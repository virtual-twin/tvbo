"""Plans how an experiment or an analysis is run by a workflow engine."""

from __future__ import annotations

import shlex
from dataclasses import dataclass, field
from typing import Any

from tvbo.run.axes import SweepAxis, dataset_subject_axis, extract_axes, narrowed_subjects
from tvbo.run.requirements import pip_spec, required
from tvbo.run.study.selection import per_subject_in_study
from tvbo.run.workflow.config import Overrides, engine_resources, holds_gpu, merge_workflow_spec
from tvbo.run.workflow.containers import container_settings
from tvbo.run.workflow.outputs import cohort_file_names
from tvbo.run.workflow.placement import place_axes, read_cells, refuse_whole_run_placement
from tvbo.run.workflow.resources import gpu_where_asked
from tvbo.specify.datamodel import Backend
from tvbo.specify.elaboration.features import TASKS, effective_backend, refuse_unoffered_method, refuse_unperformed
from tvbo.specify.elaboration.references import experiment_key, refuse_per_subject_reads_on_device, result_dependencies
from tvbo.specify.records import deep_merge
from tvbo.specify.sources.study_layout import relpath


@dataclass
class WorkflowPlan:
    """Result of planning. Drives all emitters."""

    study_key: str
    experiment_key: str | None  # None in the plan of a study that declares no experiment (study_plan)
    backend: Backend | None  # None there too, since no analysis runs on a backend
    engine: str  # local | slurm | snakemake | nextflow
    out_dir: str  # template; may contain ``{wildcard}``
    container: str | None
    container_binds: list[str]
    container_args: str | None
    retries: int
    rng: str

    vectorize_axes: list[SweepAxis] = field(default_factory=list)
    workflow_axes: list[SweepAxis] = field(default_factory=list)
    cohort_subjects: list[str] = field(
        default_factory=list
    )  # on_device: the whole cohort runs as ONE job producing these per-subject results
    cohort_result_files: list[str] = field(
        default_factory=list
    )  # canonical per-subject result filenames (build_result_path), one per cohort_subjects entry
    subject_selection: dict[str, Any] = field(
        default_factory=dict
    )  # how the cohorts the experiment reads narrowed the fan-out (SimulationExperiment.subject_selection); empty when none did

    chunk: int = 1  # cells per array task when axes are fanned; the number of array shards when the sweep is fully vectorised
    engine_block: dict[str, Any] = field(default_factory=dict)
    gpu: bool = False  # the run uses the node's GPU: the experiment, or a cell of it, declares `accelerator: gpu`, or the engine block a GPU gres
    cell_blocks: tuple[str, dict[str, dict[str, Any]]] | None = (
        None  # (wildcard, {label: block}) of each whole-run cell, where an axis sets its accelerator (read_cells)
    )
    cell_networks: list = field(
        default_factory=list, repr=False, compare=False
    )  # (pins, network) of each whole-run cell where an axis can change the network, read by the kit's check (read_cells)
    overrides: list[dict[str, Any]] = field(default_factory=list)
    requirements: list[dict[str, Any]] = field(default_factory=list)  # normalized pip/conda deps
    source_spec: str = ""  # SPEC arg for `tvbo run` (recipe path / CURIE / DB name)
    experiment_selector: str | None = None  # --experiment value picking this experiment in a study
    workflow_spec: dict[str, Any] = field(
        default_factory=dict
    )  # effective merged workflow config (study < experiment < --set)
    depends_on: list[str] = field(
        default_factory=list
    )  # experiment keys whose result seeds this run (initial_state.from_experiment)
    reference_root: str = ""  # where a launched run finds the containers it reads and does not write, passed by every launcher as `tvbo run --results-root`; `out_dir` unless the emitter states another

    def __post_init__(self) -> None:
        """A kit's runs read from its own results tree, where emission stages what they need; an emitter writing no kit states the study's results directory instead."""
        self.reference_root = self.reference_root or self.out_dir

    @property
    def container_exec_flags(self) -> str:
        """``container_binds``/``container_args`` as flags for an ``exec`` call, and ``--nv`` when the run uses a GPU.

        Apptainer and Singularity share this command line, so the Slurm and Nextflow emitters (which build the exec call themselves) and the Snakemake emitter (which hands the same string to ``--apptainer-args``) render them identically. Empty when nothing is declared, so callers can concatenate unconditionally.

        Each bind gets its own ``--bind`` rather than joining them with the comma separator: a comma is not escapable inside one ``--bind``, so a path containing one could not be expressed at all. Paths are shell-quoted because the Slurm emitters interpolate this straight into a command line, where an unquoted space would split one bind into two arguments.

        ``--nv`` binds the host's NVIDIA driver into the container, without which the image's CUDA JAX sees no GPU. It follows the declared ``container_args`` and is left out when they already hold it; on a node without a GPU the runtime only warns.
        """
        parts = ["--bind " + shlex.quote(b) for b in self.container_binds]
        if self.container_args:
            parts.append(self.container_args)
        if self.gpu and "--nv" not in (self.container_args or "").split():
            parts.append("--nv")
        return " ".join(parts)

    # ---- derived helpers --------------------------------------------------

    @property
    def subject_selection_text(self) -> str:
        """The fan-out's cohort restriction as one line, or empty when no cohort narrowed it."""
        from tvbo.specify.sources.cohort import describe_selection

        return describe_selection(self.subject_selection) if self.subject_selection else ""

    @property
    def n_workflow_cells(self) -> int:
        """Cells the workflow engine fans out: the product of the workflow axes' sizes."""
        n = 1
        for ax in self.workflow_axes:
            n *= ax.n
        return n

    @property
    def n_vectorize_cells(self) -> int:
        """Cells the backend runs inside one invocation: the product of the statically sized vectorised axes."""
        n = 1
        for ax in self.vectorize_axes:
            # A runtime-sized axis has no cell count at plan time, so it contributes no static factor to the vectorised total.
            if getattr(ax, "runtime_sized", False):
                continue
            n *= ax.n
        return n

    @property
    def n_array_tasks(self) -> int:
        """Array tasks the kit submits: one per ``chunk`` fanned cells, else ``chunk`` shards of the vectorised sweep."""
        if self.workflow_axes:
            # Fanned axes → one array task per ``chunk`` workflow cells.
            return max(1, (self.n_workflow_cells + self.chunk - 1) // self.chunk)
        # A runtime-sized sweep is split into exactly ``chunk`` array shards, each task slicing its share of the grid the backend builds; no cell-count cap, because there is no static count to cap against.
        if any(getattr(ax, "runtime_sized", False) for ax in self.vectorize_axes):
            return max(1, self.chunk)
        # Fully backend-vectorized sweep (no fanned axes): ``chunk`` is the number of SLURM array shards. Each task runs ``tvbo run --slurm-chunk=$i/N`` over 1/N of the sweep cells (the backend vmap/pmap-s its own share). Capped at the cell count so we never emit more tasks than there are cells.
        return max(1, min(self.chunk, self.n_vectorize_cells))

    @property
    def label(self) -> str:
        """What the headers of the kit's environment files name it by: its backend, or its study in a kit without one."""
        return self.backend.key if self.backend else self.study_key

    @property
    def env_name(self) -> str:
        """The name of the kit's conda environment: its study, and its experiment where it has one."""
        return "-".join(filter(None, (self.study_key, self.experiment_key))).replace(" ", "_")

    @property
    def pip_specs(self) -> list[str]:
        """The requirements a kit installs with pip, as pip-installable strings (:func:`pip_spec`), each once."""
        return list(dict.fromkeys(spec for spec in map(pip_spec, self.requirements) if spec))

    @property
    def needs_env_layer(self) -> bool:
        """Whether the kit must provision declared ``requirements`` into a run environment.

        ``requirements`` names what the study's code needs (e.g. a callable that imports ``igl``) beyond a bare tvbo. ``setup.sh`` provisions them into a ``--system-site-packages`` venv and each task prepends it to ``PYTHONPATH`` — pip resolves against the surrounding interpreter (installing only the delta) and compiles native wheels with it, so the layer is ABI-correct. This holds when the surrounding environment is a base interpreter: a conda env, or a ``container``'s image python (the venv is built via ``singularity exec`` on the image).

        It does NOT hold when a run ``venv`` is provided (``slurm.venv``): a ``--system-site-packages`` venv layered on another venv does not inherit that venv's packages (nested venvs don't chain), so pip re-resolves the FULL stack and its CPU wheels shadow the run venv's — a plain ``jaxlib`` masking ``jax[cuda]`` silently forces a CPU run. A provided venv IS the declared environment, so the kit trusts it and skips the layer (no ``setup.sh``, no ``PYTHONPATH`` prepend).
        """
        if str(self.engine_block.get("venv") or "").strip():
            return False
        return bool(self.pip_specs)

    @property
    def needs_container_layer(self) -> bool:
        """A :attr:`needs_env_layer` that layers onto a declared ``container`` specifically.

        The Slurm emitter injects the layer into the task's ``singularity exec`` via ``--env`` (container-only); the Snakemake emitter's plain ``PYTHONPATH`` prepend is substrate-agnostic and keys on :attr:`needs_env_layer` instead.
        """
        return bool(self.container and self.pip_specs)

    @property
    def container_extras_venv(self) -> str:
        """Kit-relative dir for the requirements venv (see :attr:`needs_env_layer`)."""
        return ".tvbo-extras-venv"

    @property
    def run_spec(self) -> str:
        """SPEC argument for ``tvbo run`` — the source recipe path/CURIE if known, else the ``experiment:<key>`` fallback."""
        return self.source_spec or f"experiment:{self.experiment_key}"

    @property
    def wildcards(self) -> list[str]:
        """Workflow-axis names, in the order the engine's wildcards take them."""
        return [ax.name for ax in self.workflow_axes]


def analysis_plan(
    study,
    analysis,
    overrides: dict[str, Any] | None = None,
    profile: dict[str, Any] | None = None,
    engine: str = "snakemake",
) -> tuple[dict[str, Any], dict[str, Any], list[SweepAxis]]:
    """The workflow of *analysis*'s kit rule, ``(spec, block, fanned)``: its spec, the study's ``workflow`` block refined by the analysis's own and then by the ``--set`` *overrides*, as an experiment's is; its block for the kit's *engine* (:func:`engine_resources`); and the axes of its sweep (:func:`tvbo.run.analysis.sweeps.swept_axes`) the kit fans into one rule per cell (:func:`place_axes`).

    What the analysis's own block alone decides is decided here. Its ``distribute`` places its axes, each named by its name or its parameter as an experiment's are, while the study's places the experiments and fans no analysis; ``by: workflow`` fans every axis a ``--pin`` can hold, which the axis over curated functions and an axis of a ``zip`` exploration are not. The rule holds a GPU only where the analysis asks for one, by its own block's ``gres`` or its ``execution.accelerator``, under the kit's *profile* (:func:`gpu_where_asked`).

    Raises:
        ValueError: The analysis's ``distribute.workflow`` names an axis its sweep does not hold or one no ``--pin`` holds alone, or :func:`place_axes` refuses its placement.
    """
    from tvbo.run.analysis.record import CURATED_AXIS
    from tvbo.run.analysis.sweeps import sweep_mode, swept_axes
    from tvbo.specify.elaboration.analyses import analysis_name
    from tvbo.specify.records import deep_merge

    own = merge_workflow_spec(None, analysis)
    spec = deep_merge(merge_workflow_spec(study, analysis), overrides or {})
    block = gpu_where_asked(engine_resources(spec, engine, analysis), engine_resources(own, engine, analysis), profile)
    distribute = own.get("distribute") or {}
    named = {str(a) for a in distribute.get("workflow") or []}
    if not named and str(distribute.get("by") or "auto").lower() != "workflow":
        return spec, block, []
    name, axes = analysis_name(analysis), swept_axes(analysis)
    unknown = sorted(named - {ax.parameter for ax in axes} - {ax.name for ax in axes})
    if unknown:
        raise ValueError(
            f"analysis {name!r} fans {', '.join(unknown)} through distribute.workflow, which its sweep does not hold; name its axes by name or by parameter: {', '.join(ax.parameter for ax in axes) or 'it sweeps none'}."
        )
    zipped = sweep_mode(analysis) != "product"
    held = []
    for ax in axes:
        if ax.parameter == CURATED_AXIS or zipped:
            if named & {ax.name, ax.parameter}:
                why = (
                    "invokes a curated function in each cell"
                    if ax.parameter == CURATED_AXIS
                    else "pairs its values with the other axes of a zip exploration"
                )
                raise ValueError(
                    f"analysis {name!r} fans {ax.parameter} through distribute.workflow, an axis that {why}, so no --pin holds it alone; leave it out of distribute.workflow and the rule sweeps it."
                )
            ax = SweepAxis(**{**ax.__dict__, "placement": "vectorize"})
        held.append(ax)
    return spec, block, place_axes(held, distribute)[1]


def plan(
    *,
    study_key: str,
    experiment,
    backend: str,
    engine: str = "local",
    workflow_spec: dict[str, Any] | None = None,
    overrides: list[dict[str, Any]] | None = None,
    source_spec: str = "",
    experiment_selector: str | None = None,
    study: Any = None,
) -> WorkflowPlan:
    """Compute a :class:`WorkflowPlan` from an Experiment + spec.

    *workflow_spec* mirrors the Study-level ``workflow:`` block from ``study.yaml`` (§4.10.1). Missing keys use sensible defaults, and an unset *backend* is the experiment's own (see :func:`tvbo.specify.elaboration.features.effective_backend`). *study* is the study the experiment belongs to, which tells whether an experiment it reads the result of writes one per subject (:func:`refuse_per_subject_reads_on_device`).
    """
    spec = dict(workflow_spec or {})
    bk = Backend.of(effective_backend(experiment, backend))

    distribute = dict(spec.get("distribute") or {})

    axes = extract_axes(experiment)

    # dataset.batch_mode: on_device runs the whole cohort as one job; fan_out shards per subject.
    on_device = bool(getattr(experiment, "dataset_on_device", lambda: False)())
    cohort_subjects: list[str] = []
    cohort_result_files: list[str] = []
    subject_axis = None
    depends_on = result_dependencies(experiment)
    if on_device:
        refuse_per_subject_reads_on_device(
            experiment, [d for d in depends_on if study is not None and per_subject_in_study(study, d)]
        )
        cohort_subjects = [str(s) for s in experiment.dataset_subject_ids()]
        if not cohort_subjects:
            raise ValueError(
                f"Experiment {getattr(experiment, 'id', None)!r} sets dataset.batch_mode: on_device "
                f"but no subjects were discovered, so the single cohort job's per-subject outputs "
                f"cannot be planned. Check dataset.bids_root and dataset.subjects or dataset.subjects_file."
            )
        cohort_result_files = cohort_file_names(experiment, cohort_subjects)
    else:
        subject_axis = dataset_subject_axis(experiment)
        if subject_axis is not None:
            axes = [subject_axis, *axes]
    subject_selection = narrowed_subjects(experiment) if cohort_subjects or subject_axis is not None else {}

    vectorize, workflow = place_axes(axes, distribute, bk)

    from tvbo.run.cells import refuse_renumbering, refuse_run_cell_slots

    refuse_run_cell_slots(experiment)
    whole_run = [ax for ax in axes if ax.whole_run]
    if whole_run:
        refuse_whole_run_placement(experiment, whole_run, workflow, engine, set(distribute.get("vectorize") or []), backend)
    else:
        refuse_unoffered_method(experiment, bk.key)
        refuse_unperformed(experiment, bk.key, [owner for owner in TASKS if owner != "explorations"])

    unsized = sorted(ax.parameter for ax in workflow if ax.runtime_sized)
    if unsized:
        raise ValueError(
            f"Axis {', '.join(unsized)} has cells that exist only at run time (a branch restart, a per-node parameter, `element_domains` or a `builder`), so the workflow engine has no values to fan it over. Vectorise it (`distribute.vectorize`) on a backend that can, such as tvboptim, which splits it into `chunk` array shards."
        )

    refuse_renumbering(experiment, [ax.parameter for ax in workflow])

    if on_device and workflow:
        _fanned = ", ".join(sorted(ax.parameter for ax in workflow))
        raise ValueError(
            f"An on_device cohort runs the whole cohort as ONE job, so it cannot also fan "
            f"a workflow axis ({_fanned}). Vectorise the axis (distribute.vectorize) so it "
            f"stays inside the single job, or set dataset.batch_mode: fan_out to shard per "
            f"subject instead."
        )

    chunk = int(distribute.get("chunk") or spec.get("chunk") or 1)
    engine_block = engine_resources(spec, engine, experiment)
    if "array_chunk" in engine_block:
        chunk = int(engine_block["array_chunk"])
    cell_blocks, cell_networks = read_cells(experiment, spec, engine, whole_run, backend)

    _reqs = required(study if study is not None else experiment, spec)

    return WorkflowPlan(
        **_spec_settings(spec, engine_block, study_key, experiment_key(experiment)),
        backend=bk,
        engine=engine,
        vectorize_axes=vectorize,
        workflow_axes=workflow,
        cohort_subjects=cohort_subjects,
        cohort_result_files=cohort_result_files,
        subject_selection=subject_selection,
        chunk=max(1, chunk),
        gpu=holds_gpu(experiment, engine_block, *(cell_blocks[1].values() if cell_blocks else ())),
        cell_blocks=cell_blocks,
        cell_networks=cell_networks,
        overrides=list(overrides or []),
        requirements=_reqs,
        source_spec=source_spec or "",
        experiment_selector=experiment_selector,
        depends_on=depends_on,
    )


def study_plan(
    study, *, study_key: str, workflow_spec: dict[str, Any], overrides: list[dict[str, Any]], source_spec: str, engine: str
) -> WorkflowPlan:
    """The plan of the *engine* kit of a *study* that declares no experiment, which holds what the kit's files take from its first experiment's plan otherwise: the results directory, the container and its flags, the requirements and the cluster block of *workflow_spec*, the study's ``workflow`` block with the ``--set`` *overrides* merged in. It runs nothing itself, so it names no experiment and no backend."""
    return WorkflowPlan(
        **_spec_settings(workflow_spec, engine_resources(workflow_spec, engine, study), study_key, None),
        backend=None,
        engine=engine,
        overrides=overrides,
        requirements=required(study, workflow_spec),
        source_spec=source_spec,
    )


def _spec_settings(spec: dict[str, Any], block: dict[str, Any], study_key: str, exp_key: str | None) -> dict[str, Any]:
    """The fields of a :class:`WorkflowPlan` the merged workflow *spec* and its engine *block* decide, whatever the plan runs.

    Results land in the kit's own results directory of the study layout unless ``out_dir`` names another, so a kit that travels comes back holding a derivative dataset; ``{study}`` and ``{experiment}`` in ``out_dir`` stand for the two keys, and without an *exp_key* the folders of ``out_dir`` named for the experiment are left out.
    """
    default = relpath("results")
    out_dir = str(spec.get("out_dir") or default).replace("{study}", study_key)
    if exp_key is None:
        out_dir = "/".join(part for part in out_dir.split("/") if "{experiment}" not in part) or default

    return {
        "study_key": study_key,
        "experiment_key": exp_key,
        "out_dir": out_dir.replace("{experiment}", exp_key or ""),
        **container_settings(spec, block),
        "retries": int(spec.get("retries") or 0),
        "rng": str(spec.get("rng") or "deterministic"),
        "engine_block": block,
        "workflow_spec": spec,
    }


def plan_under(study, experiment, overrides: Overrides, *, experiment_selector: str | None, **slots) -> WorkflowPlan:
    """The `plan` of *experiment* under the ``workflow`` block of *study*, refined by the experiment's own block and then by *overrides*. An experiment an openMINDS graph names comes without its study, and is selected by its id from the document the graph names."""
    if study is None and getattr(experiment, "_study_id", None):
        experiment_selector = str(experiment.id)
    return plan(
        experiment=experiment,
        study=study,
        workflow_spec=deep_merge(merge_workflow_spec(study, experiment), overrides.values),
        overrides=overrides.records,
        experiment_selector=experiment_selector,
        **slots,
    )
