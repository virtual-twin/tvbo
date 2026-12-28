"""Workflow planner.

Given a Study + Experiment + workflow spec + (resolved) backend, produce a :class:`WorkflowPlan` describing:

* which sweep axes the backend will vectorize internally,
* which axes the workflow engine must fan out as wildcards / array tasks,
* the resulting cell count, chunking, and per-cell command line.

The planner is backend-aware. It consults the capability table in :mod:`tvbo.run.backends`, so the same ``study.yaml`` produces a *different* DAG when re-rendered against a different backend. `tvbo workflow` emits the plan as a Slurm, Snakemake or Nextflow kit, and `tvbo run --shard` / `--limit` read its sweep axes to decide whether the backend can slice a run in process.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shlex
from collections.abc import Iterable
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np

from tvbo.run.backends import (
    BackendSpec,
    axis_kind_of,
    effective_backend,
    refuse_unoffered_method,
    refuse_unrun_optimizations,
    resolve_backend,
)
from tvbo.utils import is_unset

logger = logging.getLogger(__name__)

# Canonical published tvbo image. CI (``.github/workflows/docker.yml``) pushes this on every ``main``/``dev`` commit, tagged ``:<branch>``, ``:<sha>`` and ``:latest`` (default branch), and each release as its semver ``:<version>`` (:func:`container_tag`), so a registry reference tracks the source rather than a local file that goes stale.
DEFAULT_CONTAINER_IMAGE = "ghcr.io/virtual-twin/tvbo"


def container_tag(version: str) -> str:
    """The tag the docker workflow publishes the tvbo image of *version* under: the release's semver spelling (``0.9.0``, ``0.9.0-rc.1``, ``1.0.0-beta.2``), or ``latest`` for a development, post or local build, which no image is published for."""
    release = re.fullmatch(r"(\d+\.\d+\.\d+)(?:(a|b|rc)(\d+))?", version)
    if release is None:
        return "latest"
    base, kind, number = release.groups()
    return f"{base}-{ {'a': 'alpha', 'b': 'beta', 'rc': 'rc'}[kind] }.{number}" if kind else base


def default_container_tag() -> str:
    """The tag of the image built from the running CLI's source (:func:`container_tag` of its version), so a kit or a study's CI pulls that image; ``TVBO_CONTAINER_TAG`` overrides it."""
    from tvbo import __version__

    return os.environ.get("TVBO_CONTAINER_TAG") or container_tag(__version__)


def _container_repository() -> str:
    """The repository tvbo's image is pulled from: ``TVBO_CONTAINER_IMAGE``, else `DEFAULT_CONTAINER_IMAGE`."""
    return os.environ.get("TVBO_CONTAINER_IMAGE") or DEFAULT_CONTAINER_IMAGE


def _tvbo_images() -> set[str]:
    """The repositories that hold tvbo's own image: `DEFAULT_CONTAINER_IMAGE`, and the one ``TVBO_CONTAINER_IMAGE`` names when it is set."""
    return {DEFAULT_CONTAINER_IMAGE, _container_repository()}


def default_container_image() -> str:
    """``<repository>:<tag>`` of the tvbo image built from the running CLI's source, as a registry names it; each part follows its environment override (:func:`default_container_tag`, ``TVBO_CONTAINER_IMAGE``)."""
    return f"{_container_repository()}:{default_container_tag()}"


def default_container_ref() -> str:
    """The tvbo container reference used when a recipe asks for container-based execution without pinning a concrete image.

    It pulls :func:`default_container_image`, so a kit runs against the image built from the same source it was emitted with; ``TVBO_CONTAINER`` supplies a full reference verbatim instead.
    """
    return os.environ.get("TVBO_CONTAINER") or f"docker://{default_container_image()}"


_LOCAL_IMAGE_SUFFIXES = (".sif", ".simg", ".img")
_IMAGE_TRANSPORTS = ("docker-daemon:", "docker-archive:", "oci:", "oci-archive:")


def _is_bare_registry_reference(val: str) -> bool:
    """Whether *val* names a registry image without the transport that pulls it, as ``ghcr.io/org/img:tag`` or ``ubuntu:22.04`` do.

    A URI (``docker://``, ``oras://``, ``library://``), a Singularity transport (``docker-daemon:``, ``oci:`` …) or a local image file (a ``.sif``/``.simg``/``.img`` name, a path that exists, or one starting ``/``, ``.`` or ``~``) already says how to fetch it.
    """
    if "://" in val or val.startswith(_IMAGE_TRANSPORTS):
        return False
    if val.startswith(("/", ".", "~")) or val.endswith(_LOCAL_IMAGE_SUFFIXES):
        return False
    return not os.path.exists(os.path.expanduser(val))


def resolve_container_ref(raw: Any) -> str | None:
    """Resolve a recipe's declared ``container`` into a reference ``singularity exec`` / ``apptainer exec`` can pull.

    A local ``.sif``/``.simg`` path, or a reference that names its transport, passes through unchanged. A registry reference written without a transport (``ghcr.io/org/tvbo:0.7.0``, ``ubuntu``, the spellings Docker takes) gains ``docker://``, since Singularity reads a bare name as a local file path. Only tvbo's own image has its version filled in, so an unpinned request for it pulls the image built from the running CLI's source (:func:`default_container_ref`):

    - the symbolic requests ``tvbo`` / ``default``;
    - tvbo's repository written without a tag or digest (``ghcr.io/virtual-twin/tvbo``, or the repository ``TVBO_CONTAINER_IMAGE`` names), with or without ``docker://``.

    Any other reference without a tag (``ubuntu``, ``docker://rocker/r-ver``) stays untagged, so the registry's default tag applies as it would for ``docker pull``: tvbo's version is not a tag a third-party image carries.

    No container declared ⇒ ``None``: tasks run in the surrounding environment (bare, or the requirements venv ``setup.sh`` provisions — see :attr:`WorkflowPlan.needs_env_layer`). ``requirements`` are provisioned by whichever substrate the ``container`` field selects; they do NOT force a container of their own.
    """
    val = str(raw or "").strip()
    if not val:
        return None
    if val in ("tvbo", "default"):
        return default_container_ref()
    if _is_bare_registry_reference(val):
        val = f"docker://{val}"
    if val.startswith("docker://") and val.removeprefix("docker://") in _tvbo_images():
        return f"{val}:{default_container_tag()}"
    return val


# Data classes


@dataclass(frozen=True)
class SweepAxis:
    """One sweep dimension extracted from an Exploration."""

    name: str  # short identifier used as wildcard (e.g. ``G``)
    parameter: str  # dotted path (e.g. ``ReducedWongWang.G``)
    values: tuple[float, ...]
    kind: str  # AXIS_KIND (parameters | initial_conditions | ...)
    placement: str = "auto"  # auto | vectorize | workflow
    # An axis whose cells exist only at run time: a branch restart (initial_state source_point='branch') reads them from the source run's recorded branch, an axis on a per-node parameter (or swept through ``element_domains``) is expanded per node, and a ``builder`` axis is built by the backend. It splits into ``chunk`` array shards, each task slicing its share of the grid the backend builds; ``values`` is empty and ``n`` is 0.
    runtime_sized: bool = False
    whole_run: bool = False  # an axis of an `each_cell: run` exploration, whose every cell is a run of its own

    @property
    def n(self) -> int:
        """Number of values the axis sweeps; 0 for a runtime-sized axis."""
        return len(self.values)


@dataclass
class WorkflowPlan:
    """Result of planning. Drives all emitters."""

    study_key: str
    experiment_key: str | None  # None in the plan of a study that declares no experiment (study_plan)
    backend: BackendSpec | None  # None there too, since no analysis runs on a backend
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
        None  # (wildcard, {label: block}) of each whole-run cell, where an axis sets its accelerator (_read_cells)
    )
    cell_networks: list = field(
        default_factory=list, repr=False, compare=False
    )  # (pins, network) of each whole-run cell where an axis can change the network, read by the kit's check (_read_cells)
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
        from tvbo.data.cohort import describe_selection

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
        return self.backend.name if self.backend else self.study_key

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

    def cell_iter(self) -> Iterable[dict[str, float]]:
        """Iterate over the cartesian product of *workflow* axes."""
        if not self.workflow_axes:
            yield {}
            return
        from itertools import product

        names = [ax.name for ax in self.workflow_axes]
        for combo in product(*(ax.values for ax in self.workflow_axes)):
            yield dict(zip(names, combo, strict=True))


# Sweep extraction


def domain_values(ax) -> tuple[float, ...]:
    """The numbers the ``domain`` of *ax* spans, its point count from :func:`tvbo.utils.range_point_count` as the generated grid counts it; empty without a domain."""
    from tvbo.utils import range_point_count

    dom = getattr(ax, "domain", None)
    if dom is None:
        return ()
    lo = float(getattr(dom, "lo", 0.0))
    hi = float(getattr(dom, "hi", 0.0))
    n = range_point_count(dom)
    log = bool(getattr(dom, "log_scale", False))
    if n <= 1:
        return (lo,)
    if log:
        return tuple(float(v) for v in np.logspace(np.log10(lo), np.log10(hi), n))
    return tuple(float(v) for v in np.linspace(lo, hi, n))


def _axis_values(ax, whole_run: bool = False) -> tuple[float | int | str, ...]:
    """The label of each point of an ExplorationAxis: the labels of the values it lists (:func:`tvbo.run.cells.axis_labels`), kept as written where every one is an integer (:func:`tvbo.utils.is_int`), so a sweep over integers is laid out on integer coordinates, and otherwise each number a float, except a boolean on the axis of a *whole_run* exploration, whose slot takes it as written, and each other label, such as an IRI, as written; else the numbers its ``domain`` spans (:func:`domain_values`). An axis reads the numbers it lists as floats (:class:`tvbo.behaviour.exploration.ExplorationAxisBehaviour`)."""
    from tvbo.run.cells import axis_labels
    from tvbo.utils import is_int

    vals = axis_labels(ax) if getattr(ax, "explored_values", None) else []
    if vals:
        integer = all(map(is_int, vals))
        return tuple(
            v if integer or (whole_run and isinstance(v, bool)) or not isinstance(v, (int, float)) else float(v) for v in vals
        )
    return domain_values(ax)


def experiment_key(exp: Any) -> str:
    """The canonical short key for an experiment.

    An explicit ``key`` if set, else its ``id`` (the usual identifier, e.g. ``40``), else ``name``. Used for job names, result stems, and kit paths so they read ``…-40`` rather than a generic fallback — one source of truth shared by every emitter. :func:`tvbo.run.study.experiment_ids` is the wider *match* set ``--experiment`` selects by.
    """
    return str(getattr(exp, "key", None) or getattr(exp, "id", None) or getattr(exp, "name", None) or "experiment")


def _short_name(parameter: str) -> str:
    """Pick a wildcard-friendly short name from a dotted parameter path."""
    return parameter.rsplit(".", 1)[-1] or parameter.replace(".", "_")


def dynamics_parameter(experiment, path: str) -> tuple[str, Any]:
    """Where the parameter reference *path* binds, as :func:`tvbo.templates.tvboptim.utils.parameter_keypath` resolves it, and the dynamics parameter it names when that is the dynamics (``None`` when it binds a coupling, an external input or a reserved scope, or the model declares no parameter of that name)."""
    from tvbo.templates.tvboptim.utils import active_stimulus_events, parameter_keypath
    from tvbo.utils import network_couplings

    binds = parameter_keypath(
        path,
        couplings=network_couplings(getattr(experiment, "network", None)),
        external={str(event.name) for event in active_stimulus_events(experiment)},
    )
    leaf = path.rsplit(".", 1)[-1]
    params = getattr(getattr(experiment, "dynamics", None), "parameters", None) or {}
    return binds, params.get(leaf) if binds == f"dynamics.{leaf}" else None


def is_per_node(param, leaf: str, nodes: list) -> bool:
    """Whether the dynamics parameter *param* holds one value per node: its shape spans ``n_nodes``, or a node declares it at a value of its own, which the generated code promotes to a per-node array; a node that names it without a value keeps the shared one."""
    from tvbo.adapters.base import BaseAdapter

    if "n_nodes" in str(getattr(param, "shape", None) or ""):
        return True
    shared = getattr(param, "value", None)
    declared = (BaseAdapter.parse_node_parameters(nd).get(leaf) for nd in nodes)
    return any(value is not None and value != shared for value in declared)


def _expands_per_node(experiment, path: str) -> bool:
    """Whether an exploration axis on *path* sweeps a per-node dynamics parameter, which the generated grid expands into an axis per node.

    A reference in a reserved scope that tvboptim's keypath resolver cannot bind (a Brian2 projection's ``network.edges.<label>.weight``, a network parameter only `--pin` writes) names no dynamics parameter, so it is not one; the backend that renders the axis decides whether it can sweep it.
    """
    try:
        _binds, param = dynamics_parameter(experiment, path)
    except ValueError:
        return False
    nodes = list(getattr(getattr(experiment, "network", None), "nodes", None) or [])
    return param is not None and is_per_node(param, path.rsplit(".", 1)[-1], nodes)


def extract_axes(experiment) -> list[SweepAxis]:
    """Collect every ExplorationAxis declared on *experiment*.

    The axis kind is inferred from the parameter path (see :func:`tvbo.run.backends.axis_kind_of`); placement defaults to ``"auto"`` and is resolved by :func:`plan`. The axes of an exploration whose every cell is a whole run (:func:`tvbo.run.cells.runs_each_cell`) come last, sorted by parameter, and are placed on the workflow, except one that reads its point from a reference (``values``), which is one point every cell runs at (:func:`tvbo.run.cells.referenced_pins`) and fans nothing out; such ``values`` beside another source of points, or on the seed axis, is refused here (:func:`tvbo.behaviour.experiment.axis_values`), and so is a ``name`` on an axis of any other exploration, whose dimension the backend names by the parameter.
    """
    from tvbo.behaviour.experiment import axis_values
    from tvbo.run.cells import runs_each_cell
    from tvbo.utils import as_list

    explorations = as_list(getattr(experiment, "explorations", None))
    declared = [
        (ax, False) for expl in explorations if not runs_each_cell(expl) for ax in as_list(getattr(expl, "space", None))
    ]
    declared += sorted(
        (
            (ax, True)
            for expl in explorations
            if runs_each_cell(expl)
            for ax in as_list(getattr(expl, "space", None))
            if axis_values(ax) is None
        ),
        key=lambda item: str(getattr(item[0], "parameter", "") or ""),
    )

    # A from_experiment:branch experiment restarts an analysis over a sibling run's whole recorded branch: its exploration axes carry no domain (values come from the branch at run time), so they are runtime-sized shard axes rather than statically-valued grids.
    _ini = getattr(experiment, "initial_state", None)
    _is_branch = (
        _ini is not None
        and str(getattr(_ini, "method", "") or "") == "from_experiment"
        and str(getattr(_ini, "source_point", "") or "endpoint") == "branch"
    )

    out: list[SweepAxis] = []
    seen: set[str] = set()
    for ax, whole_run in declared:
        param = str(getattr(ax, "parameter", "") or "")
        if not param:
            continue
        if not whole_run and getattr(ax, "name", None):
            raise ValueError(
                f"exploration axis {param!r} states the name {ax.name!r}, and a sweep the backend evaluates in one program names its dimension by the axis's parameter; only an axis of an exploration whose every cell is a whole run (`each_cell: run`) names its dimension in the container its cells are gathered into."
            )
        name = _short_name(param)
        # Disambiguate clashing wildcard names.
        uniq = name
        i = 2
        while uniq in seen:
            uniq = f"{name}{i}"
            i += 1
        seen.add(uniq)
        _branch_axis = _is_branch and getattr(ax, "domain", None) is None and not getattr(ax, "explored_values", None)
        runtime_sized = (
            _branch_axis
            or bool(getattr(ax, "element_domains", None))
            or getattr(ax, "builder", None) is not None
            or getattr(ax, "values", None) is not None
            or _expands_per_node(experiment, param)
        )
        out.append(
            SweepAxis(
                name=uniq,
                parameter=param,
                values=() if runtime_sized else _axis_values(ax, whole_run),
                kind=axis_kind_of(param),
                placement="workflow" if whole_run else "auto",
                runtime_sized=runtime_sized,
                whole_run=whole_run,
            )
        )
    return out


def gathered_axes(experiment) -> tuple[dict[str, tuple], frozenset[str]]:
    """What a gather of *experiment*'s pinned cells places them by (:func:`tvbo.data.types.reassemble_experiment_results`): each exploration axis's declared values by parameter, empty for an axis sized at run time, and the parameters of the axes whose every cell is a whole run. A whole-run axis on a numeric slot is labelled in the type of that slot (:func:`tvbo.run.cells.slot_type`), so a seed axis reads ``0, 1, …`` and a float parameter ``1.0, 2.0, …``; any other axis by the labels of its values (:func:`tvbo.run.cells.axis_labels`), such as the IRIs of the models a ``dynamics`` axis sets."""
    from tvbo.run.cells import slot_type

    axes = extract_axes(experiment)
    whole_run = frozenset(ax.parameter for ax in axes if ax.whole_run)

    def labels(ax):
        kind = slot_type(experiment, ax.parameter)
        return tuple(kind(v) for v in ax.values) if ax.whole_run and kind in (int, float) else ax.values

    return {ax.parameter: labels(ax) for ax in axes}, whole_run


def _dataset_subject_axis(experiment) -> SweepAxis | None:
    """A workflow-fanned ``subject`` axis when the experiment has a per-subject target.

    Values are the cohort subject IDs (from ``experiment.dataset_subject_ids()``); each fanned cell runs ``tvbo run … --subject <sub>`` so the run resolves that subject's empirical target. Returns ``None`` when the experiment declares no dataset-sourced observation. An experiment that reads a cohort raises instead where its fan-out would silently vanish, and so does one whose dataset names its subjects in a file (``subjects_file``), since a list that cannot be read is no reason to run without one: when the enumeration fails, when the cohorts leave none of the dataset's subjects (:func:`_subject_selection`), and when a network read per subject (:func:`per_subject_cohorts`), which has nothing to be built from without a subject, finds none.
    """
    ids_fn = getattr(experiment, "dataset_subject_ids", None)
    if not callable(ids_fn):
        return None
    cohorts = getattr(experiment, "referenced_cohorts", list)()
    try:
        subjects = list(ids_fn())
    except Exception:
        if cohorts or getattr(getattr(experiment, "dataset", None), "subjects_file", None):
            raise
        return None
    if not subjects:
        if per_subject_cohorts(experiment) or _subject_selection(experiment):
            raise ValueError(
                f"experiment {getattr(experiment, 'id', None)!r}: it reads cohort(s) {getattr(experiment, 'per_subject_cohorts', list)()} per subject, but its dataset "
                "yields no subject that is a member of each. Declare the dataset's subjects (`subjects` or `subjects_file`) or a dataset-sourced observation, or check the cohort's members."
            )
        return None
    return SweepAxis(
        name="subject",
        parameter="dataset.active_subject",
        values=tuple(str(s) for s in subjects),
        kind="subjects",
        placement="workflow",
    )


def per_subject_cohorts(experiment) -> list[str]:
    """The cohorts *experiment*'s network reads one member of per run (:meth:`Network.per_subject_cohorts`); empty for an experiment with no network, or one that reads none."""
    return getattr(getattr(experiment, "network", None), "per_subject_cohorts", list)()


def _subject_selection(experiment) -> dict:
    """How the cohorts the experiment reads per subject (:meth:`SimulationExperiment.per_subject_cohorts`) narrowed its fan-out, or ``{}`` when none did."""
    select = getattr(experiment, "subject_selection", None)
    selection = select() if callable(select) else {}
    return selection if selection.get("cohorts") else {}


# Planner


def _norm_requirement(item) -> dict[str, Any]:
    """Normalize a dep (``'libigl>=2.5'`` string, a dict, or a SoftwareRequirement object) into ``{package, version_spec, source_url, ecosystem, role}`` for the env-file emitters and the check before a run.

    The deprecated ``version`` pins exactly (``==<version>``) where no ``version_spec`` is given, and the deprecated ``url``, a homepage, is not an install source. A string and a requirement with no ``ecosystem`` are ``pypi``, and one with no ``role`` is ``runtime``.
    """
    if item is None:
        return {}
    if isinstance(item, str):
        m = re.match(r"^\s*([A-Za-z0-9_.\-]+)\s*(.*)$", item)
        if not m:
            return {}
        item = {"package": m.group(1), "version_spec": m.group(2).strip() or None}
    get = item.get if isinstance(item, dict) else (lambda k, d=None: getattr(item, k, d))
    version = get("version")
    ecosystem = get("ecosystem")
    role = get("role")
    return {
        "package": get("package") or get("name"),
        "version_spec": get("version_spec") or (f"=={version}" if version else None),
        "source_url": get("source_url"),
        "ecosystem": str(getattr(ecosystem, "value", ecosystem) or "pypi"),
        "role": str(getattr(role, "value", role) or "runtime"),
    }


_WEAK_ROLES = ("dev", "optional")  # weakest first; every other role is needed to run


def _normalised(items) -> list[dict[str, Any]]:
    """Each of *items* normalised by :func:`_norm_requirement` and listed once per install (package, version, source and ecosystem), dropping any that names neither a package nor a source. A package declared in several roles keeps the strongest: any role a run needs, then ``optional``, then ``dev``."""
    strength = {role: rank for rank, role in enumerate(_WEAK_ROLES)}
    found: dict[tuple, dict[str, Any]] = {}
    for requirement in map(_norm_requirement, items):
        if not (requirement.get("package") or requirement.get("source_url")):
            continue
        install = tuple(v for k, v in requirement.items() if k != "role")
        held = found.setdefault(install, requirement)
        if strength.get(requirement["role"], len(_WEAK_ROLES)) > strength.get(held["role"], len(_WEAK_ROLES)):
            found[install] = requirement
    return list(found.values())


def _declared(node) -> Iterable:
    """The requirements every ``environment`` in *node*'s tree lists, at any depth: a study's, its analyses', experiments', observations' and continuations', and those of each function and PDE solver they use.

    A ``Provenance`` records the packages a run loaded rather than those its code needs, so no record is read, and an environment that names an interpreter of its own (:func:`tvbo.data.analysis_io.interpreter_environment`) holds its packages there, so this interpreter and its kit are not asked for them.
    """
    from pydantic import BaseModel

    from tvbo.data.analysis_io import interpreter_environment
    from tvbo.datamodel.pydantic import Provenance
    from tvbo.utils import environment_requirements

    containers = (BaseModel, dict, list, tuple)

    def walk(node) -> Iterable:
        if isinstance(node, Provenance):
            return
        if isinstance(node, BaseModel):
            if interpreter_environment(node) is None:
                yield from environment_requirements(node)
            items = (getattr(node, name) for name in type(node).model_fields if name != "environment")
        elif isinstance(node, dict):
            items = node.values()
        elif node and isinstance(node[0], containers):  # a list of numbers, such as a matrix row, holds no environment
            items = node
        else:
            return
        for item in items:
            if isinstance(item, containers):
                yield from walk(item)

    if isinstance(node, containers):
        yield from walk(node)


def declared_requirements(owner) -> list[dict[str, Any]]:
    """Every package *owner* (a study or an experiment) and everything below it declare under ``environment``, normalised (:func:`_normalised`), so the kit's requirements, the provenance record and anything else that asks what a study's code needs read one answer."""
    return _normalised(_declared(owner))


def pip_spec(requirement: dict[str, Any]) -> str | None:
    """A normalised requirement (:func:`_norm_requirement`) as pip installs it, ``pkg>=x`` or its source URL; None for a package of another ecosystem, which is not pip's to install."""
    if requirement.get("ecosystem", "pypi") != "pypi":
        return None
    if requirement.get("source_url"):
        return str(requirement["source_url"])
    package = requirement.get("package")
    return f"{package}{requirement.get('version_spec') or ''}" if package else None


def required(owner, workflow_spec: dict[str, Any], declared: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    """What a run of *owner* needs installed: the ``requirements`` of its *workflow_spec* where that block sets them, which replace the declared ones, else :func:`declared_requirements`, or *declared* where the caller already read them; never a ``dev`` package, which is needed to build rather than to run."""
    from tvbo.utils import as_list

    if workflow_spec.get("requirements"):
        declared = _normalised(as_list(workflow_spec["requirements"]))
    elif declared is None:
        declared = declared_requirements(owner)
    return [r for r in declared if r["role"] != "dev"]


def unmet_requirements(*owners) -> list[tuple[str, str]]:
    """Each ``pypi`` package a run of *owners* needs that this interpreter lacks or holds at a version its ``version_spec`` excludes, as its pip spec and why.

    What a run needs is what a kit of each owner installs (:func:`required` under each experiment's ``workflow`` block merged onto the study's, or under the owner's own block when it holds no experiments, and the ``requirements`` each analysis's block sets, :func:`kit_requirements`) but the ``optional`` packages, which the run uses where they are installed.
    """
    from importlib.metadata import PackageNotFoundError, version

    from packaging.specifiers import InvalidSpecifier, SpecifierSet
    from packaging.version import InvalidVersion

    from tvbo.utils import as_list

    needs = []
    for owner in owners:
        own = declared_requirements(owner)
        blocks = [merge_workflow_spec(owner, e) for e in as_list(getattr(owner, "experiments", None))] or [
            merge_workflow_spec(owner)
        ]
        needs += [r for block in blocks for r in required(owner, block, own)]
        needs += [
            r for a in as_list(getattr(owner, "analyses", None)) for r in required(owner, merge_workflow_spec(owner, a), [])
        ]
    unmet = []
    for requirement in _normalised(needs):
        spec, package, version_spec = pip_spec(requirement), requirement.get("package"), requirement.get("version_spec")
        if spec is None or package is None or requirement["role"] == "optional":
            continue
        try:
            installed = version(package)
        except PackageNotFoundError:
            unmet.append((spec, "not installed"))
            continue
        if not version_spec:
            continue
        try:
            if not SpecifierSet(version_spec).contains(installed, prereleases=True):
                unmet.append((spec, f"{installed} installed"))
        except InvalidSpecifier:
            unmet.append((spec, f"`{version_spec}` is not a version specifier"))
        except InvalidVersion:
            unmet.append((spec, f"{installed} installed, which is not a PEP 440 version"))
    return unmet


def kit_requirements(plans, extra: Iterable[dict[str, Any]] = ()) -> list[dict[str, Any]]:
    """What the one environment of a kit running every rule of *plans* needs: each plan's requirements (its workflow block's where it sets them, else the declared ones) and the *extra* its other rules' blocks set, such as an analysis's, listed once."""
    return _normalised([*(r for p in plans for r in p.requirements), *extra])


def _normalize_env(raw) -> list[dict[str, str]]:
    """Canonicalise an engine block's ``env`` into a shell-ready list.

    Accepts every shape :func:`_pairs_to_map` does — the YAML list form ``[{name, value}]`` and the mapping form ``{NAME: value}`` produced by ``--set slurm.env.NAME=value`` — so a name given twice keeps its last value. Booleans lower to ``true``/``false``; every value is shell-quoted so the template can emit ``export NAME=value`` verbatim without branching on shape or escaping.
    """
    return [{"name": name, "value": shlex.quote(value)} for name, value in _named_values(raw)]


def _pairs_to_map(items) -> dict[str, Any]:
    """Flatten a name-keyed slot (YAML ``[{name, value}]`` list or schema/CLI map) into a plain ``{name: value}`` dict."""
    if isinstance(items, dict):
        return {k: (v.get("value") if isinstance(v, dict) else v) for k, v in items.items()}
    out: dict[str, Any] = {}
    if isinstance(items, (list, tuple)):
        for item in items:
            if isinstance(item, dict) and item.get("name") is not None:
                out[item["name"]] = item.get("value")
    return out


#: Engine-block slots that are name-keyed lists in YAML but must merge by name.
_ENGINE_MAP_SLOTS = ("env", "options")


def _canonicalize_engine_maps(block: dict) -> dict:
    """Rewrite each engine block's name-keyed slots (env, options) to maps in place.

    The YAML author writes ``env: [{name, value}]`` (a list) while ``--set slurm.env.X=v`` yields a mapping; representing both as a name-keyed map lets the workflow merge (study < experiment < --set) override single entries by name instead of replacing the whole list. The plan later lowers each map back to a list via :func:`_normalize_env` / :func:`_normalize_directives`.
    """
    for engine in ("slurm", "snakemake", "nextflow"):
        eng = block.get(engine)
        if isinstance(eng, dict):
            for slot in _ENGINE_MAP_SLOTS:
                if slot in eng:
                    eng[slot] = _pairs_to_map(eng[slot])
    return block


def _normalize_directives(raw) -> list[dict[str, str]]:
    """Canonicalise an engine block's ``options`` into a ``[{name, value}]`` list.

    Same name-keyed shapes as :func:`_normalize_env`, but the values are scheduler directive tokens (e.g. a Slurm ``#SBATCH --<name>=<value>`` line), not shell words, so they are emitted verbatim rather than shell-quoted.
    """
    return [{"name": name, "value": value} for name, value in _named_values(raw)]


def _named_values(raw) -> list[tuple[str, str]]:
    """``(name, value)`` string pairs of a name-keyed slot, booleans lowered to ``true``/``false`` and nameless entries dropped."""
    return [
        (str(name), str(value).lower() if isinstance(value, bool) else str(value))
        for name, value in _pairs_to_map(raw).items()
        if name is not None
    ]


def _as_lines(raw) -> list[str]:
    """Normalize a shell-line field (``setup``) to a list of strings.

    A string (or any scalar) becomes a single line; a list/tuple is stringified per element. So ``--set slurm.setup="conda activate env"`` yields one line, not one line per character, and a bare scalar does not raise.
    """
    if raw is None:
        return []
    if isinstance(raw, (list, tuple)):
        return [str(x) for x in raw]
    return [str(raw)]


#: Slurm's ``--mem`` suffixes as multiples of a mebibyte: Slurm sizes are binary (``--mem=8G`` reserves 8 GiB = 8192 MiB) and Snakemake's ``mem_mb`` is handed back to it as a bare number in the same unit, so a decimal conversion would reserve ~2.4% less than the recipe asked for and OOM-kill a task sized to its own declared limit.
_MEM_UNIT_MIB = {"K": 1 / 1024, "M": 1, "G": 1024, "T": 1024**2, "P": 1024**3}


def mem_mb(mem) -> int | None:
    """``'8G'``/``'8GB'``/``'512M'``/``'2000'`` -> integer mebibytes.

    Feeds Snakemake's ``mem_mb`` resource, which the SLURM executor renders as ``--mem``. Every suffix ``sbatch --mem`` accepts is understood; an unrecognised one returns ``None`` rather than a wrong number, and the caller omits the resource. A sub-mebibyte request rounds up to 1, since 0 would reserve nothing.
    """
    if not mem:
        return None
    s = str(mem).strip().upper().rstrip("B")
    factor = _MEM_UNIT_MIB.get(s[-1:], None)
    try:
        if factor is not None:
            return max(1, int(float(s[:-1]) * factor))
        return max(1, int(float(s)))
    except ValueError:
        return None


def runtime_minutes(t) -> int | None:
    """A SLURM walltime -> integer minutes, for Snakemake's ``runtime`` resource.

    Accepts every spelling ``sbatch --time`` documents: ``minutes``, ``minutes:seconds``, ``hours:minutes:seconds``, ``days-hours``, ``days-hours:minutes`` and ``days-hours:minutes:seconds``. The day-prefixed forms matter — without them a ``3-00:00:00`` walltime parses as nothing, the ``runtime`` resource is omitted, and jobs silently inherit the partition default instead of the declared limit. Any leftover seconds round up to a whole minute. Returns ``None`` when unset or unparseable.
    """
    if not t:
        return None
    s = str(t).strip()
    day_part, sep, clock = s.partition("-")
    try:
        days = int(day_part) if sep else 0
        parts = [int(x) for x in (clock if sep else s).split(":")]
        if sep:  # days-hours[:minutes[:seconds]]
            hours, minutes, seconds = (parts + [0, 0])[:3]
        elif len(parts) == 3:  # hours:minutes:seconds
            hours, minutes, seconds = parts
        elif len(parts) == 2:  # minutes:seconds
            hours, minutes, seconds = 0, parts[0], parts[1]
        else:  # bare minutes
            hours, minutes, seconds = 0, parts[0], 0
        return days * 1440 + hours * 60 + minutes + (1 if seconds else 0)
    except (ValueError, IndexError):
        return None


def _requests_gpu(gres) -> bool:
    """Whether a SLURM ``gres`` asks for a GPU: ``gpu``, ``gpu:2`` or ``gpu:a100:1``, alone or as one entry of a comma-separated list."""
    return any(entry.split(":", 1)[0].strip() == "gpu" for entry in str(gres or "").split(","))


def _accelerator(owner) -> str:
    """The ``execution.accelerator`` *owner*, an experiment or an analysis, declares, lower-cased; empty when it declares none."""
    return str(getattr(getattr(owner, "execution", None), "accelerator", "") or "").lower()


def holds_gpu(owner, *blocks: dict[str, Any]) -> bool:
    """Whether a job of *owner*, an experiment or an analysis, runs on a GPU: it declares the ``gpu`` accelerator, or one of its engine *blocks* asks for one (``gres``)."""
    return _accelerator(owner) == "gpu" or any(_requests_gpu(b.get("gres")) for b in blocks)


def host_block(block: dict[str, Any]) -> dict[str, Any]:
    """*block* without its ``gres`` allocation, for a job that computes on the host: the ``gres`` and the ``options`` declared with it are dropped, and its partition is emptied, which a Snakemake rule renders as ``slurm_partition=""`` so the job runs on the cluster's default partition and not on the profile's, which a GPU study sets to its GPU one."""
    return {**{k: v for k, v in block.items() if k not in ("gres", "options")}, "partition": ""}


def gpu_where_asked(block: dict[str, Any], own: dict[str, Any], profile: dict[str, Any] | None = None) -> dict[str, Any]:
    """The allocation of a rule that holds a GPU only where *own*, the block its own declaration sets, asks for one, out of *block*, the block it inherits merged with *own*: any other runs on the host (:func:`host_block`), on the partition and with the options *own* names, if any. Where only the kit's *profile*, the block its default partition comes from, asks for a GPU, a rule that names no partition, or the profile's, would land on the profile's GPU partition, so its partition alone is emptied and its options are kept. A GPU the study's block or a ``--set`` override asks for is the experiments'."""
    if own.get("gres"):
        return block
    if block.get("gres"):
        return host_block(block) | {k: own[k] for k in ("partition", "options") if k in own}
    profile = profile or {}
    if profile.get("gres") and block.get("partition") in (None, profile.get("partition")):
        return {**block, "partition": own.get("partition", "")}
    return block


_UNASKED = {"gres": '""', "nvmap_max": 0}
"""What the job of a cell takes for a resource its own block asks none of, where another cell's does (:func:`rule_resources`): no ``gres``, and an uncapped batch."""

_ATTEMPT = "lambda wildcards, attempt: "
"""How a resource that rises with each attempt opens (:func:`rule_resources`)."""


def rule_resources(
    block: dict[str, Any],
    retries: int = 0,
    caps_batch: bool = False,
    cells: tuple[str, dict[str, dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """The Snakemake ``resources:`` of a rule allocated *block*, each ``{key: python literal}`` as the rule renders it.

    The SLURM executor reads ``cpus_per_task``, ``mem_mb`` and ``runtime`` (:func:`mem_mb`, :func:`runtime_minutes`) plus ``slurm_partition`` and ``slurm_account``, which are per rule since an experiment or an analysis declares its own; the profile carries the study-wide default for a rule that declares none, and an empty partition (:func:`host_block`) overrides it with the cluster's default. A ``gres`` is the executor's own resource, since it builds ``--gres`` itself and rejects the flag in ``slurm_extra``. ``options`` pass through verbatim: a number bare, any other value quoted. With *retries*, each attempt raises the rule's time and its memory, except that a rule holding a ``gres`` whose code *caps_batch* (an experiment's, which reads ``TVBO_NVMAP_MAX``) keeps its host memory and caps its on-device batch instead (``nvmap_max``, a resource, since Snakemake hands ``attempt`` to resource callables only).

    With *cells* (:attr:`WorkflowPlan.cell_blocks`), ``(wildcard, {label: block})``, each job takes the resources of its own cell's block in place of *block*'s, those of each cell computed as above: a resource every cell takes alike is that one, and any other is read by the job's wildcard, a cell whose block asks none of it taking :data:`_UNASKED`'s, so a cpu cell's memory rises with each attempt while a gpu cell keeps its memory and caps its batch.
    """
    if cells:
        wildcard, blocks = cells
        each = {label: rule_resources(b, retries, caps_batch) for label, b in blocks.items()}
        out = {}
        for key in dict.fromkeys(k for resources in each.values() for k in resources):
            values = {label: resources.get(key, _UNASKED.get(key)) for label, resources in each.items()}
            if len(set(map(str, values.values()))) == 1:
                out[key] = next(iter(values.values()))
            else:
                taken = ", ".join(f"{label!r}: {str(v).removeprefix(_ATTEMPT)}" for label, v in values.items())
                out[key] = f"{_ATTEMPT}{{{taken}}}[wildcards.{wildcard}]"
        return out
    out: dict[str, Any] = {}
    if block.get("cpus_per_task"):
        out["cpus_per_task"] = int(block["cpus_per_task"])
    for key, value in (("mem_mb", mem_mb(block.get("mem"))), ("runtime", runtime_minutes(block.get("time")))):
        if value is not None:
            out[key] = value
    if block.get("partition") is not None:
        out["slurm_partition"] = json.dumps(str(block["partition"]))
    if block.get("account"):
        out["slurm_account"] = json.dumps(str(block["account"]))
    if block.get("gres"):
        out["gres"] = json.dumps(str(block["gres"]))
    for opt in block.get("options") or []:
        value = str(opt["value"])
        out[opt["name"]] = int(value) if value.lstrip("-").isdigit() else json.dumps(value)
    if retries:
        capped = caps_batch and bool(block.get("gres"))
        for key in [k for k in out if k == "runtime" or (k == "mem_mb" and not capped)]:
            out[key] = f"{_ATTEMPT}{out[key]} * attempt"
        if capped:
            out["nvmap_max"] = f"{_ATTEMPT}0 if attempt <= 1 else max(1, 8 // (attempt - 1))"
    return out


def gather_block(block: dict[str, Any]) -> dict[str, Any]:
    """The allocation of the gather over the cells of a rule allocated *block*: the gather reads the cells back from disk and computes nothing, so the gather of a rule holding a ``gres``, a GPU's or any other, runs on the host (:func:`host_block`) with the rule's time and account and none of its cores, memory or options."""
    if not block.get("gres"):
        return block
    host = host_block(block)
    return {k: host[k] for k in ("time", "account", "partition") if k in host}


def gather_resources(block: dict[str, Any], retries: int = 0) -> dict[str, Any]:
    """The Snakemake resources of a gather allocated *block* (:func:`gather_block`): those of a rule (:func:`rule_resources`), its memory sized by the parts on disk, 2 GB for the interpreter plus 12 x the parts and at least what *block* declares, raised with each retry. A gather peaks at about three times the decompressed grid for an experiment's pinned cells (measured: 451 MB of cells, a 1.44 GB grid, a 4.6 GB peak) and about twice it for an analysis's, both within the budget."""
    floor = mem_mb(block.get("mem")) or 0
    return {
        **rule_resources(block, retries),
        "mem_mb": f"lambda wildcards, input, attempt: max({floor}, 2048 + 12 * int(input.size_mb)) * attempt",
    }


SUBJECT_AXIS = "dataset.active_subject"
"""The parameter a dataset fan-out's axis names: one cell per subject."""


def _wildcard(name: str) -> str:
    """A Snakemake wildcard placeholder, doubled for the f-string that carries it.

    Every emitted path lands inside an f-string that interpolates ``OUT_DIR``; a single brace would make the f-string evaluate the wildcard name as a Python variable. Doubling leaves the literal ``{name}`` that Snakemake's ``expand()`` / ``output:`` need.
    """
    return "{{" + name + "}}"


def cell_out_relpath(ep: dict, wildcard=_wildcard) -> str:
    """Per-cell output path under ``results/<key>/`` — exactly the file ``tvbo run`` writes.

    A dataset (subject) fan-out writes ``sub-<subject>_<stem>.h5``; an exploration fan writes one nested ``<axis>=<val>/…/<stem>.h5`` per cell; a sharded sweep writes ``shards/<stem with split-<i>>.h5`` per shard, the name ``tvbo run --shard`` gives it; a group run writes ``<stem>.h5``.
    *wildcard* spells an axis's placeholder in the launcher's own syntax. The default is Snakemake's, doubled (see :func:`_wildcard`) so the carrying f-string leaves it intact.
    This is the single source of truth for the fanned-cell path — the Snakefile's cell rule and gather rule and the Nextflow task's output directory resolve to the same pattern.
    """
    axes = ep["axes"]
    stem = ep["result_stem"]
    if len(axes) == 1 and axes[0]["parameter"] == SUBJECT_AXIS:
        return "sub-" + wildcard("subject") + "_" + stem + ".h5"
    if len(axes) == 1 and axes[0]["parameter"] == SHARD_AXIS:
        first = "split-" + shard_label(0)
        if ep["shard_stem"].count(first) != 1:
            raise ValueError(
                f"experiment {ep['key']}: its shard result stem {ep['shard_stem']!r} does not name the shard once as {first!r}, so the kit cannot say which file each shard writes."
            )
        return "shards/" + ep["shard_stem"].replace(first, "split-" + wildcard(axes[0]["name"])) + ".h5"
    if axes:
        return "/".join("{}={}".format(a["name"], wildcard(a["name"])) for a in axes) + "/" + stem + ".h5"
    return stem + ".h5"


def analysis_cell_relpath(output: str, axes: list[dict], wildcard=_wildcard) -> str:
    """The path under the kit's results where one cell of an analysis whose container is *output* writes, its sweep fanned over *axes*: beside the container, under ``<name>_cells/``, the cell's own path as an experiment's (:func:`cell_out_relpath`), each axis spelled by *wildcard*."""
    cells = {"axes": axes, "result_stem": output.removesuffix(".h5")}
    return f"{output.removesuffix('_result.h5')}_cells/{cell_out_relpath(cells, wildcard)}"


SHARD_AXIS = "sweep.shard"
"""The parameter name of the axis a sharded sweep fans over: its values are the shards' labels, not values of a model parameter."""


def shard_label(index: int) -> str:
    """Shard *index* as the ``split-`` entity of its result file spells it, which is also what ``--shard`` reads back as the index."""
    return f"{int(index):04d}"


def gathers(ep: dict) -> bool:
    """Whether the experiment's jobs each write a part of one result, which a gather job then assembles: a sweep fanned over some of its axes or cut into shards, each job sweeping the rest, or the cells of an exploration whose every cell is a whole run (``ep["whole_run"]``). A per-subject fan-out writes one result per subject and gathers nothing, and any other fan over every axis leaves each job its base run alone, which holds none of the exploration's output a run of the whole sweep writes, so its cells stay as they are. An analysis rule states it as ``gathers`` (:func:`tvbo.cli.workflow._kit_analyses`)."""
    if "gathers" in ep:
        return ep["gathers"]
    return (
        bool(ep["axes"])
        and bool(ep.get("vectorized") or ep.get("whole_run"))
        and not cohort_out_relpaths(ep)
        and all(a["parameter"] != SUBJECT_AXIS for a in ep["axes"])
    )


def result_relpath(ep: dict, wildcard=_wildcard) -> str:
    """The path under ``results/<key>/`` a reader of the experiment waits for: the gathered ``<stem>.h5`` of a fanned or sharded sweep (:func:`gathers`), else what its one rule writes (:func:`cell_out_relpath`)."""
    return ep["result_stem"] + ".h5" if gathers(ep) else cell_out_relpath(ep, wildcard)


def cell_run_flag(parameter: str, value: str) -> str:
    """The ``tvbo run`` flag that puts one cell of a fanned axis at *value*: ``--subject`` for the dataset fan-out, ``--shard`` for a shard of a vectorised sweep (*value* is ``<index>/<count>``), ``--pin`` for an exploration axis.

    ``--pin`` sets the axis's parameter and drops it from the sweep, so the cell is a single point, its base run and every declared observation computed there; a plain ``--set`` of a swept parameter would neither resolve nor collapse the sweep.
    """
    if parameter == SUBJECT_AXIS:
        return f"--subject={value}"
    return f"--shard={value}" if parameter == SHARD_AXIS else f"--pin={parameter}={value}"


def _cohort_result_files(experiment, subjects: list[str]) -> list[str]:
    """Canonical per-subject result filenames for an on_device cohort, one per subject.

    Built through the same :func:`tvbo.adapters.bids.build_result_path` that :meth:`ExperimentResult.save` writes through — the subject is injected as the ``_active_subject`` entity, exactly as the per-subject save does — so the rule's declared outputs cannot drift from the files the cohort job actually produces.
    """
    from tvbo.adapters.bids import build_result_path

    saved = getattr(experiment, "_active_subject", None)
    files: list[str] = []
    try:
        for sid in subjects:
            experiment._active_subject = str(sid)
            files.append(build_result_path(experiment, extension=".h5"))
    finally:
        experiment._active_subject = saved
    return files


def cohort_out_relpaths(ep: dict) -> list[str]:
    """Per-subject output relpaths an on_device cohort job writes (one per subject).

    The whole cohort runs as ONE vectorised job that saves one result per subject (the same filenames the fan-out produces), so the rule declares them all as its outputs.
    The filenames are the canonical :func:`_cohort_result_files` set computed at plan time. Empty for a non-cohort experiment.
    """
    return list(ep.get("cohort_result_files") or [])


def fan_expand_kwargs(ep: dict) -> str:
    """``axis=EXP_<RULE>_<AXIS>`` kwargs binding an ``expand()`` to the fan's value lists.

    The value lists (``EXP_<RULE>_<AXIS> = [...]``) are emitted at the top of the Snakefile, so any rule in the same Snakefile (including an ``include:``-d figure rule) can reference them to expand a fanned experiment's whole grid of cells.
    """
    return ", ".join("{}={}".format(a["name"], ep["rule_name"].upper() + "_" + a["name"].upper()) for a in ep["axes"])


def rule_output_expr(ep: dict) -> str:
    """A Snakemake input expression naming ALL of *ep*'s output files through its rule, so a reading rule plugs into the experiment's rule instead of restating where it writes.

    A group run, a cohort and an analysis are ``rules.<rule>.output``; a sweep whose jobs are gathered (:func:`gathers`), an analysis's fanned cells included, is its gather rule's output, the one container a reader opens; a per-subject fan-out is the ``expand()`` of that rule's output pattern over its wildcard-value lists, so the reader waits for every subject. A container the kit stages, which no rule makes (``rule_name`` None, a ``table:`` conversion run when the kit was built, :func:`tvbo.cli.workflow._kit_analyses`), is its file under the kit's ``OUT_DIR``. Snakemake resolves ``rules.<rule>`` when the reading rule is parsed, so the experiment's rule must be defined first, as it is for the figure rules ``rules/figures.smk`` adds at the end of the Snakefile.
    """
    if ep.get("rule_name") is None:
        return f'f"{{OUT_DIR}}/{ep["output"]}"'
    ref = f"rules.{producing_rule(ep)}.output"
    if gathers(ep) or cohort_out_relpaths(ep) or not ep["axes"]:
        return ref
    return f"expand({ref}[0], {fan_expand_kwargs(ep)})"


def producing_rule(ep: dict) -> str | None:
    """The rule a reader of *ep*, an experiment's or an analysis's rule, waits for: its gather where its jobs are gathered (:func:`gathers`), since that writes the one container a reader opens, else the rule itself, every job of a fan-out nothing gathers; ``None`` for a container the kit stages, which no rule makes."""
    if ep.get("rule_name") is None:
        return None
    return ep["rule_name"] + "_gather" if gathers(ep) else ep["rule_name"]


BINDING_CHECK = 'if ! python -c \'from tvbo.behaviour.experiment import SimulationExperimentBehaviour as S; S.arguments_bound\' >/dev/null 2>&1 && [ -z "${TVBO_SKIP_BINDING_CHECK:-}" ]; then echo "this experiment binds an argument with used:, which its code reads when it renders, and the tvbo on this node does not bind arguments. Run it under a tvbo that does, or set TVBO_SKIP_BINDING_CHECK=1." >&2; exit 1; fi'
"""The shell line a kit job runs before an experiment that binds an argument renders on the node: a tvbo without the binding would drop it, so the job stops unless ``TVBO_SKIP_BINDING_CHECK`` is set."""


KIT_FILES = ".kit_files"
"""The file of a Snakemake kit that is written again whenever a file the kit carries (:func:`carried_files`) changed, which every rule reading them takes as input."""


def carried_files(root: Path) -> list[str]:
    """The files the kit at *root* carries under ``code/``, ``data/`` and ``constants/``, relative to it and sorted: the modules, the dataset and the arrays a frozen spec names without their content, so a rule reads them unlisted.

    An array a job may itself have staged there (:data:`tvbo.data.param_io.STAGED_ARRAY`) is left out: its name holds its digest.
    """
    from tvbo.data.analysis_io import _tree_files
    from tvbo.data.param_io import STAGED_ARRAY

    held = (f for top in ("code", "data", "constants") for f in _tree_files(root / top) if not f.match(STAGED_ARRAY))
    return sorted(f.relative_to(root).as_posix() for f in held)


def code_source_lines(script: str, default: str) -> list[str]:
    """The shell lines with which a kit job picks, when it runs, between its experiment's frozen *script* and its frozen spec: ``$TVBO_CODE_SOURCE``, else *default*, set to ``frozen`` runs the script as it is where it exists, and anything else renders the spec again; they leave the ``tvbo run`` flag in ``$RENDERED``."""
    return [
        f'CODE_SOURCE="${{TVBO_CODE_SOURCE:-{default}}}"',
        f'if [ "$CODE_SOURCE" = frozen ] && [ -f {script} ]; then RENDERED="--rendered {script}"; else RENDERED=""; fi',
    ]


def result_dependencies(experiment, source_file=None, refs=None) -> list[str]:
    """The experiments whose saved results *experiment* reads, each as the identifier it is named by, in the order found: the source of a ``from_experiment`` initial state, a ``source:`` naming ``…exp<id>`` on an observation or a parameter, and a ``used:`` reference that names an experiment of its own study wherever the experiment declares it (:meth:`SimulationExperiment.declared_references`, :func:`reference_experiment`), its study being the one *source_file*, else the experiment's own, belongs to; *refs* are its declared references when the caller has them already. A plan orders the experiment after each of them."""
    # A ``from_experiment`` initial state makes this experiment depend on another experiment's completed result (its operating point). Recorded as an ordering edge so DAG engines run the source first (Snakemake input; SLURM afterok).
    depends_on: list[str] = []
    _ini = getattr(experiment, "initial_state", None)
    if _ini is not None and str(getattr(_ini, "method", "") or "") == "from_experiment":
        _src = getattr(_ini, "source_experiment", None)
        if _src is not None:
            # ``source_experiment`` is referenced by identifier; keep the raw reference (id, key, or name) as a string. The emitter resolves it to the source's canonical workflow key, so a non-numeric key/name here does not crash and an explicit ``key`` still matches its rule/output.
            _sid = getattr(_src, "id", None)
            depends_on.append(str(_sid if _sid is not None else (getattr(_src, "name", None) or _src)))

    # A post-hoc experiment (e.g. Fig 4 input-statistics) reads a prior fit's recorded parameters/observations by sourcing ``<study>.exp<id>`` on one of its observations or parameters. That is a result dependency exactly like ``from_experiment``, so record the referenced experiment id here — otherwise a DAG engine schedules the analysis before the fit it consumes. Match ``exp<id>`` as a whole dotted segment: the bare ref (``…exp30``) and a sub-reference into a prior result (``…exp30.observations.fc``) both depend on experiment 30. Anchoring on ``$`` alone would miss the dotted sub-reference.
    _exp_ref = re.compile(r"(?:^|\.)exp(\d+)(?:\.|$)")

    def _record_source_deps(container):
        _items = container.values() if hasattr(container, "values") else (container or [])
        for _it in _items:
            _src = getattr(_it, "source", None)
            if not _src:
                continue
            for _s in _src if isinstance(_src, (list, tuple)) else [_src]:
                _sn = _s if isinstance(_s, str) else (getattr(_s, "name", None) or str(_s))
                _m = _exp_ref.search(str(_sn))
                if _m and _m.group(1) != str(getattr(experiment, "id", "")) and _m.group(1) not in depends_on:
                    depends_on.append(_m.group(1))

    _record_source_deps(getattr(experiment, "observations", None))
    _dyn = getattr(experiment, "dynamics", None)
    if _dyn is not None:
        _record_source_deps(getattr(_dyn, "parameters", None))
    _record_source_deps(getattr(experiment, "parameters", None))

    # A ``used:`` reference that names an in-study experiment is the same result dependency: the PROV ``used`` edge is the ordering edge, wherever the experiment declares it (SimulationExperiment.declared_references).
    for _ref in refs if refs is not None else getattr(experiment, "declared_references", list)():
        _id = reference_experiment(_ref, source_file or getattr(experiment, "_source_file", None))
        if _id and _id != str(getattr(experiment, "id", "")) and _id not in depends_on:
            depends_on.append(_id)
    return depends_on


def reference_experiment(ref, source_file=None) -> str | None:
    """The identifier of the experiment of this study whose result a ``used:`` reference reads: its ``experiment``, its bare id when it is spelled as a token (``exp-30`` reads ``30``), or an ``iri`` whose last segment is an experiment token (``exp-30``, ``exp30``, ``30``), as :func:`tvbo.data.dataref.locate_container` reads it; ``None`` for any other reference, so a curated or dataset iri that merely contains digits names no experiment, and for an ``iri`` of another study (:func:`of_another_study`), whose experiment numbers are that study's own."""
    from tvbo.data.dataref import experiment_id

    named = getattr(ref, "experiment", None)
    if named is not None:
        named = str(getattr(named, "id", named))
        return experiment_id(named) or named
    return None if of_another_study(ref, source_file) else experiment_id(getattr(ref, "iri", None))


def of_another_study(ref, source_file) -> bool:
    """Whether *ref* is an ``iri`` scoped to a study other than the one *source_file* belongs to (``tvbo:exp/<study>/exp-3``, ``tvbo:ana/<study>/<name>``). Without *source_file*, or outside a study, a scoped ``iri`` is taken as this study's."""
    from tvbo.data.dataref import iri_scope

    owner = iri_scope(getattr(ref, "iri", None))[1]
    home = _study_names(str(Path(source_file).resolve().parent)) if owner is not None and source_file else None
    return home is not None and owner not in home


@cache
def _study_names(inside: str) -> frozenset[str] | None:
    """Every name the study holding the directory *inside* answers to (:func:`tvbo.utils.study_layout.study_names`), or ``None`` when *inside* belongs to no study."""
    from tvbo.utils.study_layout import study_names, study_root

    try:
        return frozenset(study_names(study_root(inside)))
    except FileNotFoundError:
        return None


def refuse_circular_bindings(study) -> None:
    """Raise where an experiment's value reads, through any chain of analyses and experiments, that experiment's own result, naming the chain.

    The walk starts at every experiment, since any reference it declares can close such a chain, a parameter's producer as much as a bound argument. An experiment reads the experiments :func:`result_dependencies` names and the analyses its declared references name (:meth:`SimulationExperiment.declared_references`); an analysis reads the experiments and analyses its own arguments' references name, a target quantity's by what its published side reads (:func:`tvbo.data.analysis_io.analysis_refs`), and a network such an argument reads is not loaded to look further. An ``iri`` scoped to another study reads none of this study's experiments.
    """
    from tvbo.data import analysis_io
    from tvbo.run.study import experiment_owner
    from tvbo.utils import as_list

    records = as_list(getattr(study, "experiments", None))
    source_file = getattr(study, "_source_file", None)
    owners = experiment_owner(records)
    analyses = {analysis_io.analysis_name(a): a for a in analysis_io.study_analyses(study)}
    edges: dict = {}

    def reads(node) -> list:
        if node not in edges:
            kind, key = node
            if kind == "experiment":
                refs = records[key].declared_references()
                experiments = result_dependencies(records[key], source_file, refs)
            else:
                refs = analysis_io.analysis_refs(analyses[key], getattr(study, "targets", None))
                experiments = [reference_experiment(ref, source_file) for ref in refs]
            names = [str(ref.analysis) for ref in refs if getattr(ref, "analysis", None) is not None]
            found = [("experiment", owners(e)) for e in experiments if owners(e) is not None]
            edges[node] = list(dict.fromkeys(found + [("analysis", n) for n in names if n in analyses]))
        return edges[node]

    def label(node) -> str:
        return f"experiment {records[node[1]].id}" if node[0] == "experiment" else f"analysis {node[1]!r}"

    for index in range(len(records)):
        start = ("experiment", index)
        stack, seen = [(start, [start])], {start}
        while stack:
            node, path = stack.pop()
            for after in reads(node):
                if after == start:
                    raise ValueError(
                        f"A circular binding: {' → '.join(label(n) for n in [*path, start])}. A value an experiment takes through `used:` cannot be read from its own result, which exists only once it has run; settle it on data the experiment does not produce, or state the search over its own result as a target criterion."
                    )
                if after not in seen:
                    seen.add(after)
                    stack.append((after, [*path, after]))


def writes_per_subject(experiment) -> bool:
    """Whether *experiment* writes one result per subject: it fans over its dataset's subjects, or runs them as one on-device cohort."""
    if bool(getattr(experiment, "dataset_on_device", lambda: False)()):
        return bool(experiment.dataset_subject_ids())
    return _dataset_subject_axis(experiment) is not None


def _per_subject_in_study(study, identifier: str) -> bool:
    """Whether the experiment *study* holds under *identifier* (any spelling :func:`tvbo.run.study.experiment_ids` accepts) writes one result per subject (:func:`writes_per_subject`). An identifier the study does not hold names nothing that does."""
    from tvbo.run.study import StudyRunError, runtime_experiment, select_experiments

    try:
        records = select_experiments(study, identifier)
    except StudyRunError:
        return False
    return any(writes_per_subject(runtime_experiment(study, record)) for record in records)


def refuse_per_subject_reads_on_device(experiment, per_subject_experiments: Iterable[str] = ()) -> None:
    """Raise when *experiment*, run as one on-device cohort job, would read something one subject at a time.

    The job has no subject of its own. A ``cohort`` reference that follows the run (:meth:`SimulationExperiment.per_subject_cohorts`) would read every member at once in the cohort's order, and the result of one of *per_subject_experiments* would be read as every shard at once or as the first shard, while the batch runs in the dataset's order. A reference pinned to named members reads the same values for every subject and is not refused.
    """
    cohorts = getattr(experiment, "per_subject_cohorts", list)()
    reads = [f"cohort {c!r}" for c in cohorts] + [f"the result of per-subject experiment {s}" for s in per_subject_experiments]
    if reads:
        raise ValueError(
            f"Experiment {getattr(experiment, 'id', None)!r} sets dataset.batch_mode: on_device, which runs the cohort as one job with no subject of its own, "
            f"but it reads {', '.join(reads)} one subject at a time. Use batch_mode: fan_out, or pin the reference to the member it means with `sel: {{subject: ...}}`."
        )


def _refuse_whole_run_placement(
    experiment, whole_run: list[SweepAxis], workflow: list[SweepAxis], engine: str, vectorize: set, backend: str | None
) -> None:
    """Raise where the cells of an exploration whose every cell is a whole run (*whole_run*) cannot be fanned out and gathered into the experiment's one container: an axis that sets ``execution.backend`` (:func:`tvbo.run.cells.axis_setting`) beside a *backend* asked for every cell, an axis that sets ``execution.accelerator`` in a Nextflow kit, whose process states one set of directives for every task, an axis of theirs named in ``distribute.vectorize`` (by parameter or short name), another axis fanned beside them (*workflow*: a dataset's subjects, or a plain sweep), which the gather of whole-run cells does not place, or an engine whose kit has no gather for them (Slurm; ``tvbo run`` and a Snakemake or Nextflow kit gather)."""
    from tvbo.run.cells import axis_setting

    eid = getattr(experiment, "id", None)
    axes = ", ".join(ax.parameter for ax in whole_run)
    if backend and (setting := axis_setting([ax.parameter for ax in whole_run], ("execution", "backend"))):
        raise ValueError(
            f"Experiment {eid!r} sweeps execution.backend over whole runs on its axis {setting!r} (`each_cell: run`), and --backend {backend} would run every cell on one backend. Drop --backend; each cell runs on the backend it sets."
        )
    if engine == "nextflow" and (setting := axis_setting([ax.parameter for ax in whole_run], ("execution", "accelerator"))):
        raise ValueError(
            f"Experiment {eid!r} sweeps execution.accelerator over whole runs on its axis {setting!r} (`each_cell: run`), and a Nextflow process states one set of directives for every task, so it cannot ask for a GPU for some cells and none for others. Emit it with `tvbo workflow snakemake`, whose jobs each take the resources their own cell asks for, or split the experiment by accelerator."
        )
    named = [ax.parameter for ax in whole_run if ax.parameter in vectorize or ax.name in vectorize]
    if named:
        raise ValueError(
            f"Experiment {eid!r}: axis {', '.join(named)} is in distribute.vectorize, and every cell of its exploration is a whole run (`each_cell: run`), which no backend vectorises. Drop it from distribute.vectorize; the cells are fanned out as jobs."
        )
    beside = [ax.parameter for ax in workflow if not ax.whole_run]
    if SUBJECT_AXIS in beside:
        raise ValueError(
            f"Experiment {eid!r} fans over its dataset's subjects and over the whole-run cells of {axes} (`each_cell: run`), and only the cells are gathered. Run the subjects as their own experiments."
        )
    if beside:
        raise ValueError(
            f"Experiment {eid!r} fans {', '.join(beside)} out as jobs beside the whole-run cells of {axes} (`each_cell: run`), and the gather places whole-run cells only. Vectorise {', '.join(beside)} (distribute.vectorize) so that each cell sweeps it, or declare it in the exploration whose cells are whole runs."
        )
    if engine == "slurm":
        raise ValueError(
            f"Experiment {eid!r}: the slurm kit has no gather for the whole-run cells of {axes} (`each_cell: run`), so it would leave one container per cell. Emit it with `tvbo workflow snakemake` or `tvbo workflow nextflow`, or run it with `tvbo run`."
        )


def place_axes(axes: list[SweepAxis], distribute: dict[str, Any], backend=None) -> tuple[list[SweepAxis], list[SweepAxis]]:
    """The *axes* a run keeps inside one job and those it fans out into jobs, ``(vectorize, workflow)``, as *distribute* places them.

    An axis ``distribute.vectorize`` or ``distribute.workflow`` names, by its parameter or by its name, goes there; any other goes where ``by`` puts it, ``workflow`` fanning it out and ``auto`` keeping it inside a job wherever *backend* can vectorize its kind, which without a backend is every kind. An axis built with its placement, such as the subject fan-out, keeps it.

    Raises:
        ValueError: An axis both lists name, or one ``distribute.vectorize`` names whose kind *backend* cannot vectorize.
    """
    explicit_vec = set(distribute.get("vectorize") or [])
    explicit_wf = set(distribute.get("workflow") or [])
    by = (distribute.get("by") or "auto").lower()

    def _can_vectorize(ax) -> bool:
        return backend is None or backend.can_vectorize(ax.kind)

    vectorize: list[SweepAxis] = []
    workflow: list[SweepAxis] = []
    for ax in axes:
        if ax.placement in ("workflow", "vectorize"):
            (workflow if ax.placement == "workflow" else vectorize).append(ax)
            continue
        forced_vec = ax.parameter in explicit_vec or ax.name in explicit_vec
        forced_wf = ax.parameter in explicit_wf or ax.name in explicit_wf
        if forced_vec and forced_wf:
            raise ValueError(f"Axis {ax.parameter!r} is in both distribute.vectorize and distribute.workflow.")
        if forced_vec and not _can_vectorize(ax):
            raise ValueError(
                f"Backend {backend.name!r} cannot vectorize axis kind {ax.kind!r} (parameter {ax.parameter!r}). Drop it from distribute.vectorize or pick a different backend."
            )
        fanned = forced_wf or (not forced_vec and (by == "workflow" or not _can_vectorize(ax)))
        placement = "workflow" if fanned else "vectorize"
        (workflow if fanned else vectorize).append(SweepAxis(**{**ax.__dict__, "placement": placement}))
    return vectorize, workflow


def analysis_plan(
    study,
    analysis,
    overrides: dict[str, Any] | None = None,
    profile: dict[str, Any] | None = None,
    engine: str = "snakemake",
) -> tuple[dict[str, Any], dict[str, Any], list[SweepAxis]]:
    """The workflow of *analysis*'s kit rule, ``(spec, block, fanned)``: its spec, the study's ``workflow`` block refined by the analysis's own and then by the ``--set`` *overrides*, as an experiment's is; its block for the kit's *engine* (:func:`engine_resources`); and the axes of its sweep (:func:`tvbo.data.analysis_io.swept_axes`) the kit fans into one rule per cell (:func:`place_axes`).

    What the analysis's own block alone decides is decided here. Its ``distribute`` places its axes, each named by its name or its parameter as an experiment's are, while the study's places the experiments and fans no analysis; ``by: workflow`` fans every axis a ``--pin`` can hold, which the axis over curated functions and an axis of a ``zip`` exploration are not. The rule holds a GPU only where the analysis asks for one, by its own block's ``gres`` or its ``execution.accelerator``, under the kit's *profile* (:func:`gpu_where_asked`).

    Raises:
        ValueError: The analysis's ``distribute.workflow`` names an axis its sweep does not hold or one no ``--pin`` holds alone, or :func:`place_axes` refuses its placement.
    """
    from tvbo.data.analysis_io import CURATED_AXIS, analysis_name, sweep_mode, swept_axes
    from tvbo.utils import deep_merge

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

    *workflow_spec* mirrors the Study-level ``workflow:`` block from ``study.yaml`` (§4.10.1). Missing keys use sensible defaults, and an unset *backend* is the experiment's own (see :func:`tvbo.run.backends.effective_backend`). *study* is the study the experiment belongs to, which tells whether an experiment it reads the result of writes one per subject (:func:`refuse_per_subject_reads_on_device`).
    """
    spec = dict(workflow_spec or {})
    bk = resolve_backend(effective_backend(experiment, backend))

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
            experiment, [d for d in depends_on if study is not None and _per_subject_in_study(study, d)]
        )
        cohort_subjects = [str(s) for s in experiment.dataset_subject_ids()]
        if not cohort_subjects:
            raise ValueError(
                f"Experiment {getattr(experiment, 'id', None)!r} sets dataset.batch_mode: on_device "
                f"but no subjects were discovered, so the single cohort job's per-subject outputs "
                f"cannot be planned. Check dataset.bids_root and dataset.subjects or dataset.subjects_file."
            )
        cohort_result_files = _cohort_result_files(experiment, cohort_subjects)
    else:
        subject_axis = _dataset_subject_axis(experiment)
        if subject_axis is not None:
            axes = [subject_axis, *axes]
    subject_selection = _subject_selection(experiment) if cohort_subjects or subject_axis is not None else {}

    vectorize, workflow = place_axes(axes, distribute, bk)

    from tvbo.run.cells import refuse_renumbering, refuse_run_cell_slots

    refuse_run_cell_slots(experiment)
    whole_run = [ax for ax in axes if ax.whole_run]
    if whole_run:
        _refuse_whole_run_placement(experiment, whole_run, workflow, engine, set(distribute.get("vectorize") or []), backend)
    else:
        refuse_unoffered_method(experiment, bk.name)
        refuse_unrun_optimizations(experiment, bk.name)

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
    cell_blocks, cell_networks = _read_cells(experiment, spec, engine, whole_run, backend)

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
    from tvbo.utils.study_layout import relpath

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


def container_settings(spec: dict[str, Any], block: dict[str, Any]) -> dict[str, Any]:
    """The image a job runs in under the workflow *spec* and its engine *block* (:func:`run_container`), and the binds and flags *spec* declares for it."""
    from tvbo.utils import as_list

    return {
        "container": run_container(spec, block),
        "container_binds": [str(b) for b in as_list(spec.get("container_binds") or [])],
        "container_args": spec.get("container_args") or None,
    }


def run_container(spec: dict[str, Any], block: dict[str, Any]) -> str | None:
    """The image a job runs in under the workflow *spec*: its declared ``container`` (:func:`resolve_container_ref`), unless the job's engine *block* names a run ``venv``, which wins with a notice."""
    container = resolve_container_ref(spec.get("container"))
    venv = str(block.get("venv") or "").strip()
    if container and venv:
        logger.info(f"slurm.venv set ({venv}) → running in the venv; ignoring the declared container ({container})")
        return None
    return container


def _read_cells(
    experiment, spec: dict[str, Any], engine: str, axes: list[SweepAxis], backend: str | None
) -> tuple[tuple | None, list]:
    """Build each whole-run cell of *experiment* once (:func:`tvbo.run.cells.built_cells`), so every cell is built before a kit is emitted, and keep of it only what the kit reads, each copy dropped once read: ``(wildcard, {label: block})`` where an axis among *axes* sets the cells' ``execution.accelerator``, the wildcard of the axis that decides it (:func:`tvbo.run.cells.axis_setting`), an axis over the whole ``execution`` record among them, and for each of its labels as a kit spells it (:func:`tvbo.run.cells.label_text`) the block of *engine* under the workflow *spec* (:func:`engine_resources`) the cell built there takes, else ``None``; and, where an axis can change the network (:func:`tvbo.run.cells.reaches_network`), ``(pins, network)`` for each cell, the network it builds (:func:`tvbo.run.cells.built_network`), which the kit compares with the one its frozen spec builds (:func:`tvbo.run.cells.refuse_kit_cells`), after reading the network the experiment builds pinned at no cell (:func:`tvbo.run.cells.unpinned_network`), else none.

    Raises:
        ValueError: A cell cannot be built or read, or declares a method that *backend*, or without one the backend the cell itself resolves, does not integrate by (:func:`tvbo.run.backends.refuse_unoffered_method`), naming it, a cell declares a fit that backend does not run (:func:`tvbo.run.backends.refuse_unrun_optimizations`), or the network an axis can change cannot be read.
    """
    from tvbo.run.cells import axis_setting, built_cells, built_network, label_text, reaches_network, unpinned_network

    named = {ax.parameter: ax for ax in axes}
    deciding = named.get(axis_setting(named, ("execution", "accelerator")))
    reaching = [p for p in named if reaches_network(experiment, p)]
    if reaching:
        unpinned_network(experiment, reaching[0])

    def read(run):
        cell_backend = effective_backend(run, backend)
        refuse_unoffered_method(run, cell_backend)
        refuse_unrun_optimizations(run, cell_backend)
        return engine_resources(spec, engine, run) if deciding else None, built_network(run) if reaching else None

    blocks, networks = {}, []
    for pins, (block, network) in built_cells(experiment, read):
        if deciding:
            blocks[label_text(dict(pins)[deciding.parameter])] = block
        if reaching:
            networks.append((pins, network))
    return ((deciding.name, blocks) if deciding else None), networks


def engine_resources(spec: dict[str, Any], engine: str, owner) -> dict[str, Any]:
    """The block of *engine* under the merged workflow *spec*: its own, filled with what maps across engines from the Slurm block, ``env``, ``options`` and ``setup`` normalised, and a GPU (``gres``) where *owner*, an experiment or an analysis, declares a ``gpu`` accelerator and the block pins none.

    Resources (``cpus_per_task``, ``mem``, ``time``, ``env``, ``setup``, …) map across engines (``WorkflowEngineConfig``): Snakemake orchestrates Slurm through its executor, so it also takes the Slurm scheduler identity; Nextflow takes only ``env``, the one shared slot its emitter writes, and refuses the rest when its own block states them. The engine's own block wins where it sets a key.
    """
    block = dict(spec.get(engine) or {})
    if engine != "slurm":
        shared = ["cpus_per_task", "mem", "time", "modules", "venv", "env", "setup"]
        if engine == "snakemake":
            shared += ["partition", "account", "gres"]
        elif engine == "nextflow":
            shared = ["env"]
        slurm = spec.get("slurm") or {}
        block.update({k: slurm[k] for k in shared if k not in block and k in slurm})
    if "env" in block:
        block["env"] = _normalize_env(block["env"])
    if "options" in block:
        block["options"] = _normalize_directives(block["options"])
    if "setup" in block:
        block["setup"] = _as_lines(block["setup"])
    if _accelerator(owner) == "gpu" and engine in ("slurm", "snakemake"):
        block.setdefault("gres", "gpu:1")
    return block


def workflow_config_from_spec(spec: dict) -> Any:
    """Rebuild a datamodel ``WorkflowConfig`` from the merged workflow spec dict.

    Lets an emitted kit freeze the *effective* configuration (study < experiment < ``--set``) into its spec, so the spec re-emits identically without the flags being re-supplied — full, self-contained provenance. Returns ``None`` when the spec carries no workflow settings.
    """
    from tvbo import datamodel as dm

    if not spec:
        return None
    wc = dm.WorkflowConfig()
    for key in ("out_dir", "container", "container_binds", "container_args", "retries", "rng", "chunk"):
        if spec.get(key) is not None:
            setattr(wc, key, spec[key])
    dist = spec.get("distribute")
    if isinstance(dist, dict):
        dc = dm.DistributionConfig()
        for key in ("by", "chunk"):
            if dist.get(key) is not None:
                setattr(dc, key, dist[key])
        if dist.get("vectorize"):
            dc.vectorize = list(dist["vectorize"])
        if dist.get("workflow"):
            dc.workflow = list(dist["workflow"])
        wc.distribute = dc
    for engine in ("slurm", "snakemake", "nextflow"):
        blk = spec.get(engine)
        if isinstance(blk, dict) and blk:
            setattr(wc, engine, _engine_config_from_dict(blk))
    return wc


def _engine_config_from_dict(blk: dict) -> Any:
    """Rebuild a ``WorkflowEngineConfig`` from a merged engine block (env/options as name-keyed maps or lists, values raw so they re-quote cleanly on the next emit)."""
    from tvbo import datamodel as dm

    ec = dm.WorkflowEngineConfig()
    for key in (
        "cpus_per_task",
        "mem",
        "time",
        "gres",
        "partition",
        "account",
        "cores",
        "jobs",
        "executor",
        "queue",
        "venv",
        "mail_type",
        "mail_user",
        "array_chunk",
    ):
        if blk.get(key) is not None:
            setattr(ec, key, blk[key])
    if blk.get("modules"):
        ec.modules = list(blk["modules"])
    if blk.get("setup"):
        ec.setup = _as_lines(blk["setup"])
    env_map = _pairs_to_map(blk.get("env")) if blk.get("env") else {}
    if env_map:
        ec.env = [dm.EnvironmentVariable(name=str(n), value=str(v)) for n, v in env_map.items()]
    opt_map = _pairs_to_map(blk.get("options")) if blk.get("options") else {}
    if opt_map:
        ec.options = [dm.SchedulerDirective(name=str(n), value=str(v)) for n, v in opt_map.items()]
    return ec


def merge_workflow_spec(study, experiment=None) -> dict[str, Any]:
    """Merge the study's ``workflow`` defaults with an experiment's ``workflow``.

    The experiment block refines the study block: only the fields it sets take precedence, the rest are inherited. Pass the experiment object directly — it need not carry a ``key``. With no experiment, only the study block is returned.
    """
    from tvbo.utils import deep_merge

    base = _canonicalize_engine_maps(_as_plain_dict(getattr(study, "workflow", None)))
    override = _canonicalize_engine_maps(
        _as_plain_dict(getattr(experiment, "workflow", None)) if experiment is not None else {}
    )
    return deep_merge(base, override)


def _as_plain_dict(obj) -> dict[str, Any]:
    """Convert a (possibly nested) LinkML object into a plain dict tree.

    Unset fields are dropped so an experiment's ``workflow`` block overrides only the keys it names when merged onto the study default. LinkML spells an unset scalar ``None`` and an unset multivalued slot ``[]`` — both mean "not declared", and both must be dropped: an experiment that overrides only its walltime still carries ``container_binds: []``, which would otherwise replace the study's binds with nothing and strip the mounts off that experiment's tasks. An empty container is therefore never distinguishable from an absent one here, so a list cannot be *cleared* by an override, only replaced.
    Always returns a dict (an empty one for ``None``).
    """
    plain = _plainify(obj)
    return plain if isinstance(plain, dict) else {}


def _plainify(obj):
    """Recursively turn LinkML objects / containers into plain Python values."""
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    if isinstance(obj, dict):
        return {k: _plainify(v) for k, v in obj.items() if not is_unset(v)}
    if isinstance(obj, (list, tuple)):
        return [_plainify(v) for v in obj]
    if hasattr(obj, "__dict__"):
        return {k: _plainify(v) for k, v in vars(obj).items() if not k.startswith("_") and not is_unset(v)}
    return obj
