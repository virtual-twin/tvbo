"""The axes a sweep has, and which of them a workflow fans out."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from tvbo.run.workflow.config import engine_resources
from tvbo.run.workflow.outputs import SUBJECT_AXIS
from tvbo.specify.elaboration.exploration import axis_kind_of
from tvbo.specify.elaboration.features import effective_backend, refuse_unoffered_method
from tvbo.specify.elaboration.nodes import parse_node_parameters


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


def _axis_values(ax, whole_run: bool = False) -> tuple[float | int | str, ...]:
    """The label of each point of an ExplorationAxis: the labels of the values it lists (:func:`tvbo.run.cells.axis_labels`), kept as written where every one is an integer (:func:`tvbo.specify.records.is_int`), so a sweep over integers is laid out on integer coordinates, and otherwise each number a float, except a boolean on the axis of a *whole_run* exploration, whose slot takes it as written, and each other label, such as an IRI, as written; else the numbers its ``domain`` spans (:func:`tvbo.specify.elaboration.exploration.domain_values`). An axis reads the numbers it lists as floats (:class:`tvbo.specify.methods.exploration.ExplorationAxisMethods`)."""
    from tvbo.run.cells import axis_labels
    from tvbo.specify.elaboration.exploration import domain_values
    from tvbo.specify.records import is_int

    vals = axis_labels(ax) if getattr(ax, "explored_values", None) else []
    if vals:
        integer = all(map(is_int, vals))
        return tuple(
            v if integer or (whole_run and isinstance(v, bool)) or not isinstance(v, (int, float)) else float(v) for v in vals
        )
    return domain_values(ax)


def experiment_key(exp: Any) -> str:
    """The canonical short key for an experiment.

    An explicit ``key`` if set, else its ``id`` (the usual identifier, e.g. ``40``), else ``name``. Used for job names, result stems, and kit paths so they read ``…-40`` rather than a generic fallback — one source of truth shared by every emitter. :func:`tvbo.specify.elaboration.references.experiment_ids` is the wider *match* set ``--experiment`` selects by.
    """
    return str(getattr(exp, "key", None) or getattr(exp, "id", None) or getattr(exp, "name", None) or "experiment")


def _short_name(parameter: str) -> str:
    """Pick a wildcard-friendly short name from a dotted parameter path."""
    return parameter.rsplit(".", 1)[-1] or parameter.replace(".", "_")


def dynamics_parameter(experiment, path: str) -> tuple[str, Any]:
    """Where the parameter reference *path* binds, as :func:`tvbo.generate.backends.tvboptim.keypaths.parameter_keypath` resolves it, and the dynamics parameter it names when that is the dynamics (``None`` when it binds a coupling, an external input or a reserved scope, or the model declares no parameter of that name)."""
    from tvbo.generate.backends.tvboptim.keypaths import parameter_keypath
    from tvbo.specify.elaboration.connections import network_couplings
    from tvbo.specify.elaboration.stimuli import active_stimulus_events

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
    if "n_nodes" in str(getattr(param, "shape", None) or ""):
        return True
    shared = getattr(param, "value", None)
    declared = (parse_node_parameters(nd).get(leaf) for nd in nodes)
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

    The axis kind is inferred from the parameter path (see :func:`tvbo.specify.elaboration.exploration.axis_kind_of`); placement defaults to ``"auto"`` and is resolved by :func:`plan`. The axes of an exploration whose every cell is a whole run (:func:`tvbo.specify.elaboration.exploration.runs_each_cell`) come last, sorted by parameter, and are placed on the workflow, except one that reads its point from a reference (``values``), which is one point every cell runs at (:func:`tvbo.run.cells.referenced_pins`) and fans nothing out; such ``values`` beside another source of points, or on the seed axis, is refused here (:func:`tvbo.specify.elaboration.exploration.axis_values`), and so is a ``name`` on an axis of any other exploration, whose dimension the backend names by the parameter.
    """
    from tvbo.specify.elaboration.exploration import axis_values, runs_each_cell
    from tvbo.specify.records import as_list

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
    """What a gather of *experiment*'s pinned cells places them by (:func:`tvbo.run.results.shards.reassemble_experiment_results`): each exploration axis's declared values by parameter, empty for an axis sized at run time, and the parameters of the axes whose every cell is a whole run. A whole-run axis on a numeric slot is labelled in the type of that slot (:func:`tvbo.specify.elaboration.exploration.slot_type`), so a seed axis reads ``0, 1, …`` and a float parameter ``1.0, 2.0, …``; any other axis by the labels of its values (:func:`tvbo.run.cells.axis_labels`), such as the IRIs of the models a ``dynamics`` axis sets."""
    from tvbo.specify.elaboration.exploration import slot_type

    axes = extract_axes(experiment)
    whole_run = frozenset(ax.parameter for ax in axes if ax.whole_run)

    def labels(ax):
        kind = slot_type(experiment, ax.parameter)
        return tuple(kind(v) for v in ax.values) if ax.whole_run and kind in (int, float) else ax.values

    return {ax.parameter: labels(ax) for ax in axes}, whole_run


def dataset_subject_axis(experiment) -> SweepAxis | None:
    """A workflow-fanned ``subject`` axis when the experiment has a per-subject target.

    Values are the cohort subject IDs (from ``experiment.dataset_subject_ids()``); each fanned cell runs ``tvbo run … --subject <sub>`` so the run resolves that subject's empirical target. Returns ``None`` when the experiment declares no dataset-sourced observation. An experiment that reads a cohort raises instead where its fan-out would silently vanish, and so does one whose dataset names its subjects in a file (``subjects_file``), since a list that cannot be read is no reason to run without one: when the enumeration fails, when the cohorts leave none of the dataset's subjects (:func:`narrowed_subjects`), and when a network read per subject (:func:`per_subject_cohorts`), which has nothing to be built from without a subject, finds none.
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
        if per_subject_cohorts(experiment) or narrowed_subjects(experiment):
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


def narrowed_subjects(experiment) -> dict:
    """How the cohorts the experiment reads per subject (:meth:`SimulationExperiment.per_subject_cohorts`) narrowed its fan-out, or ``{}`` when none did."""
    select = getattr(experiment, "subject_selection", None)
    selection = select() if callable(select) else {}
    return selection if selection.get("cohorts") else {}


def writes_per_subject(experiment) -> bool:
    """Whether *experiment* writes one result per subject: it fans over its dataset's subjects, or runs them as one on-device cohort."""
    if bool(getattr(experiment, "dataset_on_device", lambda: False)()):
        return bool(experiment.dataset_subject_ids())
    return dataset_subject_axis(experiment) is not None


def per_subject_in_study(study, identifier: str) -> bool:
    """Whether the experiment *study* holds under *identifier* (any spelling :func:`tvbo.specify.elaboration.references.experiment_ids` accepts) writes one result per subject (:func:`writes_per_subject`). An identifier the study does not hold names nothing that does."""
    from tvbo.run.study.errors import StudyRunError
    from tvbo.run.study.selection import runtime_experiment, select_experiments

    try:
        records = select_experiments(study, identifier)
    except StudyRunError:
        return False
    return any(writes_per_subject(runtime_experiment(study, record)) for record in records)


def refuse_whole_run_placement(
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
                f"Backend {backend.key!r} cannot vectorize axis kind {ax.kind!r} (parameter {ax.parameter!r}). Drop it from distribute.vectorize or pick a different backend."
            )
        fanned = forced_wf or (not forced_vec and (by == "workflow" or not _can_vectorize(ax)))
        placement = "workflow" if fanned else "vectorize"
        (workflow if fanned else vectorize).append(SweepAxis(**{**ax.__dict__, "placement": placement}))
    return vectorize, workflow


def read_cells(
    experiment, spec: dict[str, Any], engine: str, axes: list[SweepAxis], backend: str | None
) -> tuple[tuple | None, list]:
    """Build each whole-run cell of *experiment* once (:func:`tvbo.run.cells.built_cells`), so every cell is built before a kit is emitted, and keep of it only what the kit reads, each copy dropped once read: ``(wildcard, {label: block})`` where an axis among *axes* sets the cells' ``execution.accelerator``, the wildcard of the axis that decides it (:func:`tvbo.run.cells.axis_setting`), an axis over the whole ``execution`` record among them, and for each of its labels as a kit spells it (:func:`tvbo.run.cells.label_text`) the block of *engine* under the workflow *spec* (:func:`engine_resources`) the cell built there takes, else ``None``; and, where an axis can change the network (:func:`tvbo.run.cells.reaches_network`), ``(pins, network)`` for each cell, the network it builds (:func:`tvbo.run.cells.built_network`), which the kit compares with the one its frozen spec builds (:func:`tvbo.run.cells.refuse_kit_cells`), after reading the network the experiment builds pinned at no cell (:func:`tvbo.run.cells.unpinned_network`), else none.

    Raises:
        ValueError: A cell cannot be built or read, or declares a method that *backend*, or without one the backend the cell itself resolves, does not integrate by (:func:`tvbo.specify.elaboration.features.refuse_unoffered_method`), naming it, or the network an axis can change cannot be read.
    """
    from tvbo.run.cells import axis_setting, built_cells, built_network, label_text, reaches_network, unpinned_network

    named = {ax.parameter: ax for ax in axes}
    deciding = named.get(axis_setting(named, ("execution", "accelerator")))
    reaching = [p for p in named if reaches_network(experiment, p)]
    if reaching:
        unpinned_network(experiment, reaching[0])

    def read(run):
        refuse_unoffered_method(run, effective_backend(run, backend))
        return engine_resources(spec, engine, run) if deciding else None, built_network(run) if reaching else None

    blocks, networks = {}, []
    for pins, (block, network) in built_cells(experiment, read):
        if deciding:
            blocks[label_text(dict(pins)[deciding.parameter])] = block
        if reaching:
            networks.append((pins, network))
    return ((deciding.name, blocks) if deciding else None), networks
