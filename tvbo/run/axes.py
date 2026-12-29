"""The axes a sweep has, and the axis of subjects a dataset or a cohort adds."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from tvbo.specify.elaboration.exploration import axis_kind_of
from tvbo.specify.elaboration.nodes import parse_node_parameters

SUBJECT_AXIS = "dataset.active_subject"
"""The parameter of the axis a run fans its dataset's subjects over."""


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
    return domain_values(getattr(ax, "domain", None))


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


def pairs_axes(experiment) -> bool:
    """Whether an exploration of *experiment* pairs the values of its axes (``mode: zip``), so its points are a list and no grid."""
    from tvbo.specify.records import as_list

    return any(str(getattr(e, "mode", None) or "product") == "zip" for e in as_list(getattr(experiment, "explorations", None)))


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
        parameter=SUBJECT_AXIS,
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
