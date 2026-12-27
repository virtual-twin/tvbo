"""Observations reduced while the run integrates, so no trajectory is held: what each keeps, folds in and returns."""

from pathlib import Path
from typing import Any

from tvbo.generate.backends.tvboptim.observer import Observer
from tvbo.generate.backends.tvboptim.stream_bold import resolve_bold_stream
from tvbo.generate.backends.tvboptim.stream_periods import (
    assert_transient_on_sample_grid,
    integration_dt,
    streaming_block_size,
)
from tvbo.generate.backends.tvboptim.stream_statistics import (
    mean_accumulator,
    resolve_fc_stream,
    resolve_run_stream,
    resolve_stat_stream,
    resolve_subsample_stream,
)
from tvbo.specify.elaboration.axis_rules import expression_dims
from tvbo.specify.elaboration.observations import is_derived, whole_ratio
from tvbo.specify.elaboration.pipeline import (
    is_streaming,
    source_names,
)
from tvbo.specify.elaboration.values import to_numeric
from tvbo.specify.records import as_list, keyed_items, slot_of


def _partition_group_count(pdef: dict[str, Any], gather: str) -> int:
    """Group count for a `partition` = the leading axis of its (n_groups, n) gather table.

    Fixed at codegen: from the declared shape's literal leading dim, the literal value's outer length, or the leading dim of the materialised (produced/sourced) gather artifact, read from its header so the table itself is never loaded.
    """
    shape = pdef.get("shape")
    if shape is not None:
        head = shape[0] if isinstance(shape, (list, tuple)) else str(shape).strip().lstrip("(").split(",")[0].strip()
        try:
            return int(head)
        except (TypeError, ValueError):
            pass
    val = pdef.get("value")
    if val is not None:
        try:
            return len(val)
        except TypeError:
            pass
    lazy = pdef.get("lazy")
    if lazy:
        from tvbo.specify.sources.companion_store import LazyArrayStore

        path, key = lazy
        return int(LazyArrayStore(Path(path), {}).info(key).shape[0])
    raise ValueError(
        f"partition gather {gather!r}: cannot determine the group count from its shape ({shape!r}), "
        "value, or materialised artifact; declare a literal (n_groups, n) leading dimension."
    )


def holds_text(pdef: dict[str, Any]) -> bool:
    """Whether the materialised constant *pdef* holds text, such as a bundle's group labels, read from its file's header; a literal or a constant not yet materialised is not."""
    lazy = pdef.get("lazy")
    if not lazy:
        return False
    from tvbo.specify.sources.companion_store import LazyArrayStore

    path, key = lazy
    return LazyArrayStore(Path(path), {}).info(key).dtype.kind in "OSU"


def _resolve_propagation_gate(
    partition: Any, parameters: dict[str, Any], derived: list[dict[str, Any]], name: Any
) -> dict[str, Any] | None:
    """A partition's declared ``propagation`` gate as the wave reducer emits it, or ``None`` when the partition declares none.

    Returns the ``direction`` derived-variable names in declared order, the ``mask`` parameter and the ``min_dispersion`` threshold. Each name must be one the observer defines: a direction component that is not a derived variable, or a mask that is not an observer parameter, raises here rather than emitting a reducer that reads an unbound name.
    """
    gate = slot_of(partition, "propagation", None)
    if gate is None:
        return None
    direction = [str(d) for d in as_list(slot_of(gate, "direction"))]
    mask = str(slot_of(gate, "mask"))
    dv_names = {d["name"] for d in derived}
    missing = [d for d in direction if d not in dv_names]
    if missing:
        raise ValueError(
            f"Observation {name!r}: its `partition.propagation` direction components {missing} are not "
            f"observer derived variables ({sorted(dv_names)}); name the per-element unit direction components."
        )
    if mask not in parameters:
        raise ValueError(
            f"Observation {name!r}: its `partition.propagation` mask {mask!r} is not an observer parameter "
            f"({sorted(parameters)}); it must be the (n_groups, n_elements) element weights."
        )
    return {"direction": direction, "mask": mask, "min_dispersion": float(to_numeric(slot_of(gate, "min_dispersion")))}


def _aggregation(obs: Any) -> str:
    """The ``aggregation`` *obs* declares, in lower case, or an empty string."""
    declared = slot_of(obs, "aggregation")
    return str(getattr(declared, "value", declared) or "").lower()


def _streamed_pipeline(obs: Any, experiment: Any) -> dict[str, Any] | None:
    """The reduction of an observation marked ``reduce: streaming`` that declares no observer.

    Without a pipeline it is a running moment of its source. A pipeline step streams through the recipe registered for its callable, a subsampling step as a stride, and any other pipeline as the HRF/BOLD convolution.
    """
    pipeline = as_list(slot_of(obs, "pipeline"))
    if not pipeline and _aggregation(obs) in {"mean", "std", "variance", "last", "first_passage"}:
        return resolve_stat_stream(obs)
    lifted = pipeline and (resolve_fc_stream(obs) or resolve_run_stream(obs) or resolve_subsample_stream(obs, experiment))
    return lifted or resolve_bold_stream(obs, experiment)


def _histogram(obs: Any, named: str) -> dict[str, Any] | None:
    """The bins a streamed median counts the output of every step in, from the ``histogram`` of *obs*; a median without one is refused, since a guessed range would pin what lies outside it to an edge."""
    bins = slot_of(obs, "histogram")
    if bins is not None:
        return {
            "lo": float(slot_of(bins, "lo", -5.0)),
            "hi": float(slot_of(bins, "hi", 55.0)),
            "bins": int(slot_of(bins, "n", 512)),
        }
    if _aggregation(obs) == "median":
        raise ValueError(
            f"{named} sets aggregation: median but declares no "
            "`histogram` slot; a streaming median needs explicit bins (lo/hi/n) spanning the "
            "reduced quantity's range."
        )
    return None


def _emission(obs: Any, experiment: Any, period: float | None, named: str) -> dict[str, Any]:
    """How the observer of *obs* advances and how often it emits, in steps of the integration grid of *experiment*.

    ``period_steps`` integration steps lie between two emitted samples, ``None`` for a reduction read out once. An observer with a ``step_size`` of its own advances on it as tvboptim's ``BalloonWindkesselBold`` does on its ``dt_bw``: the input of an integration step is repeated for the ``substeps`` observer steps inside it, or every ``stride``-th input is taken, and it emits every ``observer_period`` of its own steps. Without an *experiment* there is no grid, so nothing is resolved.
    """
    emission = {"period_steps": None, "observer_step": None, "substeps": 1, "stride": 1, "observer_period": None}
    if experiment is None:
        return emission
    dt = integration_dt(experiment)
    if period:
        if not dt:
            raise ValueError(
                f"{named} declares an observer `dynamics` "
                f"and period {period} ms, but the experiment has no integration step_size to "
                "resolve it against; the observer cannot know how often to emit."
            )
        emission["period_steps"] = int(round(period / dt))
        if emission["period_steps"] < 1:
            raise ValueError(
                f"{named}: period {period} ms is shorter "
                f"than the integration step {dt} ms; an observer cannot emit faster than it advances."
            )
    own_step = slot_of(obs, "step_size")
    if own_step is None:
        return emission
    if not period:
        raise ValueError(
            f"{named} declares an observer `step_size` but no `period`; "
            "an observer advances on its own step only as a monitor, which emits every period."
        )
    step = float(to_numeric(own_step))
    if dt >= step:
        emission["substeps"] = whole_ratio(dt, step, f"{named}: the integration step over the observer `step_size`")
    else:
        emission["stride"] = whole_ratio(step, dt, f"{named}: the observer `step_size` over the integration step")
    return emission | {
        "observer_step": step,
        "observer_period": whole_ratio(period, step, f"{named}: `period` over the observer `step_size`"),
        "period_steps": whole_ratio(period, dt, f"{named}: `period` over the integration step"),
    }


def _grouped(partition: Any, observer: Observer, experiment: Any, period: float | None, named: str) -> dict[str, Any]:
    """What a ``partition`` adds to a reduction: the observer's chain is written for one group, mapped over the groups, and folded to the proportion of waves, the proportion directed and their correlation.

    The number of groups is read off the table that gathers them, so it is ``None`` without an *experiment*, where that table is not materialised.
    """
    if period is None:
        raise ValueError(
            f"{named} declares a `partition` (grouped wave "
            "reduction) but no `period`; a wave detector samples the phase on a downsample "
            "period, so `period` is required."
        )
    roles = {role: slot_of(partition, role) for role in ("waves", "directed", "correlation")}
    unset = [role for role, variable in roles.items() if variable is None]
    if unset:
        raise ValueError(
            f"{named}: its `partition` names no derived "
            f"variable for {unset}. The wave reduction emits proportion-of-waves, "
            "proportion-directed and rho together, so all three roles must be named."
        )
    parameters = observer.parameters
    gather = str(slot_of(partition, "gather"))
    if gather not in parameters:
        raise ValueError(
            f"{named} partition gathers on {gather!r}, which "
            f"is not an observer parameter ({sorted(parameters)}); it must be the produced "
            "(n_groups, n) node-index table."
        )
    over = [
        name
        for declared in as_list(slot_of(partition, "over"))
        for name in observer.bundles.get(str(declared), [str(declared)])
        if name not in parameters or not holds_text(parameters[name])
    ]
    missing = [name for name in over if name not in parameters]
    if missing:
        raise ValueError(
            f"{named} partition lists group-indexed operator(s) "
            f"{missing} in `over` that are not observer parameters ({sorted(parameters)})."
        )
    return {
        "kind": "wave",
        "n_groups": None if experiment is None else _partition_group_count(parameters[gather], gather),
        "group_vmap": {"gather": gather, "over": over},
        "wave_present": str(roles["waves"]),
        "sig_corr": str(roles["directed"]),
        "corr": str(roles["correlation"]),
        "propagation": _resolve_propagation_gate(partition, parameters, observer.chain, observer.name),
    }


def resolve_reduction(obs: Any, experiment: Any = None) -> dict[str, Any] | None:
    """What an observation keeps while the run integrates, as the context its template prints, or ``None`` for one computed after the run.

    An observation reduces as it goes in two ways: by an observer, an auxiliary ``dynamics`` that computes it as a recurrence (:class:`~tvbo.generate.backends.tvboptim.observer.Observer`), or by ``reduce: streaming`` on a statistic or a pipeline a streaming form is known for. On an observer, ``reduce: streaming`` carries it into the evaluation after a fit (:func:`streaming_post_eval_plan`).

    An observer with a ``period`` is a monitor (``kind: monitor``), whose output is emitted every period into a time series. Without one it folds the whole run into one value per node (``kind: recurrence``): the mean of what it accumulated, or the median of its output, counted in bins. A ``partition`` makes it a grouped reduction (``kind: wave``).

    Every expression in the context is a sympy expression, which the template prints for its backend. Without an *experiment* the call only answers whether and how the observation reduces: it writes no file and resolves no step count.
    """
    if slot_of(obs, "dynamics") is None:
        return _streamed_pipeline(obs, experiment) if is_streaming(obs) else None
    named = f"Observation {slot_of(obs, 'name')!r}"
    observer = Observer(obs, experiment)
    states, preamble, chain = observer.updates, observer.preamble, observer.chain
    output, output_text = observer.readout()
    aggregation, histogram = _aggregation(obs), _histogram(obs, named)
    statistic = "median" if aggregation == "median" else "mean"
    period = slot_of(obs, "period")
    period = None if period is None else float(to_numeric(period))
    if period is not None and aggregation:
        raise ValueError(
            f"{named} declares both `period` and `aggregation: {aggregation}`. "
            "An observer with a period emits its output as a time series and reduces nothing, and a median observer reduces every step and ignores the period, "
            "so the pair has no defined meaning: declare `period` for a monitor, or `aggregation` for one value per node over the whole run."
        )
    partition = slot_of(obs, "partition")
    if not states and output is None and partition is None:
        raise ValueError(
            f"{named}: its observer declares neither a state variable nor an output, so it has no value to report. "
            "Mark one derived variable `record: true`, or declare a recurrence state."
        )
    axes: dict[str, Any] = dict.fromkeys([observer.source, *(state["name"] for state in states)], ("node",))
    axes |= {name: () for name, parameter in observer.parameters.items() if not parameter["shape"]}
    for step in chain:
        axes[step["name"]] = expression_dims(step["expr"], axes) if "expr" in step else ("node",)
    scalar = output is not None and expression_dims(output, axes) == ()
    output_only = not states and period is None and statistic == "mean" and output is not None
    if output_only:
        if aggregation != "mean":
            raise ValueError(
                f"{named}: its observer declares no state_variables, so nothing carries a value from step to step. "
                "Declare `aggregation: mean` for the time mean of its output, `period` for a monitor of it, or a recurrence state of its own."
            )
        (states, output), output_text = mean_accumulator(output), None
    emission = _emission(obs, experiment, period, named)
    per_step = {observer.source, *(step["name"] for step in chain if step["name"] != observer.output_name)}
    reduction = {
        "kind": "monitor" if emission["period_steps"] else "recurrence",
        **emission,
        "scalar": scalar,  # one number per sample over all nodes
        "derived_constants": preamble,  # bound once, ahead of the scan
        "output_per_step": output is not None and (not states or any(str(s) in per_step for s in output.free_symbols)),
        "output_only": output_only,  # the running sum takes the shape of the output
        "skip_inclusive": output_only,  # a pure accumulator folds the sample at the transient's end
        "source": observer.source,
        "states": states,
        "derived": chain,
        "surrogates": observer.surrogates,
        "output_name": observer.output_name,
        "parameters": observer.parameters,
        "output": output,
        "output_text": output_text,
        "functions": observer.functions,
        "statistic": statistic,
        "histogram": histogram,
        "windowed": any(state["evict"] is not None for state in states),
    }
    if partition is not None:
        reduction |= _grouped(partition, observer, experiment, period, named)
    assert_transient_on_sample_grid(
        experiment, str(slot_of(obs, "name", "observation")), emission["period_steps"] or 0, reduction["kind"]
    )
    return reduction


def reduction_has_memory(red: dict[str, Any] | None) -> bool:
    """Whether a resolved reduction carries memory from one window to the next: a convolution's ring of past samples, or the states of an observer that emits every period. A statistic folds only the window it is handed, by design."""
    if red is None:
        return False
    return red.get("kind") == "convolution" or (red.get("kind") == "monitor" and red.get("statistic", "mean") != "median")


def resolve_reductions(experiment: Any) -> dict[str, dict[str, Any] | None]:
    """Every observation's :func:`resolve_reduction`, keyed by observation name.

    Resolving parses each observer symbolically and materialises its sourced constants, so a template resolves the set once and hands the result to :func:`streaming_post_eval_plan`, :func:`observation_dims` and the observation partials rather than letting each resolve it again.
    """
    observations = keyed_items(slot_of(experiment, "observations"), "observations")
    return {str(n): resolve_reduction(o, experiment) for n, o in observations}


def streaming_post_eval_plan(experiment: Any, reductions: dict[str, Any] | None = None) -> dict[str, Any]:
    """Plan a streaming post-tuning evaluation for a fitting experiment.

    A ``reduce: streaming`` observation (currently HRF-Volterra BOLD) is folded into the integrator carry via ``prepare(reduce=...)`` in the algorithm post-tuning evaluation, so the full-length fit trajectory is never materialised (the memory bomb an FC group fit hits at the paper's real per-stage duration). This resolves, once for the whole experiment:

    - ``names``: the streaming observations to fold (empty => no streaming post-eval; the materialise path is unchanged, so every non-opted-in experiment is untouched);
    - ``deliverables``: the derived observations computable from the streamed values plus the static network observations ALONE — i.e. WITHOUT the raw trajectory (the FC family: ``fc`` from streamed ``bold``, then ``fc_corr``/``fc_rmse`` from ``fc`` and the empirical target). Observations that need the raw trajectory (e.g. a post-scan ``mean`` over a state variable) are intentionally absent — at fit scale they cannot be materialised anyway;
    - ``period_in_steps``: the block-size unit — a multiple of every reducer's ``ds_steps * tr_stride`` — so BOLD TR boundaries align to integrator block boundaries (a partial-TR block would misalign the reducer's slot writing).

    Observation AXIS NAMES are not part of this plan: they describe every observation an experiment declares, streamed or materialised, so :func:`observation_dims` answers that independently and the caller asks it directly.

    Both the experiment template (which builds the streaming ``post_model_fn``) and the algorithm template (which consumes it) read this one plan, so the two sides cannot drift. *reductions* is :func:`resolve_reductions` of the same experiment, for a caller that already holds it.
    """
    obs_by_name = {str(n): o for n, o in keyed_items(slot_of(experiment, "observations"), "observations")}
    if reductions is None:
        reductions = resolve_reductions(experiment)

    streaming = {}
    for n, o in obs_by_name.items():
        r = reductions.get(n)
        # Fold in-carry reducers: a reduce: streaming observation (BOLD / stat stream) OR a `partition` grouped reduction (kind 'wave'), which writes per-group metrics into a sample-indexed carry the same way — so the base/post-eval run never materialises the trajectory to vmap every frame at once. A plain dynamics observer stays materialised. An observation whose every source is another observation or a static network/dataset reference is never a fold, whatever it declares: only the raw trajectory has reducers, so such an observation is served by the deliverables closure below, computed from the streamed values it sources.
        if r is None or r.get("windowed") or not (is_streaming(o) or r.get("kind") == "wave"):
            continue
        srcs = source_names(o)
        if is_derived(o, experiment) or (srcs and all(s.startswith(("network.", "dataset.")) for s in srcs)):
            continue
        streaming[str(n)] = r
    if not streaming:
        return {"names": [], "deliverables": [], "period_in_steps": None}

    def _is_static_source(o):
        s = as_list(slot_of(o, "source"))
        s0 = str(slot_of(s[0], "name", s[0])) if s else ""
        return s0.startswith("network.observations.") or s0.startswith("dataset.subject")

    # Transitive closure of derived observations reachable from the streamed values and the static (trajectory-free) network observations: a derived obs is computable iff every observation it sources is already available.
    available = set(streaming) | {str(n) for n, o in obs_by_name.items() if _is_static_source(o)}
    deliverables: list[str] = []
    changed = True
    while changed:
        changed = False
        for n, o in obs_by_name.items():
            n = str(n)
            if n in available:
                continue
            srcs = source_names(o)
            obs_srcs = [s for s in srcs if s in obs_by_name]
            # Trajectory-free only when EVERY source is an available observation or a static network/dataset ref; a bare state/column source needs the trajectory.
            if obs_srcs and all(s in available or s.startswith("network.") or s.startswith("dataset.") for s in srcs):
                available.add(n)
                deliverables.append(n)
                changed = True

    return {
        "names": sorted(streaming),
        "deliverables": deliverables,
        "period_in_steps": streaming_block_size(streaming.values()),
    }
