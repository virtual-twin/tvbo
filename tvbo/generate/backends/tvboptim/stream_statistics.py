"""Statistics, connectivity and samples of a run, accumulated in the scan as it goes."""

from typing import Any

from tvbo.generate.backends.tvboptim.stream_periods import integration_dt
from tvbo.specify.elaboration.pipeline import obs_source, step_identity, step_reducer_name
from tvbo.specify.elaboration.values import iter_parameter_values, to_numeric
from tvbo.specify.equations.expression import parse_eq
from tvbo.specify.records import as_list, keyed_items, slot_of, value_of


def reduction_init_value(sv: Any) -> float:
    """Initial scalar for an observer state: its declared ``initial_value``, else 0.0.

    An accumulator starts at its reduction identity (0.0 for a sum) and a memory state's init is irrelevant (it is overwritten on the first step), so 0.0 is the fallback — which is why this passes its own default rather than the model-state one. An observer that is a genuine ODE (the Balloon-Windkessel hemodynamics, whose blood inflow, volume and deoxyhaemoglobin rest at 1.0) declares ``initial_value`` and gets it.
    """
    from tvbo.specify.elaboration.values import initial_value

    return initial_value(sv, default=0.0)


def mean_accumulator(value):
    """The time mean of *value* as a reducer folds it: one running-sum state and the readout that divides it by the number of folded samples, ``count``."""
    import sympy as sp

    total = sp.Symbol("_s_sum")
    state = {"name": "_s_sum", "init": 0.0, "update": total + value, "evict": None, "is_accumulator": True}
    return [state], total / sp.Symbol("count")


def resolve_stat_stream(obs: Any) -> dict[str, Any]:
    """Synthesize a cumulative streaming reducer from ``aggregation``.

    An observation marked ``reduce: streaming`` whose ``aggregation`` is ``mean``, ``std``, ``variance`` or ``first_passage`` — and which has no HRF/BOLD ``pipeline`` — folds into the integrator carry as an accumulator instead of materialising the source trajectory.
    ``mean`` carries one accumulator (a running sum, divided by the sample count at finalize); ``std``/``variance`` add a sum-of-squares and read ``sqrt(E[x^2] - E[x]^2)`` (variance without the ``sqrt``) — the ddof=0 form that matches the host ``jnp.std`` / ``jnp.var``. ``first_passage`` carries a latch and a counter, giving the same crossing index the post-scan ``argmax`` form returns; streaming it is what lets a first-passage sweep reach production size, since the host form needs every cell's whole trajectory. The returned dict is shaped exactly as the recurrence resolver's and tagged ``kind: recurrence``, so a stat stream reuses :func:`render_recurrence_reduction` unchanged and declares that kind's axes — folding over time leaves one value per node, which is what ``recurrence`` names.

    ``last`` carries a memory state rather than an accumulator: it overwrites instead of reading itself, so the carry holds the newest folded sample and the readout is that sample. In ``first_passage``, ``_fp_hit`` latches at the first crossing while ``_fp_idx`` counts the samples before it and then stops, landing on the crossing index and saturating at the sample count when the source never crosses. The latch is inlined into the counter rather than read from the state because both update from the previous carry, and a crossing on the very first sample has to yield 0.

    A declared trailing window (``tail_samples`` / ``tail_duration``) gates every accumulator to the last samples of the run; it is applied where the reducer is rendered, because its length in steps needs the step size.

    ``skip_inclusive`` marks the reduction a pure accumulator with no per-sample memory dependency, so the emitter folds the sample AT ``skip`` (``_gstep >= skip``) rather than the step after it — a running mean must not silently drop its first sample, unlike a phase-difference observer whose first step has no predecessor. Every RHS is parsed to a sympy ``Expr`` against {source, the accumulators, ``count``, ``dt``}, exactly as the recurrence path resolves its updates. Takes no ``experiment`` — the full dict resolves unconditionally, so the bare ``resolve_reduction(obs)`` streaming predicate stays truthy.
    """
    import sympy as sp

    name = str(slot_of(obs, "name", "observation"))
    source = obs_source(obs)
    if source is None:
        raise ValueError(f"Observation {name!r} declares aggregation + reduce: streaming but has no source to reduce over.")
    agg = slot_of(obs, "aggregation", None)
    agg = str(getattr(agg, "value", agg) or "mean").lower()

    allowed = {source, "_s_sum", "_s_sq", "_s_last", "_fp_hit", "_fp_idx", "count", "dt"}
    loc = {n: sp.Symbol(n) for n in allowed}

    def _parse(rhs: str) -> Any:
        expr = parse_eq(rhs, local_dict=loc)
        unknown = {str(s) for s in expr.free_symbols} - allowed
        if unknown:
            raise ValueError(
                f"Observation {name!r} stat-stream reduction: unknown symbol(s) "
                f"{sorted(unknown)}; available are the source {source!r}, the accumulators "
                "_s_sum/_s_sq, and count/dt."
            )
        return expr

    if agg == "last":
        states = [{"name": "_s_last", "init": 0.0, "update": _parse(source), "evict": None, "is_accumulator": False}]
        output = _parse("_s_last")
    elif agg == "first_passage":
        threshold = (dict(iter_parameter_values(slot_of(obs, "parameters"))) or {}).get("threshold")
        if threshold is None:
            raise ValueError(
                f"Observation {name!r} streams aggregation: first_passage but has no parameters.threshold to cross."
            )
        _hit = f"Max(_fp_hit, Piecewise((1, {source} >= {threshold}), (0, True)))"
        states = [
            {"name": "_fp_hit", "init": 0.0, "update": _parse(_hit), "evict": None, "is_accumulator": True},
            {
                "name": "_fp_idx",
                "init": 0.0,
                "update": _parse(f"_fp_idx + 1 - ({_hit})"),
                "evict": None,
                "is_accumulator": True,
            },
        ]
        output = _parse("_fp_idx")
    elif agg == "mean":
        states, output = mean_accumulator(_parse(source))
    else:
        states = [
            {"name": "_s_sum", "init": 0.0, "update": _parse(f"_s_sum + {source}"), "evict": None, "is_accumulator": True},
            {"name": "_s_sq", "init": 0.0, "update": _parse(f"_s_sq + ({source})**2"), "evict": None, "is_accumulator": True},
        ]
        # ddof=0. Guard the one-pass co-moment with Abs: catastrophic f64 cancellation on a near-constant source can make it slightly negative, which two-pass jnp.var/jnp.std never return (and would NaN under the sqrt). Abs (unary → jnp.abs) is a no-op for real variance, so it stays byte-identical there while giving ~0 (not NaN) at the degenerate end.
        variance = "Abs(_s_sq / count - (_s_sum / count)**2)"
        output = _parse(f"sqrt({variance})" if agg == "std" else variance)

    return {
        "source": source,
        "states": states,
        "derived": [],
        "surrogates": [],
        "output_name": None,
        "parameters": {},
        "output": output,
        "functions": {},
        "statistic": "mean",
        "histogram": None,
        "windowed": False,
        "skip_inclusive": True,  # pure accumulator: fold the sample AT skip, not the next
        "kind": "recurrence",
    }


def streaming_recipe(step: Any, emit_kind: str) -> Any:
    """The tvboptim streaming spec registered for the pipeline *step* (:func:`step_identity`) when its ``emit_kind`` is *emit_kind* (``"window"`` emits every step), else ``None``: a spec of another kind, an unregistered step and ``TVBO_STREAMING_REDUCERS=0`` all keep the recompute path."""
    from tvbo.generate.backends.tvboptim.streaming_reducers import lookup_streaming_reducer

    spec = lookup_streaming_reducer("tvboptim", step_identity(step))
    return spec if spec is not None and spec.emit_kind == emit_kind else None


def resolve_fc_stream(obs: Any) -> dict[str, Any] | None:
    """Lift a cumulative co-moment FC reducer from a ``compute_fc`` pipeline marked ``reduce: streaming``.

    A ``pipeline: [compute_fc]`` observation — a node-node Pearson-correlation FC over a recorded source (e.g. inp_corr over the excitatory input current ``x_e_pre``) — folds into the integrator carry as a Welford co-moment accumulator: the existing ``windowed_fc`` reducer recipe's ``add`` update and zero-diagonal Pearson ``emit``, WITHOUT its sliding-window ``evict`` (this reduction is *cumulative* over the whole run, not a moving window). The ``compute_fc`` ``skip_t`` (default 0) drops the first samples exactly as the materialised pipeline does. Byte-identical to ``compute_fc(source, skip_t=...)`` to f64 summation order, holding no trajectory (``O(n^2)`` co-moment state vs the ``O(n_time * n)`` trajectory).

    The reducer's assignments are lowered to backend source here (via the shared :func:`tvbo.generate.printing.reducers.resolve_streaming_reducer`) so the render partial emits from clean context; the dict is tagged ``kind: 'comoment'`` for the matrix-state render branch. Returns ``None`` when the pipeline's first reducer has no registered ``window`` streaming form (so the caller falls through to the BOLD path). Takes no ``experiment`` — side-effect-free, so the bare ``resolve_reduction(obs)`` streaming predicate stays truthy.
    """
    from tvbo.generate.printing.reducers import resolve_streaming_reducer

    name = str(slot_of(obs, "name", "observation"))
    source = obs_source(obs)
    if source is None:
        raise ValueError(
            f"Observation {name!r} declares a compute_fc pipeline + reduce: streaming but has no source to reduce over."
        )
    step = as_list(slot_of(obs, "pipeline"))[0]
    spec = streaming_recipe(step, "window")
    if spec is None:
        return None

    # compute_fc `skip_t` (initial samples dropped before correlating), read off the step arguments (dict-keyed or a legacy list of named args).
    skip_t = 0
    for aname, arg in keyed_items(slot_of(step, "arguments", None), "arguments"):
        if str(aname) == "skip_t":
            # a named-arg object carries `.value`; a plain keyed-dict entry IS the scalar.
            _v = value_of(arg)
            if _v is not None:
                skip_t = int(to_numeric(_v))

    lowered = resolve_streaming_reducer(spec, "jax")
    return {
        "kind": "comoment",
        "source": source,
        "states": list(spec.state),  # e.g. ['count', 'mean', 'comoment']
        "add": lowered["add"],  # [(lhs, jax_rhs_src), ...] — sequential Welford update
        "emit": lowered["emit"],  # zero-diagonal Pearson correlation over the co-moment
        "skip_t": int(skip_t),
        "statistic": "mean",
        "windowed": False,
    }


def resolve_run_stream(obs: Any) -> dict[str, Any] | None:
    """Lift a reducer recipe read out once over the run (``emit_kind: run``) from the pipeline step it replaces, on an observation marked ``reduce: streaming``.

    The recipe is registered for the step's callable, as ``windowed_fc`` is for ``compute_fc``, so a step naming ``tvbo:functions/PhaseLockingValue`` streams through the ``phase_locking_value`` recipe. Its ``add`` folds every sample after the transient into its state and its ``emit`` is read out once at finalize, so no trajectory is held. The assignments are lowered here (:func:`tvbo.generate.printing.reducers.resolve_streaming_reducer`) and the dict is tagged ``kind: 'run'`` for the observation template's ``render_run_reduction``. No kind names the emitted value's axes, so the observation declares them with ``dims:``. Returns ``None`` when the step's callable has no such recipe. Takes no ``experiment``, so the bare ``resolve_reduction(obs)`` streaming predicate stays side-effect-free.
    """
    from tvbo.generate.printing.reducers import resolve_streaming_reducer

    spec = streaming_recipe(as_list(slot_of(obs, "pipeline"))[0], "run")
    if spec is None:
        return None
    lowered = resolve_streaming_reducer(spec, "jax")
    return {
        "kind": "run",
        "source": obs_source(obs),
        "states": list(spec.state),
        "add": lowered["add"],
        "emit": lowered["emit"],
    }


_STRIDE_REDUCERS = {"subsampling", "subsample", "sub_sample"}


def resolve_subsample_stream(obs: Any, experiment: Any = None) -> dict[str, Any] | None:
    """Lift a stride reducer from a pure-decimation pipeline marked ``reduce: streaming``.

    The simplest streamable pipeline is a *stride*: keep every ``k``-th sample of the source and drop the rest (``SubSampling(period=TR)``). Materialised it costs a full trajectory to produce a ``1/k`` slice of it; folded into the carry it costs only the slice. Every sample the reducer keeps is a sample the pipeline would have kept, so the streamed value is bit-identical rather than merely close.

    This is deliberately NOT the ``temporal_average`` case: averaging a window is a different operation (and tvboptim's emitted form shifts by one sample even at ``period_samples == 1``), so it is left on the materialise path.

    Returns a reduction dict tagged ``kind: 'stride'`` carrying the decimation in integration steps, or ``None`` when the pipeline is not a pure stride — in which case the caller falls through to the BOLD path, whose error message names what it needs.
    """
    pipeline = as_list(slot_of(obs, "pipeline"))
    if not pipeline or any(step_reducer_name(st).lower() not in _STRIDE_REDUCERS for st in pipeline):
        return None

    name = str(slot_of(obs, "name", "observation"))
    source = obs_source(obs)
    red: dict[str, Any] = {"kind": "stride", "source": source, "windowed": False}
    if experiment is None:
        return red  # predicate call ("is this streaming?"): stay side-effect-free

    def _arg(step, key):
        for k, a in keyed_items(slot_of(step, "arguments", None), "arguments"):
            if str(k) == key:
                return value_of(a)
        return None

    dt = integration_dt(experiment)
    period = next((_arg(st, "period") for st in pipeline if _arg(st, "period") is not None), slot_of(obs, "period"))
    if period is not None and dt:
        ds_steps = int(round(float(to_numeric(period)) / dt))
    else:
        step_arg = next((_arg(st, "step") for st in pipeline if _arg(st, "step") is not None), None)
        if step_arg is None:
            raise ValueError(
                f"Observation {name!r}: reduce: streaming could not determine the decimation "
                "stride (no `period` on the step or the observation with an integration "
                "`step_size`, and no explicit `step`)."
            )
        ds_steps = int(to_numeric(step_arg))
    red["ds_steps"] = max(1, ds_steps)
    return red
