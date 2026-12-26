"""Observations reduced while the run integrates, so no trajectory is held: what each keeps, folds in and returns."""

import math
from pathlib import Path
from typing import Any

from tvbo.generate.backends.tvboptim.equations import equation_step_code, observation_scalars
from tvbo.generate.backends.tvboptim.kernels import _assert_kernel_on_decimated_grid, kernel_support_steps
from tvbo.generate.backends.tvboptim.literals import get_param_info
from tvbo.specify.elaboration.dims import expression_dims
from tvbo.specify.elaboration.observation_axes import OBSERVER_INPUT, _step_axes, reduction_dims
from tvbo.specify.elaboration.pipeline import (
    _source_names,
    _step_holder,
    _step_reducer_name,
    argument_values,
    equation_constants,
    functions_by_name,
    is_streaming,
    literal_arguments,
    obs_source,
    pipeline_step_name,
    step_identity,
)
from tvbo.specify.elaboration.values import iter_parameter_values, to_numeric
from tvbo.specify.equations.expression import parse_eq, states_an_expression
from tvbo.specify.records import as_list, keyed_items, slot_of, value_of


def _integration_dt(experiment: Any) -> float | None:
    """The experiment's integration step in ms, or ``None`` when there is no grid.

    Every reducer that turns a declared period into a number of steps needs this, so it is read in one place rather than re-walking ``experiment.integration.step_size`` at each call site.
    """
    dt = slot_of(slot_of(experiment, "integration"), "step_size") if experiment is not None else None
    return float(to_numeric(dt)) if dt else None


def _reduction_init_value(sv: Any) -> float:
    """Initial scalar for an observer state: its declared ``initial_value``, else 0.0.

    An accumulator starts at its reduction identity (0.0 for a sum) and a memory state's init is irrelevant (it is overwritten on the first step), so 0.0 is the fallback — which is why this passes its own default rather than the model-state one. An observer that is a genuine ODE (the Balloon-Windkessel hemodynamics, whose blood inflow, volume and deoxyhaemoglobin rest at 1.0) declares ``initial_value`` and gets it.
    """
    from tvbo.specify.elaboration.values import initial_value

    return initial_value(sv, default=0.0)


def _resolve_bold_stream(obs: Any, experiment: Any = None) -> dict[str, Any]:
    """Lift a streaming ``(init, update, finalize)`` BOLD reducer from an HRF-Volterra pipeline observation marked ``reduce: streaming``.

    The materialised ``bold`` pipeline (HRF kernel -> stride decimation -> prepend the downsampled transient -> ``'valid'`` HRF convolution -> Volterra scaling -> subsample at the TR) is recast as a block reducer: a downsampled-history ring buffer folds each integration block, ``strided_convolve`` evaluates the HRF convolution ONLY at the TR boundaries, and the Volterra-scaled samples are written into a preallocated BOLD buffer — so the full trajectory is never held. Byte-identical to the pipeline value to f64 rounding (``strided_convolve`` is ~1e-12 vs the FFT ``fftconvolve``), with no FFT buffer. Streamable only when the decimation is a pure ``subsample`` stride;
    ``temporal_average`` is an averaging window (even ``period_samples == 1`` shifts by one sample — it reproduces tvboptim TemporalAverage, not identity) and raises.

    Returns a reduction dict tagged ``kind: 'convolution'`` carrying the lifted constants (source, HRF-kernel call, decimation stride, TR stride, and the code of a declared ``volterra_transform`` step over the convolution, else ``None``); the convolution branch of ``render_reduction`` emits the reducer from it. Called bare (no ``experiment``) only as the ``is this streaming?`` predicate — that path stays side-effect-free and returns the tag without resolving function defaults.
    """
    name = str(slot_of(obs, "name", "observation"))
    source = obs_source(obs)
    red: dict[str, Any] = {"kind": "convolution", "source": source}
    if experiment is None:
        # Predicate call ("is this a streaming reduction?"): stay side-effect-free and skip the function-default lookups that need the experiment. Non-None is enough.
        return red

    pipeline = as_list(slot_of(obs, "pipeline"))
    if not pipeline:
        raise ValueError(
            f"Observation {name!r} declares reduce: streaming but has no pipeline; "
            "streaming is currently supported for the HRF-Volterra BOLD pipeline only."
        )
    _fns = functions_by_name(experiment)
    _func = _fns.get

    def _fname_of(step):
        fn = slot_of(step, "function")
        return str(slot_of(fn, "name", fn)) if fn is not None else None

    def _step_by_func(fname):
        return next((st for st in pipeline if _fname_of(st) == fname), None)

    def _arg_val(argcoll, key):
        for k, a in keyed_items(argcoll, "arguments"):
            if str(k) == key:
                return value_of(a)
        return None

    def _step_or_func_arg(fname, key, default=None):
        st = _step_by_func(fname)
        v = _arg_val(slot_of(st, "arguments"), key) if st is not None else None
        if v is None:
            v = _arg_val(slot_of(_func(fname), "arguments"), key)
        return default if v is None else v

    # HRF kernel: the kernel-generator step (its Function carries a `time_range`). Reuse the emitted kernel function so the streaming kernel is byte-identical to the pipeline's; forward the step's literal arguments, else the function's own defaults.
    kernel_step = next(
        (st for st in pipeline if _func(_fname_of(st)) is not None and slot_of(_func(_fname_of(st)), "time_range")),
        None,
    )
    if kernel_step is None:
        raise ValueError(
            f"Observation {name!r} declares reduce: streaming but its pipeline has no HRF "
            "kernel generator (a Function with a time_range); cannot lift a streaming BOLD reducer."
        )
    kernel_fname = _fname_of(kernel_step)
    _kw = []
    for _k, _a in (
        (slot_of(kernel_step, "arguments") or {}).items() if hasattr(slot_of(kernel_step, "arguments") or {}, "items") else []
    ):
        _v = slot_of(_a, "value", None)
        if _v is not None and not isinstance(_v, str):
            _kw.append(f"{_k}={_v}")
    red["kernel_call"] = f"{kernel_fname}({', '.join(_kw)})"

    from tvbo.specify.elaboration.observations import sampling_kind

    # The decimation MUST be a pure subsample stride: an averaging window, a `temporal_average` function or a `window_mean` equation, is not the sample the reducer keeps, so it cannot be streamed faithfully.
    if _step_by_func("temporal_average") is not None or any(
        sampling_kind(slot_of(slot_of(st, "equation"), "rhs")) == "window" for st in pipeline
    ):
        raise ValueError(
            f"Observation {name!r}: reduce: streaming requires a subsample decimation, but the "
            "pipeline decimates with an averaging window. Replace it with a subsample step, e.g. a function "
            "`subsample: {equation: {rhs: 'subsample(data, step - 1, step)'}}` and `step: <stride>`."
        )

    # Decimation stride (ds_steps, raw integration steps per downsampled sample) and TR stride (downsampled samples per BOLD repetition time) are GRID-DERIVED: the HRF kernel is sampled on the model's `downsample_period` grid, so on an integration grid with a different `dt` the neural signal must be decimated to that same grid before convolving, and the TR subsample counts downsampled samples. A pipeline's hardcoded subsample `step` / strided `stride` are grid-specific (they assume one dt) and wrong on another grid — so derive from `downsample_period`, the observation's TR (`period`) and `dt` when available, falling back to the declared strides only when they are not.
    _dt = _integration_dt(experiment)
    _dsp = slot_of(obs, "downsample_period")
    _dsp = float(to_numeric(_dsp)) if _dsp else None
    _period = slot_of(obs, "period")
    _period = float(to_numeric(_period)) if _period is not None else None

    if _dsp is not None and _dt:
        ds_steps = int(round(_dsp / _dt))
    else:
        ds_steps = int(to_numeric(_step_or_func_arg("subsample", "step", 1) or 1))
    red["ds_steps"] = max(1, ds_steps)
    if _dsp is None or not _dt:
        _ds_origin = "its subsample step"
    elif abs(red["ds_steps"] * _dt - _dsp) <= 1e-9 * _dsp:
        _ds_origin = "its downsample_period"
    else:
        _ds_origin = f"its downsample_period of {_dsp:g} ms rounded to {red['ds_steps']} integration steps of {_dt:g} ms; a step_size that divides it keeps the two grids one"
    _assert_kernel_on_decimated_grid(
        name, kernel_fname, slot_of(kernel_step, "arguments"), _fns, red["ds_steps"], _dt, _ds_origin
    )

    if _period is not None and _dt:
        red["tr_stride"] = int(round(_period / (red["ds_steps"] * _dt)))
    else:
        # Un-fused pipeline subsamples at the TR with a `subsample_bold` step (arg `s`); the fused strided pipeline folds it into the strided convolution `stride`.
        _tr = (
            _step_or_func_arg("subsample_bold", "s", None)
            or _step_or_func_arg("strided_hrf", "stride", None)
            or _step_or_func_arg("strided_convolve", "stride", None)
        )
        if _tr is None:
            raise ValueError(
                f"Observation {name!r}: reduce: streaming could not determine the TR stride "
                "(no `period`+`dt`, nor a subsample_bold `s` / strided `stride`, available)."
            )
        red["tr_stride"] = int(to_numeric(_tr))

    # The Volterra BOLD scaling, only where the pipeline declares a `volterra_transform` step: that step's own code over the convolution `_conv`, so the streamed samples are the materialised ones bit for bit.
    _vstep = next(
        (
            st
            for st in pipeline
            if str(slot_of(st, "name", "")) == "volterra_transform" or _fname_of(st) == "volterra_transform"
        ),
        None,
    )
    red["scaling"] = None if _vstep is None else _streamed_step_code(_vstep, obs, name, _fns, _dt, pipeline)
    # Resolved here rather than from the emitted kernel array, so the reducer can state its warm-up as a literal a caller reads before any kernel is built. Without a `dt` the span cannot be counted in steps, and the caller is told there is no bound rather than a wrong one.
    red["warmup_steps"] = (
        kernel_support_steps(_fname_of(kernel_step), slot_of(kernel_step, "arguments"), _fns, _dt) if _dt else 0
    )
    return red


def _streamed_step_code(step: Any, obs: Any, name: str, fns: dict[str, Any], dt: Any, pipeline: list) -> str:
    """The code a streaming reducer emits for a pointwise pipeline *step* over the convolution ``_conv``: what the materialised pipeline emits for the same step, with the step that feeds it read from ``_conv``.

    A step naming a declared Function is that function's call, as the materialised pipeline calls it; any other is its own equation in the authored operation order (:func:`equation_step_code`). Either way the streamed value is the materialised one bit for bit. An argument the reducer cannot supply, anything but the step's input or a literal, raises rather than being guessed.

    The step is followed on the axes the reducer computes the convolution on, the one variable's ``(time, node)``, as the materialised step is followed on its own input (:func:`_step_axes`), and an equation whose operands that lays by name is laid on them, as the materialised monitor lays its own. A function whose equation would be laid there is refused: its laid copies are the materialised monitor's, made for that monitor's input, whose axes are not the convolution's.
    """
    position = next(i for i, st in enumerate(pipeline) if st is step)
    step_name = pipeline_step_name(step, position)
    where = f"Observation {name!r} step {step_name!r}"
    before = pipeline[position - 1] if position else None
    feeds = {"data"}
    for fed in (
        slot_of(step, "input"),
        before is not None and (slot_of(before, "output") or pipeline_step_name(before, position - 1)),
    ):
        if fed:
            feeds.add(str(fed))
    dims = ("time", "node")
    try:
        laid = _step_axes(
            step,
            _step_holder(step, fns),
            [dims],
            dict.fromkeys(feeds, dims),
            obs_by_name={},
            read_as_input=(),
            carriers={},
            functions=fns,
        )[1]
    except ValueError as error:
        raise ValueError(f"{where}: {error}") from None
    if step_name in fns:
        if laid is not None:
            raise ValueError(
                f"{where}: a streamed reducer calls {step_name!r} on the convolution, on {list(dims)}, where its equation lays its operands by name, and only the materialised monitor's input has a copy laid for it; write the scaling as the step's own equation."
            )
        fdef = fns[step_name] if slot_of(step, "function") else None
        arguments = {}
        for source in (slot_of(fdef, "arguments"), slot_of(step, "arguments")):
            for key, argument in keyed_items(source, "arguments"):
                if slot_of(argument, "value") is not None:
                    arguments[str(key)] = slot_of(argument, "value")
        parts = []
        for key, value in arguments.items():
            if isinstance(value, str) and value in feeds:
                parts.append(f"{key}=_conv")
            elif isinstance(value, str) and value.replace(".", "").replace("-", "").replace("_", "").isdigit():
                parts.append(f"{key}={value}")
            elif not isinstance(value, str):
                parts.append(f"{key}={value!r}")
            else:
                raise ValueError(
                    f"{where}: a streamed reducer supplies only the step's input and literals, not {key}={value!r}."
                )
        return f"{step_name}({', '.join(parts) or '_conv'})"
    equation = slot_of(step, "equation")
    if equation is None or not slot_of(equation, "rhs"):
        raise ValueError(
            f"{where} declares no equation and names no declared Function, so a streamed reducer has nothing to emit for it."
        )
    literals, derived = equation_constants(equation)
    return equation_step_code(
        slot_of(equation, "rhs"),
        "_conv",
        {
            **dict(iter_parameter_values(slot_of(obs, "parameters"))),
            **literal_arguments(argument_values(slot_of(step, "arguments"))),
            **literals,
        },
        derived,
        observation_scalars(dt, slot_of(obs, "period"), slot_of(obs, "downsample_period")),
        where,
        functions=fns,
        dims=dims,
        laid_axes=getattr(laid, "env", None),
    )


def _assert_transient_on_sample_grid(experiment: Any, name: str, period_steps: int, kind: str) -> None:
    """Require the settle to be a whole number of an observation's output samples.

    The transient is integrated in-band and its leading OUTPUT samples are dropped at finalize, so the observation's sample grid is anchored to the scan while the reported one is anchored to measurement (t=0 is the settle's last step, the boundary the window opens after). The two coincide only when the settle spans whole output periods; otherwise every reported timestamp carries a fractional-period offset that silently changes whenever ``transient_time`` does. Raising here keeps one grid instead of two.

    Per consumer, not universal, because the two conventions are not equally forced. A consumer that emits on chunk boundaries taken from the scan can only be kept on one grid by this: the ``monitor``-kind observer, whose block reshape is what fixes its phase; the ``wave`` reducer, which decimates each block as ``block[period - 1 :: period]`` and refuses a block that is not a whole number of periods; and an external monitor class, which is a black box. A pipeline monitor is anchored to measurement whatever the settle is, since the cut moved to the input and the ``valid`` convolution's first output lands on measured step 0; so is the streaming stride/convolution reducer, which carries its own phase (see ``_measured_grid``). Raising for those would refuse a recipe for a misalignment that provably cannot reach it.

    ``kind`` names the consumer in the message, so it is passed rather than assumed: the observer resolver produces a monitor or a wave reducer from the same ``period``, and telling a modeller their wave detector is misaligned as a "monitor" sends them looking for an observation they do not have.

    What the guarded consumers have in common is that they drop the settle's samples with a floor -- ``skip // period`` -- which is right only when the settle spans whole periods and silently keeps one settle sample when it does not. The unguarded ones round that division up, because a sample straddling t=0 covers settle as well as measurement and belongs to neither window.
    """
    integ = slot_of(experiment, "integration")
    _dt = _integration_dt(experiment)
    _tt = slot_of(integ, "transient_time")
    _tt = float(to_numeric(_tt)) if _tt else 0.0
    if not _tt or not _dt or period_steps <= 0:
        return
    n_transient = int(round(_tt / _dt))
    if n_transient % period_steps == 0:
        return
    _period_time = period_steps * _dt
    _lo = (n_transient // period_steps) * _period_time
    _hi = _lo + _period_time
    raise ValueError(
        f"Observation {name!r}: transient_time {_tt:g} is {n_transient / period_steps:.4g} "
        f"{kind} samples, not a whole number. The settle is integrated in-band and its leading "
        f"{kind} samples are dropped, so an unaligned settle offsets every reported timestamp by "
        f"a fraction of a sample. Set integration.transient_time to a multiple of the "
        f"{_period_time:g} sample period — nearest are {_lo:g} and {_hi:g}."
    )


def assert_measured_window_is_stable(experiment: Any, name: str) -> None:
    """Require the measured window an observation subtracts to be the one every scan it sees actually runs.

    A monitor is handed a window and tells settle from measurement by subtracting the recipe's measured step count from that window's own length. The subtraction is sound because every scan the monitor sees runs either the declared window (settle prepended, so the excess IS the settle) or a shorter tuning window (so the excess is zero and nothing is cut). An ``optimization.integration`` override breaks exactly that: it re-prepares with its own ``duration`` and ``step_size``, so a longer or finer-stepped tuning scan carries an excess that is not settle, and the monitor cuts real measurement off the front of it without saying so.

    Refused rather than accommodated, because the alternative reads of the excess are not distinguishable from inside the monitor -- shape is the only signal it has -- and a silent cut of the front of a fitting window is the kind of error that shows up as a fit that will not converge. No recipe in the tree sets the override today, so this closes a footgun rather than a live break.
    """
    optimizations = as_list(slot_of(experiment, "optimization"))
    integration = slot_of(experiment, "integration")
    for optimization in optimizations:
        override = slot_of(optimization, "integration")
        if override is None:
            continue
        for slot in ("duration", "step_size"):
            declared, overridden = slot_of(integration, slot), slot_of(override, slot)
            if overridden is None or declared is None or float(to_numeric(overridden)) == float(to_numeric(declared)):
                continue
            raise ValueError(
                f"Observation {name!r} reads its settle off the length of the window it is handed, "
                f"against integration.{slot} {to_numeric(declared)}; but optimization.integration "
                f"overrides {slot} to {to_numeric(overridden)}, so a tuning scan's window means "
                f"something else and the monitor would cut the front off it. Give the optimization "
                f"the same {slot} as the experiment, or drop the observation from the fitting stage. "
                f"An optimization.integration block carries the schema's default for every slot it "
                f"does not name, so one written to change only the method re-times the scan too — "
                f"restate {slot} on it if that was not the intent."
            )


def _mean_accumulator(value):
    """The time mean of *value* as a reducer folds it: one running-sum state and the readout that divides it by the number of folded samples, ``count``."""
    import sympy as sp

    total = sp.Symbol("_s_sum")
    state = {"name": "_s_sum", "init": 0.0, "update": total + value, "evict": None, "is_accumulator": True}
    return [state], total / sp.Symbol("count")


def _resolve_stat_stream(obs: Any) -> dict[str, Any]:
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
        states, output = _mean_accumulator(_parse(source))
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


def _resolve_fc_stream(obs: Any) -> dict[str, Any] | None:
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


def _resolve_run_stream(obs: Any) -> dict[str, Any] | None:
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


def _resolve_subsample_stream(obs: Any, experiment: Any = None) -> dict[str, Any] | None:
    """Lift a stride reducer from a pure-decimation pipeline marked ``reduce: streaming``.

    The simplest streamable pipeline is a *stride*: keep every ``k``-th sample of the source and drop the rest (``SubSampling(period=TR)``). Materialised it costs a full trajectory to produce a ``1/k`` slice of it; folded into the carry it costs only the slice. Every sample the reducer keeps is a sample the pipeline would have kept, so the streamed value is bit-identical rather than merely close.

    This is deliberately NOT the ``temporal_average`` case: averaging a window is a different operation (and tvboptim's emitted form shifts by one sample even at ``period_samples == 1``), so it is left on the materialise path.

    Returns a reduction dict tagged ``kind: 'stride'`` carrying the decimation in integration steps, or ``None`` when the pipeline is not a pure stride — in which case the caller falls through to the BOLD path, whose error message names what it needs.
    """
    pipeline = as_list(slot_of(obs, "pipeline"))
    if not pipeline or any(_step_reducer_name(st).lower() not in _STRIDE_REDUCERS for st in pipeline):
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

    dt = _integration_dt(experiment)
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


def emission_period_steps(red: dict[str, Any] | None) -> int | None:
    """Integration steps between two consecutive samples a reduction folds into, or ``None`` when it folds every step.

    One reduction, one answer, because two things need it and they must not drift: a reducer that writes into a sample-indexed buffer needs a block size a slot boundary never falls inside, and the values it reports need timestamps. The period differs by kind -- ``ds_steps * tr_stride`` for a convolution (BOLD), ``ds_steps`` for a plain stride, ``period_steps`` for a monitor observer or a ``wave`` detector.

    This is emphatically NOT the question "does the output carry a time axis". A ``wave`` reduction decimates on a period and then collapses those samples into per-group scalars: it needs the block alignment and it has no time axis. Gating this on :func:`reduction_dims` conflated the two and silently dropped a wave observation's block back to the 1000-step default, which is how the whole-trajectory vmap it exists to avoid comes back. :func:`emission_time_period` is where the time-axis question belongs.
    """
    if red is None:
        return None
    if red.get("period_steps"):
        return int(red["period_steps"])
    if not red.get("ds_steps"):
        return None
    return int(red["ds_steps"]) * int(red.get("tr_stride", 1))


def streaming_block_size(reductions: Any, declared: Any = None, default: int = 1000) -> int:
    """The solver block a set of streamed reductions folds on, and the one place that decides it.

    A reducer that writes into a sample-indexed buffer emits once per :func:`emission_period_steps`, so a block that is not a whole number of that period puts a slot boundary inside a block. The reducer's own guard then reads every block as the short *final* tail -- the branch that exists so a run may end mid-period -- which advances the observer, emits nothing, and hands back the buffer it preallocated: right shape, right dimensions, right sweep coordinates, no signal and no error. The unit is therefore the least common multiple over every slotted reducer, and a stream that folds time away carries no period and takes ``default``.

    ``declared`` is a recipe's own ``block_size``. It is honoured only as a whole multiple of that unit, which is the invariant the schema already states for it, and a violation raises here at codegen rather than emitting a run that quietly produces zeros.
    """
    slotted = [_p for _p in (emission_period_steps(r) for r in (reductions or [])) if _p]
    unit = 1
    for step in slotted:
        unit = unit * step // math.gcd(unit, step)
    unit = unit if slotted else int(default)
    if not declared:
        return unit
    declared = int(declared)
    if slotted and declared % unit:
        raise ValueError(
            f"block_size={declared} is not a whole number of the {unit}-step emission period the streamed "
            f"observations fold on, so every block would be read as a partial tail and emit nothing. "
            f"Declare {unit} or a multiple of it."
        )
    return declared


def emission_time_period(red: dict[str, Any] | None) -> int | None:
    """Integration steps between two consecutive samples of a reduction's ``time`` axis, or ``None`` for a reduction whose output has no time axis.

    Having a period is not the same as reporting one sample per period: a ``wave`` detector decimates on a period and then folds those samples away, so the time axis is asked of :data:`_REDUCTION_DIMS` and only then the period of :func:`emission_period_steps`. The generated module stamps a streamed value by this period.
    """
    if "time" not in reduction_dims(red):
        return None
    return emission_period_steps(red)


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
        from tvbo.specify.sources.matrix_io import LazyArrayStore

        path, key = lazy
        return int(LazyArrayStore(Path(path), {}).info(key).shape[0])
    raise ValueError(
        f"partition gather {gather!r}: cannot determine the group count from its shape ({shape!r}), "
        "value, or materialised artifact; declare a literal (n_groups, n) leading dimension."
    )


def _is_text(pdef: dict[str, Any]) -> bool:
    """Whether the materialised constant *pdef* holds text, such as a bundle's group labels, read from its file's header; a literal or a constant not yet materialised is not."""
    lazy = pdef.get("lazy")
    if not lazy:
        return False
    from tvbo.specify.sources.matrix_io import LazyArrayStore

    path, key = lazy
    return LazyArrayStore(Path(path), {}).info(key).dtype.kind in "OSU"


def _toposort_derived(derived: list[dict[str, Any]], dv_names: set) -> list[dict[str, Any]]:
    """Order observer derived variables so each follows the DVs its expression reads — a STABLE topological sort of the DV dependency DAG. The observer's derived variables form a DAG (each RHS reads earlier DVs, states, parameters, or the source), but the keyed collection does not preserve authoring order, so a chain like ``U = f(pgn)`` declared before ``pgn = g(pg)`` would otherwise emit ``U`` above its input and reference an unbound name. Independent variables keep their incoming order (an already-valid or single-DV chain is unchanged, so existing observers emit byte-identically); raises on a dependency cycle."""

    def _deps(entry: dict[str, Any]) -> set:
        if "surrogate" in entry:
            s = entry["surrogate"]
            d = {n for n in (str(x) for x in s["expr"].free_symbols) if n in dv_names}
            d.add(s["statistic"])  # the observed value reuses the statistic DV
            return d & dv_names
        return {n for n in (str(x) for x in entry["expr"].free_symbols) if n in dv_names}

    idx = {d["name"]: i for i, d in enumerate(derived)}
    deps = {d["name"]: _deps(d) for d in derived}
    placed: set = set()
    ordered: list[dict[str, Any]] = []
    remaining = list(derived)
    while remaining:
        ready = [d for d in remaining if deps[d["name"]] <= placed]
        if not ready:
            raise ValueError(
                f"Observation reduction has a cyclic derived-variable dependency among {sorted(d['name'] for d in remaining)}."
            )
        nxt = min(ready, key=lambda d: idx[d["name"]])
        ordered.append(nxt)
        placed.add(nxt["name"])
        remaining.remove(nxt)
    return ordered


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


def _refuse_bundle_collisions(name: Any, bundles: dict[str, list[str]], declared: dict[str, list[str]]) -> None:
    """Refuse a bundle output named like another symbol of observation *name*.

    *bundles* maps each bundle parameter to the outputs it binds (:func:`tvbo.specify.sources.param_io.bundle_outputs`), and *declared* each kind of symbol the observer declares, a ``state variable`` or a ``parameter``, to its names. An output that one of those, or another output, also names would leave the rendered update reading whichever binding came last, so it is refused, naming the bundle and the symbol.
    """
    owners = {symbol: f"{kind} {symbol!r}" for kind, names in declared.items() for symbol in names}
    for bundle, outputs in bundles.items():
        for output in outputs:
            if output in owners:
                raise ValueError(
                    f"Observation {name!r}: parameter {bundle!r} binds its producer's output {output!r}, the name of the observer's {owners[output]}; one name binds one symbol."
                )
            owners[output] = f"output {output!r} of parameter {bundle!r}"


def resolve_reduction(obs: Any, experiment: Any = None) -> dict[str, Any] | None:
    """Lift an observation's auxiliary ``dynamics`` into a backend-agnostic reduction.

    An observation may declare a co-integrated auxiliary ``Dynamics`` (the observer) that computes it online as a time recurrence, instead of a post-scan ``pipeline``.
    An observation may instead opt a post-scan ``pipeline`` into streaming via ``reduce: streaming`` (currently the HRF-Volterra BOLD pipeline), in which case the reducer is lifted by :func:`_resolve_bold_stream` (tagged ``kind: 'convolution'``).
    This resolves that Dynamics into clean context for the reduction partial: the source state variable read, and for each observer state its ``init`` value, its discrete update RHS (``equation.rhs`` with ``equation_type: recurrence``), and whether it is an *accumulator* — its update references its own symbol, so its commit is gated on the first step while its memory input is still unset (a memory state, which does not reference itself, updates every step). The readout is the observer ``output`` (a derived variable's RHS, or a bare final state), and any user ``functions`` (e.g. ``wrap``) are surfaced for the printer. Returns ``None`` when the observation declares no ``dynamics`` (the post-scan path runs).

    Every RHS is parsed to a **sympy** expression against the observer's symbolic vocabulary (its states, its ``parameters``, the source, and the framework scalars ``dt``/``count``; user functions become undefined ``Function``s). An observer parameter is a named constant exactly as a model Dynamics' parameters are, scalar or array-valued (a mesh operator, a template matrix), and binds by name in the rendered update. A parameter whose producer is a bundle (:func:`tvbo.specify.sources.param_io.bundle_outputs`) binds each of its outputs as a constant of that name instead, and a ``partition.over`` naming it stands for all of them. That makes the analysis symbolic, not string-based: accumulator classification is ``state_symbol in expr.free_symbols``, and an unknown symbol (a typo) is caught here rather than surfacing as a codegen error. The context carries sympy ``Expr`` objects; the partial renders them per backend via ``render_expression`` (which accepts sympy directly). Returns ``None`` when the observation declares no ``dynamics`` (the post-scan path runs).

    Backend array primitives (``take``, ``sum_axis``, ``clip``, ``matmul``, …) join that vocabulary as undefined ``Function``s the printer lowers later, exactly as ``parse_eq`` registers them — without it a name colliding with a SymPy builtin (``take`` is ``sympy.utilities.iterables.take``) is evaluated at parse time and blows up.

    A derived variable's ``surrogate`` reuses the already-computed statistic DV as its observed value, so the statistic has to be declared BEFORE it; the reverse order would reference a name assigned further down the emitted function, a runtime ``NameError`` with nothing failing at codegen. The family-wise (Westfall–Young) extremum follows the test sidedness — max-T for a ``>=`` test, min-T for ``<=`` — and is derived here rather than author-set, so an incoherent extremum/direction pairing cannot be expressed. Each surrogate's p-value DV is interleaved back into the chain at its declaration position so a DV consuming it is emitted after it; a surrogate entry carries no ``expr``, because the renderer emits the vmap-fold over the permutation table instead.

    A ``partition`` lifts the observer into a GROUPED reduction (``kind: 'wave'``): the per-step chain is written once for a single group, vmapped over the partition axis, and folded to per-group scalar metrics.
    """
    # Opt-in streaming of a post-scan observation: lifted to a block reducer instead of the dynamics-observer recurrence path below. A cumulative mean/std/variance over a source (no HRF/BOLD pipeline) synthesizes a running-moment accumulator; an HRF-Volterra BOLD pipeline lifts the convolution reducer. An observation that declares its own `dynamics` is already a reducer; `reduce: streaming` on it opts that reducer into the post-tuning carry (streaming_post_eval_plan) rather than selecting a pipeline-lifted one, so the observer path below owns it.
    if is_streaming(obs) and slot_of(obs, "dynamics") is None:
        _agg = slot_of(obs, "aggregation", None)
        _agg = str(getattr(_agg, "value", _agg) or "").lower()
        _pipe = as_list(slot_of(obs, "pipeline"))
        if not _pipe and _agg in {"mean", "std", "variance", "last", "first_passage"}:
            return _resolve_stat_stream(obs)
        # A step whose callable a recipe replaces streams through it (a `window` recipe as a cumulative co-moment FC, a `run` recipe as a fold over the run), a subsampling step as a stride, and any other pipeline as the HRF/BOLD convolution reducer.
        if _pipe:
            _fc = _resolve_fc_stream(obs)
            if _fc is not None:
                return _fc
            _run = _resolve_run_stream(obs)
            if _run is not None:
                return _run
            _sub = _resolve_subsample_stream(obs, experiment)
            if _sub is not None:
                return _sub
        return _resolve_bold_stream(obs, experiment)

    import sympy as sp

    dyn = slot_of(obs, "dynamics")
    if dyn is None:
        return None
    source = obs_source(obs)

    svs = slot_of(dyn, "state_variables")
    sv_pairs = list(svs.items()) if hasattr(svs, "items") else []
    sv_names = [str(n) for n, _ in sv_pairs]

    # Derived variables (per-step intermediates). Their names join the symbolic vocabulary so a richer observer's DV can reference an earlier DV (a detector chain, e.g. ``pgn = pg / nrm``); a simple observer has none and this is inert.
    dvs = slot_of(dyn, "derived_variables")
    dv_map = dict(dvs.items()) if hasattr(dvs, "items") else {}
    dv_names = [str(n) for n in dv_map]

    # Derived PARAMETERS are constants (see below); their names bind in every expression exactly as a parameter's does.
    dps = slot_of(dyn, "derived_parameters")
    dp_map = dict(dps.items()) if hasattr(dps, "items") else {}
    dp_names = [str(n) for n in dp_map]

    # Named constants the observer's expressions bind by name — resolved exactly as a model Dynamics' parameters are (same helper), so a scalar and an array-valued constant (e.g. a mesh operator) declare identically and need no observer-specific provenance path.
    from tvbo.specify.sources import param_io

    param_map = slot_of(dyn, "parameters") or {}
    param_objs = dict(param_map.items()) if hasattr(param_map, "items") else {str(slot_of(p, "name")): p for p in param_map}
    param_names, param_values, param_shapes = get_param_info(param_map)
    bundles = {n: outputs for n in param_names if (outputs := param_io.bundle_outputs(param_objs[n]))}
    _refuse_bundle_collisions(
        slot_of(obs, "name", None),
        bundles,
        {
            "state variable": sv_names,
            "derived variable": dv_names,
            "derived parameter": dp_names,
            "parameter": [n for n in param_names if n not in bundles],
        },
    )

    # Resolve each constant to what the template emits: a literal binds inline; a sourced/produced one is materialised (codegen-time) to a content-addressed artifact and emitted as a lazy (file, key) the backend reads at run time, so a large operator never enters the generated source; a bundle binds each output its producer declares as a constant of that name, all read from the producer's one artifact. The spec dir grounds a relative source path exactly as bids_dir is grounded. Materialisation runs the producer and writes to disk, so it happens ONLY when an experiment is supplied — i.e. at genuine emission. resolve_reduction is also called bare (no experiment) as a cheap "is this a streaming reducer?" predicate; that path must stay side-effect-free, so a lazy constant is left deferred (never materialised just to answer a boolean, and never triggering an igl precompute as a side effect).
    src_file = slot_of(experiment, "_source_file", None) if experiment is not None else None
    src_dir = Path(src_file).parent if src_file else None
    parameters: dict[str, Any] = {}
    for n in param_names:
        if n in bundles:
            bound = param_io.materialise_bundle(param_objs[n], context=experiment) if experiment is not None else {}
            for output in bundles[n]:
                parameters[output] = {"lazy": (str(bound[output][0]), output) if bound else None, "shape": None}
        elif n in param_values:
            parameters[n] = {"value": param_values[n], "shape": param_shapes.get(n)}
        elif experiment is None:
            parameters[n] = {"lazy": None, "shape": param_shapes.get(n)}  # deferred
        else:
            path, key = param_io.materialise(param_objs[n], source_dir=src_dir, context=experiment)
            parameters[n] = {"lazy": (str(path), key), "shape": param_shapes.get(n)}
    param_names = list(parameters)  # the names the observer binds, a bundle's outputs in place of the bundle
    # One symbol cannot denote both a per-step state and a fixed constant: the update would read whichever the renderer bound last, silently.
    shadowed = sorted(set(param_names) & set(sv_names))
    if shadowed:
        raise ValueError(
            f"Observation reduction observer declares {shadowed} as both a state "
            f"variable and a parameter; a symbol must denote one or the other."
        )

    # A curated observer cannot know which model state a study will point it at, so it writes its input as the canonical OBSERVER_INPUT — the device a curated Coupling already uses for its presynaptic state (`x_j`) and summed input (`gx`). It is bound here to whatever `source` names, so every rendered expression carries the real symbol and no backend template needs to know about the alias. An observer that declares its own symbol of that name means that symbol, and no alias applies.
    own = set(sv_names) | set(param_names) | set(dv_names) | set(dp_names)
    alias = OBSERVER_INPUT if source and OBSERVER_INPUT not in own else None

    # Symbolic vocabulary: observer states + parameters + source + framework scalars are Symbols; the observer's user functions are undefined Functions. Parse every RHS against it.
    allowed = own | ({source} if source else set()) | {"dt", "count"} | ({alias} if alias else set())
    loc: dict[str, Any] = {n: sp.Symbol(n) for n in allowed}
    loc["pi"] = sp.pi
    funcs = slot_of(dyn, "functions")
    functions: dict[str, Any] = {}
    for fname, fn in funcs.items() if hasattr(funcs, "items") else []:
        feq = slot_of(fn, "equation")
        fargs = [str(slot_of(a, "name", a)) for a in as_list(slot_of(fn, "arguments"))]
        loc[str(fname)] = sp.Function(str(fname))
        fexpr = parse_eq(feq, symbols=fargs) if states_an_expression(feq) else None
        functions[str(fname)] = {"args": fargs, "expr": fexpr}

    def _parse(rhs_str: str, where: str):
        expr = parse_eq(rhs_str, local_dict=loc)
        unknown = {str(s) for s in expr.free_symbols} - allowed
        if unknown:
            raise ValueError(
                f"Observation reduction {where}: unknown symbol(s) {sorted(unknown)}; "
                f"available are the observer states {sv_names}, its parameters "
                f"{param_names}, the source {source!r}"
                f"{f' (also as {alias!r})' if alias else ''}, and dt/count."
            )
        return expr.subs(sp.Symbol(alias), sp.Symbol(source)) if alias else expr

    from tvbo.generate.printing.verbatim import bind_names

    def _text(rhs_str):
        """*rhs_str* as written, the observer input bound to the source, for the printer that keeps the authored operation order; None when it is not plain Python arithmetic."""
        bound = bind_names(str(rhs_str), {alias: source} if alias else {})
        return bound[0] if bound is not None else None

    states: list[dict[str, Any]] = []
    windowed = False
    for name, sv in sv_pairs:
        name = str(name)
        eq = slot_of(sv, "equation")
        rhs = slot_of(eq, "rhs") if eq is not None else None
        if rhs is None:
            continue
        expr = _parse(str(rhs), f"state {name!r}")
        # Optional reverse recurrence: the per-step downdate removing the sample leaving a sliding window (the inverse of ``update``, which folds an arriving one in). Parsed against the same vocabulary — ``source`` denotes the sample being folded/removed. Its presence marks the observer a *windowed* reduction (add + evict + resync) rather than a cumulative accumulator; absent -> cumulative, unchanged.
        eeq = slot_of(sv, "evict_equation")
        erhs = slot_of(eeq, "rhs") if eeq is not None else None
        evict = _parse(str(erhs), f"evict of state {name!r}") if erhs is not None else None
        windowed = windowed or evict is not None
        states.append(
            {
                "name": name,
                "init": _reduction_init_value(sv),
                "update": expr,  # sympy Expr — the printer renders it
                "text": _text(rhs),  # the update as written, printed in its authored order where it can be
                "evict": evict,  # sympy Expr (sliding-window downdate) or None
                "is_accumulator": sp.Symbol(name) in expr.free_symbols,
            }
        )

    # The derived-variable chain, resolved as sympy exprs in declaration order (a DV may reference earlier DVs, the source, states, and parameters). A simple observer has an empty chain and reads its value straight from ``output`` below; a detector observer computes this chain per step and the renderer emits it as sequential assignments.
    derived = []
    for dname, dvobj in dv_map.items():
        deq = slot_of(dvobj, "equation")
        drhs = slot_of(deq, "rhs") if deq is not None else None
        if drhs is None:
            continue
        derived.append({"name": str(dname), "expr": _parse(str(drhs), f"derived variable {dname!r}"), "text": _text(drhs)})

    # `derived_parameters` are constants of the observer — functions of its parameters and `dt`, never of a state or the observed signal — so they are bound ONCE in the reducer's preamble rather than recomputed per step. This is the slot every other backend already uses for exactly this (model Dynamics do the same), and it is what lets a readout built only from states and constants be evaluated per emitted sample instead of per step.
    derived_constants = []
    for pname, pobj in dp_map.items() if hasattr(dp_map, "items") else []:
        peq = slot_of(pobj, "equation")
        prhs = slot_of(peq, "rhs") if peq is not None else None
        if prhs is None:
            continue
        expr = _parse(str(prhs), f"derived parameter {pname!r}")
        bad = {str(s) for s in expr.free_symbols} & (set(sv_names) | set(dv_names) | ({source} if source else set()))
        if bad:
            raise ValueError(
                f"Observation reduction derived parameter {str(pname)!r} references {sorted(bad)}, "
                "which vary per step; a derived parameter is a constant. Declare it as a "
                "derived variable instead."
            )
        derived_constants.append({"name": str(pname), "expr": expr, "text": _text(prhs)})

    # Permutation-significance surrogates: a derived variable may declare a `surrogate` (re-evaluate a named statistic DV under permutations of a field, report the exceedance p-value). Resolve each to the statistic EXPANDED for its permute symbol — DVs that depend on the permuted symbol are inlined so the statistic becomes a self-contained function of it, while DVs that don't (a captured observed value, e.g. U w.r.t. an in-strength permutation) stay as symbols the renderer binds in-step. General; the wave detector is one consumer.
    dv_expr = {d["name"]: d["expr"] for d in derived}

    def _dv_deps(expr, target, seen=frozenset()):
        for s in (str(x) for x in expr.free_symbols):
            if s == target:
                return True
            if s in dv_expr and s not in seen and _dv_deps(dv_expr[s], target, seen | {s}):
                return True
        return False

    def _expand_stat(stat_name, permute):
        expr = dv_expr[stat_name]
        for _ in range(100):
            pend = {n for n in ({str(s) for s in expr.free_symbols} & set(dv_expr)) if _dv_deps(dv_expr[n], permute)}
            if not pend:
                return expr
            expr = expr.subs({sp.Symbol(n): dv_expr[n] for n in pend})
        raise ValueError(f"surrogate statistic {stat_name!r} expansion did not converge (cyclic derived variables?)")

    surrogates = []
    _dv_order = [str(k) for k in dv_map]  # declaration order = the emitted per-step chain order
    for dname, dvobj in dv_map.items():
        surr = slot_of(dvobj, "surrogate")
        if surr is None:
            continue
        stat_name = str(slot_of(surr, "statistic"))
        if stat_name not in dv_expr:
            raise ValueError(
                f"surrogate on derived variable {str(dname)!r} names statistic {stat_name!r}, "
                f"which is not a derived variable with an equation ({sorted(dv_expr)})."
            )
        if _dv_order.index(stat_name) >= _dv_order.index(str(dname)):
            raise ValueError(
                f"surrogate on derived variable {str(dname)!r} names statistic {stat_name!r} that is "
                "declared at or after it; the statistic must be computed before its surrogate — "
                "declare it earlier in the observer's derived variables."
            )
        permute = str(slot_of(surr, "permute"))
        if permute not in allowed:
            raise ValueError(
                f"surrogate on derived variable {str(dname)!r} permutes {permute!r}, which is "
                f"not an observer symbol (states {sv_names}, parameters {param_names}, source "
                f"{source!r})."
            )
        perms = str(slot_of(surr, "permutations"))
        if perms not in param_names:
            raise ValueError(
                f"surrogate on derived variable {str(dname)!r} names permutation table {perms!r}, "
                f"which is not an observer parameter ({param_names}); declare the fixed "
                "(n_perm, n) index array as a produced/sourced constant."
            )
        direction = str(slot_of(surr, "direction") or "greater_equal")
        if direction not in ("greater_equal", "less_equal"):
            raise ValueError(
                f"surrogate on derived variable {str(dname)!r} sets direction {direction!r}; "
                "expected 'greater_equal' (positive/max-T) or 'less_equal' (negative/min-T). A "
                "silent fallthrough would flip the test sidedness and the family-wise extremum."
            )
        family_reduce = (
            ("nanmax" if direction == "greater_equal" else "nanmin") if bool(slot_of(surr, "family_wise")) else None
        )
        surrogates.append(
            {
                "name": str(dname),
                "expr": _expand_stat(stat_name, permute),  # statistic as a function of `permute`
                "statistic": stat_name,  # observed value reuses the already-computed statistic DV
                "permute": permute,
                "perms": perms,
                "compare": ">=" if direction == "greater_equal" else "<=",
                "family_reduce": family_reduce,  # nan-aware FWE extremum, or None → per-element
            }
        )

    if surrogates:
        _surr_by_name = {s["name"]: s for s in surrogates}
        _eqn_by_name = {d["name"]: d for d in derived}
        derived = [
            {"name": str(n), "surrogate": _surr_by_name[str(n)]} if str(n) in _surr_by_name else _eqn_by_name[str(n)]
            for n in dv_map
            if str(n) in _surr_by_name or str(n) in _eqn_by_name
        ]

    # Emit each derived variable AFTER the DVs its expression reads. The keyed collection does not preserve authoring order, so without this a valid DAG can emit an assignment above its input (an unbound-name crash); the stable sort leaves an already-ordered chain as is.
    derived = _toposort_derived(derived, {d["name"] for d in derived})

    # The readout: the (deprecated) `output` list, else the derived variable marked `record: true` — the current way a Dynamics names what it reports. Exactly one recorded variable can be the observation's value; several is ambiguous, not a default.
    outs = as_list(slot_of(dyn, "output"))
    if not outs:
        outs = [str(n) for n, d in dv_map.items() if slot_of(d, "record")]
        if len(outs) > 1:
            raise ValueError(
                f"Observation reduction observer marks {sorted(outs)} as `record: true`; "
                "an observation has one value, so exactly one derived variable may be recorded."
            )
    output = None
    output_text = None
    output_name = str(outs[0]) if outs else None
    if outs:
        out_name = str(outs[0])
        dv = dv_map.get(out_name)
        oeq = slot_of(dv, "equation") if dv is not None else None
        output = _parse(str(slot_of(oeq, "rhs")), f"output {out_name!r}") if oeq is not None else sp.Symbol(out_name)
        output_text = _text(slot_of(oeq, "rhs")) if oeq is not None else None

    # Time-reduction statistic (Observation.aggregation). Default (anything but 'median') folds a running sum (the accumulator state above) and divides by count. 'median' folds a per-node HISTOGRAM of the per-step output (bins from Observation.histogram) into the carry (O(bins) memory, no trajectory) and reads the 0.5 quantile at finalize — the streaming-safe way to get the robust median instantaneous frequency Koller uses, which a running sum cannot compute.
    statistic = "median" if str(slot_of(obs, "aggregation", None) or "mean").lower() == "median" else "mean"
    hist = slot_of(obs, "histogram", None)
    histogram = None
    if hist is not None:
        _bins = slot_of(hist, "n", None)
        histogram = {
            "lo": float(slot_of(hist, "lo", -5.0)),
            "hi": float(slot_of(hist, "hi", 55.0)),
            "bins": int(_bins) if _bins is not None else 512,
        }
    # A streaming median needs explicit bins spanning the reduced quantity's range; silently assuming a default window would clip out-of-range samples and pin the result to an edge. Require the histogram slot rather than guess.
    if statistic == "median" and histogram is None:
        raise ValueError(
            f"Observation {slot_of(obs, 'name', None)!r} sets aggregation: median but declares no "
            "`histogram` slot; a streaming median needs explicit bins (lo/hi/n) spanning the "
            "reduced quantity's range."
        )

    # `period` makes the observer a MONITOR: its output is emitted every period into a time series, instead of collapsing time into one value per node at the final step. That is the declared contract of Observation.dynamics ("read at the final step for a reduction ... or, when `period` is set, sub-sampled over time for a monitor"). The period is resolved against the integration grid, so it needs the experiment; the bare predicate call ("is this a reduction?") only asks whether the observer exists.
    _period = slot_of(obs, "period")
    _period = float(to_numeric(_period)) if _period is not None else None
    _aggregation = slot_of(obs, "aggregation", None)
    if _period is not None and _aggregation is not None:
        raise ValueError(
            f"Observation {slot_of(obs, 'name', None)!r} declares both `period` and `aggregation: {getattr(_aggregation, 'value', _aggregation)}`. "
            "An observer with a period emits its output as a time series and reduces nothing, and a median observer reduces every step and ignores the period, "
            "so the pair has no defined meaning: declare `period` for a monitor, or `aggregation` for one value per node over the whole run."
        )
    partition = slot_of(obs, "partition", None)
    if not states and output is None and partition is None:
        raise ValueError(
            f"Observation {slot_of(obs, 'name', None)!r}: its observer declares neither a state variable nor an output, so it has no value to report. "
            "Mark one derived variable `record: true`, or declare a recurrence state."
        )
    axes: dict[str, Any] = dict.fromkeys([source, *(s["name"] for s in states)], ("node",))
    axes |= {name: () for name, p in parameters.items() if not slot_of(p, "shape")}
    for d in derived:
        axes[d["name"]] = expression_dims(d["expr"], axes) if "expr" in d else ("node",)
    # An observer that declares only its per-step output still has a time mean: the running sum of that output, which a declared accumulator would spell by hand.
    output_only = not states and _period is None and statistic == "mean" and output is not None
    scalar = output is not None and expression_dims(output, axes) == ()
    if output_only:
        if str(getattr(_aggregation, "value", _aggregation) or "").lower() != "mean":
            raise ValueError(
                f"Observation {slot_of(obs, 'name', None)!r}: its observer declares no state_variables, so nothing carries a value from step to step. "
                "Declare `aggregation: mean` for the time mean of its output, `period` for a monitor of it, or a recurrence state of its own."
            )
        states, output = _mean_accumulator(output)
        output_text = None  # the readout is the mean, no longer the output as written
    _dt = _integration_dt(experiment)
    period_steps = None
    if _period and experiment is not None:
        if not _dt:
            raise ValueError(
                f"Observation {slot_of(obs, 'name', None)!r} declares an observer `dynamics` "
                f"and period {_period} ms, but the experiment has no integration step_size to "
                "resolve it against; the observer cannot know how often to emit."
            )
        period_steps = int(round(_period / _dt))
        if period_steps < 1:
            raise ValueError(
                f"Observation {slot_of(obs, 'name', None)!r}: period {_period} ms is shorter "
                f"than the integration step {_dt} ms; an observer cannot emit faster than it advances."
            )

    # An observer that declares its own `step_size` advances on it: each integration step's input is repeated once per observer step inside it, or the last of every stride inputs is taken, as tvboptim's BalloonWindkesselBold resamples onto its `dt_bw`; it emits every `period` of its own steps.
    observer_step, substeps, stride, observer_period = None, 1, 1, None
    if slot_of(obs, "step_size") is not None and experiment is not None:
        from tvbo.specify.elaboration.observations import whole_ratio

        if not period_steps:
            raise ValueError(
                f"Observation {slot_of(obs, 'name', None)!r} declares an observer `step_size` but no `period`; "
                "an observer advances on its own step only as a monitor, which emits every period."
            )
        observer_step = float(to_numeric(slot_of(obs, "step_size")))
        _name = slot_of(obs, "name", None)
        if _dt >= observer_step:
            substeps = whole_ratio(
                _dt, observer_step, f"Observation {_name!r}: the integration step over the observer `step_size`"
            )
        else:
            stride = whole_ratio(
                observer_step, _dt, f"Observation {_name!r}: the observer `step_size` over the integration step"
            )
        observer_period = whole_ratio(_period, observer_step, f"Observation {_name!r}: `period` over the observer `step_size`")
        period_steps = whole_ratio(_period, _dt, f"Observation {_name!r}: `period` over the integration step")

    # A readout built only from states and constants is the same value whether it is evaluated every step or once per emitted sample, so a monitor evaluates it per sample. One that reads the observed signal or a per-step derived variable cannot be deferred.
    _step_ctx = ({source} if source else set()) | {d["name"] for d in derived if d["name"] != output_name}
    output_per_step = bool(output is not None and (not states or {str(s) for s in output.free_symbols} & _step_ctx))

    red = {
        # 'monitor' emits every period_steps into a time series; 'recurrence' folds the whole run into one value per node. Both render from the same observer context.
        "kind": "monitor" if period_steps else "recurrence",
        "period_steps": period_steps,
        "scalar": scalar,  # the readout is one number per sample, over all nodes
        "observer_step": observer_step,  # the step the observer advances on and reads as `dt`, or None for the integration step
        "substeps": substeps,  # observer steps inside each integration step (its input repeated)
        "stride": stride,  # integration steps per observer step (every stride-th input taken)
        "observer_period": observer_period,  # observer steps per emitted sample, or None for period_steps
        "derived_constants": derived_constants,  # bound once in the reducer preamble
        "output_per_step": output_per_step,
        "output_only": output_only,  # the time mean of the output alone: its sum takes the output's shape
        "skip_inclusive": output_only,  # a pure accumulator folds the sample AT skip
        "source": source,
        "states": states,
        "derived": derived,  # per-step DV chain (sympy Exprs, declaration order); [] for a simple observer
        "surrogates": surrogates,  # permutation-significance tests {name, expr(function of permute), permute, perms, compare}; [] if none
        "output_name": output_name,  # the output DV's name (stays inlined at finalize; excluded from the per-step chain)
        "parameters": parameters,  # {name: {value (scalar|nested list), shape}} — named constants
        "output": output,
        "output_text": output_text,  # the readout as written, or None
        "functions": functions,
        "statistic": statistic,  # 'mean' | 'median'
        "histogram": histogram,
        "windowed": windowed,  # True if any state declares an evict_equation (sliding window)
    }

    if partition is not None:
        if _period is None:
            raise ValueError(
                f"Observation {slot_of(obs, 'name', None)!r} declares a `partition` (grouped wave "
                "reduction) but no `period`; a wave detector samples the phase on a downsample "
                "period, so `period` is required."
            )
        _roles = {r: slot_of(partition, r, None) for r in ("waves", "directed", "correlation")}
        _unset = [r for r, v in _roles.items() if v is None]
        if _unset:
            raise ValueError(
                f"Observation {slot_of(obs, 'name', None)!r}: its `partition` names no derived "
                f"variable for {_unset}. The wave reduction emits proportion-of-waves, "
                "proportion-directed and rho together, so all three roles must be named."
            )
        gather = str(slot_of(partition, "gather"))
        if gather not in parameters:
            raise ValueError(
                f"Observation {slot_of(obs, 'name', None)!r} partition gathers on {gather!r}, which "
                f"is not an observer parameter ({sorted(parameters)}); it must be the produced "
                "(n_groups, n) node-index table."
            )
        over = [
            name
            for x in as_list(slot_of(partition, "over"))
            for name in bundles.get(str(x), [str(x)])
            if name not in parameters or not _is_text(parameters[name])
        ]
        _missing = [p for p in over if p not in parameters]
        if _missing:
            raise ValueError(
                f"Observation {slot_of(obs, 'name', None)!r} partition lists group-indexed operator(s) "
                f"{_missing} in `over` that are not observer parameters ({sorted(parameters)})."
            )
        red.update(
            {
                "kind": "wave",
                # n_groups reads the produced gather table, so it needs the materialised artifact (experiment supplied). The bare predicate call (experiment=None) only asks IS this a streaming reducer, so leave it deferred there rather than force an igl precompute.
                "n_groups": _partition_group_count(parameters[gather], gather) if experiment is not None else None,
                "group_vmap": {"gather": gather, "over": over},
                "wave_present": str(slot_of(partition, "waves")),
                "sig_corr": str(slot_of(partition, "directed")),
                "corr": str(slot_of(partition, "correlation")),
                "propagation": _resolve_propagation_gate(partition, parameters, derived, slot_of(obs, "name", None)),
            }
        )
    # Deferred to here rather than to where `period_steps` is resolved, so the message names the consumer that will actually emit: a partitioned observer is a `wave` reducer, and both it and a plain monitor decimate on scan boundaries.
    _assert_transient_on_sample_grid(
        experiment, str(slot_of(obs, "name", "observation")), period_steps or 0, str(red.get("kind"))
    )
    return red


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
        srcs = _source_names(o)
        if srcs and all(s in obs_by_name or s.startswith("network.") or s.startswith("dataset.") for s in srcs):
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
            srcs = _source_names(o)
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
