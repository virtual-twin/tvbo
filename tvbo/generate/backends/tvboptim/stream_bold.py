"""The BOLD signal of a run, taken from the scan as it goes."""

from typing import Any

from tvbo.generate.backends.tvboptim.equations import equation_step_code, observation_scalars
from tvbo.generate.backends.tvboptim.kernels import assert_kernel_on_decimated_grid, kernel_support_steps
from tvbo.generate.backends.tvboptim.stream_periods import integration_dt
from tvbo.specify.elaboration.observation_axes import step_axes
from tvbo.specify.elaboration.pipeline import (
    argument_values,
    equation_constants,
    functions_by_name,
    literal_arguments,
    obs_source,
    pipeline_step_name,
    step_holder,
)
from tvbo.specify.elaboration.values import iter_parameter_values, to_numeric
from tvbo.specify.records import as_list, keyed_items, slot_of, value_of


def resolve_bold_stream(obs: Any, experiment: Any = None) -> dict[str, Any]:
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
    _dt = integration_dt(experiment)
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
    assert_kernel_on_decimated_grid(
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

    The step is followed on the axes the reducer computes the convolution on, the one variable's ``(time, node)``, as the materialised step is followed on its own input (:func:`step_axes`), and an equation whose operands that lays by name is laid on them, as the materialised monitor lays its own. A function whose equation would be laid there is refused: its laid copies are the materialised monitor's, made for that monitor's input, whose axes are not the convolution's.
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
        laid = step_axes(
            step,
            step_holder(step, fns),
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
