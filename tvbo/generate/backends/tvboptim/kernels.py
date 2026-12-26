"""The kernel of a convolution on the grid it is applied on."""

import math
import re
from typing import Any

from tvbo.specify.elaboration.values import to_numeric
from tvbo.specify.equations.expression import parse_eq
from tvbo.specify.records import keyed_items, slot_of, value_of


def kernel_time_range(
    step_name: str, step_arguments: Any, fns: dict[str, Any]
) -> tuple[float, float | None, float | None, str] | None:
    """``(lo, hi, spacing, form)`` of a kernel generator's ``time_range``, or ``None`` for a step that is not a kernel generator.

    The spacing follows the three ways the generator samples itself (``function-def.mako``): ``n`` samples ``linspace(lo, hi, n)``, spaced ``(hi - lo) / (n - 1)``; ``step`` samples ``arange(lo, hi, step)``, spaced ``step``; with neither, it steps by its own ``dt`` argument. Each quantity may be a literal, an argument's name or an expression over the arguments, resolved against the call's own arguments first, then the function's defaults; one that does not resolve is ``None``, and ``form`` names the declaration the spacing rests on so a caller can say which one, ``time_range.hi`` where an ``n`` spacing fails on its bound. Every declared argument is a symbol of its own, so one without a value stays unresolved even where its name is also a sympy constant (``E``, ``I``, ``N``).
    """
    import sympy

    fn_def = fns.get(str(step_name))
    time_range = slot_of(fn_def, "time_range") if fn_def is not None else None
    if not time_range:
        return None
    symbols, known = {}, {}
    for source in (slot_of(fn_def, "arguments"), step_arguments):
        for key, entry in keyed_items(source or {}, "arguments"):
            symbols[str(key)] = sympy.Symbol(str(key))
            value = to_numeric(value_of(entry))
            if isinstance(value, (int, float)):
                known[str(key)] = float(value)

    def _resolved(expr, default=None):
        if expr is None:
            return default
        value = to_numeric(expr)
        if isinstance(value, (int, float)):
            return float(value)
        try:
            out = parse_eq(str(expr), local_dict=symbols).subs({symbols[k]: v for k, v in known.items()})
            return float(out) if getattr(out, "is_number", False) else default
        except (TypeError, ValueError, AttributeError):
            return default

    lo, hi = _resolved(slot_of(time_range, "lo"), 0.0), _resolved(slot_of(time_range, "hi"))
    n, step = slot_of(time_range, "n", None), slot_of(time_range, "step", None)
    if n:
        count = _resolved(n)
        spacing = (hi - lo) / (count - 1) if hi is not None and count is not None and count > 1 else None
        return lo, hi, spacing, f"time_range.n = {n}" if hi is not None else f"time_range.hi = {slot_of(time_range, 'hi')}"
    if step:
        return lo, hi, _resolved(step), f"time_range.step = {step}"
    return lo, hi, _resolved("dt"), "its dt argument (time_range declares neither n nor step)"


def _assert_kernel_on_decimated_grid(
    name: str, step_name: str, step_arguments: Any, fns: dict[str, Any], ds_steps: int, dt: float | None, origin: str
) -> None:
    """Require a streamed BOLD's decimated signal and its HRF kernel to be sampled on one grid.

    The reducer convolves the signal decimated to every ``ds_steps * dt`` with the kernel sample by sample, so a kernel sampled on any other spacing is the response stretched or compressed in time, with nothing raised. It happens when an experiment's own function shadows the helper of the same name an ``iri``-referenced observation model brings, since the model's ``downsample_period`` still sets the decimation: a study's 1 ms ``hrf_kernel`` under ``tvbo:observation_models/bold_hrf_strided``'s 4 ms grid stretched the response fourfold. Compared to 1%, so a ``linspace`` kernel whose ``n`` counts both ends of its support (20000 ms over 5000 samples is 4.0008 ms) still matches its intended grid.
    """
    span = kernel_time_range(step_name, step_arguments, fns)
    if span is None or not dt:
        return
    _lo, _hi, kernel_ms, form = span
    if kernel_ms is None or kernel_ms <= 0:
        raise ValueError(
            f"Observation {name!r}: reduce: streaming convolves the decimated signal with the HRF kernel {step_name!r} "
            f"sample by sample, but the kernel's grid, {form}, does not resolve to a positive spacing, so the two grids "
            "cannot be checked against each other. Give it a literal, or an argument with a value."
        )
    signal_ms = ds_steps * dt
    if abs(kernel_ms - signal_ms) > 0.01 * signal_ms:
        raise ValueError(
            f"Observation {name!r}: reduce: streaming decimates the signal to every {signal_ms:g} ms ({origin}), "
            f"but the HRF kernel {step_name!r} it convolves with is sampled every {kernel_ms:g} ms ({form}), "
            f"which stretches the response in time by a factor of {signal_ms / kernel_ms:.3g}. An experiment function named "
            f"{step_name!r} replaces the helper of that name an iri-referenced observation model brings. Declare "
            f"downsample_period: {kernel_ms:.4g} on the observation, or sample the kernel every {signal_ms:g} ms."
        )


def kernel_support_steps(step_name: str, step_arguments: Any, fns: dict[str, Any], dt: float) -> int:
    """Integration steps the kernel's own support spans — what a 'valid' convolution eats off the front.

    Read from the generator's ``time_range`` in time, not in samples, so it is right whatever grid the kernel is sampled on: a kernel decimated to n points over the same span consumes the same span of signal. Returns 0 for a step that is not a kernel generator.
    """
    span = kernel_time_range(step_name, step_arguments, fns)
    if span is None:
        return 0
    lo, hi, _spacing, _form = span
    if hi is None:
        raise ValueError(
            f"kernel generator {step_name!r}: time_range.hi does not resolve to a number, so the "
            "warm-up its convolution consumes cannot be counted. Give it a literal, or an argument with a value."
        )
    return int(round((hi - lo) / dt))


def kernel_arguments(fn_def: Any, step_arguments: Any = None, scalars: dict[str, Any] | None = None) -> dict[str, Any]:
    """The argument values a kernel generator is called with: its declared values, then the pipeline step's, then the observation's own scalar of the same name.

    The last is how a kernel is sampled on its observation's grid: one that declares a ``downsample_period`` argument is handed the observation's, as tvboptim's HRF kernels are handed their monitor's ``downsample_dt``. Only arguments the kernel declares are bound.
    """
    values = {}
    for name, entry in (slot_of(fn_def, "arguments") or {}).items():
        if slot_of(entry, "value") is not None:
            values[str(name)] = to_numeric(entry.value)
    for name, entry in step_arguments.items() if hasattr(step_arguments, "items") else ():
        value = value_of(entry)
        if str(name) in values and value is not None:
            values[str(name)] = to_numeric(value)
    values.update({name: value for name, value in (scalars or {}).items() if name in values and value is not None})
    return values


def kernel_sample_count(
    step_name: str, step_arguments: Any, fns: dict[str, Any], scalars: dict[str, Any] | None = None
) -> int:
    """Samples the kernel itself holds: its declared ``time_range.n``, else the length of ``arange(lo, hi, step)``.

    A history joined per segment is kept at the rate the kernel convolves, so this is how many of its rows the join keeps. An expression ``n`` is evaluated on the arguments the kernel is called with (:func:`kernel_arguments`), printed as the generated kernel prints it, so the count is the one it computes. Bounds and step resolve on those same arguments through :func:`kernel_time_range`, so a ``step`` that names an argument, or the ``dt`` argument a kernel steps by when it declares neither, counts like a literal.
    """
    fn_def = fns.get(str(step_name))
    time_range = slot_of(fn_def, "time_range") if fn_def is not None else None
    if not time_range:
        return 0
    n = slot_of(time_range, "n")
    if isinstance(n, str) and not n.strip().isdigit():
        from tvbo.generate.printing.verbatim import render_verbatim

        arguments = kernel_arguments(fn_def, step_arguments, scalars)
        texts = sorted(
            name for name, value in arguments.items() if isinstance(value, str) and re.search(rf"\b{re.escape(name)}\b", n)
        )
        if texts:  # a bound text would be printed into the code evaluated below
            raise ValueError(
                f"kernel generator {step_name!r}: time_range.n {n!r} reads {', '.join(texts)}, which holds text and not a number."
            )
        code = render_verbatim(n, format="python", bindings=arguments)
        if code is None:
            raise ValueError(f"kernel generator {step_name!r}: time_range.n {n!r} is not an expression over its arguments.")
        return int(eval(code, {"math": math}))
    if n:
        return int(n)
    lo, hi, spacing, form = kernel_time_range(step_name, kernel_arguments(fn_def, step_arguments, scalars), fns)
    if hi is None or not spacing or spacing <= 0:
        raise ValueError(
            f"kernel generator {step_name!r}: its support and {form} do not resolve to numbers, so its sample count, "
            "and with it the history a per-segment join keeps, cannot be counted. Give each a literal or an argument "
            "with a value, or declare history_join: continuous."
        )
    return max(0, math.ceil((hi - lo) / spacing))
