"""Utilities for base templates.

Extracts Python logic from Mako templates for cleaner, testable code.
"""

import re
from typing import Any

from tvbo.specify.equations.expression import referenced


def docstring_text(text) -> str:
    r"""``text`` written so that, between the triple double quotes of a generated Python string, the string's value is ``text`` itself.

    Recipe prose carries LaTeX, and Python reads its backslashes as escape sequences: ``\sin`` is an invalid one that warns on every parse, while ``\tau``, ``\rho``, ``\nabla``, ``\bar`` and ``\frac`` are valid ones that silently become a tab, a carriage return, a newline, a backspace and a form feed. Doubling each backslash keeps the text as written, and escaping each double quote keeps one inside the text, or at its end, from closing the string.
    """
    return str(text).replace("\\", "\\\\").replace('"', '\\"')


def julia_string_text(text) -> str:
    r"""``text`` written so that, between the double quotes of a generated Julia string, the string's value is ``text`` itself: a backslash doubled, a double quote escaped so it cannot end the string, and a dollar sign escaped so Julia does not interpolate what follows it, as it would in ``$mV/ms$``."""
    return str(text or "").replace("\\", "\\\\").replace('"', '\\"').replace("$", "\\$")


def time_series_inputs(candidates, body, where="a pipeline step"):
    """Which of *candidates* the function *body* reads as its incoming samples.

    A pipeline function names the samples either ``X`` (the generator's own convention) or by an argument the spec declared without a default — ``data`` in a body written as ``jnp.mean(data[...])``. Both must resolve to ``ts.data``; binding only ``X`` left the spec's name pointing at an unfilled positional parameter, so calling the function raised :class:`TypeError`.

    One name stands for the samples. A body that reads two of the candidates reads an argument nothing supplies, ``spatial_mean`` in ``spatial_mean @ X``, and binding that to the samples as well would compute ``X @ X``, so it is refused by name under *where*.
    """
    inputs = referenced(list(dict.fromkeys(candidates)), body)
    if len(inputs) > 1:
        raise ValueError(
            f"{where}: {inputs} would all be bound to the incoming samples. One name stands for them, `X` or the one "
            "argument declared without a value; give each of the others a `value`."
        )
    return inputs


def retime(body, inputs):
    r"""Rewrite *body* to read the time axis, substituting ``t_<name>`` for each input.

    ``apply_on_dimension: time`` applies the same expression to the time vector, so the sample symbols swap for their time counterparts.

    An attribute of the same name is left alone. ``\\b`` matches immediately after a dot, so a plain word-boundary substitution rewrote ``ts.data`` into ``ts.t_data`` and the generated function raised ``AttributeError`` on the TimeSeries. The lookbehind requires the name to start a reference, not continue one.
    """
    import re

    out = body
    for name in inputs:
        out = re.sub(rf"(?<![\w.]){re.escape(name)}\b", f"t_{name}", out)
    return out


def get_source_code(func):
    """Backend-ready source text a function supplies directly, or ``None``.

    A ``Function`` states its body either as an ``equation`` (symbolic, printed per backend) or as ``source_code`` (already written in the target language). A generator that reads only the first emits nothing for the second — which is how the JAX observation for ``kuramoto_order`` came out as ``data = 0.0``.
    """
    if getattr(func, "source_code", None):
        return func.source_code
    equation = getattr(func, "equation", None)
    if equation is not None and getattr(equation, "pycode", None):
        return equation.pycode
    return None


def array_literal(value, module: str) -> str | None:
    """The source of *value* as an array of *module* (``jnp``, ``np``) where it is a list or tuple of numbers, nested or not, since code that computes on it as an array needs one; ``None`` for anything else, a list of labels, which no numeric array holds, included, and for a format with no array module."""

    def numeric(items):
        return all(numeric(item) if isinstance(item, (list, tuple)) else isinstance(item, (int, float)) for item in items)

    if not module or not isinstance(value, (list, tuple)) or not numeric(value):
        return None
    return f"{module}.array({list(value)!r})"


def renders_equation(func) -> bool:
    """Whether *func*'s body is printed from its ``equation``, which computes on its arguments as arrays: it has one, and no code of its own (:func:`get_source_code`), time range or callable."""
    equation = getattr(func, "equation", None)
    return (
        bool(getattr(equation, "rhs", equation))
        and get_source_code(func) is None
        and not getattr(func, "time_range", None)
        and getattr(func, "callable", None) is None
    )


def get_func_args(f):
    """Extract argument names from a function object.

    Handles both dict-like (f.arguments.values()) and list-like arguments.
    """
    args = f.arguments
    if hasattr(args, "values"):
        return [arg.name if hasattr(arg, "name") else str(arg) for arg in args.values()]
    return [arg.name if hasattr(arg, "name") else str(arg) for arg in args]


def np_module(fmt):
    """Get numpy module name for format."""
    return "jnp" if fmt == "jax" else "np"


# Special functions that require scipy.special (numpy) or jax.scipy.special (jax)
SCIPY_SPECIAL_FUNCTIONS = {"erfc", "erf", "gamma", "gammaln", "bessel", "beta"}


def needs_scipy_special(model, fmt):
    """Whether the emitted body will contain a ``scipy.special`` / ``jsp.special`` call.

    Unlike :func:`model_reads`, this is a question about the *printer's* output rather than about the expression: which sympy function lands on ``scipy.special.erfc`` is the printer's dispatch to decide, so the only honest answer comes from rendering.

    Every group the body will contain is searched. Checking the state and derived equations alone missed `ZerlautAdaptationSecondOrder`, which calls `erfc` only from inside a model function, and emitted a module that used `scipy` without importing it.
    """
    token = "scipy.special" if fmt in ("numpy", "scipy") else "jsp.special"
    return any(
        token in model.render_equation(element, format=fmt)
        for group in ("state_variables", "derived_variables", "derived_parameters", "functions")
        for element in (getattr(model, group, None) or {}).values()
    )


_NUMBER = re.compile(r"[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?")


def argument_literal(value: Any) -> Any:
    """The declared *value* of a function's argument as it is written into Python: text that states a number as it stands, any other text quoted, and what is no text unchanged."""
    if not isinstance(value, str) or _NUMBER.fullmatch(value):
        return value
    return repr(value)


def sample_expression(dist):
    """Julia drawing one value of a per-node parameter uniform on its *dist*'s `domain` from the NetworkDynamics.jl module's `rng`, the one parameter draw that backend makes: another family is refused (`refuse_undrawn_starts`), and so is a draw over time (`tvbo.specify.elaboration.features.refuse_unsupported`)."""
    lo, hi = dist.domain.lo, dist.domain.hi
    return f"{lo} .+ ({hi} - {lo}) .* rand(rng)"
