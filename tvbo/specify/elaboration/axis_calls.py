"""Which axis, name or fixed argument each library call takes, by its own signature."""

from __future__ import annotations

from collections.abc import Callable, Mapping

import sympy as sp

from tvbo.specify.elaboration.axis_labels import Dims

Calls = Mapping[str, Callable[[list], Dims | None]]
"""The axes a call to each named function leaves, given the axes of what it passes in order (``None`` for an argument whose axes are unknown), ``None`` where they are unknown: a function the code calls whose axes no rule of :data:`_RULES` follows, such as an experiment's own."""


MODULE_REDUCTIONS = ("sum", "mean", "std", "var", "max", "min", "prod", "any", "all")
"""The numpy reductions an equation calls by their module names, ``name(x[, axis])``: a name given as the axis is an axis where it names one of the operand's axes (:func:`named_axis`), and a variable otherwise, whose value numpy reads as the axis."""


AXIS_ARGUMENTS: dict[str, int] = {
    "sum_axis": 1,
    "rankdata": 1,
    "normalize": 1,
    "slice_axis": 1,
    "slice_from": 1,
    "shape": 1,
    "median": 1,
    "percentile": 2,
    "nanmean": 1,
    "nanmedian": 1,
    "sort": 1,
    "cumsum": 1,
    "argmax": 1,
    "argmin": 1,
    "squeeze": 1,
    "diff": 2,
    "positions": 1,
    **dict.fromkeys((*MODULE_REDUCTIONS, "norm"), 1),
}
"""For each primitive that takes an axis, the position of that argument. The axis is an integer literal or the name of one of its operand's axes."""


NAME_ARGUMENTS: dict[str, int] = {"get_window": 0, "ravel": 1, "welch": 6, "spectrogram": 6}
"""For each primitive that takes a literal name, the position of that argument: a name fixed when the code is generated, not a variable."""


FIXED_ARGUMENTS: dict[str, dict[int, type]] = {
    name: {AXIS_ARGUMENTS[name]: int} | extra if name in AXIS_ARGUMENTS else extra
    for name, extra in {
        **dict.fromkeys(AXIS_ARGUMENTS, {}),
        "hann": {0: int},
        "tukey": {0: int, 1: float},
        "get_window": {1: int, 2: float},
        "rfftfreq": {0: int},
        "welch": {3: int, 4: int, 5: int},
        "spectrogram": {3: int, 4: int, 5: int},
        "histogram": {1: int, 4: int},
        "scatter_sum": {2: int},
        "upper_triangle": {1: int},
        "slice_axis": {2: int, 3: int, 4: int},
        "slice_from": {2: int},
        "subsample": {1: int, 2: int},
        "diff": {1: int},
        "window_mean": {1: int},
        "complete_window_mean": {1: int},
        "strided_convolve": {2: int},
        "sampled_convolve": {2: int},
        "grid_positions": {0: int, 1: int},
    }.items()
}
"""For each primitive whose generated code needs some of its arguments as numbers when it is compiled, the position of each and the type it takes there: its axis (:data:`AXIS_ARGUMENTS`), a length, a count, a stride, a slice bound or a flag an integer, and a value that decides which formula runs, as ``tukey``'s ``alpha``, a float."""


FREQUENCY = "frequency"
"""The axis a spectrum lies along."""


SEGMENT = "segment"
"""The axis a spectrogram's segments lie along."""


BIN = "bin"
"""The axis a histogram's bins lie along."""


SAMPLE = "sample"
"""The axis a window function's samples lie along, the samples of one segment it tapers."""


def resolve_axis(axis, operand_dims: Dims | None, signature: str, name: str = "axis") -> int:
    """*axis* as an ``int``: an integer literal, or the name of one of the operand's *operand_dims*.

    An array axis is fixed when the code is compiled, so a traced or symbolic value is refused. A name is refused when the operand's axes are not known at this point, naming the way out: give the position, or declare ``dims:`` on the source so the name can be followed.
    """
    if getattr(axis, "is_Integer", False):
        return int(axis)
    if (at := axis_named(axis, operand_dims)) is not None:
        return at
    if isinstance(axis, sp.Symbol):
        where = (
            "; its axes are not known here, so give the axis as a position or declare `dims:` on the source"
            if operand_dims is None
            else f"; its axes are {list(operand_dims)}"
        )
        raise ValueError(f"{signature}: {name} {str(axis)!r} is not an axis of the operand{where}.")
    raise ValueError(f"{signature}: {name} must be an integer literal or an axis name, got {axis!r}.")


def axis_named(axis, operand_dims: Dims | None) -> int | None:
    """The position among *operand_dims* of the axis the symbol *axis* names, else ``None``."""
    return operand_dims.index(str(axis)) if isinstance(axis, sp.Symbol) and str(axis) in (operand_dims or ()) else None


def time_position(dims: Dims | None) -> int:
    """Where the axis a spectrum is taken along stands among an operand's *dims*: the one named ``time``, or the leading one where none is or they are unknown."""
    return dims.index("time") if dims and "time" in dims else 0


def literal_at(node) -> int | None:
    """The position of *node*'s axis (:data:`AXIS_ARGUMENTS`) or name (:data:`NAME_ARGUMENTS`) argument where a symbol stands in it, else ``None``."""
    name = getattr(getattr(node, "func", None), "__name__", "")
    at = AXIS_ARGUMENTS.get(name, NAME_ARGUMENTS.get(name))
    return at if at is not None and len(node.args) > at and isinstance(node.args[at], sp.Symbol) else None


def named_axis(node, dims_of: Callable) -> int | None:
    """The position among its operand's axes, read by *dims_of* (:func:`dims_reader`), of the axis the module reduction *node* (:data:`MODULE_REDUCTIONS`) is given by name, else ``None``: no axis, an integer, or a name that is no axis of the operand and so a variable."""
    at = literal_at(node)
    return None if at is None else axis_named(node.args[at], dims_of(node.args[0]))


def text_arguments(expr, values: Mapping) -> tuple[dict[str, sp.Symbol], set[str]]:
    """The arguments among *values* (a name to its value) that are text and stand only in an axis or a name position of *expr* (:data:`AXIS_ARGUMENTS`, :data:`NAME_ARGUMENTS`), each to the literal it binds there, as if its text were written there quoted; and the text arguments that stand anywhere else.

    Where an argument stands tells text from a name, never what the text says: ``spectrogram(x, w, fs, o, n, 1, scaling)`` with ``scaling: spectrum`` reads the scaling ``spectrum``, whatever else is called so.
    """
    texts = {str(n) for n, v in values.items() if isinstance(v, str)}
    if not texts:
        return {}, set()
    elsewhere = {
        str(arg)
        for node in sp.preorder_traversal(expr)
        for at in [literal_at(node)]
        for i, arg in enumerate(getattr(node, "args", ()))
        if isinstance(arg, sp.Symbol) and str(arg) in texts and i != at
    } | ({str(expr)} & texts if isinstance(expr, sp.Symbol) else set())
    bound = {n: sp.Symbol(str(values[n])) for n in texts & {str(f) for f in expr.free_symbols} - elsewhere}
    return bound, elsewhere


def fixed_arguments(expr, names) -> dict[str, tuple[type, str]]:
    """The arguments among *names* that stand in a position of *expr* whose value the generated code needs fixed (:data:`FIXED_ARGUMENTS`), each to the type it takes there and the primitive it stands in, read at its first such position that takes an integer, or at its first such position where none does."""
    found: dict[str, tuple[type, str]] = {}
    for node in sp.preorder_traversal(expr):
        primitive = getattr(getattr(node, "func", None), "__name__", "")
        for at, kind in FIXED_ARGUMENTS.get(primitive, {}).items():
            arg = node.args[at] if len(node.args) > at else None
            name = str(arg)
            if not isinstance(arg, sp.Symbol) or name not in names:
                continue
            if name not in found or (kind is int and found[name][0] is float):
                found[name] = (kind, primitive)
    return found
