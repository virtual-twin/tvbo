"""The axes an expression's value carries, followed by name through the expression tree.

A result is keyed by its axis names wherever they are known, so a step that reshapes its input (``sum_axis``, indexing, ``welch``) must say which axes it keeps rather than leave the container to guess from a shape. This module is that statement for the array vocabulary of :mod:`tvbo.parse.expression`: :func:`expression_dims` propagates a mapping of symbol names to axis names through one expression, and :func:`resolve_axis` lets a reduction name the axis it drops (``sum_axis(x, node)``) as well as number it. Both are backend-neutral; the printers in :mod:`tvbo.codegen.code` call them at codegen and the tvboptim observation layer uses them to declare a derived observation's axes. :func:`expression_axes` follows the labels along each axis too, which is how an equation analysis keeps the coordinates of what it kept and lays a spectrum on its frequencies.

It is also the one reader of a declared ``shape``: :func:`shape_terms` parses it, :func:`resolve_shape` sizes it, :func:`shape_code` writes it into generated code, :func:`dynamics_sizes` finds and checks the sizes a dynamics' shapes name, and :func:`per_node_dims` types a per-node equation by the element axes those shapes give its operands.
"""

from __future__ import annotations

import ast
import itertools
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import cache

import numpy as np
import sympy as sp

from tvbo.parse.text import sympify

Dims = tuple[str, ...]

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
    if (at := _axis_named(axis, operand_dims)) is not None:
        return at
    if isinstance(axis, sp.Symbol):
        where = (
            "; its axes are not known here, so give the axis as a position or declare `dims:` on the source"
            if operand_dims is None
            else f"; its axes are {list(operand_dims)}"
        )
        raise ValueError(f"{signature}: {name} {str(axis)!r} is not an axis of the operand{where}.")
    raise ValueError(f"{signature}: {name} must be an integer literal or an axis name, got {axis!r}.")


def _axis_named(axis, operand_dims: Dims | None) -> int | None:
    """The position among *operand_dims* of the axis the symbol *axis* names, else ``None``."""
    return operand_dims.index(str(axis)) if isinstance(axis, sp.Symbol) and str(axis) in (operand_dims or ()) else None


def _literal_at(node) -> int | None:
    """The position of *node*'s axis (:data:`AXIS_ARGUMENTS`) or name (:data:`NAME_ARGUMENTS`) argument where a symbol stands in it, else ``None``."""
    name = getattr(getattr(node, "func", None), "__name__", "")
    at = AXIS_ARGUMENTS.get(name, NAME_ARGUMENTS.get(name))
    return at if at is not None and len(node.args) > at and isinstance(node.args[at], sp.Symbol) else None


def named_axis(node, dims_of: Callable) -> int | None:
    """The position among its operand's axes, read by *dims_of* (:func:`dims_reader`), of the axis the module reduction *node* (:data:`MODULE_REDUCTIONS`) is given by name, else ``None``: no axis, an integer, or a name that is no axis of the operand and so a variable."""
    at = _literal_at(node)
    return None if at is None else _axis_named(node.args[at], dims_of(node.args[0]))


def axis_symbols(expr, env: Mapping[str, Dims | None] | None = None, calls: Calls | None = None) -> set[str]:
    """The names standing in an axis position (:data:`AXIS_ARGUMENTS`) or a name position (:data:`NAME_ARGUMENTS`) anywhere in *expr*, which are literals rather than free variables; in a module reduction's only a name of one of its operand's axes, followed through *env* and *calls* (:func:`named_axis`), any other name there being a variable."""
    dims_of = dims_reader(env or {}, calls)
    return {
        str(node.args[at])
        for node in sp.preorder_traversal(expr)
        if (at := _literal_at(node)) is not None
        and (node.func.__name__ not in MODULE_REDUCTIONS or named_axis(node, dims_of) is not None)
    }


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
        for at in [_literal_at(node)]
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


def _broadcast(parts: list[Dims | None]) -> Dims | None:
    """The axes an elementwise combination of operands carrying *parts* has: a scalar takes the other's, equal axes stay, and a trailing subset (numpy's alignment, by name) takes the longer; anything else is unknown."""
    if any(p is None for p in parts):
        return None
    out: Dims = ()
    for p in parts:
        if len(p) > len(out):
            out, p = p, out
        if p != out[len(out) - len(p) :]:
            return None
    return out


@dataclass(frozen=True)
class Unlabelled:
    """The labels of an axis of *size* entries that no coordinate labels: an input axis that carries none, or an axis whose entries left the places their labels name (``sort``)."""

    size: int


class _StandIn:
    """The labels of the length-one axis an operand is given where it lacks an axis the others carry, which broadcasts and so labels nothing."""

    def __repr__(self):
        return "STAND_IN"


STAND_IN = _StandIn()

Axes = tuple[tuple[str, object], ...]
"""Each axis of a value by name, with its labels: the coordinate values along it (an array), :class:`Unlabelled`, :data:`STAND_IN`, or ``None`` where they cannot be followed. :func:`expression_dims` reads only the names."""


def _names(axes: Axes) -> Dims:
    return tuple(name for name, _ in axes)


def _size(labels) -> int | None:
    if labels is None:
        return None
    if labels is STAND_IN:
        return 1
    return labels.size if isinstance(labels, Unlabelled) else len(labels)


LABEL_RTOL = 1e-12
"""The relative difference, of a label or of the axis' largest label, within which two float labels name the same entry: stamps computed two ways (``1.44`` and ``1.4400000000000002``) differ by roundoff only."""

LABEL_EPSILONS = 16
"""How many machine epsilons of the coarser float labels two labels may differ by, where that is more than :data:`LABEL_RTOL`, and name the same entry: a stamp stored in float32 lies within a few of its epsilons of the same stamp in float64."""


def _label_rtol(a: np.ndarray, b: np.ndarray) -> float | None:
    """The relative difference within which labels of *a* and *b* name the same entry, :data:`LABEL_RTOL` or :data:`LABEL_EPSILONS` epsilons of the coarser float dtype, whichever is wider; ``None`` where one holds no float and they are compared exactly, or either holds no number."""
    eps = [np.finfo(x.dtype).eps for x in (a, b) if np.issubdtype(x.dtype, np.floating)]
    if not eps or not all(np.issubdtype(x.dtype, np.number) for x in (a, b)):
        return None
    return max(LABEL_RTOL, LABEL_EPSILONS * max(eps))


def same_labels(a, b) -> bool:
    """Whether *a* and *b* are the same labels: float labels within :func:`_label_rtol` of the axis' largest label, any other exactly."""
    if a is b:
        return True
    if isinstance(a, (Unlabelled, _StandIn)) or isinstance(b, (Unlabelled, _StandIn)) or np.shape(a) != np.shape(b):
        return False
    a, b = np.asarray(a), np.asarray(b)
    if np.array_equal(a, b):
        return True
    rtol = _label_rtol(a, b)
    if rtol is None:
        return False
    scale = max(np.abs(a).max(initial=0), np.abs(b).max(initial=0))
    return np.allclose(a, b, rtol=rtol, atol=rtol * scale)


def labels_agree(arrays, dim: str) -> bool:
    """Whether the labelled *arrays* label *dim* alike (:func:`same_labels`, which tolerates roundoff), or hold as many entries along it where none of them labels it; one that labels it beside one that does not is no match."""
    labels = [v[dim].values if dim in v.coords else v.sizes[dim] for v in arrays]
    return all(same_labels(labels[0], other) for other in labels[1:])


def matching_labels(held, wanted) -> tuple[np.ndarray, np.ndarray]:
    """For each label of *wanted*, how many labels of *held* it names and the position in *held* of the first of them: a float label within :func:`_label_rtol` times the largest finite absolute label of the two, the tolerance :func:`same_labels` compares two axes at, so that 0.0 names an axis' roundoff zero, any other label exactly. A label within roundoff of two held labels names both, and NaN names nothing. Labels of kinds that sort together are looked up in *held* sorted, so the cost grows with the two lengths and not their product; any others are compared pairwise."""
    held, wanted = np.ravel(held), np.ravel(wanted)
    kinds = {held.dtype.kind, wanted.dtype.kind}
    if not (kinds <= set("biuf") or len(kinds) == 1 and "O" not in kinds):
        hits = wanted[:, None] == held[None, :]
        return hits.sum(axis=1), hits.argmax(axis=1)
    order = np.argsort(held, kind="stable")
    ordered = held[order]
    low = high = wanted
    rtol = _label_rtol(held, wanted)
    if rtol is not None:
        magnitudes = np.abs(np.concatenate([held, wanted]).astype(float))
        scale = magnitudes[np.isfinite(magnitudes)].max(initial=0)
        tolerance = np.where(np.isfinite(wanted), rtol * (scale + np.abs(wanted)), 0)
        low, high = wanted - tolerance, wanted + tolerance
    first = np.searchsorted(ordered, low, "left")
    counts = np.searchsorted(ordered, high, "right") - first
    if rtol is not None:
        counts[np.isnan(wanted)] = 0
    return counts, order[np.minimum(first, len(order) - 1)] if len(order) else first


def _neighbours(a, b) -> bool:
    """Whether labels *a* and *b* are one axis' labels offset by one entry, as the two slices of a difference of neighbours are."""
    return len(a) == len(b) > 1 and (same_labels(a[1:], b[:-1]) or same_labels(b[1:], a[:-1]))


def _merge_labels(name: str, seen: list):
    """The labels of axis *name* of an elementwise combination: a length-one axis that carries no labels (:data:`STAND_IN`) broadcasts and takes the longer operand's labels, and equal labels stay; an operand's axis that carries none leaves the axis :class:`Unlabelled`. Operands that label it with different labels, a length-one labelled axis beside a longer one among them, are refused, naming both label lists (:func:`tvbo.utils.labels_offered`), since numpy would pair them by position where xarray pairs them by label."""
    if any(labels is None for labels in seen):
        return None
    real = [labels for labels in seen if labels is not STAND_IN] or [STAND_IN]
    labelled = [labels for labels in real if not isinstance(labels, (Unlabelled, _StandIn))]
    clash = next((labels for labels in labelled[1:] if not same_labels(labelled[0], labels)), None)
    if clash is not None:
        way_out = (
            f"; a difference of neighbouring entries is `diff(x, 1, {name})`, later minus earlier, which keeps the later labels"
            if _neighbours(labelled[0], clash)
            else ""
        )
        from tvbo.utils import labels_offered

        first, other = np.asarray(labelled[0]).tolist(), np.asarray(clash).tolist()
        raise ValueError(
            f"the operands label `{name}` differently, [{labels_offered(other, first)}] and [{labels_offered(first, other)}], so they would be paired by position; select or order one onto the other's labels{way_out}."
        )
    longer = [labels for labels in real if _size(labels) != 1] or real
    if len({_size(labels) for labels in longer}) > 1:
        return None
    return Unlabelled(_size(longer[0])) if any(isinstance(labels, Unlabelled) for labels in longer) else longer[0]


def _merge(parts: list[Axes | None]) -> Axes | None:
    """The axes of an elementwise combination of operands carrying *parts*, aligned by name as :func:`_broadcast` aligns them, each labelled by :func:`_merge_labels`."""
    if any(p is None for p in parts):
        return None
    names = _broadcast([_names(p) for p in parts])
    if names is None:
        return None
    return tuple((name, _merge_labels(name, [dict(p)[name] for p in parts if name in _names(p)])) for name in names)


def _axis_of(axes: Axes, axis, signature: str) -> int | None:
    at = resolve_axis(axis, _names(axes), signature)
    return at % len(axes) if -len(axes) <= at < len(axes) else None


def _along(x: Axes | None, axis, edit: Callable, signature: str = "axis") -> Axes | None:
    """*x* with the labels of one axis (a literal or a name) passed through *edit*; ``None`` where *x* is unknown, a scalar, or has no such axis."""
    if not x:
        return None
    k = _axis_of(x, axis, signature)
    return None if k is None else x[:k] + ((x[k][0], edit(x[k][1])),) + x[k + 1 :]


def _without(x: Axes | None, axis, signature: str) -> Axes | None:
    """*x* without one axis, which a reduction drops; ``None`` where *x* is unknown, a scalar, or has no such axis."""
    if not x:
        return None
    k = _axis_of(x, axis, signature)
    return None if k is None else x[:k] + x[k + 1 :]


def is_static(expr) -> bool:
    """Whether *expr* is known when the code is generated: built from literals and ``shape(x, axis)`` calls by arithmetic and SymPy's own functions (``Min``, ``Max``, ``floor``), with no symbol and no other array function. Every value in it is a number or the length of an axis, a Python number under ``jit``, so it can set a shape or a slice bound; the printers keep it one, and a dims rule reads its value (:func:`_bound`)."""
    expr = sympify(expr)
    if getattr(expr.func, "__name__", "") == "shape":
        return True
    if expr.is_Symbol or isinstance(expr, sp.core.function.AppliedUndef):
        return False
    return all(is_static(arg) for arg in expr.args)


def _value(d, node):
    """*node* as the SymPy number it is when the code is generated, each ``shape(x, axis)`` in it sized from *x*'s labels: an integer, a rational, or a float at its own binary value, which ``sp.Rational`` reads exactly; ``None`` where it is not static (:func:`is_static`) or not a finite number."""
    if not is_static(node):
        return None
    sizes = {}
    for term in sp.preorder_traversal(node):
        if getattr(term.func, "__name__", "") == "shape":
            axes = d(term.args[0])
            k = _axis_of(axes, term.args[1], "shape(x, axis)") if axes else None
            size = None if k is None else _size(axes[k][1])
            if size is None:
                return None
            sizes[term] = sp.Integer(size)
    value = sympify(node).xreplace(sizes)
    return value if value.is_Number and value.is_finite else None


def counts_from_end(bound) -> bool:
    """Whether the *bound* of a slice is a negative number, which counts from the end of the axis."""
    return bool(bound.is_negative)


def may_count_from_end(bound) -> bool:
    """Whether the sign of the *bound* of a slice depends on the values in it, as that of ``1 - n`` and of ``-n`` does, which is 0 for ``n = 0``: it subtracts something, and from no length of an axis."""
    terms = sp.Add.make_args(bound)
    subtracted = [term.as_coeff_Mul()[0] < 0 for term in terms]
    from_length = any(
        getattr(call.func, "__name__", None) == "shape"
        for term, minus in zip(terms, subtracted, strict=True)
        if not minus
        for call in term.atoms(sp.Function)
    )
    return any(subtracted) and not from_length


def _bound(d, node) -> int | None:
    """*node* as an integer (:func:`_value`); ``None`` where it is not one. A negative one that is not written as one (:func:`counts_from_end`, :func:`may_count_from_end`) is refused, since the code printed for it holds the expression and not its sign."""
    value = _value(d, node)
    if value is not None and value.is_Integer and value < 0 and not (counts_from_end(node) or may_count_from_end(node)):
        raise ValueError(
            f"The bound {node} is {value} here; only a bound written as a negative number counts from the end of an axis."
        )
    return int(value) if value is not None and value.is_Integer else None


def _slicing(signature: str, bounds: list):
    """The edit that slices an axis' labels ``start[:stop[:step]]`` by *bounds* (:func:`_sliced`), or leaves them unknown where a bound is."""
    return (lambda labels: None) if not bounds or None in bounds else (lambda labels: _sliced(labels, signature, *bounds))


def _sliced(labels, signature: str, start, stop=None, step=None):
    """*labels* sliced ``start:stop:step``; ``None`` where they are unknown. Where the axis' size is known, a negative bound counts from the end, and a bound outside the axis and a step below 1 are refused, naming the bound, since the printed gather reads such a bound otherwise than a Python slice does."""
    size = _size(labels)
    if size is None:
        return None
    for name, value in (("start", start), ("stop", stop)):
        if value is not None and not -size <= value <= size:
            raise ValueError(
                f"{signature}: {name} {value} is outside an axis of {size} entries; a bound lies in [-{size}, {size}]."
            )
    if step is not None and step < 1:
        raise ValueError(f"{signature}: step {step} must be at least 1.")
    cut = slice(start, stop, step)
    return labels[cut] if isinstance(labels, np.ndarray) else Unlabelled(len(range(size)[cut]))


def _keep(d, args) -> Axes | None:
    return d(args[0]) if args else None


def _relabelled(axis: int):
    """The rule of a primitive that keeps its operand's axes and gathers, windows or contracts along *axis*, whose labels it leaves unknown."""

    def rule(d, args):
        x = d(args[0])
        return _along(x, sp.Integer(axis), lambda labels: None) if x and -len(x) <= axis < len(x) else x

    return rule


def _reduce(signature: str):
    """The rule of a reduction over its axis argument, which it drops; without the argument, where the signature makes it optional, every axis is reduced."""
    return lambda d, args: _without(d(args[0]), args[1], signature) if len(args) > 1 else ()


def _module_reduction(name: str):
    """The rule of the module reduction *name* (:data:`MODULE_REDUCTIONS`), that of :func:`_reduce`, except that a scalar given as the axis by a name that is no axis of the operand is a variable, read as the axis only when the code runs, so the axes it leaves are unknown."""
    reduce = _reduce(f"{name}(x[, axis])")

    def rule(d, args):
        variable = len(args) > 1 and isinstance(args[1], sp.Symbol) and d(args[1]) == ()
        if variable and _axis_named(args[1], _names(d(args[0]) or ())) is None:
            return None
        return reduce(d, args)

    return rule


def _reversed(d, args):
    operand = d(args[0])
    return None if operand is None else tuple(reversed(operand))


def _matmul(d, args):
    """``matmul(a, b)`` sums over the last axis of ``a`` and the first of a matrix ``b``; two that differ in length are refused by name."""
    a, b = d(args[0]), d(args[1])
    if not a or not b:
        return None
    (left, along_a), (right, along_b) = a[-1], b[-2] if len(b) > 1 else b[0]
    n, m = _size(along_a), _size(along_b)
    if None not in (n, m) and n != m:
        raise ValueError(
            f"matmul(a, b): sums over {left!r}, the last of a's axes {list(_names(a))}, and {right!r} of b's {list(_names(b))}, which hold {n} and {m} entries. Select along the axis that should not be there (`sel:`, or `squeeze(x, axis)` where it holds one entry)."
        )
    return a[:-1] + b[1:]


def _outer(d, args):
    """``outer(x, y)`` lies on ``x``'s axes, then ``y``'s. A scalar operand is unknown: numpy ravels it into a length-one axis that no name describes and that pairs with whatever it later meets by position."""
    a, b = d(args[0]), d(args[1])
    return None if not a or not b else a + b


def _frequencies(n, fs, d=sp.Integer(1)):
    """The labels of a real FFT's :data:`FREQUENCY` axis of length *n* at sampling rate *fs* and sample spacing *d*, each a number :func:`_value` read: bin ``k`` at ``k * fs / (n * d)``, computed exactly and rounded once, so a frequency two FFT lengths or rates share is the same float in both and a sweep's cells line up on it. ``numpy.fft.rfftfreq`` rounds twice and may differ from these by one ulp. Unknown (``None``) where any of them is unknown or 0, as a traced sampling rate is."""
    if not all((n, fs, d)):
        return None
    step = sp.Rational(fs) / (sp.Rational(n) * sp.Rational(d))
    p, q = int(step.p), int(step.q)
    return np.array([k * p / q for k in range(int(n) // 2 + 1)])


def time_position(dims: Dims | None) -> int:
    """Where the axis a spectrum is taken along stands among an operand's *dims*: the one named ``time``, or the leading one where none is or they are unknown."""
    return dims.index("time") if dims and "time" in dims else 0


def _spectral(*trailing: str):
    """The rule of a spectrum of ``(x, window, fs, noverlap, nfft, detrend)`` over time (:func:`time_position`): :data:`FREQUENCY` on its frequencies (:func:`_frequencies`), then the *trailing* axes it makes, then the operand's other axes."""

    def rule(d, args):
        x = d(args[0])
        if not x:
            return None
        frequencies = _frequencies(_value(d, args[4]), _value(d, args[2])) if len(args) > 4 else None
        at = time_position(_names(x))
        return ((FREQUENCY, frequencies),) + tuple((name, None) for name in trailing) + x[:at] + x[at + 1 :]

    return rule


def _rfftfreq(d, args):
    """``rfftfreq(n, d)`` lies on the frequencies it computes (:func:`_frequencies`). Its values come from the backend's ``rfftfreq``, ``jnp.fft.rfftfreq`` under tvboptim, which rounds twice, so they may differ from this exactly rounded coordinate by one ulp."""
    return ((FREQUENCY, _frequencies(_value(d, args[0]), sp.Integer(1), _value(d, args[1])) if len(args) == 2 else None),)


def _concatenated(d, args):
    """``concatenate(x, y, ..., axis)``: the parts joined along *axis*, 0 where no literal gives it, each other axis labelled as an elementwise combination labels it (:func:`_merge_labels`). The joined axis is not followed, since the parts' labels end to end may repeat."""
    parts = [d(a) for a in args if not getattr(a, "is_Integer", False)]
    if not parts or any(p is None for p in parts) or len({_names(p) for p in parts}) > 1:
        return None
    joined = _axis_of(
        parts[0], next((a for a in args if getattr(a, "is_Integer", False)), sp.Integer(0)), "concatenate(x, ..., axis)"
    )
    return tuple(
        (name, None if k == joined else _merge_labels(name, [p[k][1] for p in parts]))
        for k, name in enumerate(_names(parts[0]))
    )


def _percentile(d, args):
    """The axes of ``q`` first, then those the reduction leaves, as numpy orders a percentile's result."""
    q = d(args[1])
    rest = _without(d(args[0]), args[2], "percentile(x, q, axis)") if len(args) > 2 else ()
    return None if q is None or rest is None else q + rest


def _corrcoef(d, args):
    """One axis per row of the operand, twice, named as a network's edge matrix is (:func:`pair_dims`) and labelled by the rows. An operand of more than two axes has no rows to correlate and is refused by its axes' names."""
    operand = d(args[0])
    if operand is None:
        return None
    if len(operand) > 2:
        raise ValueError(
            f"corrcoef(M): the operand lies on {list(_names(operand))}, where a matrix of two axes is correlated row by row. Select along the axis it should not have (`sel:`, or `squeeze(x, axis)` where it holds one entry), or give the observation read its own `dims:`."
        )
    if len(operand) < 2:
        return ()
    (row, labels), _ = operand
    return tuple((axis, labels) for axis in pair_dims(row))


def _slice_from(d, args):
    signature = "slice_from(x, axis, start)"
    return _along(d(args[0]), args[1], _slicing(signature, [_bound(d, b) for b in args[2:3]]), signature)


def _slice_axis(d, args):
    signature = "slice_axis(x, axis, start, stop[, step])"
    return _along(d(args[0]), args[1], _slicing(signature, [_bound(d, b) for b in args[2:]]), signature)


def _subsample(d, args):
    signature = "subsample(x, step) or subsample(x, start, step)"
    if len(args) < 2:
        return None
    start, step = (args[1], args[2]) if len(args) >= 3 else (args[1] - 1, args[1])
    start, step = _bound(d, start), _bound(d, step)
    edit = (lambda labels: None) if None in (start, step) else (lambda labels: _sliced(labels, signature, start, None, step))
    return _along(d(args[0]), sp.Integer(0), edit, signature)


def _diff(d, args):
    """``diff(x[, n[, axis]])`` keeps the later sample of each difference, as xarray's ``label="upper"`` labels it: the labels from the ``n``-th on, along the last axis by default."""
    signature = "diff(x[, n[, axis]])"
    n = _bound(d, args[1]) if len(args) > 1 else 1
    return _along(d(args[0]), args[2] if len(args) > 2 else sp.Integer(-1), _slicing(signature, [n]), signature)


def _sort(d, args):
    """``sort(x[, axis])`` moves the entries along its axis, the last by default, so their labels no longer name them."""
    return _along(
        d(args[0]),
        args[1] if len(args) > 1 else sp.Integer(-1),
        lambda labels: None if labels is None else Unlabelled(_size(labels)),
        "sort(x[, axis])",
    )


def _cumsum(d, args):
    """``cumsum(x[, axis])`` keeps the axes of ``x`` and their labels, each entry the sum up to its label; without an axis numpy flattens an operand of several, onto one axis no name describes."""
    x = d(args[0])
    if len(args) > 1:
        return _along(x, args[1], lambda labels: labels, "cumsum(x[, axis])")
    return x if x and len(x) == 1 else None


def _convolve(d, args):
    """``convolve(x, k)`` keeps the axes of ``x``; its leading axis keeps the label of the sample each window ends on, from the kernel's length on, where that length is known."""
    signature = "convolve(x, k)"
    kernel = d(args[1]) if len(args) > 1 else None
    n = _size(kernel[0][1]) if kernel and len(kernel) == 1 else None
    return _along(d(args[0]), sp.Integer(0), _slicing(signature, [None if n is None else n - 1]), signature)


def _scalar(d, args):
    return ()


def _raveled(d, args):
    """``ravel(x, name)`` lays every entry of *x* along one axis of that name, unlabelled; without a name its axis is unknown."""
    x = d(args[0])
    if x is None or len(args) < 2:
        return None
    sizes = [_size(labels) for _, labels in x]
    return ((str(args[1]), None if None in sizes else Unlabelled(int(np.prod(sizes)))),)


def _positions(d, args):
    """``positions(x, axis)`` lies along that one axis of *x*, with *x*'s labels on it. A scalar operand and an axis out of its range are refused by name."""
    signature = "positions(x, axis)"
    x = d(args[0])
    if x is None:
        return None
    if not x:
        raise ValueError(f"{signature}: the operand is a scalar, which has no axis.")
    k = _axis_of(x, args[1], signature)
    if k is None:
        raise ValueError(f"{signature}: axis {args[1]} is out of range for the operand's {len(x)} axes {list(_names(x))}.")
    return (x[k],)


def _broadcast_axes(d, args):
    """``broadcast_axes(x, held, to)`` (:func:`broadcast_by_name`): *x*'s axes in the order *to* names them, each it lacks of length one and labelled :data:`STAND_IN`."""
    x = d(args[0])
    if x is None:
        return None
    labels = dict(x)
    return tuple((str(name), labels.get(str(name), STAND_IN)) for name in args[2])


_RULES: dict[str, Callable] = {
    "sum_axis": lambda d, args: _without(d(args[0]), args[1], "sum_axis(x, axis)"),
    "rankdata": _keep,
    "normalize": _keep,
    "zero_diagonal": _keep,
    "fill_diagonal": _keep,
    "minmax_rescale": _keep,
    "interp": _keep,
    "slice_axis": _slice_axis,
    "slice_from": _slice_from,
    "subsample": _subsample,
    "diff": _diff,
    "sort": _sort,
    "cumsum": _cumsum,
    "window_mean": _relabelled(0),
    "complete_window_mean": _relabelled(0),
    "take": lambda d, args: d(args[1]),
    "global_mean": _relabelled(-2),
    "node_mean": _relabelled(2),
    "mode_sum": _relabelled(-1),
    "mode_dot": _relabelled(-1),
    "transpose": _reversed,
    "pinv": _reversed,
    "matmul": _matmul,
    "outer": _outer,
    "convolve": _convolve,
    "sampled_convolve": _relabelled(0),
    "strided_convolve": _relabelled(0),
    **dict.fromkeys(("hann", "tukey", "get_window"), lambda d, args: ((SAMPLE, None),)),
    "welch": _spectral(),
    "spectrogram": _spectral(SEGMENT),
    "rfftfreq": _rfftfreq,
    "histogram": lambda d, args: ((BIN, None),),
    "pearson": _scalar,
    "spearman": _scalar,
    "shape": _scalar,
    "concatenate": _concatenated,
    "median": _reduce("median(x[, axis])"),
    "nanmean": _reduce("nanmean(x[, axis])"),
    "nanmedian": _reduce("nanmedian(x[, axis])"),
    "argmax": _reduce("argmax(x[, axis])"),
    "argmin": _reduce("argmin(x[, axis])"),
    "squeeze": lambda d, args: _without(d(args[0]), args[1], "squeeze(x[, axis])") if len(args) > 1 else None,
    "percentile": _percentile,
    "corrcoef": _corrcoef,
    "positions": _positions,
    **{name: _module_reduction(name) for name in (*MODULE_REDUCTIONS, "norm")},
    "ravel": _raveled,
    "broadcast_axes": _broadcast_axes,
}
"""How each array primitive's axes, and the labels along them, follow from its operands'. A reduction drops its axis (``argmax``, ``median``, ``sum``, ``mean`` and the rest with no axis reduce every axis, as numpy's do); ``ravel(x, name)`` lays every entry along one axis of that name; a slice keeps the labels it takes (:func:`_sliced`); ``diff`` keeps the later sample of each difference and ``sort`` leaves its axis :class:`Unlabelled`; a gather, window or contraction keeps its axis with labels unknown (:func:`_relabelled`); ``take(x, idx)``, which the printers emit without an axis, lies on ``idx``'s axes and labels; a window function (``hann``, ``tukey``, ``get_window``) lies on one :data:`SAMPLE` axis. A primitive of the vocabulary with no rule (``upper_triangle``, ``off_diagonal``, ``diag``, ``eigvals``, ``scatter_sum``, the samplers, the graph constructors) has axes no name describes, so its value is unknown here and an observation built on it declares its ``dims:``. ``squeeze`` without an axis is unknown too, since which axes have length 1 is not in their names."""

_ELEMENTWISE = frozenset({"clip", "round", "isclose", "where", "take_where"}) | {
    name
    for name, function in vars(np).items()
    if isinstance(function, np.ufunc) and function.signature is None and function.nout == 1
}
"""The functions that act entry by entry, NumPy's own of one result among them, so their axes are those of an elementwise combination of their operands."""

MOVING = frozenset(
    {
        "slice_axis",
        "slice_from",
        "subsample",
        "diff",
        "sort",
        "window_mean",
        "complete_window_mean",
        "take",
        "concatenate",
        "welch",
        "spectrogram",
        "histogram",
        "upper_triangle",
        "off_diagonal",
        "diag",
        "strided_convolve",
        "sampled_convolve",
        "convolve",
        "scatter_sum",
    }
)
"""The primitives that move, drop or gather entries along an axis, so an input's labels no longer name the entries that axis holds once one of them has been applied."""


def expression_axes(expr, env: Mapping[str, Axes | None]) -> Axes | None:
    """The axes of *expr*'s value with their labels (:data:`Axes`), given *env*, those of each symbol it reads (``()`` for a scalar), or ``None`` where they cannot be followed.

    This is what keeps a result's coordinates: ``slice_from(bold, 0, shape(bold, 0) - 50)`` keeps the last 50 time stamps of ``bold``. A bound is an integer once each ``shape(x, axis)`` in it is sized, so every other symbol in a bound is substituted into *expr* first.

    Numbers are scalars; indexing drops one leading axis per index; the array primitives follow :data:`_RULES`; a symbol or an array primitive the table does not know is unknown, as is any operand that is; any other operation, and an :data:`_ELEMENTWISE` primitive, combines its operands elementwise (:func:`_merge`, :func:`_combines`). Every sub-expression is followed, each once and before the expression it is part of, also one whose enclosing call does not need its axes (a whole reduction, a function with no rule), so operands that label an axis differently are refused wherever they are combined elementwise (:func:`_merge_labels`).
    """
    return _axes_reader(env)(expr)


def _axes_reader(env: Mapping[str, Axes | None], calls: Calls | None = None) -> Callable:
    """The reader :func:`expression_axes` follows *expr* with: a sub-expression to its axes given *env*, each followed once however often it is asked, a call to one of *calls* on the axes that rule gives it, unlabelled."""
    calls = calls or {}

    @cache
    def d(node):
        for arg in node.args:
            d(arg)
        if isinstance(node, sp.Symbol):
            return env.get(str(node))
        if getattr(node, "is_Number", False) or isinstance(node, sp.NumberSymbol) or node in (sp.true, sp.false):
            return ()
        if isinstance(node, sp.Indexed):
            base = env.get(str(node.base.label))
            if base is None or len(node.indices) > len(base) or not all(getattr(i, "is_Number", False) for i in node.indices):
                return None
            return base[len(node.indices) :]
        if isinstance(node, sp.Piecewise):
            return _merge([d(pair.expr) for pair in node.args] + [d(pair.cond) for pair in node.args])
        if _called(node, calls):
            held = calls[node.func.__name__]([None if (a := d(arg)) is None else _names(a) for arg in node.args])
            return None if held is None else tuple((name, None) for name in held)
        if isinstance(node, sp.Function) and node.func.__name__ in _RULES:
            return _RULES[node.func.__name__](d, node.args)
        return _merge([d(a) for a in node.args]) if _combines(node) else None

    return d


def _called(node, calls: Calls) -> bool:
    """Whether *node* is a call to one of the functions *calls* gives the axes of, a name :data:`_RULES` follows excepted: the printer prints that name as its own operation whatever function goes by it, as ``subsample`` in the body of a function named ``subsample``."""
    name = node.func.__name__ if isinstance(node, sp.core.function.AppliedUndef) else None
    return name in calls and name not in _RULES


def _combines(node, calls: Calls | None = None) -> bool:
    """Whether :func:`expression_axes` reads *node* as an elementwise combination of its arguments: an operation on arguments other than a symbol, an index and a ``Piecewise``, a function among them only where neither *calls* nor :data:`_RULES` has a rule for it and it is one SymPy defines or one of :data:`_ELEMENTWISE`, since a function known by its name alone may move or drop an axis."""
    from tvbo.parse.expression import ARRAY_FUNCTIONS

    if not node.args or isinstance(node, (sp.Symbol, sp.Indexed, sp.Piecewise)) or _called(node, calls or {}):
        return False
    if isinstance(node, sp.Function):
        name = node.func.__name__
        named_only = isinstance(node, sp.core.function.AppliedUndef) or name in ARRAY_FUNCTIONS or name in AXIS_ARGUMENTS
        return name not in _RULES and (name in _ELEMENTWISE or not named_only)
    return True


def _same_parts(parts, held) -> bool:
    """Whether every one of *parts* is the very object *held* holds in its place, so nothing was laid among them."""
    return all(a is b for a, b in zip(parts, held, strict=True))


_BROADCAST_AXES = sp.Function("broadcast_axes", commutative=True)
"""``broadcast_axes(x, held, to)``, the call :func:`broadcast_by_name` wraps an operand in to lay its axes *held* on *to*, commutative like its array, so arithmetic prints as written."""


class PositionalPairing(ValueError):
    """An operand whose axes cannot be followed combined with one whose axes are known, which numpy would pair by position (:func:`broadcast_by_name`)."""


def broadcast_by_name(expr, env: Mapping[str, Dims | None], calls: Calls | None = None):
    """*expr* with the operands of each elementwise combination laid on one set of axes by name, as xarray combines labelled arrays, given *env*, the axes of each symbol it reads.

    Where numpy would pair the operands' axes by position otherwise than by name, each array among them is wrapped in ``broadcast_axes(x, held, to)``, which moves its axes *held* into the order *to* and adds a length-one axis for each it lacks, so a value from which a reduction removed an axis meets another by name rather than by position. The combination's axes are then its operands' together, in the order *env* first names them and any other after them in the order the operands do, and an array whose axes are the trailing axes of those, in their order, is left as it is. A combination whose operands numpy already pairs by name, each operand's axes the trailing axes of the longest's (:func:`_broadcast`), is left as it is, so a positional operation after it sees the axes in numpy's order, as is one whose operands' axes cannot be followed and are beside scalars only, and the whole expression where nothing is laid; what laying rebuilds keeps its form, unevaluated. An array read whole as a truth value, an argument or an earlier step standing as a ``Piecewise`` condition or as an operand of a logical combination (``&``, ``|``, ``~``) at any depth, is laid as ``broadcast_axes(...) != 0``, since SymPy takes no call as a truth value.

    Raises:
        PositionalPairing: An operand whose axes cannot be followed (a primitive with no axis rule, such as ``diag`` or ``squeeze`` without an axis) is combined with one whose axes are known, which numpy would pair by position, naming the two.
        ValueError: An operand that carries one axis name more than once, as a matrix declared on ``(node, node)`` does, is combined with operands it would be laid beside, since no name tells its axes apart, naming the operand.
    """
    order = list(dict.fromkeys(name for axes in env.values() if axes for name in axes))
    axes_of = _axes_reader(
        {key: None if axes is None else tuple((name, None) for name in axes) for key, axes in env.items()}, calls
    )

    def laid(parts, truths):
        held = [axes_of(part) for part in parts]
        unknown = [part for part, axes in zip(parts, held, strict=True) if axes is None]
        known = next(((part, axes) for part, axes in zip(parts, held, strict=True) if axes), None)
        if unknown and known:
            raise PositionalPairing(
                f"`{unknown[0]}` has axes no name describes, beside `{known[0]}` on {list(_names(known[1]))}, so the two would be paired by position. Name the axis the primitive acts on where it takes one, or combine the operand with scalars only."
            )
        if unknown:
            return parts
        held = [_names(axes) for axes in held]
        if _broadcast(held) is not None:
            return parts
        for part, axes in zip(parts, held, strict=True):
            if repeated := next((name for name in axes if axes.count(name) > 1), None):
                raise ValueError(
                    f"`{part}` carries the axis name {repeated!r} more than once, {list(axes)}, so laying it by name beside the operands it is combined with cannot tell those axes apart. Give each axis its own name, as `node_i` and `node_j`."
                )
        seen = list(dict.fromkeys(name for axes in held for name in axes))
        to = tuple(sorted(seen, key=lambda name: order.index(name) if name in order else len(order) + seen.index(name)))
        return [lay(part, axes, to, truth) for part, axes, truth in zip(parts, held, truths, strict=True)]

    def lay(part, held, to, truth):
        """*part*, which carries the axes *held*, on the axes *to*: as it is where *held* are the trailing axes of *to*; a comparison or a logical combination through its operands, since a condition takes no array in its place, the operands of a logical one standing as truth values; and an array standing as a truth value (*truth*), a symbol among them, as that array laid ``!= 0``."""
        if held == to[len(to) - len(held) :]:
            return part
        if isinstance(part, sp.logic.boolalg.Boolean) and not isinstance(part, sp.Symbol):
            return built(
                part.func,
                [
                    lay(arg, _names(axes_of(arg) or ()), to, truth)
                    for arg, truth in zip(part.args, _truth_operands(part), strict=True)
                ],
            )
        array = _BROADCAST_AXES(part, sp.Tuple(*map(sp.Symbol, held)), sp.Tuple(*map(sp.Symbol, to)))
        return built(sp.Ne, [array, 0]) if truth else array

    def built(func, args):
        """``func(*args)`` as it stands, so laying wraps operands and keeps the expression's own form."""
        with sp.evaluate(False):
            return func(*args)

    def rewrite(node):
        if isinstance(node, sp.Piecewise):
            held = [part for pair in node.args for part in (pair.expr, pair.cond)]
            parts = laid([rewrite(part) for part in held], _truth_operands(node))
            return node if _same_parts(parts, held) else built(sp.Piecewise, zip(parts[::2], parts[1::2], strict=True))
        if not node.args or isinstance(node, (sp.Symbol, sp.Indexed)):
            return node
        args = [rewrite(arg) for arg in node.args]
        if _combines(node, calls):
            args = laid(args, _truth_operands(node))
        return node if _same_parts(args, node.args) else built(node.func, args)

    return rewrite(sympify(expr))


def _truth_operands(node) -> list[bool]:
    """Which operands of *node* stand as truth values: the conditions of a ``Piecewise``, laid after each value as its arguments are flattened, the condition of a ``where`` and the mask of a ``take_where``, and every operand of a logical combination."""
    if isinstance(node, sp.Piecewise):
        return [False, True] * len(node.args)
    if (at := {"where": 0, "take_where": 1}.get(node.func.__name__)) is not None:
        return [position == at for position in range(len(node.args))]
    return [isinstance(node, sp.logic.boolalg.BooleanFunction)] * len(node.args)


def expression_dims(expr, env: Mapping[str, Dims | None], calls: Calls | None = None) -> Dims | None:
    """The axes *expr*'s value carries, given *env*, the axes of each symbol it reads (``()`` for a scalar), and *calls*, those a call to each function they name leaves, or ``None`` where they cannot be followed: the names of :func:`expression_axes` over unknown labels."""
    return dims_reader(env, calls)(expr)


def dims_reader(env: Mapping[str, Dims | None], calls: Calls | None = None) -> Callable:
    """:func:`expression_dims` over *env* and *calls* as a reader of any sub-expression, each followed once however often it is asked, as a printer asks of every operand it resolves an axis on."""
    d = _axes_reader({k: None if v is None else tuple((name, None) for name in v) for k, v in env.items()}, calls)
    return lambda node: None if (axes := d(node)) is None else _names(axes)


NODE = "node"
"""The axis every per-node array carries, which the shape term ``n_nodes`` sizes."""

N_NODES = "n_nodes"
"""The shape term for the owning network's node count."""


def pair_dims(axis: str) -> tuple[str, str]:
    """The two axes of a matrix with one entry for every two entries along *axis*: *axis* with ``_i`` appended, then with ``_j``, as a correlation names the rows it correlates."""
    return (f"{axis}_i", f"{axis}_j")


EDGE_DIMS = pair_dims(NODE)
"""The axes of a node-by-node array, the network's edge axes: the target node, then the source node, each labelled by the node labels."""

NODE_AXES = (NODE, *EDGE_DIMS)
"""The axes node labels belong on: ``node`` and the network's edge axes, :data:`EDGE_DIMS`."""

REDUCTIONS = frozenset(MODULE_REDUCTIONS) - {"any", "all"}
"""The one-argument array functions that a per-node equation reads as a reduction over the element axis."""


def shape_terms(shape) -> tuple[int | str, ...] | None:
    """The terms of a declared shape: ``None`` when none is declared, else its integer literals and names in order.

    A shape is written as a Python tuple, ``"(n_nodes, n)"``, ``"(2, 2)"`` or ``"()"`` for a scalar; a single parenthesised term without its comma, ``"(n_nodes)"``, is read as the one-term tuple. Anything else is refused, naming the shape.
    """
    if shape is None or str(shape).strip() == "":
        return None
    text = str(shape).strip()
    try:
        body = ast.parse(text, mode="eval").body
    except SyntaxError as exc:
        raise ValueError(f"shape {text!r} is not a Python tuple of integers and names, such as '(n_nodes, n)'") from exc
    terms: list[int | str] = []
    for element in body.elts if isinstance(body, ast.Tuple) else [body]:
        if isinstance(element, ast.Constant) and type(element.value) is int and element.value >= 0:
            terms.append(element.value)
        elif isinstance(element, ast.Name):
            terms.append(element.id)
        else:
            raise ValueError(
                f"shape {text!r}: a term is an integer, `n_nodes` or the name of a size, not {ast.unparse(element)!r}"
            )
    return tuple(terms)


def terms_code(terms, sizes: Mapping[str, int] | None = None) -> str:
    """Shape terms as the tuple a generated module writes, without spaces, each size replaced by its integer and ``n_nodes`` kept as the module's name for the node count."""
    parts = [str((sizes or {}).get(term, term)) for term in terms]
    return "(" + ",".join(parts) + ("," if len(parts) == 1 else "") + ")"


def shape_code(shape, sizes: Mapping[str, int] | None = None) -> str:
    """The declared shape written as :func:`terms_code` writes its terms."""
    return terms_code(shape_terms(shape) or (), sizes)


def resolve_shape(
    shape, *, owner: str, sizes: Mapping[str, int] | None = None, n_nodes: int | None = None
) -> tuple[int, ...] | None:
    """The shape's integer extents, ``None`` when none is declared.

    ``n_nodes`` takes *n_nodes*, a size its value in *sizes*. A term that is neither, or ``n_nodes`` where no node count is known, is refused, naming *owner*, the shape and the term.
    """
    terms = shape_terms(shape)
    if terms is None:
        return None
    sizes = sizes or {}
    extents = []
    for term in terms:
        if isinstance(term, int):
            extents.append(term)
        elif term == N_NODES and n_nodes is not None:
            extents.append(int(n_nodes))
        elif term in sizes:
            extents.append(int(sizes[term]))
        elif term == N_NODES:
            raise ValueError(f"{owner}: shape {shape!r} names `n_nodes`, and no network gives a node count here")
        else:
            raise ValueError(
                f"{owner}: shape {shape!r} names {term!r}, which is neither `n_nodes` nor a size; a shape term is an integer, `n_nodes`, or a parameter of the same dynamics that holds an integer"
            )
    return tuple(extents)


def terms_dims(terms) -> Dims:
    """The axis names shape *terms* (:func:`shape_terms`) give an array: ``node`` for ``n_nodes`` and ``element_<term>`` for an integer or a size. Terms that name ``n_nodes`` twice are node by node and lie on the network's edge axes, ``node_i`` then ``node_j``, as an edge layer does."""
    terms = terms or ()
    nodes = iter(EDGE_DIMS) if terms.count(N_NODES) == 2 else itertools.repeat(NODE)
    return tuple(next(nodes) if term == N_NODES else f"element_{term}" for term in terms)


def shape_dims(shape) -> Dims:
    """The axis names a declared shape gives its array (:func:`terms_dims`)."""
    return terms_dims(shape_terms(shape))


def declared_output_dims(
    declared, arguments: Mapping[str, Dims | None], texts: Mapping[str, str] | None = None
) -> Dims | None:
    """The axes a function's ``output_dims`` (*declared*, an ``OutputDims`` record) gives its output, called with *arguments*, each argument's axes (``None`` where unknown), and *texts*, the arguments whose value is text.

    The axes of the argument ``of`` names, none without one, less each axis ``drop`` names, each kept axis twice where ``pairwise`` is set (:func:`pair_dims`, every first axis of a pair before every second), followed by each axis ``add`` names. An entry that names one of *texts* stands for its text. ``None`` where the ``of`` argument's axes are unknown.

    Raises:
        ValueError: ``of`` names no argument, ``drop`` names an axis the argument does not carry, or the output would name an axis twice, each naming the axis and the axes.
    """
    texts = texts or {}

    def axis(entry) -> str:
        return str(texts.get(str(entry), entry))

    of = declared.of
    if of is not None and str(of) not in arguments:
        raise ValueError(f"output_dims: `of: {of}` names no argument with axes; the arguments are {sorted(arguments)}")
    held = () if of is None else arguments[str(of)]
    if held is None:
        return None
    drop = {axis(e) for e in declared.drop or ()}
    if missing := sorted(drop - set(held)):
        raise ValueError(f"output_dims: axis {missing[0]!r} is not among the axes {tuple(held)} of `{of}`")
    kept = [a for a in held if a not in drop]
    if declared.pairwise:
        pairs = [pair_dims(a) for a in kept]
        kept = [i for i, _ in pairs] + [j for _, j in pairs]
    out = kept + [axis(a) for a in declared.add or ()]
    if len(set(out)) != len(out):
        raise ValueError(f"output_dims: the output would name an axis twice, {tuple(out)}")
    return tuple(out)


def dynamics_sizes(dynamics, experiment=None) -> dict[str, int]:
    """The sizes *dynamics* declares: each of its parameters that one of its shapes names, with its integer value.

    A shape here is a parameter's or a state variable's. A size fixes an array's extent when the code is compiled, so it must be a literal integer that nothing changes: one that is drawn, sourced, produced or not an integer is refused, and so, given *experiment*, is one that a fit, an update rule, a continuation or a sweep acts on, as :func:`tvbo.utils.parameters_acted_on` names them. Each refusal names the size and the parameter or state whose shape reads it.
    """
    from tvbo.utils import parameters_acted_on

    parameters = getattr(dynamics, "parameters", None) or {}
    owners = {
        **{f"parameter {name!r}": p for name, p in parameters.items()},
        **{f"state {name!r}": sv for name, sv in (getattr(dynamics, "state_variables", None) or {}).items()},
    }
    readers: dict[str, str] = {}
    for owner, element in owners.items():
        for term in shape_terms(getattr(element, "shape", None)) or ():
            if isinstance(term, str) and term in parameters:
                readers.setdefault(term, owner)
    acted = parameters_acted_on(experiment, dynamics) if experiment is not None else {}
    sizes = {}
    for name, reader in readers.items():
        parameter = parameters[name]
        value = getattr(parameter, "value", None)
        why = next(
            (
                reason
                for reason, applies in (
                    ("is drawn from a distribution", getattr(parameter, "distribution", None) is not None),
                    ("is sourced", any(getattr(parameter, slot, None) for slot in ("source", "measure", "used"))),
                    ("is produced", getattr(parameter, "producer", None) is not None),
                    (f"is {acted.get(name)}", name in acted),
                    (
                        f"holds {value!r}, not an integer",
                        not (isinstance(value, (int, float)) and not isinstance(value, bool) and float(value).is_integer()),
                    ),
                )
                if applies
            ),
            None,
        )
        if why is not None:
            raise ValueError(
                f"size {name!r}, which the shape of {reader} names, {why}; a size fixes an array's extent when the code is compiled, so it is a literal integer"
            )
        sizes[name] = int(value)
    return sizes


def per_node_dims(expr, env: Mapping[str, Dims]) -> Dims:
    """The element axes *expr* carries in a per-node equation, given *env*, each symbol's element axes (``()`` for a scalar per node).

    The node axis is the equation's own batch axis, so it never appears here: a per-region readout of shape ``(n_nodes, n)`` reads as ``(element_n,)`` at its node. ``matmul`` contracts the left operand's last axis with the right one's first, which must be the same axis; ``sum``, ``mean``, ``max``, ``min``, ``std``, ``var`` and ``prod`` of one argument reduce its element axis; ``+ - * /`` and every other function combine operands of equal axes or a scalar. A mismatch, an index into an element and a symbol *env* does not know are refused, naming the operands.
    """

    def d(node) -> Dims:
        if isinstance(node, sp.Symbol):
            if str(node) not in env:
                raise ValueError(f"{expr}: {str(node)!r} has no declared axes here")
            return tuple(env[str(node)])
        if getattr(node, "is_Number", False) or isinstance(node, sp.NumberSymbol) or node in (sp.true, sp.false):
            return ()
        if isinstance(node, sp.Indexed):
            raise ValueError(f"{expr}: indexing an element, {node}, is not read in a per-node equation")
        name = node.func.__name__ if isinstance(node, sp.Function) else None
        if name == "matmul":
            a, b = d(node.args[0]), d(node.args[1])
            if not a or not b or a[-1] != b[0]:
                raise ValueError(f"{node}: {node.args[0]} {list(a)} @ {node.args[1]} {list(b)} contracts no shared axis")
            return a[:-1] + b[1:]
        if name in REDUCTIONS and len(node.args) == 1:
            d(node.args[0])
            return ()
        if not node.args:
            raise ValueError(f"{expr}: {node} has no declared axes here")
        parts = [(arg, d(arg)) for arg in node.args]
        shaped = [(arg, dims) for arg, dims in parts if dims]
        for arg, dims in shaped[1:]:
            if dims != shaped[0][1]:
                raise ValueError(
                    f"{node}: {shaped[0][0]} {list(shaped[0][1])} and {arg} {list(dims)} have different element axes"
                )
        return shaped[0][1] if shaped else ()

    return d(expr)
