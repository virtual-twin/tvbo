"""The axes an expression's value carries, followed by name through the expression tree.

A result is keyed by its axis names wherever they are known, so a step that reshapes its input (``sum_axis``, indexing, ``welch``) must say which axes it keeps rather than leave the container to guess from a shape. This module is that statement for the array vocabulary of :mod:`tvbo.specify.equations.expression`: :func:`expression_dims` propagates a mapping of symbol names to axis names through one expression, and :func:`expression_axes` follows the labels along each axis too, which is how an equation analysis keeps the coordinates of what it kept and lays a spectrum on its frequencies. Both are backend-neutral: the printers in :mod:`tvbo.generate.printing.code` call them when they write code, and the tvboptim observation layer uses them to declare a derived observation's axes.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from functools import cache

import numpy as np
import sympy as sp

from tvbo.specify.elaboration.axis_calls import (
    AXIS_ARGUMENTS,
    BIN,
    FREQUENCY,
    MODULE_REDUCTIONS,
    SAMPLE,
    SEGMENT,
    Calls,
    axis_named,
    literal_at,
    named_axis,
    resolve_axis,
    time_position,
)
from tvbo.specify.elaboration.axis_labels import STAND_IN, Axes, Dims, Unlabelled, axis_names, axis_size, merge, merge_labels
from tvbo.specify.elaboration.shapes import pair_dims
from tvbo.specify.equations.text import sympify


def axis_symbols(expr, env: Mapping[str, Dims | None] | None = None, calls: Calls | None = None) -> set[str]:
    """The names standing in an axis position (:data:`AXIS_ARGUMENTS`) or a name position (:data:`NAME_ARGUMENTS`) anywhere in *expr*, which are literals rather than free variables; in a module reduction's only a name of one of its operand's axes, followed through *env* and *calls* (:func:`named_axis`), any other name there being a variable."""
    dims_of = dims_reader(env or {}, calls)
    return {
        str(node.args[at])
        for node in sp.preorder_traversal(expr)
        if (at := literal_at(node)) is not None
        and (node.func.__name__ not in MODULE_REDUCTIONS or named_axis(node, dims_of) is not None)
    }


def _axis_of(axes: Axes, axis, signature: str) -> int | None:
    at = resolve_axis(axis, axis_names(axes), signature)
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
            size = None if k is None else axis_size(axes[k][1])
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
    size = axis_size(labels)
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
        if variable and axis_named(args[1], axis_names(d(args[0]) or ())) is None:
            return None
        return reduce(d, args)

    return rule


def _reversed(d, args):
    operand = d(args[0])
    return None if operand is None else tuple(reversed(operand))


def _pair_base(name: str) -> str:
    """The axis *name* is an end of, where it is one of a pair (:func:`tvbo.specify.elaboration.shapes.pair_dims`), else *name*."""
    return name.removesuffix("_i").removesuffix("_j")


def sums_by_name(a: Dims, b: Dims) -> bool:
    """Whether ``matmul(a, b)`` sums over one axis both operands name in whatever order the axes *a* and *b* lie: they share one, and neither operand carries it twice or with the other end of its pair."""
    shared = {_pair_base(name) for name in a if name in b}
    return len(shared) == 1 and sum(_pair_base(name) in shared for name in (*a, *b)) == 2


def product_order(a: Dims, b: Dims) -> tuple[Dims, Dims]:
    """The axes *a* and *b* of the operands of ``matmul(a, b)`` in the order the product reads them: the one axis both name last in *a* and on the rows of *b*, so it is summed over however either is stored. They stay as they are where the last of *a* and the rows of *b* are one axis already, or the two of a pair (:func:`tvbo.specify.elaboration.shapes.pair_dims`), as a matrix from node to node meets a vector over the nodes, and where the operands share no axis or several; an operand that names the shared axis more than once, as a matrix on ``(node, node)`` does, stays as it is too.

    Raises:
        ValueError: The names tell no single axis to sum over: the operands share one and hold the two ends of a pair besides, as ``(parcel, vertex_j)`` and ``(parcel, vertex)`` do.
    """
    shared = {name for name in a if name in b}
    if not shared or _pair_base(a[-1]) == _pair_base(b[-2:][0]):
        return a, b
    ends = {name for x, y in ((a, b), (b, a)) for name in x if name not in shared and _pair_base(name) in map(_pair_base, y)}
    if ends:
        raise ValueError(
            f"matmul(a, b): the names of the axes {list(a)} and {list(b)} do not tell which one is summed over, since both hold {', '.join(sorted(shared | ends))}. Transpose the operands so that the axis stands last in the first and on the rows of the second."
        )
    if len(shared) > 1:
        return a, b
    (along,) = shared
    rest_a, rest_b = (tuple(name for name in x if name != along) for x in (a, b))
    return (
        a if a.count(along) > 1 else (*rest_a, along),
        b if b.count(along) > 1 else (*rest_b[:-1], along, *rest_b[-1:]),
    )


def _matmul(d, args):
    """``matmul(a, b)`` lies on the rows of ``a`` and the columns of ``b``, behind the axes a stack of matrices is stacked along. It sums over the axis both name, or else over the last axis of ``a`` and the rows of ``b`` (:func:`product_order`); two that differ in length are refused by name. Two stacks along one axis are labelled as an elementwise combination labels it (:func:`merge`); two along different axes are unknown: they pair by position."""
    a, b = d(args[0]), d(args[1])
    if not a or not b:
        return None
    to_a, to_b = product_order(axis_names(a), axis_names(b))
    a, b = (x if axis_names(x) == to else tuple((name, dict(x)[name]) for name in to) for x, to in ((a, to_a), (b, to_b)))
    (left, along_a), (right, along_b) = a[-1], b[-2] if len(b) > 1 else b[0]
    n, m = axis_size(along_a), axis_size(along_b)
    if None not in (n, m) and n != m:
        raise ValueError(
            f"matmul(a, b): sums over {left!r}, the last of a's axes {list(axis_names(a))}, and {right!r} of b's {list(axis_names(b))}, which hold {n} and {m} entries. Select along the axis that should not be there (`sel:`, or `squeeze(x, axis)` where it holds one entry)."
        )
    stacks = [x[:-2] for x in (a, b) if len(x) > 2]
    if len({axis_names(stack) for stack in stacks}) > 1:
        return None
    stack = merge(stacks) if stacks else ()
    return None if stack is None else stack + a[-2:-1] + (b[-1:] if len(b) > 1 else b[:0])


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


def _spectral(*trailing: str):
    """The rule of a spectrum of ``(x, window, fs, noverlap, nfft, detrend)`` over time (:func:`time_position`): :data:`FREQUENCY` on its frequencies (:func:`_frequencies`), then the *trailing* axes it makes, then the operand's other axes."""

    def rule(d, args):
        x = d(args[0])
        if not x:
            return None
        frequencies = _frequencies(_value(d, args[4]), _value(d, args[2])) if len(args) > 4 else None
        at = time_position(axis_names(x))
        return ((FREQUENCY, frequencies),) + tuple((name, None) for name in trailing) + x[:at] + x[at + 1 :]

    return rule


def _rfftfreq(d, args):
    """``rfftfreq(n, d)`` lies on the frequencies it computes (:func:`_frequencies`). Its values come from the backend's ``rfftfreq``, ``jnp.fft.rfftfreq`` under tvboptim, which rounds twice, so they may differ from this exactly rounded coordinate by one ulp."""
    return ((FREQUENCY, _frequencies(_value(d, args[0]), sp.Integer(1), _value(d, args[1])) if len(args) == 2 else None),)


def _end_to_end(labels: list):
    """The *labels* of several parts one after the other, or ``None`` where a part has none, a label would name two entries, or the parts name theirs by different types."""
    if not all(isinstance(part, np.ndarray) for part in labels):
        return None
    names = [name for part in labels for name in part.tolist()]
    return np.concatenate(labels) if len(set(names)) == len(names) and len(set(map(type, names))) == 1 else None


def _concatenated(d, args):
    """``concatenate(x, y, ..., axis)``: the parts joined along *axis*, 0 where no literal gives it, each other axis labelled as an elementwise combination labels it (:func:`merge_labels`). The joined axis takes the parts' labels end to end where every part has them and none repeats, and is not followed otherwise."""
    parts = [d(a) for a in args if not getattr(a, "is_Integer", False)]
    if not parts or any(p is None for p in parts) or len({axis_names(p) for p in parts}) > 1:
        return None
    joined = _axis_of(
        parts[0], next((a for a in args if getattr(a, "is_Integer", False)), sp.Integer(0)), "concatenate(x, ..., axis)"
    )
    return tuple(
        (name, _end_to_end([p[k][1] for p in parts]) if k == joined else merge_labels(name, [p[k][1] for p in parts]))
        for k, name in enumerate(axis_names(parts[0]))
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
            f"corrcoef(M): the operand lies on {list(axis_names(operand))}, where a matrix of two axes is correlated row by row. Select along the axis it should not have (`sel:`, or `squeeze(x, axis)` where it holds one entry), or give the observation read its own `dims:`."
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
        lambda labels: None if labels is None else Unlabelled(axis_size(labels)),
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
    n = axis_size(kernel[0][1]) if kernel and len(kernel) == 1 else None
    return _along(d(args[0]), sp.Integer(0), _slicing(signature, [None if n is None else n - 1]), signature)


def _scalar(d, args):
    return ()


def _raveled(d, args):
    """``ravel(x, name)`` lays every entry of *x* along one axis of that name, unlabelled; without a name its axis is unknown."""
    x = d(args[0])
    if x is None or len(args) < 2:
        return None
    sizes = [axis_size(labels) for _, labels in x]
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
        raise ValueError(f"{signature}: axis {args[1]} is out of range for the operand's {len(x)} axes {list(axis_names(x))}.")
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


ELEMENTWISE = frozenset({"clip", "round", "isclose", "where", "take_where"}) | {
    name
    for name, function in vars(np).items()
    if isinstance(function, np.ufunc) and function.signature is None and function.nout == 1
}
"""The functions that act entry by entry, NumPy's own of one result among them, so their axes are those of an elementwise combination of their operands."""


FLATTENED = {"ravel": None, "take": 2, "argmin": 1, "argmax": 1, "cumsum": 1}
"""The functions that number the entries of an array along all its axes in turn, with the number of arguments they do so at where one more names an axis."""

ORDER_FREE = {"sort", "sum", "mean", "median", "std", "var", "min", "max", "amin", "amax", "quantile", "percentile"}
"""The functions whose value does not depend on the order in which the entries of a flattened array are numbered."""


FIXED_AXIS = frozenset(
    {
        "window_mean",
        "complete_window_mean",
        "global_mean",
        "node_mean",
        "mode_sum",
        "mode_dot",
        "subsample",
        "convolve",
        "sampled_convolve",
        "strided_convolve",
        "concatenate",
        "corrcoef",
        "upper_triangle",
        "off_diagonal",
    }
)
"""The functions that act on axes of their operand fixed by position, which no argument names."""


def by_position(call, axes_of: Callable) -> bool:
    """Whether *call* reads its operand by position, so that its value depends on the order the operand's axes lie in: it acts on an axis fixed by position (:data:`FIXED_AXIS`), or is a spectrum of an operand without a ``time`` axis (:func:`time_position`), it numbers the entries in turn (:data:`FLATTENED`), or it takes an axis (:data:`AXIS_ARGUMENTS`) that is given as a number, or left out where axes remain in its value, read by *axes_of* (:func:`axes_reader`)."""
    name = call.func.__name__
    if name in FIXED_AXIS:
        return True
    if name in ("welch", "spectrogram"):
        return "time" not in axis_names(axes_of(call.args[0]) or ())
    if name not in FLATTENED and name not in AXIS_ARGUMENTS:
        return False
    at = FLATTENED.get(name, AXIS_ARGUMENTS.get(name))
    if at is None:
        return True
    if len(call.args) <= at:
        return name in FLATTENED or axes_of(call) != ()
    return bool(call.args[at].is_Integer)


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

    Numbers are scalars; indexing drops one leading axis per index; the array primitives follow :data:`_RULES`; a symbol or an array primitive the table does not know is unknown, as is any operand that is; any other operation, and an :data:`ELEMENTWISE` primitive, combines its operands elementwise (:func:`merge`, :func:`combines`). Every sub-expression is followed, each once and before the expression it is part of, also one whose enclosing call does not need its axes (a whole reduction, a function with no rule), so operands that label an axis differently are refused wherever they are combined elementwise (:func:`merge_labels`).
    """
    return axes_reader(env)(expr)


def axes_reader(env: Mapping[str, Axes | None], calls: Calls | None = None) -> Callable:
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
            return merge([d(pair.expr) for pair in node.args] + [d(pair.cond) for pair in node.args])
        if _called(node, calls):
            held = calls[node.func.__name__]([None if (a := d(arg)) is None else axis_names(a) for arg in node.args])
            return None if held is None else tuple((name, None) for name in held)
        if isinstance(node, sp.Function) and node.func.__name__ in _RULES:
            return _RULES[node.func.__name__](d, node.args)
        return merge([d(a) for a in node.args]) if combines(node) else None

    return d


def _called(node, calls: Calls) -> bool:
    """Whether *node* is a call to one of the functions *calls* gives the axes of, a name :data:`_RULES` follows excepted: the printer prints that name as its own operation whatever function goes by it, as ``subsample`` in the body of a function named ``subsample``."""
    name = node.func.__name__ if isinstance(node, sp.core.function.AppliedUndef) else None
    return name in calls and name not in _RULES


def combines(node, calls: Calls | None = None) -> bool:
    """Whether :func:`expression_axes` reads *node* as an elementwise combination of its arguments: an operation on arguments other than a symbol, an index and a ``Piecewise``, a function among them only where neither *calls* nor :data:`_RULES` has a rule for it and it is one SymPy defines or one of :data:`ELEMENTWISE`, since a function known by its name alone may move or drop an axis."""
    from tvbo.specify.equations.array_functions import ARRAY_FUNCTIONS

    if not node.args or isinstance(node, (sp.Symbol, sp.Indexed, sp.Piecewise)) or _called(node, calls or {}):
        return False
    if isinstance(node, sp.Function):
        name = node.func.__name__
        named_only = isinstance(node, sp.core.function.AppliedUndef) or name in ARRAY_FUNCTIONS or name in AXIS_ARGUMENTS
        return name not in _RULES and (name in ELEMENTWISE or not named_only)
    return True


def expression_dims(expr, env: Mapping[str, Dims | None], calls: Calls | None = None) -> Dims | None:
    """The axes *expr*'s value carries, given *env*, the axes of each symbol it reads (``()`` for a scalar), and *calls*, those a call to each function they name leaves, or ``None`` where they cannot be followed: the names of :func:`expression_axes` over unknown labels."""
    return dims_reader(env, calls)(expr)


def dims_reader(env: Mapping[str, Dims | None], calls: Calls | None = None) -> Callable:
    """:func:`expression_dims` over *env* and *calls* as a reader of any sub-expression, each followed once however often it is asked, as a printer asks of every operand it resolves an axis on."""
    d = axes_reader({k: None if v is None else tuple((name, None) for name in v) for k, v in env.items()}, calls)
    return lambda node: None if (axes := d(node)) is None else axis_names(axes)
