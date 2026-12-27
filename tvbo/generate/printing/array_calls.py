"""One handler for each array function whose call differs from its library's by more than the name.

Array-manipulation primitives are the ones SymPy cannot represent natively. Each is a handler `(printer, expr) -> code string` in `ARRAY_FUNCTION_PRINTERS`, shared by the NumPy and JAX printers so a new primitive is one dict entry rather than one per backend. A handler stays backend-agnostic by calling the printer's own rendering primitives — `_cat`, `_render_index`, `_slice_axis`, `_transpose`, `_reduce_axis`, `_shape` — which each printer implements for its own conventions: numpy and jax use Python's 0-based slicing, Julia 1-based and `end`-relative. Adding an operation is therefore one handler, plus one primitive override wherever a backend's syntax genuinely differs, and never the same string-building duplicated across printers.
"""

from sympy import Abs, Function, Indexed, S, Symbol, false, oo, sqrt, true
from sympy.logic.boolalg import Boolean
from sympy.printing.precedence import PRECEDENCE

from tvbo.specify.elaboration.axis_calls import MODULE_REDUCTIONS, NAME_ARGUMENTS, named_axis, time_position


def _afp_concatenate(p, expr):
    args = list(expr.args)
    if args and args[-1].is_integer:
        axis, arrays = int(args[-1]), args[:-1]
    else:
        axis, arrays = 0, args
    return p._cat([p._print(a) for a in arrays], axis)


def operand(p, x):
    """The array *x* as *p* prints it, in brackets where it binds looser than a call: a ``.shape`` or an index written after it would else belong to its last factor alone."""
    return p.parenthesize(x, PRECEDENCE["Func"], strict=True)


def _afp_window_mean(p, expr):
    return p._window_mean(operand(p, expr.args[0]), p._print(expr.args[1]))


def _afp_subsample(p, expr):
    """Strided slice of the leading (time) axis, taking the last sample of each stride.

    ``subsample(x, step)`` -> ``x[step - 1::step]``, ``subsample(x, start, step)`` -> ``x[start::step]``. A sample row is the state after its step, so the two-argument form keeps the samples at ``step, 2 step, ...`` steps into the series: the grid TVB's periodic monitors, tvboptim's ``SubSampling``, the streamed stride reducer and the period-end stamp of an observation all use. The three-argument form states another phase.
    """
    a = expr.args
    if len(a) >= 3:
        return p._render_index(a[0], [(a[1], None, a[2])])
    return p._render_index(a[0], [(a[1] - 1, None, a[1])])


def _afp_slice_axis(p, expr):
    """``slice_axis(x, axis, start, stop[, step])`` -> bounded slice of one axis (keeps ndim)."""
    a = expr.args
    step = a[4] if len(a) > 4 else None
    return p._slice_axis(
        operand(p, a[0]), _literal_axis(p, a[0], a[1], "slice_axis(x, axis, start, stop[, step])"), a[2], a[3], step
    )


def _afp_slice_from(p, expr):
    """``slice_from(x, axis, start)`` -> open-ended slice of one axis (to the end)."""
    a = expr.args
    return p._slice_from(operand(p, a[0]), _literal_axis(p, a[0], a[1], "slice_from(x, axis, start)"), a[2])


def _shape_of(p, x, axis, signature):
    """The length of *x* along *axis* as *p* prints it."""
    return p._shape(operand(p, x), _literal_axis(p, x, axis, signature))


def _afp_shape(p, expr):
    """``shape(x, axis)`` -> length of ``x`` along ``axis`` (for open-ended slices etc.)."""
    return _shape_of(p, expr.args[0], expr.args[1], "shape(x, axis)")


def _afp_positions(p, expr):
    """``positions(x, axis)`` -> ``0, 1, …, n - 1``, *n* the length of *x* along ``axis``."""
    x, axis = _afp_arity(expr, 2, "positions(x, axis)")
    return f"{p._afn('arange')}({_shape_of(p, x, axis, 'positions(x, axis)')})"


def _afp_ravel(p, expr):
    """``ravel(x[, name])`` -> every entry of *x* along one axis, in row-major order; the name only names that axis."""
    return f"{p._afn('ravel')}({p._print(expr.args[0])})"


def _afp_reduction(p, expr):
    """``name(x[, axis])``, a module reduction (:data:`tvbo.specify.elaboration.axis_calls.MODULE_REDUCTIONS`): an axis given by the name of one of the operand's axes is printed as its position, as :func:`_afp_axis` prints it (:func:`tvbo.specify.elaboration.axis_calls.named_axis`), and every other call as the printer's own function table prints it, any other name in the axis's place being a variable."""
    if (selection := _selection(expr.args[0])) is not None:
        return _of_selection(p, expr, *selection)
    if named_axis(expr, p._operand_dims) is None:
        return p._named_call(expr)
    name = expr.func.__name__
    return _afp_axis(name, 1, f"{name}(x[, axis])")(p, expr)


_NEUTRAL = {"sum": S.Zero, "prod": S.One, "min": oo, "max": -oo, "any": false, "all": true}
"""What an entry a mask leaves out counts as in each reduction but the mean, whose count of entries the mask changes too. The extremum of nothing is thereby infinite, which no reader takes for a value."""


def _selection(x):
    """``(x, mask)`` of a selection, ``take_where(x, mask)`` or the ``x[mask]`` SymPy's own parser reads where the text is no Python expression; ``None`` where *x* is none."""
    if getattr(x.func, "__name__", None) == "take_where":
        return x.args
    if isinstance(x, Indexed) and len(x.indices) == 1 and _is_condition(x.indices[0]):
        return x.base.label, x.indices[0]
    return None


def _is_condition(x) -> bool:
    """Whether *x* is a truth value by its form; a bare symbol, which SymPy counts as one too, is not."""
    return isinstance(x, Boolean) and not x.is_Symbol


def _of_selection(p, expr, x, mask):
    """A reduction of the entries of *x* that *mask* keeps, over every entry of *x*, those *mask* leaves out standing as :data:`_NEUTRAL`, and a mean by the module's own ``where=``."""
    name, rest = expr.func.__name__, expr.args[1:]
    if name == "mean":
        return f"{p._print(expr.func(x, *rest)).removesuffix(')')}, where={p._print(mask)})"
    return p._print(expr.func(Function("where")(mask, x, _NEUTRAL[name]), *rest))


def _afp_norm(p, expr):
    """``norm(x[, axis])`` -> ``sqrt(sum(abs(x)**2[, axis]))``, over the entries a selection keeps."""
    x, *rest = _afp_arity(expr, range(1, 3), "norm(x[, axis])")
    x, *mask = _selection(x) or (x,)
    squares = Function("take_where")(Abs(x) ** 2, *mask) if mask else Abs(x) ** 2
    return p._print(sqrt(Function("sum")(squares, *rest)))


def _afp_where(p, expr):
    """``where(c, a, b)`` -> ``_where3``."""
    return p._where3(*map(p._print, _afp_arity(expr, 3, "where(condition, a, b)")))


def _afp_selected(p, expr):
    """A selection no reduction reads, which has no shape to write."""
    raise ValueError(
        f"`{expr.args[0]}` is selected by `{expr.args[1]}` outside a reduction, and how many entries that keeps depends on the data."
    )


def _afp_diag(p, expr):
    """``diag(M)`` -> ``_diag``. An operand whose axes are known (:func:`tvbo.specify.elaboration.axis_rules.expression_dims`) and are fewer than two is refused by name, since ``diag`` takes a diagonal and builds no matrix from a vector."""
    (m,) = _afp_arity(expr, 1, "diag(M)")
    known = p._operand_dims(m)
    if known is not None and len(known) < 2:
        raise ValueError(
            f"diag(M): `{m}` carries the axes {list(known)}, fewer than the two whose main diagonal `diag` takes; it builds no matrix from a vector."
        )
    return p._diag(p._print(m))


def _afp_global_mean(p, expr):
    return p._reduce_axis("mean", p._print(expr.args[0]), -2, keepdims=True)


def _afp_node_mean(p, expr):
    """``node_mean(X)`` -> the mean over axis 2, the node axis of an observation series in both the `[time, variable, node, mode]` and the mode-free `[time, variable, node]` layout, kept at width one."""
    return p._reduce_axis("mean", p._print(expr.args[0]), 2, keepdims=True)


def _afp_transpose(p, expr):
    """``transpose(X)`` -> *X* with its axes reversed; an operand that binds looser than a call (a product, a power) is parenthesised, since ``.T`` would bind to its last factor alone."""
    return p._transpose(operand(p, expr.args[0]))


def _afp_broadcast_axes(p, expr):
    """``broadcast_axes(x, held, to)`` (:func:`tvbo.specify.elaboration.axis_pairing.broadcast_by_name`) -> *x*, whose axes are named *held*, with its axes moved into the order *to* names them and a length-one axis added for each it lacks."""
    x, held, to = _afp_arity(expr, 3, "broadcast_axes(x, held, to)")
    held, to = [str(name) for name in held], [str(name) for name in to]
    order = tuple(held.index(name) for name in to if name in held)
    printed = p._print(x)
    if order != tuple(range(len(held))):
        printed = f"{p._afn('transpose')}({printed}, {order})"
    added = tuple(at for at, name in enumerate(to) if name not in held)
    return f"{p._afn('expand_dims')}({printed}, {added})" if added else printed


def _afp_mode_dot(p, expr):
    """Contract X's mode axis with matrix M (TVB's ``numpy.dot(xi, A_ik)``)."""
    return p._mat_dot(p._print(expr.args[0]), p._print(expr.args[1]))


def _afp_mode_sum(p, expr):
    """Sum over the mode axis, broadcasting back (TVB's ``coupling[0].sum(axis=1)[:, None]``)."""
    return p._reduce_axis("sum", p._print(expr.args[0]), -1, keepdims=True)


def _afp_arity(expr, n, signature):
    """Check a primitive's argument count, *n*, or a ``range`` of counts where trailing arguments are optional.

    Indexing ``expr.args`` blind raises a bare ``IndexError: tuple index out of range`` from inside the printer, naming neither the primitive nor the step that wrote it.
    """
    counts = range(n, n + 1) if isinstance(n, int) else n
    if len(expr.args) not in counts:
        expected = n if isinstance(n, int) else f"{counts.start} to {counts.stop - 1}"
        raise ValueError(f"{signature} expects {expected} argument(s), got {len(expr.args)}.")
    return expr.args


def _literal_axis(p, operand, axis, signature, name="axis"):
    """*axis* as an ``int``: an integer literal, or the name of one of *operand*'s axes where the printer *p* knows them (:func:`tvbo.specify.elaboration.axis_calls.resolve_axis`).

    An array axis is fixed when the code is compiled. With no *operand* the argument is a plain offset (a diagonal's ``k``) that only a literal can give.
    """
    from tvbo.specify.elaboration.axis_calls import resolve_axis

    if operand is None and not getattr(axis, "is_Integer", False):
        raise ValueError(f"{signature}: {name} must be an integer literal, got {axis!r}.")
    known = p._operand_dims(operand) if isinstance(axis, Symbol) else None
    return resolve_axis(axis, known, signature, name)


def _afp_forward(primitive, arity, signature, attached=False):
    """Build the handler for a primitive that prints its *arity* arguments and hands them to the printer method *primitive*.

    What the operation means is documented on that method, which is also what a backend overrides; *signature* names the call in the arity error. A method that writes a ``.shape`` or an index after an argument has them *attached* (:func:`_operand`).
    """

    def handler(p, expr):
        args = _afp_arity(expr, arity, signature)
        return getattr(p, primitive)(*(operand(p, arg) if attached else p._print(arg) for arg in args))

    handler.__name__ = f"_afp_{signature.split('(')[0]}"
    handler.__doc__ = f"``{signature}`` -> ``{primitive}``."
    return handler


def _afp_sum_axis(p, expr):
    """``sum_axis(x, axis)`` -> reduce a single axis (e.g. the numerator of an axis-1 masked mean). ``axis`` is an integer literal or, where ``x``'s axes are known, the name of one of them (:func:`_literal_axis`)."""
    axis = _literal_axis(p, expr.args[0], expr.args[1], "sum_axis(x, axis)")
    return p._reduce_axis("sum", p._print(expr.args[0]), axis)


def _afp_rankdata(p, expr):
    """``rankdata(x, axis)`` -> average-tie ranks of ``x`` along ``axis``, an integer literal or an axis name as for ``sum_axis``."""
    args = _afp_arity(expr, 2, "rankdata(x, axis)")
    return p._rankdata(p._print(args[0]), _literal_axis(p, args[0], args[1], "rankdata(x, axis)"))


def _afp_upper_triangle(p, expr):
    """``upper_triangle(M, k)`` -> the entries of ``M`` on and above its ``k``-th diagonal; ``k`` must be an integer literal, since it fixes which entries the compiled code gathers."""
    signature = "upper_triangle(M, k)"
    args = _afp_arity(expr, 2, signature)
    return p._upper_triangle(p._print(args[0]), _literal_axis(p, None, args[1], signature, "k"))


def _flag(arg, signature, name, meaning):
    """*arg* as the ``bool`` its literal 0 or 1 stands for, which decides the code that is emitted; anything else is refused, naming *meaning*."""
    if not (getattr(arg, "is_Integer", False) and int(arg) in (0, 1)):
        raise ValueError(f"{signature}: {name} must be {meaning}, got {arg!r}.")
    return bool(int(arg))


SCALINGS = ("density", "spectrum")
"""How ``welch`` and ``spectrogram`` scale a segment's power, as scipy's ``scaling`` does: per unit frequency (``density``, the default), or as power (``spectrum``)."""


SPECTRAL_SIGNATURE = "{}(x, window, fs, noverlap, nfft, detrend[, scaling])"
"""The call ``welch`` and ``spectrogram`` take, as their errors name it."""


def _afp_spectral(primitive):
    """Build the handler for ``welch`` or ``spectrogram``, ``(x, window, fs, noverlap, nfft, detrend[, scaling])`` over the axis named ``time``, the leading one where none is (:func:`tvbo.specify.elaboration.axis_calls.time_position`), which is moved to the front and handed to the printer method of the same name; ``detrend`` must be the literal 0 or 1, and ``scaling`` one of :data:`SCALINGS`, quoted, ``'density'`` where it is left out."""
    signature = SPECTRAL_SIGNATURE.format(primitive)
    at = NAME_ARGUMENTS[primitive]

    def handler(p, expr):
        args = _afp_arity(expr, range(at, at + 2), signature)
        detrend = _flag(args[5], signature, "detrend", "0 (none) or 1 (remove each segment's mean)")
        scaling = SCALINGS[0] if len(args) == at else str(args[at]) if isinstance(args[at], Symbol) else None
        if scaling not in SCALINGS:
            raise ValueError(f"{signature}: scaling must be 'density' or 'spectrum', quoted, got {args[at]}.")
        x, *rest = map(p._print, args[:5])
        if at_time := time_position(p._operand_dims(args[0])):
            x = f"{p._afn('moveaxis')}({x}, {at_time}, 0)"
        return getattr(p, f"_{primitive}")(x, *rest, detrend=detrend, scaling=scaling)

    handler.__name__ = f"_afp_{primitive}"
    handler.__doc__ = f"``{signature}`` -> ``_{primitive}``."
    return handler


def _afp_histogram(p, expr):
    """``histogram(x, n_bins, lower, upper, density)`` -> ``_histogram``; ``density`` must be the literal 0 or 1."""
    signature = "histogram(x, n_bins, lower, upper, density)"
    args = _afp_arity(expr, 5, signature)
    density = _flag(args[4], signature, "density", "0 (counts) or 1 (counts over their sum and the bin width)")
    return p._histogram(*map(p._print, args[:4]), density=density)


def _afp_axis(name, n_required, signature):
    """Build the handler for the module function *name*, which takes *n_required* arguments and then optional ones up to its axis, at the position :data:`tvbo.specify.elaboration.axis_calls.AXIS_ARGUMENTS` gives, every argument in numpy's positional order.

    The axis is an integer literal or an axis name (:func:`_literal_axis`), printed as its position.
    """
    from tvbo.specify.elaboration.axis_calls import AXIS_ARGUMENTS

    at = AXIS_ARGUMENTS[name]

    def handler(p, expr):
        args = _afp_arity(expr, range(n_required, at + 2), signature)
        printed = [str(_literal_axis(p, args[0], a, signature)) if i == at else p._print(a) for i, a in enumerate(args)]
        return f"{p._afn(name)}({', '.join(printed)})"

    handler.__name__ = f"_afp_{name}"
    handler.__doc__ = f"``{signature}`` -> ``{name}``, its axis resolved."
    return handler


def _afp_predicate(name):
    """Build the handler for a truth-valued primitive, printed as the module function of the same name with its arguments in order. It is printed here rather than through the module's name table because a name in that table is reparsed as a plain function, which can no longer stand as a ``Piecewise`` condition."""

    def handler(p, expr):
        return f"{p._afn(name)}({', '.join(map(p._print, expr.args))})"

    handler.__name__ = f"_afp_{name}"
    handler.__doc__ = f"``{name}(...)`` -> ``{name}``."
    return handler


_WINDOWS = {"hann": ("_hann", 1), "boxcar": ("_boxcar", 1), "tukey": ("_tukey", 2)}
"""The windows ``get_window`` names, each as the printer method that builds it and the number of arguments that method takes."""


def _afp_get_window(p, expr):
    """``get_window('name', n[, param])`` -> the printer method :data:`_WINDOWS` names. The name is fixed when the code is generated; it is written quoted, since ``hann`` and ``tukey`` unquoted are the primitives themselves."""
    signature = "get_window('name', n[, param])"
    args = expr.args
    name = str(args[0]) if args and isinstance(args[0], Symbol) else None
    if name not in _WINDOWS:
        raise ValueError(
            f"{signature}: the name must be one of {sorted(_WINDOWS)}, quoted, got {args[0] if args else None!r}."
        )
    method, arity = _WINDOWS[name]
    if len(args) - 1 != arity:
        raise ValueError(f"{signature}: the {name!r} window takes {arity} argument(s) after its name, got {len(args) - 1}.")
    return getattr(p, method)(*map(p._print, args[1:]))


def _afp_normalize(p, expr):
    """``normalize(M, axis)`` -> ``M`` divided by its sum along ``axis`` (column-normalised in-strength when axis=0). ``axis`` is an integer literal or an axis name, as for ``sum_axis``."""
    args = _afp_arity(expr, 2, "normalize(M, axis)")
    axis = _literal_axis(p, args[0], args[1], "normalize(M, axis)")
    return p._normalize(p._print(args[0]), axis)


def _afp_sample(distribution, n_params):
    """Build the handler for one distribution's sampler.

    ``sample_<d>(key, <n_params params>, *shape)``. The PRNG state leads because JAX is functionally pure — there is no ambient RNG a rendered expression could reach — so every backend receives the state explicitly and derives the same sub-streams. The trailing arguments are the sample shape.
    """

    def handler(p, expr):
        args = expr.args
        if len(args) < 2 + n_params:
            raise ValueError(
                f"sample_{distribution}(key, substream, ...) expects a key, a substream "
                f"index and {n_params} distribution parameter(s), got {len(args)} "
                f"argument(s)."
            )
        key = p._print(args[0])
        substream = p._print(args[1])
        params = [p._print(a) for a in args[2 : 2 + n_params]]
        shape = [p._print(a) for a in args[2 + n_params :]]
        return p._sample(distribution, key, substream, params, shape)

    handler.__name__ = f"_afp_sample_{distribution}"
    handler.__doc__ = f"``sample_{distribution}(key, ...)`` -> a draw from {distribution}."
    return handler


ARRAY_FUNCTION_PRINTERS = {
    "concatenate": _afp_concatenate,
    "window_mean": _afp_window_mean,
    "complete_window_mean": _afp_forward("_complete_window_mean", 2, "complete_window_mean(X, w)"),
    "subsample": _afp_subsample,
    "slice_axis": _afp_slice_axis,
    "slice_from": _afp_slice_from,
    "shape": _afp_shape,
    "positions": _afp_positions,
    "ravel": _afp_ravel,
    **dict.fromkeys(MODULE_REDUCTIONS, _afp_reduction),
    "norm": _afp_norm,
    "where": _afp_where,
    "take_where": _afp_selected,
    "global_mean": _afp_global_mean,
    "node_mean": _afp_node_mean,
    "transpose": _afp_transpose,
    "broadcast_axes": _afp_broadcast_axes,
    "mode_dot": _afp_mode_dot,
    "mode_sum": _afp_mode_sum,
    "outer": _afp_forward("_outer", 2, "outer(a, b)"),
    "diag": _afp_diag,
    "zero_diagonal": _afp_forward("_zero_diagonal", 1, "zero_diagonal(M)"),
    "matmul": _afp_forward("_matmul", 2, "matmul(A, B)"),
    "strided_convolve": _afp_forward("_strided_convolve", 3, "strided_convolve(X, k, s)", attached=True),
    "sampled_convolve": _afp_forward("_sampled_convolve", 3, "sampled_convolve(X, k, s)", attached=True),
    "convolve": _afp_forward("_convolve", 2, "convolve(x, k)"),
    "take": _afp_forward("_gather", 2, "take(x, idx)"),
    "scatter_sum": _afp_forward("_scatter_sum", 3, "scatter_sum(values, index, size)"),
    "sum_axis": _afp_sum_axis,
    "pearson": _afp_forward("_pearson", 2, "pearson(x, y)"),
    "spearman": _afp_forward("_spearman", 3, "spearman(x, y, mask)"),
    "upper_triangle": _afp_upper_triangle,
    # Graph-construction primitives (Procedural GraphGenerator DAG).
    "grid_positions": _afp_forward("_grid_positions", 4, "grid_positions(nx, ny, x_extent, y_extent)"),
    "pairwise_distance": _afp_forward("_pairwise_distance", 1, "pairwise_distance(pos)"),
    "fill_diagonal": _afp_forward("_fill_diagonal", 2, "fill_diagonal(M, value)"),
    "gaussian_pdf": _afp_forward("_gaussian_pdf", 3, "gaussian_pdf(pos, mean, cov)"),
    "normalize": _afp_normalize,
    "minmax_rescale": _afp_forward("_minmax_rescale", 3, "minmax_rescale(x, lo, hi)"),
    "eigvals": _afp_forward("_eigvals", 1, "eigvals(M)"),
    "pinv": _afp_forward("_pinv", 2, "pinv(M, rtol)"),
    "rankdata": _afp_rankdata,
    "hann": _afp_forward("_hann", 1, "hann(n)"),
    "rfftfreq": _afp_forward("_rfftfreq", 2, "rfftfreq(n, d)"),
    "welch": _afp_spectral("welch"),
    "spectrogram": _afp_spectral("spectrogram"),
    "histogram": _afp_histogram,
    "tukey": _afp_forward("_tukey", 2, "tukey(n, alpha)"),
    "get_window": _afp_get_window,
    "corrcoef": _afp_forward("_corrcoef", 1, "corrcoef(M)"),
    "off_diagonal": _afp_forward("_off_diagonal", 1, "off_diagonal(M)"),
    "median": _afp_axis("median", 1, "median(x[, axis])"),
    "percentile": _afp_axis("percentile", 2, "percentile(x, q[, axis])"),
    "nanmean": _afp_axis("nanmean", 1, "nanmean(x[, axis])"),
    "nanmedian": _afp_axis("nanmedian", 1, "nanmedian(x[, axis])"),
    "sort": _afp_axis("sort", 1, "sort(x[, axis])"),
    "cumsum": _afp_axis("cumsum", 1, "cumsum(x[, axis])"),
    "argmax": _afp_axis("argmax", 1, "argmax(x[, axis])"),
    "argmin": _afp_axis("argmin", 1, "argmin(x[, axis])"),
    "squeeze": _afp_axis("squeeze", 1, "squeeze(x[, axis])"),
    "diff": _afp_axis("diff", 1, "diff(x[, n[, axis]])"),
    "isclose": _afp_predicate("isclose"),
    "isfinite": _afp_predicate("isfinite"),
    "sample_normal": _afp_sample("normal", 2),
    "sample_uniform": _afp_sample("uniform", 2),
    "sample_lognormal": _afp_sample("lognormal", 2),
    "sample_beta": _afp_sample("beta", 2),
    "sample_exponential": _afp_sample("exponential", 1),
}
