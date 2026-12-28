"""The array functions an equation may call, each with the SymPy function it becomes.

`ARRAY_FUNCTIONS` is the single source of truth for parsing. Each entry is an undefined SymPy `Function` — that is what makes `mean(x)` parse as a call rather than being split by implicit multiplication into `m*e*a*n*(x)`. The names are lowercase to keep them distinct from SymPy's own symbolic `Sum` and `Product`, which need explicit index variables where these reduce over whole arrays, numpy-style. Printer mappings live in `tvbo.generate.printing.code`.

**Every argument is positional.** SymPy's parser forwards `f(x, axis=0)` into `Basic`'s options and raises `ValueError: Unknown options`, so a primitive can never carry a keyword. Anything that would be one — a metric, an axis, a target range, a distribution, a seed — is a schema field on the DAG step and is lowered into a positional argument, which is why the `Procedural` graph-generator DAG is typed rather than free-form.

The registry covers array manipulation with Python-specific semantics (`window_mean`, `subsample`), structural slice and shape ops so a pipeline that selects a variable of interest, trims a transient or downsamples is authored as declarative equations rather than `source_code`, general ops for per-timestep detectors and permutation-significance tests (`take`, `scatter_sum`, `sum_axis`, `pearson`, `spearman`), order statistics and element-wise tests (`median`, `percentile`, `sort`, `argmax`, `isclose`, …), the spectra and windows a study's signal analysis is declared with (`welch`, `spectrogram`, `histogram`, `hann`, `tukey`, `get_window`), the graph-construction primitives a `Procedural` GraphGenerator lowers to, and the distribution samplers.

A sampler takes its PRNG state as the **first** argument, because JAX is functionally pure and a key cannot be threaded implicitly through a rendered expression; the trailing arguments are the sample shape. Draws are *not* bit-identical across backends — numpy's PCG64 is not jax's Threefry.
"""

from sympy import Function, Piecewise
from sympy.core.function import UndefinedFunction
from sympy.logic.boolalg import Boolean
from sympy.printing.precedence import PRECEDENCE


class Mean(Function):
    """Mean over indexed expression: Mean(f(x[i]), (i, 0, N-1)).

    Mathematical notation for averaging over a dimension. Translates to jnp.mean(jax.vmap(...)) or jnp.mean(...) depending on the inner function.

    Example:
        Mean(1 - correlation(x[i], y[i]), (i, 0, N-1))
        -> jnp.mean(jax.vmap(lambda x, y: 1 - correlation(x, y))(x, y))
    """

    @classmethod
    def eval(cls, *args):
        """Suppress automatic simplification so the symbol survives to codegen.

        SymPy calls this classmethod when a `Mean(...)` is constructed. Returning `None` signals that no closed-form evaluation should be performed, keeping the expression as an unevaluated `Mean` node that the code printers in [`tvbo.generate.printing.code`](../../generate/printing/code.qmd) translate into the backend's mean/reduction call.

        Args:
            *args: The positional arguments the `Mean` was called with (the inner expression and index limit tuple). Left unused.

        Returns:
            Always `None`, leaving the `Mean` application unevaluated.
        """
        return None


def _latex_base(text, exp):
    """*text* as LaTeX, in brackets under the exponent *exp* SymPy hands a function it raises to a power."""
    return text if exp is None else rf"\left({text}\right)^{{{exp}}}"


def _typeset(name, write):
    """The array function *name* with the notation of linear algebra in LaTeX: ``write(p, *args)`` gives it for the printer *p*, where SymPy would write a call."""
    latex = lambda self, p, exp=None: _latex_base(write(p, *self.args), exp)  # noqa: E731
    return UndefinedFunction(name, __dict__={"_latex": latex, "is_commutative": True})


def _bracketed(p, arg, level, product=None):
    """*arg* printed by *p* in brackets where it binds looser than *level* or is a matrix or outer product other than *product*, which SymPy takes for an atom."""
    if getattr(arg.func, "__name__", None) in {"matmul", "outer"} - {product}:
        return rf"\left({p._print(arg)}\right)"
    return p.parenthesize(arg, PRECEDENCE[level])


def _subscripted(p, x, index):
    """*x* printed by *p* with the subscript *index*, in brackets unless it is a single term."""
    return rf"{{{p.parenthesize(x, PRECEDENCE['Atom'], strict=True)}}}_{{{index}}}"


def _slice(p, x, axis, start, stop=None, step=None):
    """A slice as the subscript it is written as, ``x_{:, 1:3}``, its axis counted by the colons before it or, where it is a name, given by it."""
    bounds = ":".join(
        "" if bound is None else p._print(bound) for bound in ((start, stop) if step is None else (start, stop, step))
    )
    before = ":, " * int(axis) if axis.is_Integer and axis >= 0 else f"{p._print(axis)}="
    return _subscripted(p, x, before + bounds)


def _predicate(name):
    """An array function whose value is a truth value, so it can stand as a ``Piecewise`` condition and combine with ``&``, ``|`` and ``~``: ``Piecewise((0, isclose(a, b, rtol)), (1, True))``. SymPy asks a condition for the set it holds on when one ``Piecewise`` stands in the condition of another, and is told by ``NotImplementedError`` that the function has none it could state."""

    def _eval_as_set(self):
        raise NotImplementedError(f"{name} states no set of values it holds on")

    return type(name, (Function, Boolean), {"_eval_as_set": _eval_as_set})


ARRAY_FUNCTIONS = {
    "sum": Function("sum"),
    "mean": Function("mean"),
    "std": Function("std"),
    "var": Function("var"),
    "max": Function("max"),
    "min": Function("min"),
    "abs": Function("abs"),
    "prod": Function("prod"),
    "concatenate": Function("concatenate"),
    # Python-specific semantics; the printers expand these to the right JAX / NumPy call.
    "window_mean": Function("window_mean"),  # window_mean(X, w) → jnp.mean(X.reshape(-1, w, *X.shape[1:]), axis=1)
    "complete_window_mean": Function(
        "complete_window_mean"
    ),  # complete_window_mean(X, w) → the mean of each complete window of w samples from the first, a trailing partial window dropped
    "subsample": Function("subsample"),  # subsample(X, step[, start]) → X[start::step]
    # Structural slice/shape ops.
    "slice_axis": _typeset(
        "slice_axis", _slice
    ),  # slice_axis(X, axis, start, stop[, step]) → bounded slice of one axis (keeps ndim)
    "slice_from": _typeset(
        "slice_from", _slice
    ),  # slice_from(X, axis, start)               → open-ended slice of one axis (to the end)
    "shape": Function("shape"),  # shape(X, axis)                           → length of X along axis
    "global_mean": Function("global_mean"),  # global_mean(X) → jnp.mean(X, axis=-2, keepdims=True)
    "node_mean": Function("node_mean"),  # node_mean(X) → mean over the node axis (2) of X, keepdims
    "transpose": _typeset(
        "transpose", lambda p, x: rf"{_bracketed(p, x, 'Pow')}^{{\top}}"
    ),  # transpose(X) → X.T, as which it may be written
    "mode_dot": Function("mode_dot"),  # mode_dot(X, M) → X·M contracted over the mode axis ({np,jnp}.dot)
    "mode_sum": Function(
        "mode_sum"
    ),  # mode_sum(X) → sum over the mode axis, keepdims ({np,jnp}.sum(X, axis=-1, keepdims=True))
    # Linear-algebra ops (e.g. streaming co-moment reducers, projections).
    "outer": _typeset(
        "outer", lambda p, a, b: rf"{_bracketed(p, a, 'Mul', 'outer')} \otimes {_bracketed(p, b, 'Mul', 'outer')}"
    ),  # outer(a, b) → rank-1 outer product a_i b_j
    "diag": Function("diag"),  # diag(M) → the main diagonal of the trailing two axes of M, its leading axes kept
    "zero_diagonal": Function("zero_diagonal"),  # zero_diagonal(M) → M with its main diagonal set to 0
    "matmul": _typeset(
        "matmul", lambda p, a, b: rf"{_bracketed(p, a, 'Mul', 'matmul')} \cdot {_bracketed(p, b, 'Mul', 'matmul')}"
    ),  # matmul(A, B) → ordinary matrix product A @ B, as which it may be written
    "norm": _typeset(
        "norm", lambda p, x, *axis: rf"\left\lVert {p._print(x)}\right\rVert" + "".join(f"_{{{p._print(a)}}}" for a in axis)
    ),  # norm(x[, axis]) → Euclidean length of x, sqrt(sum(abs(x)**2))
    # A choice by a condition, entry by entry, and the entries a condition keeps.
    "where": _typeset(
        "where", lambda p, c, a, b: p._print(Piecewise((a, c), (b, True)))
    ),  # where(c, a, b) → a where c holds, else b
    "take_where": _typeset(
        "take_where", lambda p, x, mask: _subscripted(p, x, p._print(mask))
    ),  # take_where(x, mask) → x[mask], as which it is written; only a reduction in SELECTING reads it
    "strided_convolve": Function(
        "strided_convolve"
    ),  # strided_convolve(X, k, s) → 'valid' conv of X⊛k evaluated only at the [s::s] output indices (fuses convolve+subsample; no full FFT)
    "sampled_convolve": Function(
        "sampled_convolve"
    ),  # sampled_convolve(X, k, s) → the samples of strided_convolve, on the route (direct or FFT) the printer's backend takes
    "convolve": Function(
        "convolve"
    ),  # convolve(x, k) → 'valid' convolution of every column of x along its leading axis with k, always by FFT (scipy.signal.fftconvolve)
    # A 2-D gather, a single-axis reduction, and Pearson correlation.
    "take": Function("take"),  # take(x, idx) → gather x by an int index array (result has idx.shape)
    "scatter_sum": Function(
        "scatter_sum"
    ),  # scatter_sum(values, index, size) → size slots, each the sum of the values whose index names it (np.add.at)
    "arange": Function("arange"),  # arange(n) → 0, 1, …, n - 1
    "positions": Function("positions"),  # positions(x, axis) → 0, 1, …, n - 1 along one axis of x, on that axis
    "sum_axis": Function("sum_axis"),  # sum_axis(x, axis) → reduce one axis ({np,jnp}.sum(x, axis=..))
    "pearson": Function(
        "pearson"
    ),  # pearson(x, y) → Pearson r of two FLAT/1-D operands (reduces all elements; the per-step node-collapsing corr — NOT a columnwise 2-D corr, and distinct from the loss-helper `correlation`)
    "spearman": Function(
        "spearman"
    ),  # spearman(x, y, mask) → Spearman's rho of the entries where mask is nonzero, ties averaged (scipy.stats.spearmanr of those entries)
    "upper_triangle": Function(
        "upper_triangle"
    ),  # upper_triangle(M, k) → entries on and above M's k-th diagonal, flat and row by row (M[triu_indices(n, k, m)]); k=1 is the off-diagonal half a Pearson FC agreement compares
    "clip": Function("clip"),  # clip(x, lo, hi) → bound x to [lo, hi] ({np,jnp}.clip); e.g. clip(cos_sim, -1, 1) before acos
    "interp": Function(
        "interp"
    ),  # interp(x, xp, fp) → piecewise-linear interpolation of fp(xp) at x, ends held ({np,jnp}.interp)
    "rankdata": Function(
        "rankdata"
    ),  # rankdata(x, axis) → 1-based ranks along axis, ties averaged (scipy.stats.rankdata, method='average')
    "pinv": Function("pinv"),  # pinv(M, rtol) → Moore-Penrose pseudo-inverse, singular values ≤ rtol·max treated as zero
    "hann": Function("hann"),  # hann(n) → periodic Hann window of n samples (scipy.signal.get_window('hann', n))
    "ravel": Function("ravel"),  # ravel(x, name) → every entry of x along one axis of that name
    "rfftfreq": Function("rfftfreq"),  # rfftfreq(n, d) → frequencies of a length-n real FFT at sample spacing d
    "welch": Function(
        "welch"
    ),  # welch(x, window, fs, noverlap, nfft, detrend[, scaling]) → one-sided Welch PSD along the leading axis, or its power with 'spectrum' (scipy.signal.welch)
    "any": Function("any"),  # any(x) → True if any element is truthy ({np,jnp}.any); e.g. any(p_div <= sig)
    "all": Function("all"),  # all(x) → True if every element is truthy ({np,jnp}.all)
    # Order statistics and one-axis operations, each with numpy's positional arguments and defaults; an axis is an integer literal or an axis name.
    "median": Function("median"),  # median(x[, axis]) → {np,jnp}.median
    "percentile": Function(
        "percentile"
    ),  # percentile(x, q[, axis]) → q-th percentile, linear interpolation ({np,jnp}.percentile)
    "nanmean": Function("nanmean"),  # nanmean(x[, axis]) → mean of the entries that are not NaN
    "nanmedian": Function("nanmedian"),  # nanmedian(x[, axis]) → median of the entries that are not NaN
    "cumsum": Function("cumsum"),  # cumsum(x[, axis]) → running sum along axis; without one, of the flattened array
    "sort": Function("sort"),  # sort(x[, axis]) → x sorted ascending along axis, the last by default
    "argmax": Function(
        "argmax"
    ),  # argmax(x[, axis]) → index of the largest entry, the first of a tie; without an axis, of the flattened array
    "argmin": Function(
        "argmin"
    ),  # argmin(x[, axis]) → index of the smallest entry, the first of a tie; without an axis, of the flattened array
    "squeeze": Function("squeeze"),  # squeeze(x[, axis]) → x without the named length-1 axis, or without every length-1 axis
    "diff": Function(
        "diff"
    ),  # diff(x[, n[, axis]]) → n-th difference along axis, n 1 and the last axis by default ({np,jnp}.diff)
    # Element-wise tests and transforms.
    "round": Function("round"),  # round(x[, decimals]) → rounded half to even ({np,jnp}.round)
    "isclose": _predicate(
        "isclose"
    ),  # isclose(a, b[, rtol[, atol]]) → |a - b| <= atol + rtol |b|, rtol 1e-5 and atol 1e-8 by default
    "isfinite": _predicate("isfinite"),  # isfinite(x) → True where x is neither NaN nor infinite
    "log10": Function("log10"),  # log10(x) → base-10 logarithm
    # Matrix parts.
    "corrcoef": Function(
        "corrcoef"
    ),  # corrcoef(M) → Pearson correlation between the ROWS of M ({np,jnp}.corrcoef); the FC of a time-by-node series is corrcoef(transpose(x))
    "off_diagonal": Function(
        "off_diagonal"
    ),  # off_diagonal(M) → the entries of square M off its main diagonal, flat and row by row (M[~eye(n)])
    # Spectra and windows.
    "histogram": Function(
        "histogram"
    ),  # histogram(x, n_bins, lower, upper, density) → counts (or density) in n_bins equal bins on [lower, upper] ({np,jnp}.histogram), traceable
    "spectrogram": Function(
        "spectrogram"
    ),  # spectrogram(x, window, fs, noverlap, nfft, detrend[, scaling]) → one-sided density of each segment along the leading axis, or its power with 'spectrum' (scipy.signal.spectrogram)
    "tukey": Function(
        "tukey"
    ),  # tukey(n, alpha) → periodic Tukey window of n samples (scipy.signal.windows.tukey(n, alpha, sym=False))
    "get_window": Function(
        "get_window"
    ),  # get_window('name', n[, param]) → the periodic window scipy.signal.get_window names: 'hann', 'boxcar' or 'tukey'
    # Graph-construction primitives: the vocabulary a `Procedural` GraphGenerator's DAG lowers to.
    "grid_positions": Function(
        "grid_positions"
    ),  # grid_positions(nx, ny, x_extent, y_extent) → [nx*ny, 2] regular-lattice node coordinates, x-major
    "pairwise_distance": Function(
        "pairwise_distance"
    ),  # pairwise_distance(pos) → [n,n] euclidean distances between rows of pos
    "fill_diagonal": Function(
        "fill_diagonal"
    ),  # fill_diagonal(M, v) → M with its main diagonal set to v (v=inf suppresses self-connections)
    "gaussian_pdf": Function(
        "gaussian_pdf"
    ),  # gaussian_pdf(pos, mean, cov) → isotropic multivariate-normal density at each row of pos
    "normalize": Function("normalize"),  # normalize(M, axis) → M divided by its sum along `axis` (axis must be a literal int)
    "minmax_rescale": Function(
        "minmax_rescale"
    ),  # minmax_rescale(x, lo, hi) → x affinely rescaled from its own min/max onto [lo, hi]
    "eigvals": Function("eigvals"),  # eigvals(M) → eigenvalues of M (e.g. spectral-radius rescaling)
    # One head per distribution; each backend's printer supplies the matching sampler.
    "sample_normal": Function("sample_normal"),  # sample_normal(key, mean, std, *shape)
    "sample_uniform": Function("sample_uniform"),  # sample_uniform(key, lo, hi, *shape)
    "sample_lognormal": Function("sample_lognormal"),  # sample_lognormal(key, mu, sigma, *shape)
    "sample_beta": Function("sample_beta"),  # sample_beta(key, a, b, *shape)
    "sample_exponential": Function("sample_exponential"),  # sample_exponential(key, scale, *shape)
}
