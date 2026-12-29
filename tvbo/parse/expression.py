"""Parse TVBO equation strings into SymPy expressions.

Provides [`parse_eq`](expression.qmd#parse_eq) for turning an `Equation` (or a raw string) into a SymPy expression, along with the custom aggregation symbols and the `ARRAY_FUNCTIONS` registry of array reduction/manipulation functions (`sum`, `mean`, `slice_axis`, `mode_dot`, …) that the code printers in `tvbo.codegen.code` lower to backend-specific calls.

`parse_eq` is the only parser in TVBO. An `Equation` states its right-hand side either directly or as a list of conditional branches, and `parse_eq` resolves both, so callers never have to ask which form they were given — the branch that used to be written out at each call site now lives here once. The namespace to parse against is supplied by the caller, normally as a [`SymbolContext`](symbols.qmd#SymbolContext).

`ARRAY_FUNCTIONS` is the single source of truth for parsing. Each entry is an undefined SymPy `Function` — that is what makes `mean(x)` parse as a call rather than being split by implicit multiplication into `m*e*a*n*(x)`. The names are lowercase to keep them distinct from SymPy's own symbolic `Sum` and `Product`, which need explicit index variables where these reduce over whole arrays, numpy-style. Printer mappings live in `tvbo.codegen.code`.

**Every argument is positional.** SymPy's parser forwards `f(x, axis=0)` into `Basic`'s options and raises `ValueError: Unknown options`, so a primitive can never carry a keyword. Anything that would be one — a metric, an axis, a target range, a distribution, a seed — is a schema field on the DAG step and is lowered into a positional argument, which is why the `Procedural` graph-generator DAG is typed rather than free-form.

The registry covers array manipulation with Python-specific semantics (`window_mean`, `subsample`), structural slice and shape ops so a pipeline that selects a variable of interest, trims a transient or downsamples is authored as declarative equations rather than `source_code`, general ops for per-timestep detectors and permutation-significance tests (`take`, `scatter_sum`, `sum_axis`, `pearson`, `spearman`), order statistics and element-wise tests (`median`, `percentile`, `sort`, `argmax`, `isclose`, …), the spectra and windows a study's signal analysis is declared with (`welch`, `spectrogram`, `histogram`, `hann`, `tukey`, `get_window`), the graph-construction primitives a `Procedural` GraphGenerator lowers to, and the distribution samplers.

A sampler takes its PRNG state as the **first** argument, because JAX is functionally pure and a key cannot be threaded implicitly through a rendered expression; the trailing arguments are the sample shape. Draws are *not* bit-identical across backends — numpy's PCG64 is not jax's Threefry.

Symbolic summation uses SymPy's own `Sum`, which needs explicit index variables: `Sum(x[i]*y[i], (i, 0, n-1))`. Index variables are detected from the `Sum` and `Product` limits, and the code printers handle the translation.
"""

import ast
import builtins
import io
import keyword
import re
import tokenize
import types
from collections.abc import Collection

import sympy
from sympy import Function, IndexedBase, Ne, Piecewise, Product, Sum, Symbol, SympifyError, oo, sqrt, true, zoo
from sympy.core.basic import Basic
from sympy.core.function import FunctionClass, UndefinedFunction
from sympy.logic.boolalg import Boolean
from sympy.parsing.sympy_parser import (
    convert_xor,
    function_exponentiation,
    implicit_application,
    implicit_multiplication,
    split_symbols_custom,
    standard_transformations,
)

# Implicit multiplication WITHOUT split_symbols: multi-letter identifiers (e.g. "perturbation") stay as a single Symbol instead of being expanded into the product of their letters. Digit-prefix splitting like "2x" -> "2*x" is unaffected because that lives in `implicit_multiplication`.
_no_split_symbols = split_symbols_custom(lambda _name: False)
_implicit_mul_app_no_split = (
    _no_split_symbols,
    implicit_multiplication,
    implicit_application,
    function_exponentiation,
)
from sympy.printing.precedence import PRECEDENCE

from tvbo.datamodel import Equation
from tvbo.parse.latex import from_latex, states_latex
from tvbo.parse.text import _namespace, parse_expr

_MATHEMATICAL_CONSTANTS = frozenset({"pi", "E", "I", "oo", "zoo", "nan", "true", "false"})
"""The bare names that mean a number rather than a model quantity."""

_BARE_NAME = re.compile(r"\b([a-zA-Z_]\w*)\s*(\(?)")


def _quantity_names(expression: str):
    """The names *expression* uses as quantities rather than as functions.

    A quantity is whatever its author named it, so an undeclared `beta` is the model's `beta` and not SymPy's Beta function — the star-imported namespace `parse_expr` falls back to would otherwise decide that for every name the caller's scope leaves out.
    Applied names keep resolving there: `exp(x)`, `Piecewise(...)` and the `ARRAY_FUNCTIONS` are functions in the notation, not quantities.
    """
    return {name for name, applied in _BARE_NAME.findall(expression) if not applied and name not in _MATHEMATICAL_CONSTANTS}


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

        SymPy calls this classmethod when a `Mean(...)` is constructed. Returning `None` signals that no closed-form evaluation should be performed, keeping the expression as an unevaluated `Mean` node that the code printers in [`tvbo.codegen.code`](../codegen/code.qmd) translate into the backend's mean/reduction call.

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
    ),  # welch(x, window, fs, noverlap, nfft, detrend[, scaling]) → one-sided Welch PSD over the axis named `time`, else the leading one, or its power with 'spectrum' (scipy.signal.welch)
    "any": Function("any"),  # any(x) → True if any element is truthy ({np,jnp}.any); e.g. any(p_div <= sig)
    "all": Function("all"),  # all(x) → True if every element is truthy ({np,jnp}.all)
    # Order statistics and one-axis operations, each with numpy's positional arguments and defaults; an axis is an integer literal or an axis name.
    "median": Function("median"),  # median(x[, axis]) → {np,jnp}.median
    "percentile": Function(
        "percentile"
    ),  # percentile(x, q[, axis]) → q-th percentile, linear interpolation ({np,jnp}.percentile)
    "nanmean": Function("nanmean"),  # nanmean(x[, axis]) → mean of the entries that are not NaN
    "nanmedian": Function("nanmedian"),  # nanmedian(x[, axis]) → median of the entries that are not NaN
    "sort": Function("sort"),  # sort(x[, axis]) → x sorted ascending along axis, the last by default
    "cumsum": Function("cumsum"),  # cumsum(x[, axis]) → running sum along axis; without one, of the flattened array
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
    ),  # spectrogram(x, window, fs, noverlap, nfft, detrend[, scaling]) → one-sided density of each segment over the axis named `time`, else the leading one, or its power with 'spectrum' (scipy.signal.spectrogram)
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


def function_bodies(model):
    """A model's function definitions as ``{name: (arg_names, body)}``.

    The table [`inline_functions`](../codegen/code.qmd#inline_functions) consumes, for the backends that have no user-function mechanism and must expand every call before printing.

    Read from the model's symbolic layer, so a body is parsed once however many backends inline it. A free function rather than a `Dynamics` method because both flavours of model need it: the runtime `Dynamics` in `tvbo.classes` and the generated one an edge's `resolved_dyn` is. Both carry the layer, so both answer from the same parse, and the caller no longer supplies a namespace of its own, which is what let a body be parsed against names the model does not declare.

    The layer's scope registers every function name as a function, so a call to one inside another's body parses as an application rather than a product — Zerlaut's `sigmaV` calls `muV`. Functions with no arguments or no equation are skipped: there is nothing to substitute into, and a call to one is left for the printer to emit verbatim.
    """
    return {
        name: ([str(argument) for argument in equation.lhs.args], equation.rhs)
        for name, equation in model.symbolic_system.form()["functions"].items()
    }


def states_an_expression(equation) -> bool:
    """Whether `equation` states anything to parse — a right-hand side, or branches.

    An `Equation` carries its expression in either slot, so a caller that guards with `if eq.rhs:` silently skips every equation written purely as conditional branches.
    Guard with this instead and hand the whole `Equation` to [`parse_eq`](#parse_eq), which resolves both spellings.
    """
    if isinstance(equation, str):
        return bool(equation)
    if equation is None:
        return False
    return bool(equation.rhs or equation.conditionals)


_STATES_ITS_BRANCHES = re.compile(r"\bPiecewise\b|\\begin\b")
"""A right-hand side that restates the equation's conditionals as a whole, ``Piecewise`` or a LaTeX ``cases``; any other choice, ``where`` among them, is a default like every other text."""


def _has_unfolded_conditionals(equation: Equation) -> bool:
    """Whether `equation`'s branches still need folding into its right-hand side.

    `rhs` means two different things depending on how a model was authored. Written out as branches, `rhs` is the Piecewise's *default* — the value when no condition holds — and the branches fold in around it. But 42 curated equations instead state the whole `Piecewise(...)` in `rhs` directly while still populating `conditionals`; folding those again would nest the expression inside its own default branch.

    Sniffing the string is how TVBO tells the two spellings apart. It was previously written out at two of the five call sites and omitted at the other three, which is why those sites could disagree; stating it once is what lets them agree.
    """
    conditionals = getattr(equation, "conditionals", None)
    if not conditionals:
        return False
    return not _STATES_ITS_BRANCHES.search(str(equation.rhs or ""))


def _piecewise_from_conditionals(equation: Equation, local_dict):
    """Assemble an equation's conditional branches into one `Piecewise`.

    Parsed unevaluated so the authored term order reaches the printers intact. The final branch is the equation's own `rhs` — the value when no condition holds — or zero when it has none; it is unreachable whenever the last conditional is itself unconditional, and SymPy drops it then.
    """

    def read(text):
        return parse_eq(text, local_dict=local_dict, latex=equation.latex, evaluate=False)

    branches = [(read(conditional.expression), read(conditional.condition)) for conditional in equation.conditionals]
    default = read(equation.rhs) if equation.rhs else 0
    return Piecewise(*branches, (default, true))


_ARITHMETIC = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow)
"""The binary operators that do arithmetic on their operands; ``&`` and ``|`` combine truth values in SymPy, and ``@`` is ``matmul``."""

_EQUALITIES = {ast.Eq: "Eq", ast.NotEq: "Ne"}
"""The SymPy relation each equality operator names. SymPy reads a bare ``x == y`` as a structural test of the two expressions, ``False`` for two different symbols, so an equality is spelled out wherever it stands, a ``Piecewise`` condition included."""


_BUILTIN_FUNCTIONS = frozenset(name for name, obj in vars(builtins).items() if isinstance(obj, types.BuiltinFunctionType))
"""The names SymPy's parser resolves to a Python builtin function where no vocabulary binds them, ``bin`` and ``hex`` among them, which no SymPy expression can hold."""


_EXPRESSION_KEYWORDS = frozenset({"True", "False", "None", "and", "or", "not", "if", "else", "lambda", "for", "in", "is"})
"""The Python keywords a Python expression holds as syntax: the three constants, the boolean operators, a conditional, a ``lambda``, and the words of a comprehension, a membership test and an identity test. Every other keyword, ``pass``, ``class`` or ``return``, stands in an expression only as a name."""


def _is_python(expression: str) -> bool:
    """Whether *expression* is a Python expression."""
    try:
        ast.parse(expression, mode="eval")
    except SyntaxError:
        return False
    return True


def _refuse_keyword_names(expression: str) -> None:
    """Refuse *expression*, a text that is not Python, where it reads a Python keyword as a name, naming the first: a keyword no expression holds as syntax (:data:`_EXPRESSION_KEYWORDS`) wherever it stands, the axis ``pass`` of ``nanmean(x, pass)``, and one an expression does hold, the ``lambda`` of ``lambda * x``, where the text is Python once that word is read as a name. Python, and SymPy's parser after it, would refuse either without naming it; a text that is not Python for another reason as well, implicit multiplication (``2 lambda``), is left to SymPy's parser."""
    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(expression).readline))
    except (tokenize.TokenError, SyntaxError):
        return
    for word in (t for t in tokens if t.type == tokenize.NAME and keyword.iskeyword(t.string)):
        named = (t._replace(string="_" * len(t.string)) if t is word else t for t in tokens)
        if word.string not in _EXPRESSION_KEYWORDS or _is_python(tokenize.untokenize(named)):
            raise ValueError(
                f"{word.string!r} is a reserved word of Python, which an expression cannot read as a name; name it otherwise."
            )


_RENAMED = {"maximum": "Max", "minimum": "Min", "heaviside": "Heaviside"}
"""The array libraries' element-wise names of functions SymPy names itself."""

_CHOICES = frozenset({"where", "ifelse"})
"""The functions that choose between two values by a condition, NumPy's and JAX's ``where`` and Julia's ``ifelse``: each is a ``Piecewise`` of two branches."""

_ARRAY_MODULES = frozenset({"np", "jnp", "numpy"})
"""The module names an array function may be written under, as in ``jnp.where``."""

_CONNECTIVES = {ast.And: "And", ast.Or: "Or"}
"""The SymPy function each boolean operator names. Python evaluates ``and``, ``or``, ``not`` and a chained ``a < b < c`` by the truth of their operands, which a SymPy relation of symbols has none of."""

SELECTING = frozenset({"sum", "mean", "prod", "min", "max", "any", "all", "norm"})
"""The reductions that take a selection, ``mean(x[x > 0])``: the ones whose value over the kept entries is that over all of them with a neutral value in the others' place, so its shape does not depend on the data."""


def _call(name, *args):
    """The call ``name(*args)`` as a syntax tree."""
    return ast.Call(func=ast.Name(name, ast.Load()), args=list(args), keywords=[])


_TRUTHS = frozenset({"And", "Or", "Not", "Xor", "Eq", "Ne", "Lt", "Le", "Gt", "Ge"}) | {
    name for name, function in ARRAY_FUNCTIONS.items() if issubclass(function, Boolean)
}
"""The functions whose value is a truth value."""


def _is_truth(node) -> bool:
    """Whether *node* states a truth value: a comparison, a combination by ``and``, ``or``, ``not``, ``&``, ``|`` or ``~``, which SymPy reads as one of truth values whatever it combines, or a call of :data:`_TRUTHS`."""
    if isinstance(node, (ast.BinOp, ast.UnaryOp)):
        return isinstance(node.op, (ast.BitAnd, ast.BitOr, ast.Not, ast.Invert))
    if isinstance(node, ast.Call):
        return getattr(node.func, "id", None) in _TRUTHS
    return isinstance(node, (ast.Compare, ast.BoolOp)) or (isinstance(node, ast.Constant) and isinstance(node.value, bool))


def _choice(condition, value, otherwise) -> ast.Call:
    """``Piecewise((value, condition), (otherwise, True))``; a *condition* that is a number, as an array library lets a mask be, holds where it is not zero."""
    if not (_is_truth(condition) or isinstance(condition, ast.Name)):
        condition = ast.Compare(condition, [ast.NotEq()], [ast.Constant(0)])
    branches = ((value, condition), (otherwise, ast.Constant(True)))
    return _call("Piecewise", *(ast.Tuple(list(branch), ast.Load()) for branch in branches))


def _piecewise(condition, value, otherwise):
    """The choice :func:`_choice` writes, for a call of ``ifelse`` in text that is not Python syntax (implicit multiplication, ``where(x > 0, 2x, 0)``), which only SymPy's parser reads."""
    if not isinstance(condition, (Boolean, Symbol)):
        condition = Ne(condition, 0)
    return Piecewise((value, condition), (otherwise, true))


def _divided_as_floats(expression):
    """*expression* with ``oo`` for each ``zoo`` inside a ``Piecewise``: SymPy divides by a choice branch by branch, and a branch of zero gives infinity in floating point, whose sign is that of the factors outside the choice."""
    return expression.replace(
        lambda part: isinstance(part, Piecewise) and part.has(zoo), lambda part: part.xreplace({zoo: oo})
    )


def _acts_on_whole(name) -> bool:
    """Whether the function *name* reads its operand as a whole, a reduction or a matrix product, and not entry by entry."""
    from tvbo.codegen.dims import _ELEMENTWISE

    return name in ARRAY_FUNCTIONS and name not in _ELEMENTWISE


class _Unselected(ast.NodeTransformer):
    """Takes the selections ``x[mask]`` out of a reduction's operand, ``x[mask] * y[mask]`` becoming ``x * y``, and keeps their masks in ``masks``. It enters only what combines entries one by one; a selection inside anything else, a matrix product, a transpose, a further index, a function that reads a whole array or one the record declares, stays and is refused there."""

    def __init__(self):
        self.masks = []

    def visit_Call(self, node):
        name = getattr(node.func, "id", "")
        by_entry = not _acts_on_whole(name) and (name in ARRAY_FUNCTIONS or hasattr(sympy, name))
        return self.generic_visit(node) if by_entry else node

    def visit_BinOp(self, node):
        return node if isinstance(node.op, ast.MatMult) else self.generic_visit(node)

    def visit_Attribute(self, node):
        return node

    def visit_Subscript(self, node):
        if not _is_truth(node.slice):
            return node
        self.masks.append(node.slice)
        return node.value


class _ArraySyntax(ast.NodeTransformer):
    """Writes the array syntax and the conditionals a SymPy expression cannot hold in terms it can, and records in ``changed`` whether it wrote anything; a call of a name in *defined*, a function of the caller's own, is left as it is.

    Every spelling of a choice is one ``Piecewise``: ``a if c else b``, ``where(c, a, b)`` and ``ifelse(c, a, b)`` (:data:`_CHOICES`), also under the name of an array module (``jnp.where``). ``and``, ``or``, ``not`` and a chained comparison become ``And``, ``Or`` and ``Not``, and ``maximum``, ``minimum`` and ``heaviside`` the SymPy functions of that meaning (:data:`_RENAMED`).

    ``a @ b`` becomes ``matmul(a, b)``, the array product the vocabulary names, since a SymPy symbol has no ``@``. A comparison that arithmetic applies to, the ``p <= alpha`` of ``(p <= alpha) * mask``, becomes ``Piecewise((1, p <= alpha), (0, True))``, 1 where it holds and 0 where not, since a SymPy relational is a truth value and takes no arithmetic. A comparison anywhere else (a ``Piecewise`` condition, an index, an argument of ``any``) stays a comparison. Wherever it stands, ``==`` becomes ``Eq`` and ``!=`` becomes ``Ne`` (:data:`_EQUALITIES`). Vectors and matrices are written as in numpy: ``M.T`` is ``transpose(M)``, a slice ``x[1:3]`` or ``M[:, 0]`` the slices of the vocabulary, and ``mean(x[x > 0])``, or ``mean(x, x > 0)``, the reduction of a selection (:data:`SELECTING`). A ``Piecewise`` that a function inside a condition reads as a whole, ``x > max(Piecewise(…))``, becomes ``where``: SymPy moves a ``Piecewise`` out of a condition branch by branch, which is right entry by entry and not for a maximum. A name in an axis or a name position (:data:`tvbo.codegen.dims.AXIS_ARGUMENTS`, :data:`tvbo.codegen.dims.NAME_ARGUMENTS`) that a Python builtin function holds becomes ``Symbol("<name>")``, so ``sum(x, bin)`` reads the axis ``bin`` rather than the builtin (:data:`_BUILTIN_FUNCTIONS`).
    """

    _in_condition = False
    _in_whole = False

    def __init__(self, defined: Collection[str] = ()):
        self.changed = False
        self.defined = defined

    def visit_IfExp(self, node):
        self.changed = True
        return self.visit(_choice(node.test, node.body, node.orelse))

    def visit_BoolOp(self, node):
        self.generic_visit(node)
        return self._written(_CONNECTIVES[type(node.op)], *node.values)

    def _within(self, node, **state):
        """*node* rewritten with the attributes *state* set, which the parts around it do not see."""
        before = {name: getattr(self, name) for name in state}
        vars(self).update(state)
        try:
            return self.visit(node)
        finally:
            vars(self).update(before)

    def _written(self, name, *args):
        """The call that stands for a notation SymPy cannot hold."""
        self.changed = True
        return _call(name, *args)

    def visit_Call(self, node):
        from tvbo.codegen.dims import AXIS_ARGUMENTS, NAME_ARGUMENTS

        func = node.func
        qualified = isinstance(func, ast.Attribute) and getattr(func.value, "id", None) in _ARRAY_MODULES
        name = func.attr if qualified else getattr(func, "id", None)
        if name not in self.defined:
            if name in _CHOICES and len(node.args) == 3 and not node.keywords:
                self.changed = True
                return self.visit(_choice(*node.args))
            if name in _RENAMED:
                self.changed = True
                node.func = ast.Name(_RENAMED[name], ast.Load())
        name = getattr(node.func, "id", None)
        if name in SELECTING and name not in self.defined and node.args:
            self._select(node)
        at = AXIS_ARGUMENTS.get(name, NAME_ARGUMENTS.get(name))
        if at is not None and len(node.args) > at and getattr(node.args[at], "id", None) in _BUILTIN_FUNCTIONS:
            self.changed = True
            node.args[at] = _call("Symbol", ast.Constant(node.args[at].id))
        if name == "Piecewise" and all(isinstance(pair, ast.Tuple) and len(pair.elts) == 2 for pair in node.args):
            return self._cases([pair.elts for pair in node.args])
        whole = self._in_whole or (self._in_condition and _acts_on_whole(name))
        parts = ast.Tuple([node.func, *node.args, *(named.value for named in node.keywords)], ast.Load())
        node.func, *values = self._within(parts, _in_whole=whole).elts
        node.args = values[: len(node.args)]
        for named, value in zip(node.keywords, values[len(node.args) :], strict=True):
            named.value = value
        return node

    def _cases(self, pairs):
        """The ``Piecewise`` of the branches *pairs*, or the ``where`` it is inside what a condition reads as a whole."""
        pairs = [(self.visit(value), self._within(condition, _in_condition=True)) for value, condition in pairs]
        if not self._in_whole:
            return _call("Piecewise", *(ast.Tuple(list(pair), ast.Load()) for pair in pairs))
        *branches, (value, otherwise) = pairs
        if ast.unparse(otherwise) != "True":
            raise ValueError(
                f"The Piecewise of {ast.unparse(value)!r} for {ast.unparse(otherwise)!r} says nothing of the entries no condition holds for; end it with a branch for `True`."
            )
        for branch, condition in reversed(branches):
            value = self._written("where", condition, branch, value)
        return value

    def _select(self, node):
        """Writes the selection the reduction *node* reads, ``x[mask]`` in its operand or a mask after it, as ``take_where(x, mask)``."""
        unselected = _Unselected()
        operand, masks = unselected.visit(node.args[0]), unselected.masks
        if len(node.args) > 1 and _is_truth(node.args[1]):
            masks.append(node.args.pop(1))
        if len({ast.dump(mask) for mask in masks}) > 1:
            raise ValueError(f"{ast.unparse(node)!r} selects by more than one mask; combine them with `&` into one.")
        if masks:
            node.args[0] = self._written("take_where", operand, masks[0])

    def visit_Attribute(self, node):
        self.generic_visit(node)
        return self._written("transpose", node.value) if node.attr == "T" else node

    def visit_Subscript(self, node):
        """A slice of one or more axes, each taken from the last to the first so an axis an index drops moves none still to be read."""
        self.generic_visit(node)
        indices = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
        if any(map(_is_truth, indices)):
            raise ValueError(
                f"{ast.unparse(node)!r} selects by a condition outside a reduction, and how many entries it keeps depends on the data. Write the reduction of it, one of {', '.join(sorted(SELECTING))}, or `where(condition, x, other)`."
            )
        if not any(isinstance(index, ast.Slice) for index in indices):
            return node
        x = node.value
        for axis, index in reversed(list(enumerate(indices))):
            if isinstance(index, ast.Slice):
                x = self._sliced(x, ast.Constant(axis), index.lower, index.upper, index.step)
            else:
                x = self._entry(x, ast.Constant(axis), index)
        return x

    def _entry(self, x, axis, index):
        """The single entry *index* of *axis*, which it drops; a negative one is counted from the end, so that the entry after it is too."""
        if isinstance(index, ast.Constant) and index.value in (None, ...):
            raise ValueError(f"`{ast.unparse(index)}` in a slice adds or skips axes; write one slice or index per axis.")
        if isinstance(index, ast.UnaryOp) and isinstance(index.op, ast.USub):
            index = ast.BinOp(_call("shape", x, axis), ast.Sub(), index.operand)
        after = ast.BinOp(index, ast.Add(), ast.Constant(1))
        return self._written("squeeze", self._written("slice_axis", x, axis, index, after), axis)

    def _sliced(self, x, axis, start, stop, step):
        """*x* sliced along *axis*."""
        if step is not None and ast.unparse(step).startswith("-"):
            raise ValueError(
                f"A slice of {ast.unparse(x)!r} runs backwards, by a step of {ast.unparse(step)}; a step is positive."
            )
        if start is stop is step is None:
            return x
        start = start or ast.Constant(0)
        if stop is step is None:
            return self._written("slice_from", x, axis, start)
        stride = () if step is None else (step,)
        return self._written("slice_axis", x, axis, start, stop or _call("shape", x, axis), *stride)

    def visit_BinOp(self, node):
        if isinstance(node.op, _ARITHMETIC):
            node.left, node.right = self._indicator(node.left), self._indicator(node.right)
        self.generic_visit(node)
        if isinstance(node.op, ast.MatMult):
            return self._written("matmul", node.left, node.right)
        return node

    def visit_UnaryOp(self, node):
        if isinstance(node.op, (ast.UAdd, ast.USub)):
            node.operand = self._indicator(node.operand)
        self.generic_visit(node)
        if isinstance(node.op, ast.Not):
            self.changed = True
            return _call("Not", node.operand)
        return node

    def visit_Compare(self, node):
        if len(node.ops) > 1:
            operands = [node.left, *node.comparators]
            links = (ast.Compare(a, [op], [b]) for a, op, b in zip(operands, node.ops, operands[1:], strict=False))
            return self.visit(self._written("And", *links))
        node.left, *node.comparators = (self._within(part, _in_condition=True) for part in (node.left, *node.comparators))
        relation = _EQUALITIES.get(type(node.ops[0]))
        return node if relation is None else self._written(relation, node.left, node.comparators[0])

    def _indicator(self, node):
        """*node* as the 0/1 ``Piecewise`` of the truth value it is, or as it is when it is none."""
        if not _is_truth(node) or isinstance(node, ast.Constant):
            return node
        self.changed = True
        return _choice(node, ast.Constant(1), ast.Constant(0))


def array_syntax(expression: str, defined: Collection[str] = ()) -> str:
    """*expression* as the SymPy parser can read it (:class:`_ArraySyntax`), or unchanged when it holds nothing to rewrite or is not Python syntax (implicit multiplication, ``2x``, which only the SymPy parser reads), unless it is not Python because it reads a Python keyword as a name, which is refused by that name (:func:`_refuse_keyword_names`). A function of the caller's own whose name is one the rewriting reads, a model's ``heaviside``, is named in *defined* and kept.

    :func:`parse_eq` applies it to every expression, so an equation reads alike wherever it is declared.
    """
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError:
        _refuse_keyword_names(expression)
        return expression if "where" in defined else re.sub(r"\bwhere\s*\(", "ifelse(", expression)
    rewriter = _ArraySyntax(defined)
    tree = rewriter.visit(tree)
    return ast.unparse(tree) if rewriter.changed else expression


def called_names(expression: str) -> set[str]:
    """The names *expression* calls as functions, ``kernel`` in ``kernel(x) + 1`` but not the method ``mean`` in ``x.mean(axis=0)``, read as Python syntax; text that is not Python syntax (implicit multiplication, ``2x``) is read as the names :func:`_quantity_names` leaves out."""
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError:
        return {name for name, applied in _BARE_NAME.findall(expression) if applied}
    return {n.func.id for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}


def _index_names(expression: str) -> set[str]:
    """The names the sums, products and means of *expression* run over, ``I`` in ``Sum(x[I], (I, 0, 2))``, each an index there and not the number it may name elsewhere; none for text that is not Python syntax."""
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError:
        return set()
    reductions = (
        n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "id", None) in ("Sum", "Product", "Mean")
    )
    limits = (limit.elts[0] for node in reductions for limit in node.args[1:] if isinstance(limit, ast.Tuple) and limit.elts)
    return {index.id for index in limits if isinstance(index, ast.Name)}


def parse_eq(
    equation: Equation,
    parameters=None,
    **kwargs,
):
    """Parse the right-hand side of an equation or a raw expression string.

    Extends parsing with the ability to pass parameters, functions, symbols, and arbitrary SymPy objects commonly used in nonlinear systems dynamics.

    A user-defined parameter always overrides a SymPy built-in of the same name, so a model free to call something `gamma` or `beta` gets its own symbol rather than the special function. A Python keyword is no name, so an expression reading one as a name, `lambda` included, is refused by that name (:func:`_refuse_keyword_names`). A name the expression only calls and nobody declares is a function of that name, never a factor of a product. A name given both as a parameter and as a function is the function where the expression calls it (:func:`called_names`) and the parameter where it only reads it, so a function's argument named like another function of its scope is the value it is passed. Indexed variables are detected in the source text and bound as `IndexedBase`, which likewise overrides any `Symbol` of that name — `x[i]` cannot be parsed against a plain `Symbol`. Every other name the expression reads is a plain `Symbol`, except that `pi`, `E`, `I`, `oo` and `nan` are the numbers they name (:data:`_MATHEMATICAL_CONSTANTS`) unless the caller declares a quantity of that name or a `Sum`, `Product` or `Mean` runs over it (:func:`_index_names`).

    Parameters
    ----------
    equation : Equation | str
        An Equation from tvbo's datamodel or a raw expression string. An `Equation` with `latex=True`, and any text that holds a LaTeX command, is read as LaTeX against the names given here ([`from_latex`](latex.qmd#from_latex)).
    parameters : Iterable[str] | Mapping[str, object] | None
        Names or a mapping of parameter names to SymPy objects or numbers. If an iterable of strings is provided, they are created as SymPy Symbols and injected into the parsing context. If a mapping is provided, the values are injected as-is (Symbols, Functions, Expressions, numbers, etc.).

    Keyword-only enhancements (optional)
    ------------------------------------
    local_dict : dict
        Additional local names to inject into the parser (merged on top of defaults).
    functions : Iterable[str] | Mapping[str, object]
        Names or mapping for functions. String names are created as undefined SymPy functions, e.g., Function('f'). Mapping values are used as-is.
    symbols : Iterable[str] | Mapping[str, Symbol]
        Extra symbol names or mapping for state variables, etc. String names are created as SymPy Symbols. Mapping values are used as-is.
    objects : Mapping[str, object]
        Arbitrary additional objects (e.g., Heaviside, MatrixSymbol, IndexedBase, Derivative alias, etc.) to inject into the local namespace.
    extra_transformations : Iterable[callable]
        Extra SymPy parser transformations to augment the defaults.
    transformations : Iterable[callable]
        Full control over the transformation pipeline (overrides defaults if provided).
    latex : bool
        Whether a raw string is LaTeX although it holds no LaTeX command, as an `Equation` states by its own `latex`.

    Returns:
    -------
    sympy.Expr
        Parsed SymPy expression.

    Raises:
    ------
    ValueError
        The text is no expression (`SympifyError`), or holds more than mathematics.
    """
    # Start with user-provided locals (sympy's parse_expr handles pi, E, etc. by default)
    local_dict = dict(kwargs.pop("local_dict", {}))

    local_dict.setdefault("Sum", Sum)
    local_dict.setdefault("Product", Product)
    local_dict.setdefault("IndexedBase", IndexedBase)
    local_dict.setdefault("Mean", Mean)  # Custom Mean function for indexed averaging
    local_dict.setdefault("sqrt", sqrt)
    local_dict.setdefault("ifelse", _piecewise)

    # Merge array functions (user-provided local_dict takes precedence)
    for name, fn in ARRAY_FUNCTIONS.items():
        if name not in local_dict:
            local_dict[name] = fn

    def _update_from_names_or_map(container, factory) -> dict:
        """Bind each name of *container* in the parser's namespace, returning what it bound by name."""
        if not container:
            return {}
        # Mapping case - user values override everything; an array bound with `used:` is the module constant it spells
        if isinstance(container, dict):
            from tvbo.data.matrix_io import StagedArray

            bound = {k: Symbol(v.name) if isinstance(v, StagedArray) else v for k, v in container.items()}
            local_dict.update(bound)
            return bound
        # Iterable of names/objects
        bound = {}
        try:
            for item in container:
                if isinstance(item, str):
                    bound[item] = factory(item)  # Override any existing (including SymPy functions)
                else:
                    # Allow passing actual SymPy objects; try to infer name
                    name = getattr(item, "name", None)
                    if name:
                        bound[name] = item
        except TypeError:
            # Not iterable -> ignore
            pass
        local_dict.update(bound)
        return bound

    # Parameters: create Symbols for bare string names; accept mapping of name->object/value
    given = _update_from_names_or_map(parameters, Symbol)

    # Functions: create undefined SymPy Functions for bare string names; accept mapping
    named = _update_from_names_or_map(kwargs.pop("functions", None), lambda n: Function(n))
    displaced = {n: given[n] for n in given.keys() & named.keys()}

    # Symbols/variables: explicit symbols beyond parameters
    _update_from_names_or_map(kwargs.pop("symbols", None), Symbol)

    # Arbitrary additional objects (e.g., Derivative, Heaviside, MatrixSymbol)
    objs = kwargs.pop("objects", None) or kwargs.pop("extras", None)
    if isinstance(objs, dict):
        local_dict.update(objs)

    # Determine expression string to parse
    if isinstance(equation, Basic):
        return equation  # already parsed; accepted so callers need not test for it
    if isinstance(equation, str):
        expression = equation
    elif _has_unfolded_conditionals(equation):
        return _piecewise_from_conditionals(equation, local_dict)
    else:
        expression = equation.rhs

    if expression is None:
        raise ValueError(
            f"{equation!r} states no right-hand side and no conditionals, so there is "
            "nothing to parse. Callers that tolerate an element stating nothing should "
            "ask `states_an_expression` first rather than parse and test the result."
        )

    # If it's already an Expr, return it directly
    if not isinstance(expression, str):
        return expression
    stated = expression

    applied = {n for n, v in local_dict.items() if isinstance(v, FunctionClass)}
    if kwargs.pop("latex", False) or getattr(equation, "latex", False) or states_latex(expression):
        expression = from_latex(expression, local_dict.keys() - applied, applied)

    if "\n" in expression.strip():
        expression = f"({expression})"  # a line goes on in the next inside a bracket

    expression = array_syntax(expression, defined={n for n in applied if local_dict[n] is not ARRAY_FUNCTIONS.get(n)})
    calls = called_names(expression)
    local_dict.update({n: v for n, v in displaced.items() if local_dict[n] is named[n] and n not in calls})

    for name in _quantity_names(expression) | _index_names(expression):
        only_read = name in ARRAY_FUNCTIONS and name not in calls and isinstance(local_dict[name], type)
        if only_read or name not in local_dict:
            local_dict[name] = Symbol(name)
    for name in calls - local_dict.keys() - _namespace().keys():
        local_dict[name] = Function(name)

    indexed_pattern = re.compile(r"\b([a-zA-Z_][a-zA-Z0-9_]*)\s*\[")
    for match in indexed_pattern.finditer(expression):
        var_name = match.group(1)
        # Override even if already defined - indexed access requires IndexedBase
        local_dict[var_name] = IndexedBase(var_name)

    # Build transformations pipeline
    extra_transformations = tuple(kwargs.pop("extra_transformations", ()))
    transformations = kwargs.pop(
        "transformations",
        standard_transformations + _implicit_mul_app_no_split + (convert_xor,) + extra_transformations,
    )

    # Remaining kwargs forwarded to parse_expr (e.g., evaluate=False, global_dict=...)
    try:
        parsed = parse_expr(expression, local_dict=local_dict, transformations=transformations, **kwargs)
    except (tokenize.TokenError, SyntaxError, IndexError) as error:
        raise SympifyError(stated, error) from error
    return _divided_as_floats(parsed) if isinstance(parsed, Basic) else parsed
