"""The printers of Python code: numpy, jax, brian2 and TVB."""

import sympy.printing.numpy as spn
from sympy import S
from sympy.printing import StrPrinter
from sympy.printing.pycode import PythonCodePrinter as _PythonCodePrinter

from tvbo.generate.printing.array_names import _MODULE_ARRAY_FUNCTIONS, ARRAY_FUNCTION_MAPPINGS, _qualify
from tvbo.generate.printing.arrays import _ArrayFunctionPrinterMixin, _ElementwiseLogicMixin
from tvbo.generate.printing.reserved import _PythonKeywordsMixin


class NumPyPrinter(_PythonKeywordsMixin, _ElementwiseLogicMixin, _ArrayFunctionPrinterMixin, spn.NumPyPrinter):
    """NumPy code printer for TVBO symbolic expressions.

    Extends SymPy's `NumPyPrinter` with the array-function vocabulary from `ARRAY_FUNCTION_MAPPINGS["numpy"]` and the backend-abstracted array primitives supplied by `_ArrayFunctionPrinterMixin`. Known functions and constants are module-qualified with `module`, and `erf`/`erfc` are routed to `scipy.special`.

    Args:
        settings: Printer settings forwarded to the SymPy base printer.
        module: Module prefix used to qualify NumPy names (e.g. `np`).
    """

    def __init__(self, settings=None, module="np"):
        self._module = module
        self._kf = _qualify(module, spn._known_functions_numpy)
        self._kc = _qualify(module, spn._known_constants_numpy)

        self._kf.update({"erfc": "scipy.special.erfc"})
        self._kf.update({"erf": "scipy.special.erf"})
        super().__init__(settings=settings)
        self.known_functions.update(_qualify(module, _MODULE_ARRAY_FUNCTIONS))

    def _module_format(self, fqn, register=True):
        """Drop the separator SymPy leaves behind when this printer has no module.

        SymPy builds some of its own names as ``self._module + ".sqrt"``, which for a module-less printer is the unparseable ``.sqrt``. Declared here rather than on ``_ArrayFunctionPrinterMixin``: that mixin also serves the Julia printers, whose base has no ``_module_format`` to delegate to, so the override would be a latent ``AttributeError`` there. A no-op for any printer that does have a module.
        """
        formatted = super()._module_format(fqn, register)
        return formatted[1:] if not self._module and formatted.startswith(".") else formatted


class JaxPrinter(_PythonKeywordsMixin, _ElementwiseLogicMixin, _ArrayFunctionPrinterMixin, spn.JaxPrinter):
    """JAX code printer for TVBO symbolic expressions.

    Extends SymPy's `JaxPrinter` with the array-function vocabulary from `ARRAY_FUNCTION_MAPPINGS["jax"]` and the mixin's array primitives, routing `erf`/`erfc`/`gamma` to `jsp.special`, where they take traced values. When broadcasting inference is enabled it analyzes the index usage of indexed subexpressions to insert explicit axes so that `jnp` operations broadcast correctly.

    Args:
        settings: Printer settings forwarded to the SymPy base printer.
        module: Module prefix used to qualify JAX names (e.g. `jnp`).
    """

    def __init__(self, settings=None, module="jnp"):
        self._module = module
        self._kf = _qualify(module, spn._known_functions_numpy)
        self._kc = _qualify(module, spn._known_constants_numpy)

        self._kf.update({"erfc": "jsp.special.erfc"})
        self._kf.update({"erf": "jsp.special.erf"})
        self._kf.update({"gamma": "jsp.special.gamma"})
        super().__init__(settings=settings)
        self.known_functions.update(_qualify(module, _MODULE_ARRAY_FUNCTIONS))
        # Context for broadcasting inference
        self._index_context = None  # Set by top-level print to enable broadcasting

    def _scatter_sum(self, values, index, size):
        """``scatter_sum`` as an ``.at[index].add`` on fresh zeros, which adds a slot named twice as ``numpy.add.at`` does and stays functional under tracing."""
        return f"(lambda _v, _i: {self._slots(size)}.at[_i].add(_v))({values}, {index})"

    def _sample(self, distribution, key, substream, params, shape):
        """Draw from ``distribution`` with an explicit, functionally-pure PRNG key.

        ``substream`` is folded into the key, the jax-native way to derive an independent stream from an integer — structurally the same derivation numpy performs by re-seeding, which is what the RNG contract requires of every backend.

        jax.random exposes standardised variates, so location/scale families are composed from the standard draw rather than passed as parameters — which is also what keeps the draw differentiable with respect to those parameters. The shape is required (there is no implicit scalar draw), so an empty shape renders as ``()``.
        """
        shape_arg = f"({', '.join(shape)},)" if shape else "()"
        rnd = "jax.random"
        key = f"jax.random.fold_in({key}, {substream})"
        if distribution == "normal":
            mean, std = params
            return f"({mean} + {std} * {rnd}.normal({key}, {shape_arg}))"
        if distribution == "uniform":
            lo, hi = params
            return f"{rnd}.uniform({key}, {shape_arg}, minval={lo}, maxval={hi})"
        if distribution == "lognormal":
            mu, sigma = params
            return f"{self._afn('exp')}({mu} + {sigma} * {rnd}.normal({key}, {shape_arg}))"
        if distribution == "beta":
            a, b = params
            return f"{rnd}.beta({key}, {a}, {b}, {shape_arg})"
        if distribution == "exponential":
            (scale,) = params
            return f"({scale} * {rnd}.exponential({key}, {shape_arg}))"
        raise ValueError(f"jax sampler for distribution {distribution!r} is not defined.")

    def _analyze_indices(self, expr):
        """Analyze all indexed expressions to build index context.

        Returns a dict mapping index symbols to their position (axis), the maximum dimensionality found, and Sum reduction info.

        Example: For expr containing a[i,j], b[i,j], rmse[i]:
        - index_positions = {i: 0, j: 1}
        - max_dims = 2

        For Sum(f(a[i,j]), (j, 0, m-1)) - the result has only index i.
        """
        from sympy import Indexed, Sum, preorder_traversal

        index_positions = {}  # {index_symbol: axis_position}
        max_dims = 0
        sum_reduced_indices = set()  # Indices that are reduced by Sum

        for sub_expr in preorder_traversal(expr):
            if isinstance(sub_expr, Sum):
                # Track which indices are being summed over
                for limit in sub_expr.limits:
                    sum_reduced_indices.add(limit[0])
            elif isinstance(sub_expr, Indexed):
                indices = sub_expr.indices
                # Only count indices that are NOT reduced by a Sum
                [idx for idx in indices if idx not in sum_reduced_indices]
                max_dims = max(max_dims, len(indices))
                for pos, idx in enumerate(indices):
                    if idx not in index_positions:
                        index_positions[idx] = pos

        return {"positions": index_positions, "max_dims": max_dims, "reduced": sum_reduced_indices}

    def _print_with_broadcasting(self, expr):
        """Print expression with automatic broadcasting inference.

        Analyzes index usage across the entire expression and generates appropriate broadcasting (e.g., [:, None]) for lower-dimensional terms.
        """
        # Analyze the full expression to understand index context
        self._index_context = self._analyze_indices(expr)
        try:
            return self._print(expr)
        finally:
            self._index_context = None

    def _print_Indexed(self, expr):
        """Print indexed expression with automatic broadcasting.

        A concrete component index (`x_j[1]`) prints as written, with or without an index context. When index context is set:
        - a[i,j] in a 2D context -> a (no change needed)
        - rmse[i] in a 2D context -> rmse[:, None] (broadcast over missing j dimension)

        The key insight: if rmse[i] appears alongside a[i,j], then:
        - i is at axis 0 for both
        - j is at axis 1, but rmse doesn't have it
        - So rmse needs [:, None] to broadcast correctly
        """
        base_name = self._print(expr.base)
        indices = expr.indices

        if all(getattr(index, "is_Integer", False) for index in indices):
            return f"{base_name}[{', '.join(str(int(index)) for index in indices)}]"
        if self._index_context is None:
            return base_name

        max_dims = self._index_context["max_dims"]
        index_positions = self._index_context["positions"]

        # If this indexed expr has the same dimensionality as max, no broadcasting needed
        if len(indices) >= max_dims:
            return base_name

        covered_axes = set()  # broadcasting dims are added for the axes this expr does not cover
        for idx in indices:
            if idx in index_positions:
                covered_axes.add(index_positions[idx])

        # Build slice notation: [:, None, :, None, ...] where : is for axes we have, None is for axes we're missing
        slices = []
        for axis in range(max_dims):
            if axis in covered_axes:
                slices.append(":")
            else:
                slices.append("None")

        return f"{base_name}[{', '.join(slices)}]"

    def _print_Sum(self, expr):
        """Convert SymPy Sum to jnp.sum for array operations.

        Handles patterns with single, multi-index, or nested sums:

        Single index (full reduction):
        - Sum(x[i], (i, 0, n-1)) -> jnp.sum(x)
        - Sum(x[i]*y[i], (i, 0, n-1)) -> jnp.sum(x*y)

        Multi-index (partial reduction - row/column-wise):
        - Sum(a[i,j], (j, 0, m-1)) -> jnp.sum(a, axis=1)  # sum over j (cols), keep i (rows)
        - Sum((a[i,j] - b[i,j])**2, (j, 0, m-1)) -> jnp.sum((a - b)**2, axis=1)

        Nested sums (full reduction over multiple indices):
        - Sum(a[i,j], (i, 0, n-1), (j, 0, m-1)) -> jnp.sum(a)  # full reduction

        The dummy index position determines the axis: for a[i,j], i=axis0, j=axis1.
        Summing over j means axis=1. The remaining index i yields the output shape.
        """
        from sympy import Indexed, preorder_traversal

        func = expr.function  # The expression being summed
        limits = expr.limits  # ((i, lower, upper), (j, lower, upper), ...)

        if not limits:
            # No limits - just print the function
            return f"{self._module}.sum({self._print(func)})"

        # Collect ALL dummy variables from all limits
        dummies = [lim[0] for lim in limits]

        # Find all indexed expressions and determine axes from index positions
        axes = []  # List of axes to reduce over
        max_indices = 0
        remaining_indices = set()  # Indices that remain after reduction

        for sub_expr in preorder_traversal(func):
            if isinstance(sub_expr, Indexed):
                indices = sub_expr.indices
                if len(indices) > max_indices:
                    max_indices = len(indices)
                # Find positions of all dummies in this indexed expression
                for idx, index_sym in enumerate(indices):
                    if index_sym in dummies:
                        if idx not in axes:
                            axes.append(idx)
                    else:
                        remaining_indices.add(index_sym)

        # Replace indexed expressions: remove the summed indices
        result = func
        for sub_expr in list(preorder_traversal(func)):
            if isinstance(sub_expr, Indexed):
                has_dummy = any(d in sub_expr.indices for d in dummies)
                if has_dummy:
                    # Replace indexed expr with its base array
                    result = result.subs(sub_expr, sub_expr.base)

        # Generate code with appropriate axis specification
        n_axes_to_reduce = len(axes)
        if n_axes_to_reduce == max_indices or n_axes_to_reduce == 0:
            # Full reduction: summing over ALL indices -> scalar
            return f"{self._module}.sum({self._print(result)})"
        elif n_axes_to_reduce == 1:
            # Partial reduction over single axis
            axis = axes[0]
            sum_code = f"{self._module}.sum({self._print(result)}, axis={axis})"

            # Check if we need to add broadcasting dimensions
            if self._index_context is not None:
                ctx_max_dims = self._index_context["max_dims"]
                ctx_positions = self._index_context["positions"]

                # The Sum result has (max_indices - 1) dimensions
                result_dims = max_indices - 1

                if result_dims < ctx_max_dims:
                    covered_axes = set()
                    for idx in remaining_indices:
                        if idx in ctx_positions:
                            covered_axes.add(ctx_positions[idx])

                    # Build slice notation
                    slices = []
                    for ax in range(ctx_max_dims):
                        if ax in covered_axes:
                            slices.append(":")
                        else:
                            slices.append("None")

                    sum_code = f"({sum_code})[{', '.join(slices)}]"

            return sum_code
        else:
            axes_tuple = tuple(sorted(axes))  # back to front, so earlier axis numbers stay valid
            return f"{self._module}.sum({self._print(result)}, axis={axes_tuple})"

    def _convolve(self, x, k):
        """The JAX form: ``jax.scipy.signal.fftconvolve`` of one column, mapped by one ``vmap`` over axis 1 for each trailing axis of ``x``, so a ``(time, variable, node)`` signal is mapped over its variables and, inside, over its nodes."""
        column = "lambda _c: jax.scipy.signal.fftconvolve(_c, _k, 'valid')"
        nest = f"(lambda _nest: _nest(_nest, _x.ndim - 1))(lambda _nest, _n: ({column}) if _n == 0 else jax.vmap(_nest(_nest, _n - 1), in_axes=1, out_axes=1))"
        return f"(lambda _x, _k: {nest}(_x))({x}, {k})"

    def _sampled_convolve(self, X, k, s):
        """The JAX form, computed as tvboptim's ``HRFBold`` computes its ``'valid'`` samples so the two agree bit for bit.

        ``X`` is ``[time, channel, node]``. Nothing is emitted while the valid length does not exceed ``s``. Otherwise the route is chosen from the static shapes as tvboptim chooses it: one reversed-kernel dot per retained sample where that is no more work than one padded FFT (``n_emit * len(k) <= L * max(1, log2(L))`` for the power of two ``L`` covering the full convolution), else the FFT convolution of every channel and node, sampled at ``[s::s]``.
        """
        direct = f"jax.lax.map(lambda _i: jnp.tensordot(_k[::-1], jax.lax.dynamic_slice_in_dim(_x, _i, _k.shape[0], axis=0), axes=(0, 0)), jnp.arange({s}, _v, {s}))"
        fft = f"jax.vmap(lambda _c: jax.vmap(lambda _s: jax.scipy.signal.fftconvolve(_s, _k, mode='valid'), in_axes=1, out_axes=1)(_c), in_axes=1, out_axes=1)(_x)[{s}::{s}]"
        fft_work = (
            "(lambda _l: _l * max(1, _l.bit_length() - 1))(1 << (max(1, _x.shape[0] + _k.shape[0] - 1) - 1).bit_length())"
        )
        route = f"({direct} if ((_v - 1) // {s}) * _k.shape[0] <= {fft_work} else {fft})"
        return f"(lambda _x, _k: (lambda _v: _x[:0] if _v <= {s} else {route})(_x.shape[0] - _k.shape[0] + 1))({X}, {k})"


class PythonCodePrinter(_PythonKeywordsMixin, _PythonCodePrinter):
    """Plain-Python code printer for TVBO symbolic expressions.

    Extends SymPy's `PythonCodePrinter` to run non-strict (partial printing of unknown constructs) and adds `ceil`, `sign`, and the `ARRAY_FUNCTION_MAPPINGS["python"]` vocabulary. `Piecewise` is rendered as nested conditional expressions and `sign(x)` as an inline comparison, so the output depends only on `math` and the standard library.

    Args:
        settings: Printer settings forwarded to the SymPy base printer; `strict` defaults to `False`.
    """

    def __init__(self, settings=None):
        settings = settings or {}
        # Be lenient: allow partial printing for unknown constructs
        settings.setdefault("strict", False)
        super().__init__(settings=settings)

        # Add additional math functions not in the base printer
        self.known_functions.update(
            {
                "ceil": "math.ceil",
                "sign": "math.copysign(1, {0})",  # Python's math doesn't have sign directly
            }
        )
        # Add array function mappings
        self.known_functions.update(ARRAY_FUNCTION_MAPPINGS["python"])

    def _print_Piecewise(self, expr):
        # Basic nested conditional for plain Python
        args = expr.args
        default = self._print(args[-1][0])
        result = default

        for value, condition in reversed(args[:-1]):
            condition_str = self._print(condition)
            value_str = self._print(value)
            result = f"({value_str} if {condition_str} else {result})"

        return result

    def _print_sign(self, expr):
        # sign(x) -> (1 if x > 0 else (-1 if x < 0 else 0))
        arg = self._print(expr.args[0])
        return f"(1 if {arg} > 0 else (-1 if {arg} < 0 else 0))"


class Brian2Printer(PythonCodePrinter):
    """Code printer for Brian2 equation strings.

    Brian2's equation DSL is Python-like but expects **unqualified** function names (``exp``, ``sin``, ``abs`` …), not the ``math.``-prefixed forms SymPy's ``PythonCodePrinter`` emits — Brian2 resolves them against its own runtime functions so the same equation compiles under any codegen target. Otherwise the plain-Python scalar printing (including the nested-conditional ``Piecewise``, which Brian2 accepts) is exactly what a per-neuron Brian2 equation needs. Units are not printed here — they are carried by the Brian2 namespace and the ``: dimension`` annotations the template adds.
    """

    # SymPy function name -> Brian2 function name (all unqualified).
    _BRIAN2_FUNCTIONS = {
        "exp": "exp",
        "log": "log",
        "log10": "log10",
        "sqrt": "sqrt",
        "sin": "sin",
        "cos": "cos",
        "tan": "tan",
        "sinh": "sinh",
        "cosh": "cosh",
        "tanh": "tanh",
        "asin": "arcsin",
        "acos": "arccos",
        "atan": "arctan",
        "floor": "floor",
        "ceiling": "ceil",
        "ceil": "ceil",
        "Abs": "abs",
        "sign": "sign",
    }

    def __init__(self, settings=None):
        super().__init__(settings=settings)
        # Override the math.-qualified names inherited from PythonCodePrinter.
        self.known_functions.update(self._BRIAN2_FUNCTIONS)

    def _print_sign(self, expr):
        # Brian2 has a native sign().
        return f"sign({self._print(expr.args[0])})"

    def _print_Piecewise(self, expr):
        """A comparison's 0/1 indicator, ``Piecewise((1, c), (0, True))``, as Brian2's ``int(c)``: its equations have no conditional expression, and ``int`` of a comparison is how they write one as a number. Any other ``Piecewise`` prints as :class:`PythonCodePrinter` prints it."""
        if len(expr.args) == 2 and expr.args[0].expr == 1 and expr.args[1].expr == 0 and expr.args[1].cond == S.true:
            return f"int({self._print(expr.args[0].cond)})"
        return super()._print_Piecewise(expr)


class TVBEquationPrinter(NumPyPrinter):
    """Print an expression for TVB's ``Equation.equation`` DSL.

    TVB evaluates that string with `numexpr` (falling back to `eval` against ``numpy.__dict__``), a vocabulary narrower than NumPy's in three ways: names are unqualified, comparisons are operators rather than ``numpy.greater`` calls, and boolean connectives are bitwise. Everything else is NumPy — in particular a `Piecewise` still lowers to ``where(...)`` through the one shared `_print_Piecewise`, which is what makes a conditional stimulus array-safe. Rendering one as a Python ``a if c else b`` instead, as TVBO did before, produces a string `numexpr` refuses outright.

    The relational and boolean methods come from `StrPrinter`, whose operator spelling is exactly the accepted one but for the two equalities, which it writes as SymPy's ``Eq`` and ``Ne``.
    """

    _print_Relational = StrPrinter._print_Relational
    _print_And = StrPrinter._print_And
    _print_Or = StrPrinter._print_Or
    _print_Not = StrPrinter._print_Not

    def __init__(self, settings=None):
        super().__init__(settings=settings, module="")

    def _print_Equality(self, expr):
        return f"{self._print(expr.lhs)} == {self._print(expr.rhs)}"

    def _print_Unequality(self, expr):
        return f"{self._print(expr.lhs)} != {self._print(expr.rhs)}"
