"""The array functions of an equation, printed for the libraries that work on whole arrays."""

from tvbo.generate.printing.array_calls import ARRAY_FUNCTION_PRINTERS, SPECTRAL_SIGNATURE, operand
from tvbo.specify.elaboration.axis_rules import counts_from_end, dims_reader, is_static, may_count_from_end


class ArrayFunctionPrinterMixin:
    """Shared printer hooks + backend-abstracted array primitives.

    Routes array primitives (``concatenate``, ``subsample``, ``mode_dot``, …) through ``ARRAY_FUNCTION_PRINTERS`` and ``Piecewise`` through ``_where3``, deferring to the parent printer otherwise. Kept as a mixin listed first in the MRO so ``super()`` resolves to the concrete SymPy printer base.

    The ``_*`` primitive methods below emit the **numpy/jax** forms (Python, 0-based slicing). ``JuliaPrinter`` overrides the ones whose syntax differs (1-based, ``end``-relative indexing), so each array op is defined once as a backend-agnostic handler and only its differing syntax is overridden per backend.
    """

    # --- routing ---
    def _print_Piecewise(self, expr):
        """The pieces as nested conditionals of the printer's own (`_where3`), the last piece innermost."""
        *pieces, (default, _) = expr.args
        text = self._print(default)
        for value, condition in reversed(pieces):
            text = self._where3(self._print(condition), self._print(value), text)
        return text

    def _print_Min(self, expr):
        return self._static_minmax("min", expr.args) if is_static(expr) else self._minmax("minimum", expr.args)

    def _print_Max(self, expr):
        return self._static_minmax("max", expr.args) if is_static(expr) else self._minmax("maximum", expr.args)

    def _print_floor(self, expr):
        """``floor`` of a value known when the code is generated (:func:`tvbo.specify.elaboration.axis_rules.is_static`) as a Python int, which can set a length under ``jit``; any other as the backend's elementwise ``floor``."""
        if is_static(expr):
            return self._static_floor(self._print(expr.args[0]))
        parent = getattr(super(), "_print_floor", None)
        return parent(expr) if parent else self._print_Function(expr)

    def _static_minmax(self, name, args):
        """``Min``/``Max`` of values known when the code is generated as Python's ``min``/``max``, so the result stays a Python number under ``jit``."""
        return f"{name}({', '.join(self._print(arg) for arg in args)})"

    def _static_floor(self, x):
        """``floor`` of a value known when the code is generated, as a Python int."""
        return f"int(({x}) // 1)"

    dims_env: dict = {}
    """The axis names of each symbol an expression reads, set by :func:`render_expression` so a primitive may name the axis it acts on (``sum_axis(x, node)``); empty, only a position names an axis."""

    dims_calls: dict = {}
    """The axes a call to each function the expression names leaves (:data:`tvbo.specify.elaboration.axis_calls.Calls`), set by :func:`render_expression` beside :attr:`dims_env`."""

    def _operand_dims(self, node):
        """The axis names *node*'s value carries, followed through :attr:`dims_env` and :attr:`dims_calls` in one pass per printer (:func:`tvbo.specify.elaboration.axis_rules.dims_reader`), or ``None`` where they cannot be followed."""
        if "_dims_of" not in vars(self):
            self._dims_of = dims_reader(self.dims_env, self.dims_calls)
        return self._dims_of(node)

    def _print_Float(self, expr):
        """A double-precision float as a literal that parses back to the same double.

        SymPy prints a 53-bit ``Float`` at 15 significant digits, which drops the last bits of a value such as ``1/3`` or ``0.1 + 0.2``; such a value is printed as Python's shortest round-tripping ``repr`` instead, and every other literal keeps SymPy's text.
        """
        printed = super()._print_Float(expr)
        if expr._prec != 53:
            return printed
        try:
            exact = float(printed) == float(expr)
        except ValueError:
            exact = False
        return printed if exact else repr(float(expr))

    def _print_Function(self, expr):
        handler = ARRAY_FUNCTION_PRINTERS.get(expr.func.__name__)
        if handler is not None:
            return handler(self, expr)
        return self._named_call(expr)

    def _named_call(self, expr):
        """The call as the printer's own function table spells it."""
        return super()._print_Function(expr)

    # --- backend-abstracted array primitives (numpy/jax defaults) ---
    def _afn(self, name):
        """Module-qualify an array function, e.g. ``jnp.take``.

        A printer with no module prefix emits the bare name, for the targets that resolve the array vocabulary themselves rather than through an import — TVB's `numexpr`-evaluated equation DSL, and Brian2's.
        """
        return f"{self._module}.{name}" if self._module else name

    def _minmax(self, name, args):
        """Fold ``Min``/``Max`` into nested elementwise calls.

        SymPy's own numpy printer emits ``functools.reduce(numpy.minimum, [...])``, which needs a ``functools`` import that generated modules do not carry — an undefined name in code that is otherwise valid. Nesting the binary primitive needs no import and stays elementwise, so it broadcasts like every other term.
        """
        rendered = [self._print(arg) for arg in args]
        folded = rendered[0]
        for nxt in rendered[1:]:
            folded = f"{self._afn(name)}({folded}, {nxt})"
        return folded

    def _where3(self, cond, a, b):
        return f"{self._afn('where')}({cond}, {a}, {b})"

    def _cat(self, arrays, axis):
        return f"{self._afn('concatenate')}([{', '.join(arrays)}], axis={axis})"

    def _transpose(self, base):
        return f"{base}.T"

    def _mat_dot(self, a, b):
        return f"{self._afn('dot')}({a}, {b})"

    def _outer(self, a, b):
        """``outer(a, b)``: the rank-1 outer product ``a_i b_j`` (a mean/co-moment update)."""
        return f"{self._afn('outer')}({a}, {b})"

    def _diag(self, base):
        """``diag(M)``: the main diagonal of the trailing two axes of ``M``, its leading axes kept, so a matrix gives one vector and a stack of matrices one per matrix."""
        return f"{self._afn('diagonal')}({base}, axis1=-2, axis2=-1)"

    def _zero_diagonal(self, base):
        """``zero_diagonal(M)``: ``M`` with its main diagonal set to 0 (e.g. FC self-links)."""
        # ``M - diag(diag(M))``: extract the diagonal, embed it back as a diagonal matrix, subtract -> exact-zero diagonal (M_ii - M_ii), off-diagonal untouched. Byte-identical to a scatter-set of the diagonal to 0.
        return f"({base} - {self._afn('diag')}({self._afn('diag')}({base})))"

    def _matmul(self, a, b):
        """``matmul(A, B)``: the ordinary matrix product ``A @ B`` (e.g. the ``Xᵀ X`` co-moment)."""
        # Parenthesize both operands: `@` and `/`/`*` share precedence and left-associate, so `A @ B/c` would parse as `(A @ B)/c`. matmul(hhd, pg/nrm) must stay hhd @ (pg/nrm).
        return f"(({a}) @ ({b}))"

    def _reduce_axis(self, fn, base, axis, keepdims=False):
        kw = ", keepdims=True" if keepdims else ""
        return f"{self._afn(fn)}({base}, axis={axis}{kw})"

    def _gather(self, base, idx):
        """``take(x, idx)``: gather ``x`` by an integer index array; the result takes the shape of ``idx`` (a 2-D k-ring neighbour gather, a scatter-read, …)."""
        # numpy/jax: `take` with an int index array returns the index array's shape (a fancy-index gather). JuliaPrinter overrides for 1-based indexing.
        return f"{self._afn('take')}({base}, {idx})"

    def _scatter_sum(self, values, index, size):
        """``scatter_sum(values, index, size)``: ``size`` slots, each the sum of the entries of ``values`` whose entry in ``index`` names that slot, as ``numpy.add.at`` accumulates them: a slot named twice adds both entries, and a slot no entry names stays 0. ``index`` has the shape of ``values`` and names slots 0 to ``size - 1``, as a mesh's faces name the vertices a per-corner field of the faces sums onto.

        NumPy accumulates into fresh zeros in place; :class:`JaxPrinter` writes the functional ``.at[index].add``.
        """
        accumulate = f"(lambda _z: ({self._afn('add.at')}(_z, _i, _v), _z)[1])"
        return f"(lambda _v, _i: {accumulate}({self._slots(size)}))({values}, {index})"

    def _slots(self, size):
        """The fresh zeros ``scatter_sum`` accumulates the values ``_v`` into: ``size`` of them, in the values' dtype."""
        return f"{self._afn('zeros')}({self._length(size, 'scatter_sum(values, index, size)', 'size')}, _v.dtype)"

    # --- graph-construction primitives (Procedural GraphGenerator DAG) ---
    def _pairwise_distance(self, pos):
        """`||p_i - p_j||`: broadcast `[n,1,d]` against `[1,n,d]` and reduce the coordinate axis.

        Built from `_expand_dims` rather than a literal `[:, None, :]` slice, so the expansion carries no Python indexing syntax and a backend that spells broadcasting differently overrides `_expand_dims` alone instead of re-deriving the formula. That is the pattern for this whole group: expressed through the reduction and array primitives above, so a backend implementing those inherits these for free.

        ``pairwise_distance(pos)`` gives the [n, n] euclidean distance matrix between the rows of ``pos`` ([n, d] positions): the distance kernel every spatially-embedded generator starts from (Koller's 2-D sheet, Roberts 2019, Pang 2023).
        """
        rows = self._expand_dims(pos, 1)
        cols = self._expand_dims(pos, 0)
        return f"{self._afn('sqrt')}({self._afn('sum')}(({rows} - {cols})**2, axis=-1))"

    def _expand_dims(self, base, axis):
        return f"{self._afn('expand_dims')}({base}, {axis})"

    def _grid_positions(self, nx, ny, x_extent, y_extent):
        """``grid_positions(nx, ny, x_extent, y_extent)``: the [nx*ny, 2] coordinates of a regular lattice spanning [0, x_extent] x [0, y_extent], ordered x-major (row k = (x[k//ny], y[k%ny])).

        Node ORDER is part of the contract, not an implementation detail. A connectome's row order is its node identity, so a layout that ordered nodes differently would silently permute every downstream per-node quantity.

        Built from a flat index rather than meshgrid+reshape so the expansion needs only arange/stack, which every backend's function table already carries.

        The spacing denominators are floored at 1 because a degenerate axis (nx or ny of 1 — a line of nodes, the standard 1-D neural-field layout) otherwise divides by zero. With nx=1 every ``k // ny`` is 0, so the coordinate is 0 regardless of the spacing, which is exactly what ``linspace(0, extent, 1)`` returns.
        """
        k = f"{self._afn('arange')}({nx} * {ny})"
        dx = f"({x_extent} / {self._afn('maximum')}({nx} - 1, 1))"
        dy = f"({y_extent} / {self._afn('maximum')}({ny} - 1, 1))"
        px = f"(({k} // {ny}) * {dx})"
        py = f"(({k} % {ny}) * {dy})"
        return f"{self._afn('stack')}([{px}, {py}], axis=-1)"

    def _fill_diagonal(self, base, value):
        """``base`` with its main diagonal replaced by ``value``, off-diagonal untouched.

        Written as a ``where`` over an identity mask rather than an in-place scatter so it stays functional and therefore valid under jax tracing.

        ``fill_diagonal(M, v)`` is the declarative form of "no self-connections": a generator sets the diagonal to ``inf`` before a decaying distance kernel (so the kernel evaluates to 0 there) or to 0 after one. It generalises ``zero_diagonal``, which is the v=0 special case.
        """
        eye = f"{self._afn('eye')}({self._shape(base, 0)})"
        return self._where3(f"{eye} > 0", value, base)

    def _gaussian_pdf(self, pos, mean, cov):
        """Isotropic multivariate-normal density at each row of ``pos``.

        ``exp(-||p - mu||^2 / 2c) / (2*pi*c)^(d/2)``, with ``mean`` a coordinate tuple and ``cov`` the isotropic scalar variance (covariance matrix ``cov * I``), matching the sink/source Gaussian fields that build a spatial gradient.
        """
        d = f"({pos} - {self._afn('asarray')}({mean}))"
        sq = f"{self._afn('sum')}({d}**2, axis=-1)"
        norm = f"(2 * {self._afn('pi')} * {cov})**({self._shape(pos, -1)} / 2)"
        return f"({self._afn('exp')}(-{sq} / (2 * {cov})) / {norm})"

    def _normalize(self, base, axis):
        """``base`` divided by its sum along ``axis``.

        A zero sum is divided by 1 instead, leaving that slice as zeros. Without the guard an unconnected node — which a stochastic connection mask produces routinely at low density — yields an all-NaN column that propagates silently into the connectome instead of a harmless zero column.
        """
        total = self._reduce_axis("sum", base, axis, keepdims=True)
        return f"({base} / {self._where3(f'{total} == 0', '1', total)})"

    def _minmax_rescale(self, x, lo, hi):
        """``x`` affinely mapped from its own [min, max] onto [lo, hi] (e.g. a difference-of-Gaussians field rescaled to [-1, 1] as a gradient template).

        A constant input has zero span; it maps to the MIDPOINT of the target interval rather than dividing by zero. That keeps a degenerate field neutral (a flat field rescaled to [-1, 1] becomes 0, matching what a hand-written generator special-cases it to) instead of emitting NaN everywhere.
        """
        xmin, xmax = f"{self._afn('min')}({x})", f"{self._afn('max')}({x})"
        span = f"({xmax} - {xmin})"
        safe = self._where3(f"{span} == 0", "1", span)
        scaled = f"({lo} + (({x} - {xmin}) / {safe}) * ({hi} - {lo}))"
        midpoint = f"(({lo} + {hi}) / 2)"
        return self._where3(f"{span} == 0", midpoint, scaled)

    def _eigvals(self, base):
        """``eigvals(M)``: the eigenvalues of ``M`` (spectral-radius rescaling of a reservoir substrate reads ``max(abs(eigvals(M)))``)."""
        return f"{self._linalg('eigvals')}({base})"

    def _pinv(self, M, rtol):
        """``pinv(M, rtol)``: the Moore-Penrose pseudo-inverse of ``M``, singular values at or below ``rtol`` times the largest treated as zero, as ``numpy.linalg.pinv(M, rtol=rtol)`` computes it.

        ``rtol`` is an argument rather than a default because the defaults differ: numpy cuts at 1e-15 of the largest singular value, JAX at ten times ``max(M.shape)`` machine epsilons, so a near-singular design would get a different inverse on each backend.
        """
        return f"{self._linalg('pinv')}({M}, rtol={rtol})"

    def _rankdata(self, x, axis):
        """``rankdata(x, axis)``: the 1-based rank of each element of ``x`` among the elements that share its other indices, ties given their average rank, as ``scipy.stats.rankdata(x, method='average', axis=axis)`` computes it.

        Written as counts rather than a sort, so it is one broadcast expression on every backend: an element's rank is the number of elements below it, plus half the number equal to it (itself included), plus one half. The comparison holds the square of the axis length in booleans. NaN compares unequal to everything, so ``x`` must hold none; scipy would return NaN ranks. ``x`` is bound once through a lambda, so a compound operand is evaluated once.
        """
        this, other = (axis + 1, axis) if axis >= 0 else (axis, axis - 1)
        pairs = self._expand_dims("_x", other), self._expand_dims("_x", this)
        below = self._reduce_axis("sum", f"({pairs[0]} < {pairs[1]})", this)
        equal = self._reduce_axis("sum", f"({pairs[0]} == {pairs[1]})", this)
        return f"(lambda _x: {below} + ({equal} + 1) / 2)({x})"

    def _length(self, value, signature, name):
        """*value* as the integral length a shape needs, checked in the emitted code: ``512`` and ``512.0`` pass as ``512``, anything else raises naming the primitive and the argument, so a length that arrives as a float from a derived parameter is never rounded in silence.

        Emitted inline, so a kit stays self-contained. A traced value cannot set a shape, and ``float()`` of a tracer raises the backend's own concretization error at the same point.
        """
        message = f"{signature}: {name} must be an integral length (512 or 512.0), got %r"
        return f"(lambda _n: int(_n) if float(_n).is_integer() else (_ for _ in ()).throw(ValueError({message!r} % (_n,))))({value})"

    def _hann(self, n):
        """``hann(n)``: the periodic Hann window of ``n`` samples, ``0.5 - 0.5 cos(2 pi k / n)``, which is ``scipy.signal.get_window('hann', n)`` and the window ``scipy.signal.welch`` uses by default; a one-sample window is ``[1]``, as scipy has it."""
        return f"(lambda _m: {self._hann_of_m()})({self._length(n, 'hann(n)', 'n')})"

    def _hann_of_m(self):
        """The window of :meth:`_hann` over the ``_m`` samples an enclosing lambda binds."""
        return self._where3(
            "_m == 1", "1.0", f"(0.5 - 0.5 * {self._afn('cos')}(2 * {self._afn('pi')} * {self._afn('arange')}(_m) / _m))"
        )

    def _rfftfreq(self, n, d):
        """``rfftfreq(n, d)``: the frequencies of a real FFT of length ``n`` at sample spacing ``d``, ``k / (n d)`` for ``k`` up to ``n // 2``, as ``numpy.fft.rfftfreq`` gives them; the frequency axis of ``welch`` with ``d = 1 / fs``."""
        return f"{self._afn('fft.rfftfreq')}({self._length(n, 'rfftfreq(n, d)', 'n')}, {d})"

    def _welch(self, x, w, fs, noverlap, nfft, *, detrend, scaling):
        """``welch(x, window, fs, noverlap, nfft, detrend[, scaling])``: Welch's power spectral density of ``x`` along its leading (time) axis, one-sided and density-scaled, or a power spectrum with ``scaling`` ``spectrum``, as ``scipy.signal.welch(x, fs, window, len(window), noverlap, nfft, detrend, scaling=scaling, axis=0)`` computes it: the segments' densities of :meth:`_spectral`, averaged over segments. The result has ``nfft // 2 + 1`` rows, at ``rfftfreq(nfft, 1 / fs)``, and the trailing axes of ``x``."""

        def average(power, weights, trailing):
            return f"{self._afn('mean')}({power}, axis=0) * {self._afn('reshape')}({weights}, (-1,) + {trailing})"

        return self._spectral("welch", x, w, fs, noverlap, nfft, detrend, scaling, average)

    def _spectrogram(self, x, w, fs, noverlap, nfft, *, detrend, scaling):
        """``spectrogram(x, window, fs, noverlap, nfft, detrend[, scaling])``: the one-sided, density-scaled power of each segment of ``x`` along its leading (time) axis, or its power with ``scaling`` ``spectrum``, as ``scipy.signal.spectrogram(x, fs, window, len(window), noverlap, nfft, detrend, scaling=scaling, axis=0)`` computes it: the segments' densities of :meth:`_spectral`, frequency first. The result is frequency (``nfft // 2 + 1`` rows, at ``rfftfreq(nfft, 1 / fs)``) by segment by the trailing axes of ``x``; segment ``i`` is centred on sample ``i * (len(window) - noverlap) + len(window) / 2``."""

        def per_segment(power, weights, trailing):
            return f"{self._afn('moveaxis')}({power}, 0, 1) * {self._afn('reshape')}({weights}, (-1, 1) + {trailing})"

        return self._spectral("spectrogram", x, w, fs, noverlap, nfft, detrend, scaling, per_segment)

    def _spectral(self, primitive, x, w, fs, noverlap, nfft, detrend, scaling, assemble):
        """The segment densities ``welch`` averages and ``spectrogram`` keeps, which *assemble* lays out.

        ``x`` is cut into segments of ``len(window)`` samples, ``len(window) - noverlap`` apart, a trailing remainder dropped. With ``detrend`` each segment's mean is removed first (scipy's ``'constant'``). Each segment is multiplied by ``window`` and transformed by a real FFT of length ``nfft``. *assemble* receives the squared magnitudes (segment by frequency by the trailing axes of ``x``), the one-sided weights (2 on every bin but DC and an even ``nfft``'s Nyquist bin, 1 there) and the trailing axes' broadcast shape, and the result is divided by ``fs * sum(window**2)``, power per unit frequency, or with ``scaling`` ``spectrum`` by ``sum(window)**2``, power, as scipy scales them. ``x`` and ``window`` are bound once through a lambda, so each is evaluated once however often the formula reads it.
        """
        af, X, W, n = self._afn, "_x", "_w", "_n"
        length = f"{W}.shape[0]"
        starts = f"{af('arange')}(0, {X}.shape[0] - {length} + 1, {length} - _o)"
        seg = f"{X}[{starts}[:, None] + {af('arange')}({length})[None, :]]"
        if detrend:
            seg = f"({seg} - {af('mean')}({seg}, axis=1, keepdims=True))"
        trailing = f"(1,) * ({X}.ndim - 1)"
        power = f"{af('abs')}({af('fft.rfft')}({seg} * {af('reshape')}({W}, (1, -1) + {trailing}), n={n}, axis=1)) ** 2"
        k = f"{af('arange')}({n} // 2 + 1)"
        weights = f"{af('where')}(({k} == 0) | (2 * {k} == {n}), 1, 2)"
        signature = SPECTRAL_SIGNATURE.format(primitive)
        lengths = f"{self._length(noverlap, signature, 'noverlap')}, {self._length(nfft, signature, 'nfft')}"
        scale = f"({fs}) * {af('sum')}({W} ** 2)" if scaling == "density" else f"{af('sum')}({W}) ** 2"
        return f"(lambda _x, _w, _o, _n: {assemble(power, weights, trailing)} / ({scale}))({x}, {w}, {lengths})"

    def _histogram(self, x, n_bins, lower, upper, *, density):
        """``histogram(x, n_bins, lower, upper, density)``: the number of entries of ``x``, read flat, in each of ``n_bins`` bins of equal width from ``lower`` to ``upper``, as ``numpy.histogram(x, n_bins, (lower, upper))`` cuts them: each bin closed below and open above, the last closed on both sides, an entry outside the range or NaN not counted. With ``density`` each count is divided by the bin width and the total count, so the result integrates to 1 over the range.

        ``n_bins`` fixes the result's length, so it is an integer known when the code is compiled; ``lower`` and ``upper`` may be traced. The curated ``tvbo:functions/Histogram`` is the analysis function that also returns the edges and centres and takes a mask; this primitive is the count alone, inside an equation.
        """
        signature = "histogram(x, n_bins, lower, upper, density)"
        bins = self._length(n_bins, signature, "n_bins")
        return f"{self._afn('histogram')}({x}, bins={bins}, range=({lower}, {upper}), density={density})[0]"

    def _corrcoef(self, M):
        """``corrcoef(M)``: the Pearson correlation between the rows of ``M``, as ``numpy.corrcoef(M)`` computes it, a matrix with one row and column per row of ``M``. The functional connectivity of a time-by-node series ``x`` is ``corrcoef(transpose(x))``, which is ``numpy.corrcoef(x, rowvar=False)``. Two vectors are correlated by ``pearson``."""
        return f"{self._afn('corrcoef')}({M})"

    def _off_diagonal(self, M):
        """``off_diagonal(M)``: the entries of the square matrix ``M`` off its main diagonal, flat and row by row, which is ``M[~numpy.eye(n, dtype=bool)]``; leading axes of ``M`` are kept, so a stack of matrices gives one row of entries per matrix.

        The entries are gathered by index, not by a boolean mask, so the result has a shape known when the code is compiled: entry ``k`` is row ``k // (n - 1)`` and column ``k % (n - 1)``, moved one to the right where it reaches the diagonal. ``M`` is bound once, so an expression passed as ``M`` is evaluated once.
        """
        n = "_m.shape[-1]"
        step = f"max({n} - 1, 1)"
        k = f"{self._afn('arange')}({n} * ({n} - 1))"
        return f"(lambda _m: (lambda _r, _c: _m[..., _r, _c + (_c >= _r)])({k} // {step}, {k} % {step}))({M})"

    def _tukey(self, n, alpha):
        """``tukey(n, alpha)``: the periodic Tukey window of ``n`` samples, which is ``scipy.signal.windows.tukey(n, alpha, sym=False)`` and ``scipy.signal.get_window(('tukey', alpha), n)``, the default window of ``scipy.signal.spectrogram`` at ``alpha = 0.25``.

        A cosine taper rises over the first ``floor(alpha n / 2) + 1`` samples and falls over the last ``floor(alpha n / 2)``, and the samples between are 1. Each taper is written as scipy writes it, so the numpy form matches scipy bit for bit. ``alpha <= 0`` is the rectangular window and ``alpha >= 1`` the periodic Hann window (:meth:`_hann`), as scipy has them, and a one-sample window is ``[1]``. ``alpha`` decides which formula runs, so it is a number when the code runs, not a traced value.
        """
        af = self._afn
        k, edge = f"{af('arange')}(_m)", f"{af('floor')}(_a * _m / 2.0)"
        rise = f"0.5 * (1 + {af('cos')}({af('pi')} * (-1 + 2.0 * {k} / _a / _m)))"
        fall = f"0.5 * (1 + {af('cos')}({af('pi')} * (-2.0 / _a + 1 + 2.0 * {k} / _a / _m)))"
        taper = self._where3(f"{k} <= {edge}", rise, self._where3(f"{k} >= _m - {edge}", fall, "1.0"))
        length = self._length(n, "tukey(n, alpha)", "n")
        return f"(lambda _m, _a: {af('ones')}(_m) if _a <= 0 or _m == 1 else {self._hann_of_m()} if _a >= 1 else {taper})({length}, {alpha})"

    def _boxcar(self, n):
        """``get_window('boxcar', n)``: the rectangular window, ``n`` ones."""
        return f"{self._afn('ones')}({self._length(n, 'boxcar(n)', 'n')})"

    def _linalg(self, name):
        """Module path for a linear-algebra routine (``np.linalg.eigvals``)."""
        return self._afn(f"linalg.{name}")

    def _sample(self, distribution, key, substream, params, shape):
        """A draw from ``distribution`` given explicit PRNG state and a sub-stream index.

        ``substream`` selects an independent stream derived from the generator's base seed, so two draws in one procedure are independent *and* every backend derives them the same structural way (here a freshly-seeded Generator; under jax a folded key). Without it, backends would differ in how draws decorrelate — the silent cross-backend divergence the RNG contract exists to prevent.
        """
        shape_arg = f", size=({', '.join(shape)},)" if shape else ""
        rng = f"{self._afn('random.default_rng')}({key} + {substream})"
        return f"{rng}.{distribution}({', '.join(params)}{shape_arg})"

    def _pearson(self, x, y):
        """``pearson(x, y)``: the Pearson correlation of two FLAT/1-D operands, reduced over all elements.

        This is the per-step, node-collapsing correlation an observer needs (e.g. corr(in-strength, flow-potential) for one timestep); it is NOT a columnwise correlation of 2-D operands. Distinct from the loss-helper ``correlation`` in ``codegen/functions.py``, which is a preserved call to a generated function, not an inline-expanded expression primitive.
        """
        # Pearson r over the shared axis, expanded into the reduction primitives so it is backend-agnostic: sum(xc*yc) / sqrt(sum(xc^2)*sum(yc^2)), xc = x - mean(x).
        xc = f"({x} - {self._afn('mean')}({x}))"
        yc = f"({y} - {self._afn('mean')}({y}))"
        num = f"{self._afn('sum')}({xc} * {yc})"
        den = f"{self._afn('sqrt')}({self._afn('sum')}({xc}**2) * {self._afn('sum')}({yc}**2))"
        return f"({num} / {den})"

    def _spearman(self, x, y, mask):
        """``spearman(x, y, mask)``: Spearman's rank correlation of ``x`` and ``y`` over the entries where ``mask`` is nonzero, ties given their average rank, which is ``scipy.stats.spearmanr`` of the kept entries alone.

        The three are read flat, entry by entry, so they hold the same number of entries, as a padded group's vertices and its mask do. An entry the mask leaves out is excluded twice. It is counted in no kept entry's rank: each kept entry's rank is the number of kept entries below it, plus half the number tied with it, itself included, plus one half, as :meth:`_rankdata` counts a whole axis, so the kept entries rank 1 to n among themselves. And its own rank is set to the kept entries' mean rank, (n + 1) / 2, so it adds nothing to the Pearson correlation of the ranks (:meth:`_pearson`) and leaves the ranks' means where the kept entries put them. A left-out entry's value only ever meets a comparison, so padding needs no cleaning, NaN included; a kept entry has to hold a number. Fewer than two kept entries, or kept ranks all tied, give NaN, as scipy does. Like :meth:`_rankdata` it compares every pair, so it holds the square of the entry count.
        """
        kept = self._expand_dims("_m", 0)

        def ranks(v):
            others, each = self._expand_dims(v, 0), self._expand_dims(v, 1)
            below = self._reduce_axis("sum", f"({kept} & ({others} < {each}))", 1)
            tied = self._reduce_axis("sum", f"({kept} & ({others} == {each}))", 1)
            return self._where3("_m", f"({below} + ({tied} + 1) / 2)", f"(({self._afn('sum')}(_m) + 1) / 2)")

        flat = ", ".join(f"{self._afn('ravel')}({a})" for a in (x, y))
        correlation = f"(lambda _rx, _ry: {self._pearson('_rx', '_ry')})({ranks('_x')}, {ranks('_y')})"
        return f"(lambda _x, _y, _m: {correlation})({flat}, {self._afn('ravel')}({mask}) != 0)"

    def _upper_triangle(self, M, k):
        """``upper_triangle(M, k)``: the entries of ``M`` on and above its ``k``-th diagonal as one flat vector, row by row, which is ``M[numpy.triu_indices(n, k, m)]``.

        ``k = 1`` drops the diagonal, leaving the off-diagonal half of a symmetric matrix once: the entries a Pearson agreement between a simulated and an empirical FC is computed over, ``pearson(upper_triangle(fc, 1), upper_triangle(empirical_fc, 1))``, so neither the constant diagonal nor the mirrored half inflates it. ``M`` is bound once, so an expression passed as ``M`` is evaluated once.
        """
        return f"(lambda _m: _m[{self._afn('triu_indices')}(_m.shape[0], {k}, _m.shape[1])])({M})"

    def _window_mean(self, X, w):
        return f"{self._afn('mean')}({X}.reshape(-1, {w}, *{X}.shape[1:]), axis=1)"

    def _complete_window_mean(self, X, w):
        """``complete_window_mean(X, w)``: the mean of each complete window of ``w`` samples along the leading axis, counted from the first sample, a trailing partial window dropped.

        Printed as a static slice, reshape and mean, the operations of tvboptim's ``TemporalAverage``, so the two reduce in the same order wherever the input is a traced value or a constant the compiler folds.
        """
        return f"(lambda _x: {self._afn('mean')}(_x[: (_x.shape[0] // {w}) * {w}].reshape((-1, {w}) + _x.shape[1:]), axis=1))({X})"

    def _strided_convolve(self, X, k, s):
        """``strided_convolve(X, k, s)``: the ``'valid'`` convolution of ``X`` (leading time axis) with kernel ``k``, evaluated ONLY at output indices ``[s::s]``.

        Fuses a full convolution and a strided subsample: computing just the retained outputs is a small ``(n_kept, len(k))`` window matmul instead of an FFT over the whole signal, so it avoids the FFT buffer entirely. Trailing axes are preserved (per-node), matching ``fftconvolve(..., 'valid')[s::s]``.
        """
        # 'valid' convolution X⊛k sampled only at the [s::s] output indices. Build the retained windows by gathering the leading (time) axis with the index grid kept[:, None] + arange(len(k)), then contract the reversed kernel over the window axis; trailing axes (nodes, …) ride along via tensordot. Equivalent to fftconvolve(X, k, 'valid')[s::s] to FFT roundoff, and byte-identical to a direct full 'valid' convolution then [s::s] — no FFT buffer.
        af = self._afn
        kept = f"{af('arange')}({s}, {X}.shape[0] - {k}.shape[0] + 1, {s})"
        idx = f"({kept}[:, None] + {af('arange')}({k}.shape[0])[None, :])"
        return f"{af('tensordot')}({k}[::-1], {X}[{idx}], axes=([0], [1]))"

    def _sampled_convolve(self, X, k, s):
        """``sampled_convolve(X, k, s)``: the samples of :meth:`_strided_convolve`; a backend that has to match another implementation's arithmetic overrides the route."""
        return self._strided_convolve(X, k, s)

    def _convolve(self, x, k):
        """``convolve(x, k)``: the ``'valid'`` convolution of every column of ``x`` along its leading axis with the 1-D kernel ``k``, ``len(x) - len(k) + 1`` samples, each the window that ends on its sample, by FFT as ``scipy.signal.fftconvolve`` computes it. It always takes the FFT route and keeps every sample, where ``sampled_convolve`` keeps only every ``s``-th and picks its route by size. ``k`` is reshaped to broadcast along the trailing axes of ``x``; both are bound once through a lambda."""
        return f"(lambda _x, _k: scipy.signal.fftconvolve(_x, {self._afn('reshape')}(_k, (-1,) + (1,) * (_x.ndim - 1)), mode='valid', axes=0))({x}, {k})"

    def _shape(self, base, axis):
        return f"{base}.shape[{axis}]"

    def _render_index(self, base, specs):
        """``base[...]`` with one entry of *specs* per axis: ``None`` for the whole axis, or ``(start, stop, step)`` with ``None`` parts."""
        written = [spec and [None if part is None else self._print(part) for part in spec] for spec in specs]
        return f"{operand(self, base)}[{', '.join(':' if spec is None else self._slice_text(*spec) for spec in written)}]"

    def _slice_text(self, start, stop, step=None):
        """The slice from the 0-based *start* up to *stop*, which it leaves out, by *step*, each printed or ``None``."""
        return ":".join(part or "" for part in ((start, stop) if step is None else (start, stop, step)))

    def _bound(self, base, axis, bound):
        """A bound of a slice, a negative one (:func:`tvbo.specify.elaboration.axis_rules.counts_from_end`) counted from the end of the axis and, as in numpy, no further than its first entry."""
        size = self._shape(base, axis)
        if counts_from_end(bound):
            return f"max({size} - {self._print(-bound)}, 0)"
        if may_count_from_end(bound):
            return self._from_either_end(self._print(bound), size)
        return self._print(bound)

    def _stop(self, base, axis, bound):
        """The upper :meth:`_bound` of a slice, as in numpy no further than the end of the axis."""
        code, size = self._bound(base, axis, bound), self._shape(base, axis)
        inside = code == size or counts_from_end(bound) or may_count_from_end(bound)
        return code if inside else f"min({code}, {size})"

    def _from_either_end(self, bound, size):
        """A *bound* whose sign its value tells, as numpy reads it."""
        return f"(lambda _b: max({size} + _b, 0) if _b < 0 else min(_b, {size}))({bound})"

    def _slice_axis(self, base, axis, start, stop, step=None):
        rng = f"{self._afn('arange')}({self._bound(base, axis, start)}, {self._stop(base, axis, stop)}"
        rng += f", {self._print(step)})" if step is not None else ")"
        return f"{self._afn('take')}({base}, {self._int_index(rng, start, stop, step)}, axis={axis})"

    def _slice_from(self, base, axis, start):
        rng = f"{self._afn('arange')}({self._bound(base, axis, start)}, {self._shape(base, axis)})"
        return f"{self._afn('take')}({base}, {self._int_index(rng, start)}, axis={axis})"

    def _int_index(self, rng, *bounds):
        """An index range, cast to integer only when its bounds are not already integral.

        Indexing requires integers. A literal bound is already one and the cast would be noise on every slice in the codebase, so it is not applied. A DERIVED bound is not: the number of whole windows that fit in a trace is ``floor((n - 1) / w)``, and `floor` returns a real, so the range comes out floating and indexing rejects it with ``indices must have an integer type``. The cast goes on the index rather than on the expression that computed the bound, because it is indexing that demands an integer; `floor` is doing real arithmetic and is right to return a real.

        A bound counts as integral only when SymPy says so outright. ``is_integer`` is tri-state there -- ``True``, ``False``, or ``None`` for "cannot tell" -- while on a plain Python number it is a bound METHOD and therefore truthy whatever the value is, so a bare truth test would read 2.5 as whole and skip the cast the bound needs.
        """
        if all(b is None or getattr(b, "is_integer", None) is True for b in bounds):
            return rng
        return f"{rng}.astype(int)"


class ElementwiseLogicMixin:
    """``&`` and ``|`` taken entry by entry, as nested ``logical_and`` and ``logical_or``, for the array printers: SymPy's own form stacks the operands into one array and reduces it, which refuses two comparisons on different axes, such as a per-model test beside a per-step one, instead of broadcasting them."""

    def _print_And(self, expr):
        return self._minmax("logical_and", expr.args)

    def _print_Or(self, expr):
        return self._minmax("logical_or", expr.args)
