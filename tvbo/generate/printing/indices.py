"""Index notation, ``Sum(W[i, j] * x[j], (j, 0, N - 1))``, as operations on whole arrays.

An index names an axis. Every array of an expression is laid on the axes the expression as a whole varies along, by the names of its indices and never by their positions, so ``W[i, j] * x[j]`` pairs the columns of ``W`` with the entries of ``x`` and ``W[i, j] * r[i]`` its rows with those of ``r``.

The axes of the result are the indices no ``Sum`` takes, in the order the arrays hold them (:func:`axes_of`). Where they do not say, as in ``Sum(X[t, i] * Y[t, j], (t, 0, T - 1))``, the order is alphabetical, as ``numpy.einsum`` orders an output nobody states.
"""

from __future__ import annotations

from collections.abc import Iterator
from itertools import pairwise
from string import ascii_letters

from sympy import Indexed, Mul, Sum, Symbol
from sympy.core.function import AppliedUndef
from sympy.logic.boolalg import Boolean

from tvbo.specify.equations.python_syntax import acts_on_whole


def _reads_whole(node) -> bool:
    """Whether *node* calls an array function that reads its arguments as whole arrays, so an index inside it is none of the value's axes. A function the record declares is read entry by entry, as its argument is written."""
    return isinstance(node, AppliedUndef) and acts_on_whole(node.func.__name__)


def _numbers(node) -> set[Symbol]:
    """The names *node* reads as numbers, not as the indices of an array."""
    if isinstance(node, Indexed):
        return set()
    return {node} if isinstance(node, Symbol) else set().union(*map(_numbers, node.args))


def _runs(node, summed=frozenset()) -> Iterator[tuple[Symbol, ...]]:
    """The indices of each array *node* reads, in the order of the array's axes; one of *summed*, the indices an enclosing ``Sum`` runs over, counts where it stands as a number too."""
    if isinstance(node, Indexed):
        yield tuple(index for index in node.indices if not index.is_Integer)
    elif isinstance(node, Sum):
        inside = {limit[0] for limit in node.limits}
        for run in _runs(node.function, summed | inside):
            yield tuple(index for index in run if index not in inside)
    elif node in summed:
        yield (node,)
    elif not _reads_whole(node):
        for arg in node.args:
            yield from _runs(arg, summed)


def axes_of(node, summed=frozenset()) -> tuple[Symbol, ...]:
    """The indices *node*'s value varies along, in the order of its axes: the one the arrays hold them in, and alphabetical where that leaves it open or two arrays disagree."""
    before: dict[Symbol, set[Symbol]] = {}
    for run in _runs(node, summed):
        for index in run:
            before.setdefault(index, set())
        for first, second in pairwise(run):
            before[second].add(first)
    left, order = sorted(before, key=str), []
    while left:
        order.append(next((index for index in left if not before[index] & {*left} - {index}), left[0]))
        left.remove(order[-1])
    return tuple(order)


class IndexNotationMixin:
    """Prints index notation for a printer of whole-array code whose ``_afn`` qualifies the array functions."""

    _axes: tuple[Symbol, ...] | None = None
    """The indices the expression being printed is laid on; ``None`` where no expression around it says."""

    _ranges: dict[Symbol, tuple[str, str]] = {}
    """For each index an enclosing ``Sum`` runs over, the numbers it takes, as ``arange`` prints them, and the subscript that takes them from an axis."""

    def doprint(self, expr, assign_to=None):
        """*expr* printed on the axes it varies along itself."""
        self._axes = axes_of(expr) if hasattr(expr, "args") else None
        try:
            return super().doprint(expr, assign_to)
        finally:
            self._axes = None

    def _print_on(self, axes, node):
        """*node* printed on the indices *axes*."""
        outer, self._axes = self._axes, axes
        try:
            return self._print(node)
        finally:
            self._axes = outer

    def _laid(self, code, held):
        """*code*, an array whose axes are the indices *held*, on the indices of the expression around it, each it lacks as an axis of one entry."""
        wanted = held if self._axes is None else self._axes
        kept = tuple(index for index in wanted if index in held)
        if kept != tuple(held):
            code = f"{self._afn('einsum')}('{_subscripts([held], kept)}', {code})"
        laid = [":" if index in held else "None" for index in wanted]
        while laid and laid[0] == "None":  # numpy adds leading axes itself
            laid.pop(0)
        return f"{code}[{', '.join(laid)}]" if "None" in laid else code

    def _print_Function(self, expr):
        if not _reads_whole(expr) or not expr.args:
            return super()._print_Function(expr)
        inside = {index for arg in expr.args for index in axes_of(arg) if index.is_Symbol}
        inside |= _numbers(expr) & {*self._ranges, *(self._axes or ())}
        if inside:
            raise ValueError(
                f"`{expr}` reads the index {', '.join(sorted(map(str, inside)))} inside a function of whole arrays, which takes none; write the arrays without it, a mask as a condition, `mean(x[m > 0])`, or a Sum over it."
            )
        outer, self._axes = self._axes, None
        try:
            return super()._print_Function(expr)
        finally:
            self._axes = outer

    def _print_Symbol(self, expr):
        if expr in self._ranges:
            return self._laid(self._ranges[expr][0], (expr,))
        if expr in (self._axes or ()):
            raise ValueError(
                f"The index {expr} stands as a number where no Sum runs over it, so how far it counts is not said."
            )
        return super()._print_Symbol(expr)

    def _print_Indexed(self, expr):
        """An array under indices: a number takes that entry, a condition is refused, since it selects entries, and a name is the axis there."""
        computed = [index for index in expr.indices if not (index.is_Integer or index.is_Symbol)]
        if any(isinstance(index, Boolean) for index in computed):
            raise ValueError(
                f"`{expr}` selects by a condition outside a reduction, and how many entries it keeps depends on the data."
            )
        if computed:
            raise ValueError(
                f"`{expr}` is read at a computed index; an index is a name or a number, and `x[1:]` is `x` shifted by one entry."
            )
        taken = [str(index) if index.is_Integer else self._ranges.get(index, ("", ":"))[1] for index in expr.indices]
        code = self._print(expr.base)
        if set(taken) != {":"}:
            code = f"{code}[{', '.join(taken)}]"
        return self._laid(code, tuple(index for index in expr.indices if index.is_Symbol))

    def _print_Sum(self, expr):
        """The sum over the axes its indices name. Factors that no one of them holds every index of, as in a matrix product, are summed by ``einsum``, which never lays them out as one array."""
        summed = {limit[0] for limit in expr.limits}
        inside = axes_of(expr.function, summed)
        if not summed & ({*inside} | expr.function.free_symbols):
            return f"{self._afn('sum')}({self._print(expr.function)})"
        if summed - {*inside}:
            raise ValueError(
                f"`{expr}` sums over {', '.join(sorted(map(str, summed - {*inside})))}, which nothing in it is read at."
            )
        ranges = {index: self._range(expr, index, *bounds) for index, *bounds in expr.limits}
        outer, self._ranges = self._ranges, {**self._ranges, **ranges}
        try:
            held = axes_of(expr)
            factors = _joined(Mul.make_args(expr.function), summed)
            operands = [axes_of(factor, summed) for factor in factors]
            if max(map(len, operands)) < len(inside):
                printed = ", ".join(self._print_on(axes, factor) for axes, factor in zip(operands, factors, strict=True))
                code = f"{self._afn('einsum')}('{_subscripts(operands, held)}', {printed})"
            else:
                over = [axis for axis, index in enumerate(inside) if index in summed]
                axis = "" if len(over) == len(inside) else f", axis={over[0] if len(over) == 1 else tuple(over)}"
                code = f"{self._afn('sum')}({self._print_on(inside, expr.function)}{axis})"
                held = tuple(index for index in inside if index not in summed)
        finally:
            self._ranges = outer
        return self._laid(code, held)

    def _range(self, expr, index, first, last):
        """The entry of :attr:`_ranges` for *index* from *first* to *last*, both included. From 0 to a size less one is the whole axis, whatever its size is named."""
        if {*axes_of(expr), *(limit[0] for limit in expr.limits)} & (first.free_symbols | last.free_symbols):
            raise ValueError(
                f"`{expr}` sums over {index} between bounds another index sets, which leaves every row another number of entries."
            )
        if first == 1 and last.is_Symbol:
            raise ValueError(
                f"`{expr}` counts {index} from 1; the first entry of an axis is 0, so write ({index}, 0, {last} - 1)."
            )
        after = last.doit() + 1
        lo, end = self._print_on((), first), self._print_on((), after)
        whole = first == 0 and after.is_Symbol
        return f"{self._afn('arange')}({lo}, {end})", ":" if whole else f"{lo}:{end}"


def _subscripts(operands, result) -> str:
    """The ``einsum`` subscripts of *operands*, each given by its indices, and *result*: the names of the indices where each is one letter, else a letter for each."""
    names = list(dict.fromkeys(str(index) for held in operands for index in held))
    letters = dict(zip(names, names if all(name in ascii_letters for name in names) else ascii_letters, strict=False))
    inputs, output = (["".join(letters[str(index)] for index in held) for held in part] for part in (operands, [result]))
    return f"{','.join(inputs)}->{output[0]}"


def _joined(factors, summed):
    """*factors* with those read at no index, numbers and names of values, multiplied into the first that is, since ``einsum`` takes none of them on an axis."""
    plain = [factor for factor in factors if not axes_of(factor, summed)]
    first, *rest = (factor for factor in factors if axes_of(factor, summed))
    return [Mul(*plain, first), *rest]
