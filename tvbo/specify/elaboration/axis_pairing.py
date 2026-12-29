"""Pairs the operands of an expression by the names of their axes."""

from __future__ import annotations

from collections.abc import Mapping

import sympy as sp

from tvbo.specify.elaboration.axis_calls import Calls
from tvbo.specify.elaboration.axis_labels import Dims, axis_names, broadcast
from tvbo.specify.elaboration.axis_rules import axes_reader, combines, product_order
from tvbo.specify.equations.text import sympify


def _same_parts(parts, held) -> bool:
    """Whether every one of *parts* is the very object *held* holds in its place, so nothing was laid among them."""
    return all(a is b for a, b in zip(parts, held, strict=True))


_BROADCAST_AXES = sp.Function("broadcast_axes", commutative=True)
"""``broadcast_axes(x, held, to)``, the call :func:`broadcast_by_name` wraps an operand in to lay its axes *held* on *to*, commutative like its array, so arithmetic prints as written."""


class PositionalPairing(ValueError):
    """An operand whose axes cannot be followed combined with one whose axes are known, which numpy would pair by position (:func:`broadcast_by_name`)."""


def broadcast_by_name(expr, env: Mapping[str, Dims | None], calls: Calls | None = None):
    """*expr* with the operands of each elementwise combination laid on one set of axes by name, as xarray combines labelled arrays, given *env*, the axes of each symbol it reads.

    Where numpy would pair the operands' axes by position otherwise than by name, each array among them is wrapped in ``broadcast_axes(x, held, to)``, which moves its axes *held* into the order *to* and adds a length-one axis for each it lacks, so a value from which a reduction removed an axis meets another by name rather than by position. The combination's axes are then its operands' together, in the order *env* first names them and any other after them in the order the operands do, and an array whose axes are the trailing axes of those, in their order, is left as it is. A combination whose operands numpy already pairs by name, each operand's axes the trailing axes of the longest's (:func:`broadcast`), is left as it is, so a positional operation after it sees the axes in numpy's order, as is one whose operands' axes cannot be followed and are beside scalars only, and the whole expression where nothing is laid; what laying rebuilds keeps its form, unevaluated. An array read whole as a truth value, an argument or an earlier step standing as a ``Piecewise`` condition or as an operand of a logical combination (``&``, ``|``, ``~``) at any depth, is laid as ``broadcast_axes(...) != 0``, since SymPy takes no call as a truth value.

    Raises:
        PositionalPairing: An operand whose axes cannot be followed (a primitive with no axis rule, such as ``diag`` or ``squeeze`` without an axis) is combined with one whose axes are known, which numpy would pair by position, naming the two.
        ValueError: An operand that carries one axis name more than once, as a matrix declared on ``(node, node)`` does, is combined with operands it would be laid beside, since no name tells its axes apart, naming the operand.
    """
    order = list(dict.fromkeys(name for axes in env.values() if axes for name in axes))
    axes_of = axes_reader(
        {key: None if axes is None else tuple((name, None) for name in axes) for key, axes in env.items()}, calls
    )

    def laid(parts, truths):
        held = [axes_of(part) for part in parts]
        unknown = [part for part, axes in zip(parts, held, strict=True) if axes is None]
        known = next(((part, axes) for part, axes in zip(parts, held, strict=True) if axes), None)
        if unknown and known:
            raise PositionalPairing(
                f"`{unknown[0]}` has axes no name describes, beside `{known[0]}` on {list(axis_names(known[1]))}, so the two would be paired by position. Name the axis the primitive acts on where it takes one, or combine the operand with scalars only."
            )
        if unknown:
            return parts
        held = [axis_names(axes) for axes in held]
        if broadcast(held) is not None:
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
                    lay(arg, axis_names(axes_of(arg) or ()), to, truth)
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
        if combines(node, calls):
            args = laid(args, _truth_operands(node))
        elif node.func.__name__ == "matmul" and all(held := [axis_names(axes_of(arg) or ()) for arg in args]):
            args = [lay(arg, axes, to, False) for arg, axes, to in zip(args, held, product_order(*held), strict=True)]
        return node if _same_parts(args, node.args) else built(node.func, args)

    return rewrite(sympify(expr))


def _truth_operands(node) -> list[bool]:
    """Which operands of *node* stand as truth values: the conditions of a ``Piecewise``, laid after each value as its arguments are flattened, the condition of a ``where`` and the mask of a ``take_where``, and every operand of a logical combination."""
    if isinstance(node, sp.Piecewise):
        return [False, True] * len(node.args)
    if (at := {"where": 0, "take_where": 1}.get(node.func.__name__)) is not None:
        return [position == at for position in range(len(node.args))]
    return [isinstance(node, sp.logic.boolalg.BooleanFunction)] * len(node.args)
