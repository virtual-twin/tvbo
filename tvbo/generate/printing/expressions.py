"""A declared expression as a function that computes it here: lowered to a backend's array library once, and called with the values its names stand for."""

from __future__ import annotations

import functools
from collections.abc import Mapping

from tvbo.specify.elaboration.analyses import arg_items
from tvbo.specify.records import keyed_items, slot_of


def dims_and_values(value):
    """``(dims, array)`` for a labelled input, or ``((), value)`` for a scalar/bare array."""
    dims = tuple(getattr(value, "dims", ()) or ())
    return dims, (value.values if dims else value)


EXPRESSION_NAMESPACES = {
    "jax": lambda: {
        "jax": __import__("jax"),
        "jnp": __import__("jax.numpy", fromlist=["numpy"]),
        "jsp": __import__("jax.scipy", fromlist=["scipy"]),
    },
    "numpy": lambda: {"np": __import__("numpy"), "numpy": __import__("numpy")},
}
"""Backend name -> the module bindings its printer's output expects at call time.

A printer and the namespace its code runs in are one choice, not two: printing ``numpy.tanh`` into a scope holding only ``jnp`` compiles fine and raises ``NameError`` on the first call, so the pair is registered together and an unknown *fmt* is refused here rather than at the call site.
"""


@functools.lru_cache(maxsize=256)
def lowered(
    rhs: str,
    names: tuple[str, ...],
    fmt: str,
    constants: tuple[tuple[str, int | float | str], ...],
    dims: tuple[tuple[str, tuple[str, ...]], ...] = (),
):
    """``(function, source, expression)`` of the expression *rhs* over *names*, printed for *fmt*, with each ``(name, value)`` of *constants* bound in as its integer, as an observation step binds a literal argument, as its float, printed to the 17 digits that give it back exactly, or as its text where it stands in an axis or a name position (:func:`tvbo.specify.elaboration.axis_calls.text_arguments`), text anywhere else being refused by name, and each ``(name, axes)`` of *dims* the axes that argument carries, so the printer resolves an axis named in the expression.

    One function object per expression, constants and axes, so ``jax.jit``, whose trace and compile cache is keyed on it, compiles an analysis on one device once however many cells of a sweep call it with new values of its traced arguments (:func:`_jitted`); a new value of a constant is a new program.
    """
    import sympy as sp

    from tvbo.generate.printing.code import get_printer
    from tvbo.specify.elaboration.axis_calls import text_arguments
    from tvbo.specify.elaboration.axis_pairing import broadcast_by_name

    axis_names = {a for _, axes in dims for a in axes}
    texts = {n: v for n, v in constants if isinstance(v, str)}
    literals = {n: sp.Integer(v) if isinstance(v, int) else sp.Float(v, 17) for n, v in constants if n not in texts}
    expr = parsed(rhs, (*axis_names, *names, *texts), literals)
    bound, elsewhere = text_arguments(expr, texts)
    if elsewhere:
        n = sorted(elsewhere)[0]
        raise ValueError(
            f"argument {n!r} is the text {texts[n]!r}, which an equation reads only where it stands in an axis or a name position, as `median(x, axis)` or the `scaling` of `welch`; give a number or an array here."
        )
    expr = broadcast_by_name(
        expr.xreplace({sp.Symbol(n): b for n, b in bound.items()}), {**dict.fromkeys(names, ()), **dict(dims)}
    )
    printer = get_printer(fmt)
    printer.dims_env = dict(dims)
    src = printer.doprint(expr)
    ns: dict = {}
    exec(f"def _analysis({', '.join(names)}):\n    return {src}\n", EXPRESSION_NAMESPACES[fmt](), ns)
    return ns["_analysis"], src, expr


def parsed(rhs: str, symbols, literals=None, **options):
    """The expression *rhs* parsed against tvbo's array functions, ``pi`` and one symbol per name of *symbols*, each name of *literals* standing for its value; *options* go to the parser."""
    import sympy as sp

    from tvbo.specify.equations.expression import parse_eq

    return parse_eq(rhs, local_dict={"pi": sp.pi, **{n: sp.Symbol(n) for n in symbols}, **(literals or {})}, **options)


def declared_coordinates(where: str, coords, values: Mapping) -> dict:
    """``{name: (dim, labels, value)}`` for each coordinate *coords* declares, its ``equation`` evaluated once over the entries of *values* it reads, printed for numpy as an analysis's expression is (:func:`lowered`): an analysis's arguments, a procedure's earlier steps, none for an observation's. *dim* is the axis it lies along, its own name unless it declares one, and *labels* the labels along *dim* of the entries it reads that carry them, by which a coordinate that is no dimension is joined (:func:`with_coordinates`), or ``None``.

    Refused, naming *where* and the coordinate: an expression reading a name *values* does not hold, a value that is not one-dimensional, entries it reads that label *dim* differently, and a coordinate that is no dimension whose expression reads nothing labelled along its axis or whose value holds another number of entries than those labels.
    """
    import numpy as np

    from tvbo.specify.elaboration.axis_labels import labels_agree
    from tvbo.specify.elaboration.axis_rules import axis_symbols

    out = {}
    for name, coordinate in arg_items(coords, "coords"):
        at, rhs = f"{where}, coordinate {name!r}", str(slot_of(slot_of(coordinate, "equation"), "rhs"))
        dim = str(slot_of(coordinate, "dim") or name)
        names = names_read(rhs, tuple(values))
        dims = tuple((n, dims_and_values(values[n])[0]) for n in names)
        fn, _, expr = lowered(rhs, names, "numpy", (), dims)
        unknown = sorted({str(s) for s in expr.free_symbols} - set(names) - axis_symbols(expr, dict(dims)))
        if unknown:
            raise ValueError(f"{at}: reads {unknown}, which name no argument it can read (have {sorted(values)}).")
        value = np.asarray(fn(*(dims_and_values(values[n])[1] for n in names)))
        if value.ndim != 1:
            raise ValueError(f"{at}: is {value.ndim}-dimensional; a coordinate is one label per entry of its axis.")
        labelled = {n: values[n] for n in names if dim in getattr(values[n], "coords", {})}
        if not labels_agree(labelled.values(), dim):
            raise ValueError(
                f"{at}: reads {sorted(labelled)}, which label `{dim}` differently, so its value would pair their entries by position; lay them out on one set of labels with `join` first."
            )
        first = next(iter(labelled), None)
        labels = None if first is None else np.asarray(labelled[first][dim])
        if dim != name:
            if first is None:
                raise ValueError(
                    f"{at}: lies along `{dim}` and reads nothing labelled along it, so it has no labels to be joined on."
                )
            if len(value) != len(labels):
                raise ValueError(
                    f"{at}: holds {len(value)} values where `{dim}` has the {len(labels)} labels of `{first}`; a coordinate that is no dimension is joined one value per label."
                )
        out[name] = (dim, labels, value)
    return out


@functools.lru_cache(maxsize=1024)
def names_read(rhs, names: tuple) -> tuple:
    """The entries of *names* the expression *rhs* reads, in the order of *names*, *rhs* parsed over them as an equation is parsed to be lowered (:func:`parsed`), once per expression and names."""
    free = {str(symbol) for symbol in parsed(str(rhs), names).free_symbols}
    return tuple(n for n in names if n in free)


def declared_observation_coords(source) -> dict:
    """The coordinates each of *source*'s observations declares, keyed by observation name, each evaluated once over literals as :func:`tvbo.generate.printing.expressions.declared_coordinates` gives them, and refused there by name where one cannot be. They are evaluated where a program is written (`tvbo.generate.formats.render`), before any simulation, and its result labels each observation's own array with them when it is written."""
    from tvbo.generate.printing.expressions import declared_coordinates

    return {
        str(n): declared_coordinates(f"observation {str(n)!r}", getattr(o, "coords", None), {})
        for n, o in keyed_items(getattr(source, "observations", None), "observations")
    }
