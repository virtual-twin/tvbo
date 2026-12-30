"""The declared shape of a parameter or an output, and the axes it stands for.

The one reader of a declared ``shape``: :func:`shape_terms` parses it, :func:`resolve_shape` sizes it, :func:`shape_code` writes it into generated code, :func:`dynamics_sizes` finds and checks the sizes a dynamics' shapes name, and :func:`per_node_dims` types a per-node equation by the element axes those shapes give its operands.
"""

from __future__ import annotations

import ast
import itertools
from collections.abc import Mapping

import sympy as sp

from tvbo.specify.elaboration.axis_calls import MODULE_REDUCTIONS
from tvbo.specify.elaboration.axis_labels import Dims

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

    A shape here is a parameter's or a state variable's. A size fixes an array's extent when the code is compiled, so it must be a literal integer that nothing changes: one that is drawn, sourced, produced or not an integer is refused, and so, given *experiment*, is one that a fit, an update rule, a continuation or a sweep acts on, as :func:`tvbo.specify.elaboration.values.parameters_acted_on` names them. Each refusal names the size and the parameter or state whose shape reads it.
    """
    from tvbo.specify.elaboration.values import parameters_acted_on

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
