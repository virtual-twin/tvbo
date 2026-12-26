"""Transform vocabulary: the network's own edge attributes, and masked reductions.

A ``transforms:`` entry is a ``Function`` whose equation is written over the network's edge attributes — ``weight``, ``length``, or the canonical ``network.edges.<label>`` — resolved by the same :func:`tvbo.specify.elaboration.connections.edge_label` that observation sources and exploration axes go through. There is no second, invented vocabulary: a derived quantity is spelled as the reduction it is (``max(weight)``), so nothing has to be declared twice and no backend can be handed a name the runtime never defined.

A reduction may be scoped by a boolean mask, in either of two spellings, because the notation people reach for differs and both are unambiguous:

.. code-block:: yaml

    rhs: "weight / mean(weight[weight > 0])"    # the boolean subscript
    rhs: "weight / mean(weight, weight > 0)"    # the predicate as an argument

Both normalise to one node, ``red(expr, predicate)``, lowered once into ``Piecewise``.
Each printer already turns that into its own ``where``/``ifelse``, so the mask is backend-independent for free and no two backends can disagree about what it means. A boolean subscript is only legal *inside* a reduction: on its own it has a data-dependent output shape, so it cannot be jitted and is rejected.
"""

from __future__ import annotations

from collections.abc import Sequence

import jax.numpy as jnp
from sympy import (
    Basic,
    Function,
    Indexed,
    IndexedBase,
    Integer,
    Piecewise,
    Symbol,
    oo,
    preorder_traversal,
)
from sympy.logic.boolalg import Boolean

MASK_PREFIX = "_mask"

REDUCTIONS: dict[str, Basic] = {
    "sum": Integer(0),
    "mean": Integer(0),
    "min": oo,
    "nanmin": oo,
    "max": -oo,
    "nanmax": -oo,
}
"""Reduction head to the value a masked-out entry contributes.

``sum`` and ``mean`` fill with zero. An extremum fills with its identity, so a mask that
keeps nothing yields ±inf and poisons the result loudly, rather than returning the
plausible-looking extremum of the entries it was told to ignore. ``mean`` additionally
divides by the number of kept entries, which is the whole reason an unmasked
``mean(weight)`` over a sparse connectome is not the mean of its edges.
"""


def _plain(expr):
    """*expr* with every ``IndexedBase`` collapsed to its bare symbol.

    ``parse_expr`` builds ``IndexedBase`` for any name it sees subscripted, including in the predicate, so the same edge attribute would otherwise reach the printer as two different objects depending on where it appeared.
    """
    bases = {b: b.label for b in expr.atoms(IndexedBase)}
    return expr.xreplace(bases) if bases else expr


def _split_mask(node):
    """A reduction node's ``(operand, predicate)``, for either inline spelling.

    Returns ``(operand, None)`` when the reduction declares no mask of its own.
    """
    args = node.args
    if len(args) == 2 and isinstance(args[1], Boolean):
        return args[0], args[1]
    if len(args) == 1 and isinstance(args[0], Indexed):
        indices = args[0].indices
        if len(indices) == 1 and isinstance(indices[0], Boolean):
            return args[0].base.label, indices[0]
    return args[0] if args else None, None


def canonical_reductions(expr):
    """Rewrite either mask spelling into the canonical ``red(operand, predicate)``."""
    replacements = {}
    for node in preorder_traversal(expr):
        head = getattr(getattr(node, "func", None), "__name__", None)
        if head not in REDUCTIONS or not node.args:
            continue
        operand, mask = _split_mask(node)
        if mask is None:
            continue
        replacements[node] = Function(head)(operand, mask)
    return expr.xreplace(replacements) if replacements else expr


def lower_reductions(expr):
    """Lower canonical masked reductions to ``Piecewise``, which every printer handles.

    ``mean`` becomes a kept-sum over a kept-count rather than a masked ``mean``, because an array library's ``mean`` divides by the full size no matter what it was handed.
    That mentions the predicate twice, so each distinct one is replaced by a symbol the caller binds once: ``create_network`` runs eagerly, and XLA never gets to CSE the duplicate.

    Returns:
        A ``(lowered, mask_bindings)`` pair, mapping each mask symbol to its predicate.
    """
    replacements: dict[Basic, Basic] = {}
    bindings: dict[Symbol, Basic] = {}

    def _bind(mask):
        for symbol, bound in bindings.items():
            if bound == mask:
                return symbol
        symbol = Symbol(f"{MASK_PREFIX}{len(bindings)}")
        bindings[symbol] = mask
        return symbol

    for node in preorder_traversal(expr):
        head = getattr(getattr(node, "func", None), "__name__", None)
        if head not in REDUCTIONS or len(node.args) != 2 or not isinstance(node.args[1], Boolean):
            continue
        operand, mask = node.args
        symbol = _bind(mask)
        kept = Piecewise((operand, symbol), (REDUCTIONS[head], True))
        if head == "mean":
            counted = Function("sum")(Piecewise((Integer(1), symbol), (Integer(0), True)))
            replacements[node] = Function("sum")(kept) / counted
        else:
            replacements[node] = Function(head)(kept)
    return (expr.xreplace(replacements) if replacements else expr), bindings


def prepare(expr, what: str = "transform"):
    """Normalise, lower and validate a transform expression. The one entry point.

    Both the runtime and every emitter go through this, so a mask cannot mean one thing when evaluated and another when printed.

    Args:
        expr: The parsed transform expression.
        what: How to name the transform in an error.

    Returns:
        A ``(lowered, mask_bindings)`` pair, both ready for
        :func:`tvbo.generate.printing.code.render_expression`. Bind each mask before the expression that reads it.

    Raises:
        ValueError: A boolean subscript survived outside a reduction. Its output shape depends on the data, so there is nothing static to emit.
    """
    lowered, bindings = lower_reductions(canonical_reductions(_plain(expr)))
    lowered = _plain(lowered)
    bindings = {symbol: _plain(mask) for symbol, mask in bindings.items()}
    for node in preorder_traversal(lowered):
        if isinstance(node, Indexed) and any(isinstance(i, Boolean) for i in node.indices):
            raise ValueError(
                f"{what} subscripts {node.base} with a boolean outside a reduction. "
                f"A boolean subscript selects a data-dependent number of entries, so it has "
                f"no static shape to emit; only a reduction over it does. Write the reduction "
                f"explicitly, e.g. `mean({node.base}[{node.indices[0]}])`."
            )
    return lowered, bindings


def edge_symbols(expr, masks=None) -> list[str]:
    """Names to resolve as edge attributes, in sorted order.

    A mask symbol stands for a predicate the caller binds itself, so it is excluded while the names *inside* that predicate are included — those are edge attributes too.
    """
    names = {str(s) for s in _plain(expr).free_symbols}
    for mask in (masks or {}).values():
        names |= {str(s) for s in _plain(mask).free_symbols}
    return sorted(names - {str(symbol) for symbol in (masks or {})})


def runtime_env(resolve, symbols: Sequence[str], jnp, jsp=None) -> dict[str, object]:
    """Bind every symbol *expr* names to a live array.

    Args:
        resolve: Callable mapping an edge-attribute name to its matrix, or None.
        symbols: The names to bind, from :func:`edge_symbols`.
        jnp: The array module the lowered expression is evaluated against.
        jsp: Optional scipy namespace, for a transform equation that uses one.

    Returns:
        Mapping of each resolvable name to its array, plus the array modules.
    """
    env: dict[str, object] = {}
    for name in symbols:
        value = resolve(name)
        if value is not None:
            env[name] = value
    env.update(jnp=jnp, np=jnp, jsp=jsp)
    return env


def emit_env(symbols: Sequence[str], resolve, targets: Sequence[str] = ()) -> tuple[list[str], list[str]]:
    """Source lines binding the edge attributes *symbols* names, for an emitted script.

    Args:
        symbols: The names to bind, from :func:`edge_symbols`.
        resolve: Callable mapping an edge-attribute name to the expression the emitted code calls it, or None for a name that is not an edge attribute.
        targets: The names the transform's own target goes by on the network, lower-cased (``Network.layer_names``), as the runtime matches them. That attribute binds to the value flowing through the chain, so a second transform sees the first one's output; every other attribute binds once to the network's stored matrix.

    Returns:
        A ``(chained_lines, constant_lines)`` pair. ``chained_lines`` are re-emitted for each transform in a chain; ``constant_lines`` are bound once.
    """
    from tvbo.specify.elaboration.connections import edge_label

    chained: list[str] = []
    constant: list[str] = []
    for name in dict.fromkeys(symbols):
        source = resolve(name)
        if source is None:
            continue
        label = str(edge_label(name) or name).lower()
        (chained if label in targets else constant).append(f"{name} = {source}")
    return chained, constant


def graph_laplacian(M):
    """Combinatorial graph Laplacian ``L = W - diag(rowsum(W))`` of a weight matrix.

    A standard network primitive (diffusive coupling operator): every row of ``L`` sums to zero. Referenced declaratively from a `Network.transforms` entry via ``callable: {module: tvbo.specify.elaboration.transforms, name: graph_laplacian}`` — e.g. for a delay/diffusion-coupled Hopf network whose coupling matrix is the Laplacian of the (normalised) connectome. Cannot be expressed in the elementwise symbolic transform path because it needs a diagonal built from the row sums.
    """
    return M - jnp.diag(M.sum(axis=1))


def normalized_graph_laplacian(M):
    """Graph Laplacian of the max-normalised weight matrix: ``L(W / max(W))``.

    The coupling operator for a diffusion-coupled network whose global coupling strength ``G`` is expressed in the max-normalised connectome scale (so ``G`` stays O(0.01–0.1) regardless of the raw streamline-count magnitude). Referenced via ``callable: {module: tvbo.specify.elaboration.transforms, name: normalized_graph_laplacian}``.
    Equivalent to the reference two-liner ``W = W / W.max(); L = W - diag(W.sum(1))``.
    """
    return graph_laplacian(M / jnp.max(M))


def max_row_sum_normalized(M):
    """The weight matrix divided by its largest row sum, ``W / max(rowsum(W))``.

    The normalisation the multiscale DBS network models used: the strongest total input any node receives becomes 1, so the global coupling ``G`` is expressed against the largest afferent load rather than against the largest single edge. Referenced via ``callable: {module: tvbo.specify.elaboration.transforms, name: max_row_sum_normalized}``. A row sum is not expressible in the elementwise symbolic transform path, which is why this is a callable.
    """
    return M / jnp.max(M.sum(axis=1))
