"""Transform vocabulary: the network's own edge attributes, and masked reductions.

A ``transforms:`` entry is a ``Function`` whose equation is written over the network's edge attributes — ``weight``, ``length``, or the canonical ``network.edges.<label>`` — resolved by the same :func:`tvbo.specify.elaboration.connections.edge_label` that observation sources and exploration axes go through. There is no second, invented vocabulary: a derived quantity is spelled as the reduction it is (``max(weight)``), so nothing has to be declared twice and no backend can be handed a name the runtime never defined.

A reduction may be scoped by a mask, ``mean(weight[weight > 0])`` or ``mean(weight, weight > 0)``, the notation of every tvbo equation (:data:`tvbo.specify.equations.python_syntax.SELECTING`).
"""

from __future__ import annotations

from collections.abc import Sequence

from sympy import IndexedBase

from tvbo.specify.records import keyed_items


def plain(expr):
    """*expr* with every ``IndexedBase`` collapsed to its bare symbol.

    ``parse_expr`` builds ``IndexedBase`` for any name it sees subscripted, including in the predicate, so the same edge attribute would otherwise reach the printer as two different objects depending on where it appeared.
    """
    bases = {b: b.label for b in expr.atoms(IndexedBase)}
    return expr.xreplace(bases) if bases else expr


def edge_symbols(expr) -> list[str]:
    """Names to resolve as edge attributes, in sorted order."""
    return sorted(str(s) for s in expr.free_symbols)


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


def sourced_arguments(transform) -> dict:
    """The arguments *transform* declares with ``used:``, as ``{argument name: Argument}``."""
    return {
        str(key): argument
        for key, argument in keyed_items(getattr(transform, "arguments", None), "arguments")
        if getattr(argument, "used", None) is not None
    }
