"""TVBO graph generators — declarative typed DAGs, one resolver.

A curated ``GraphGenerator`` under ``tvbo/explore/database/graph_generators/`` is defined by its ``procedure:`` block: an ordered DAG of typed steps whose options are schema fields.
:mod:`tvbo.specify.methods.network.generators.procedural` resolves that DAG to SymPy and renders it through the printer tables in ``tvbo/generate/printing/code.py``, so eager construction at ``Network`` load time and emitted backend source are the same expressions rendered twice. There are no per-generator Python materialisers.

Two kinds of generator sit outside the DAG, both through the standard ``bindings`` slot: library wrappers (Graphs.jl / NetworkX families, TVB-Optim's random delay graph) and the documented Callable exception below, for a construction the backend-independent primitive set genuinely cannot express.

The helper below is a *thin convenience wrapper* over the resolver (it holds no generation algorithm) for scripts and notebooks that want a matrix directly.
"""

from __future__ import annotations

from typing import Any, Optional

from tvbo.specify.methods.network.generators.catalog import library_weights, load_matrix, run_generator


def random_reservoir(
    n_nodes: int,
    sparsity: float = 0.1,
    spectral_radius: float = 0.95,
    weight_distribution: Any | None = None,
    seed: int | None = None,
) -> dict:
    """Materialise a ``RandomReservoir`` adjacency through the typed-DAG resolver."""
    params: dict = {"n_nodes": n_nodes, "sparsity": sparsity, "spectral_radius": spectral_radius}
    # Left unset, the generator's `raw` step falls back to the standard Normal it declares; binding None here would look like a supplied-but-empty distribution.
    if weight_distribution is not None:
        params["weight_distribution"] = weight_distribution
    return run_generator("RandomReservoir", params, seed=seed)


def weight_shuffle(source: str, preserve: str = "binary_mask", seed: int | None = None) -> dict:
    """Materialise a ``WeightShuffle`` null-model adjacency: permute the non-zero weights.

    This is the documented exception to the typed-DAG rule: a masked extract, a permutation and a scatter are not expressible in the backend-independent primitive set. Boolean-mask extraction in particular cannot survive expression parsing at all — ``M[M != 0]`` evaluates its comparison to a plain Python ``True`` before an expression tree is ever built. So the algorithm lives here as ordinary Python, reached through the generator's ``bindings.python`` binding like any other library wrapper.

    ``preserve='binary_mask'`` keeps the ``{0, nonzero}`` pattern and permutes the weight values among their existing positions, so density and topology are held fixed while the weight-to-edge assignment is randomised.

    Args:
        source: IRI, path or database name of the reference Network to shuffle.
        preserve: Structural property to hold fixed. Only ``binary_mask`` is implemented.
        seed: PRNG seed; ``None`` means 0, matching the generator's declared default.

    Returns:
        ``{"weights": ndarray}`` — the permuted adjacency matrix.
    """
    if preserve != "binary_mask":
        raise ValueError(
            f"WeightShuffle: preserve={preserve!r} is not implemented. Only "
            f"'binary_mask' is available, and silently falling back to it would produce "
            f"a null model that does not control what the caller asked it to control — "
            f"invalidating the comparison the null model exists to support."
        )
    import numpy as np

    matrix = np.asarray(load_matrix(source), dtype=float)
    nonzero = matrix != 0
    # argwhere and boolean extraction are both row-major, so the permuted values land back on the positions they were taken from, in the same order.
    positions = np.argwhere(nonzero)
    permuted = np.random.default_rng(0 if seed is None else seed).permutation(matrix[nonzero])
    shuffled = np.zeros(matrix.shape, dtype=float)
    shuffled[positions[:, 0], positions[:, 1]] = permuted
    return {"weights": shuffled}


def random_delay_graph(
    n_nodes: int,
    density: float = 1.0,
    symmetric: bool = True,
    weight_dist: str = "lognormal",
    max_delay: float = 50.0,
    delay_dist: str = "uniform",
    allow_self_loops: bool = False,
    seed: int | None = None,
) -> dict:
    """Materialise a ``RandomDelayGraph``: TVB-Optim's ``DenseDelayGraph.random`` with these arguments and ``key=jax.random.key(seed)``.

    The draws are the library's own, made in JAX's single precision, in which its documentation builds these graphs and on which the numbers drawn depend, so a graph of one size and seed is the same whatever precision the calling process has switched on. The delays are returned as the lengths, in the network's distance unit, which a network with a conduction speed of 1 reads back as the same delays.

    Args:
        n_nodes: Number of nodes, the network's ``number_of_nodes``.
        density: Fraction of the possible edges present.
        symmetric: Whether the edges, their weights and their delays are undirected.
        weight_dist: ``lognormal``, ``uniform`` or ``binary``.
        max_delay: Largest delay, or the one delay of a ``constant`` distribution.
        delay_dist: ``uniform`` on [0, ``max_delay``] or ``constant``.
        allow_self_loops: Whether a node may connect to itself.
        seed: PRNG seed; ``None`` means 0, matching the generator's declared default.

    Returns:
        ``{"weights": ndarray, "lengths": ndarray}``, both ``n_nodes x n_nodes`` in float64.
    """
    import jax
    import numpy as np
    from tvboptim.experimental.network_dynamics.graph import DenseDelayGraph

    with jax.enable_x64(False):
        graph = DenseDelayGraph.random(
            int(n_nodes),
            density=float(density),
            symmetric=bool(symmetric),
            weight_dist=str(weight_dist),
            max_delay=float(max_delay),
            delay_dist=str(delay_dist),
            allow_self_loops=bool(allow_self_loops),
            key=jax.random.key(0 if seed is None else int(seed)),
        )
    return {"weights": np.asarray(graph.weights, dtype=float), "lengths": np.asarray(graph.delays, dtype=float)}


__all__ = ["random_delay_graph", "random_reservoir", "weight_shuffle", "library_weights", "load_matrix", "run_generator"]
