"""The weight transforms a network names as a ``callable``: the graph Laplacians and a row-sum normalisation."""

import jax.numpy as jnp


def graph_laplacian(M):
    """Combinatorial graph Laplacian ``L = W - diag(rowsum(W))`` of a weight matrix.

    A standard network primitive (diffusive coupling operator): every row of ``L`` sums to zero. Referenced declaratively from a `Network.transforms` entry via ``callable: {module: tvbo.specify.elaboration.weight_transforms, name: graph_laplacian}`` — e.g. for a delay/diffusion-coupled Hopf network whose coupling matrix is the Laplacian of the (normalised) connectome. Cannot be expressed in the elementwise symbolic transform path because it needs a diagonal built from the row sums.
    """
    return M - jnp.diag(M.sum(axis=1))


def normalized_graph_laplacian(M):
    """Graph Laplacian of the max-normalised weight matrix: ``L(W / max(W))``.

    The coupling operator for a diffusion-coupled network whose global coupling strength ``G`` is expressed in the max-normalised connectome scale (so ``G`` stays O(0.01–0.1) regardless of the raw streamline-count magnitude). Referenced via ``callable: {module: tvbo.specify.elaboration.weight_transforms, name: normalized_graph_laplacian}``.
    Equivalent to the reference two-liner ``W = W / W.max(); L = W - diag(W.sum(1))``.
    """
    return graph_laplacian(M / jnp.max(M))


def max_row_sum_normalized(M):
    """The weight matrix divided by its largest row sum, ``W / max(rowsum(W))``.

    The normalisation the multiscale DBS network models used: the strongest total input any node receives becomes 1, so the global coupling ``G`` is expressed against the largest afferent load rather than against the largest single edge. Referenced via ``callable: {module: tvbo.specify.elaboration.weight_transforms, name: max_row_sum_normalized}``. A row sum is not expressible in the elementwise symbolic transform path, which is why this is a callable.
    """
    return M / jnp.max(M.sum(axis=1))
