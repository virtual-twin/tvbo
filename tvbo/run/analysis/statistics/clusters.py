"""Hierarchical clustering of the rows of an array."""

from __future__ import annotations

import numpy as np

from tvbo.run.analysis.statistics.axes import MIN_POINTS, along_dim, some


def _clusters(tree: np.ndarray, order: np.ndarray, cut: float) -> np.ndarray:
    """The cluster of each leaf of the linkage matrix *tree*, in the dendrogram order *order*, the tree cut at *cut* times its highest merge.

    A cluster is the subtree under a merge that lies below the cut where the merge above it, if there is one, does not, as :func:`scipy.cluster.hierarchy.dendrogram` colours the links below its ``color_threshold``; a merge at the cut is not below it. Clusters are numbered 1, 2, ... in the order their leaves come in the dendrogram from the left, the order in which scipy gives them the colours ``C1``, ``C2``, ..., and a leaf that no merge below the cut joins to another is 0, scipy's ``C0``. The numbers do not wrap round after nine as scipy's colours do.
    """
    n = len(order)
    threshold = cut * tree[:, 2].max()
    top = np.full(2 * n - 1, -1)  # each node's highest ancestor or self below the threshold, -1 for none
    for merge in range(n - 2, -1, -1):
        node = n + merge
        if top[node] < 0 and tree[merge, 2] < threshold:
            top[node] = node
        top[tree[merge, :2].astype(int)] = top[node]
    tops = top[order].tolist()
    number = {node: k for k, node in enumerate(dict.fromkeys(t for t in tops if t >= 0), start=1)}
    return np.array([number.get(t, 0) for t in tops])


def _led_by(tree: np.ndarray, leaf: int, cut: float) -> np.ndarray:
    """The linkage matrix *tree* with the branch holding *leaf* put first at every merge on its way to the top that lies at or above *cut* times the highest merge, the merges :func:`_clusters` leaves outside every cluster.

    Swapping the two branches of a merge reorders the leaves of a dendrogram and changes no merge, no height and no cluster's members; it only moves *leaf*'s cluster to the left of every cluster it is not merged with below the cut.
    """
    n = len(tree) + 1
    threshold = cut * tree[:, 2].max()
    led, path = tree.copy(), {leaf}
    for merge in range(n - 1):
        first, second = led[merge, :2].astype(int)
        if path & {first, second}:
            path.add(n + merge)
            if second in path and led[merge, 2] >= threshold:
                led[merge, :2] = second, first
    return led


def hierarchical_clustering(features, dim: str, cut: float, lead=None) -> dict:
    """Ward hierarchical clustering of the units of *dim* by their correlation profiles, the tree cut at *cut* times its highest merge.

    *features* holds one row per unit of *dim* and one column per feature along its one other dimension. The rows are correlated over the features (Pearson's r, :func:`numpy.corrcoef`), each unit is described by its row of that correlation matrix, and Ward's linkage on the Euclidean distances between those rows builds the tree: :func:`scipy.cluster.hierarchy.linkage` with ``method="ward"`` on the correlation matrix, as Koller et al. (2024, doi:10.1038/s41467-024-47860-x) cluster the components of their NMF fits (released ``scripts/results/48_results.ipynb``, cells 40 and 47). The rows are put in the order of their labels along *dim* before anything is computed, positions 0, 1, ... standing in for labels where *dim* has none, so the result, a tie between two merges included, depends on the labels and never on the order the rows come in. The clusters are cut from the tree as :func:`_clusters` states; 0.7 is the multiple below which :func:`scipy.cluster.hierarchy.dendrogram` colours by default, and the one Koller et al.'s two clusters come from (cell 49).

    A dendrogram orders its leaves only up to swapping the two branches of a merge, so which cluster scipy puts first says nothing about the units in it. *lead*, a label of *dim*, puts the cluster that holds it first, numbered 1, by swapping the branches of the merges above the cut on its way to the top where they hold it second (:func:`_led_by`); the clusters, their members and every height stay as they are, and without *lead* the order is scipy's.

    A row that is constant or holds a value that is not finite has no correlation and is refused by its label, as are fewer than two units, fewer than :data:`MIN_POINTS` features, a dimension beyond the two, a *cut* that is not one finite number above 0, and a *lead* that is not a label of *dim*.

    Returns:
        ``correlation`` on *dim* and *dim* with ``_j`` appended, both labelled and in dendrogram order, so that a heatmap of it shows the clustered matrix; ``linkage``, scipy's linkage matrix of the label-sorted rows on ``merge`` and ``field`` (``first``, ``second``, ``height``, ``size``), whose leaf ids are positions among the sorted labels and whose merge k forms the id n + k, its branches in the order the dendrogram draws them; ``leaf_order``, each unit's position in the dendrogram from the left; and ``cluster``, each unit's cluster (:func:`_clusters`). The last two run along *dim* in dendrogram order.
    """
    import xarray as xr
    from scipy.cluster.hierarchy import leaves_list, linkage

    level = np.asarray(cut)
    if level.ndim or level.dtype.kind not in "fiu" or not 0 < float(level) < np.inf:
        raise ValueError(
            f"`cut` is the height the tree is cut at as a multiple of its highest merge, one finite number above 0, got {cut!r}."
        )
    features = along_dim(features, dim, "features")
    if features.ndim != 2:
        raise ValueError(
            f"`features` holds one row per unit of {dim!r} and one column per feature, two dimensions; its dimensions are {list(features.dims)}."
        )
    if dim not in features.indexes:
        features = features.assign_coords({dim: np.arange(features.sizes[dim])})
    rows = features.sortby(dim).transpose(dim, ...)
    labels, values = rows.indexes[dim], np.asarray(rows.values, dtype=float)
    if values.shape[0] < 2 or values.shape[1] < MIN_POINTS:
        raise ValueError(
            f"`features` needs at least two units along {dim!r} and {MIN_POINTS} features to correlate them over; it has {values.shape[0]} and {values.shape[1]}."
        )
    defined = np.isfinite(values).all(axis=1) & (values.max(axis=1) > values.min(axis=1))
    if not defined.all():
        raise ValueError(
            f"`features` has no correlation for {some(labels[~defined])} along {dim!r}: a row that is constant or holds a value that is not finite correlates with nothing."
        )
    correlation = np.corrcoef(values)
    tree = linkage(correlation, method="ward")
    if lead is not None:
        lead = np.asarray(lead).item()
        if lead not in labels:
            raise ValueError(f"`lead` is a unit of {dim!r} whose cluster comes first; {lead!r} is not one of {some(labels)}.")
        tree = _led_by(tree, labels.get_loc(lead), float(level))
    order = leaves_list(tree)
    leaves = labels.values[order]
    return {
        "correlation": xr.DataArray(
            correlation[np.ix_(order, order)], dims=[dim, f"{dim}_j"], coords={dim: leaves, f"{dim}_j": leaves}
        ),
        "linkage": xr.DataArray(tree, dims=["merge", "field"], coords={"field": ["first", "second", "height", "size"]}),
        "leaf_order": xr.DataArray(np.arange(len(order)), dims=[dim], coords={dim: leaves}),
        "cluster": xr.DataArray(_clusters(tree, order, float(level)), dims=[dim], coords={dim: leaves}),
    }
