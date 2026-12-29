"""The labels of an axis, and whether two axes carry the same ones."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

Dims = tuple[str, ...]


def broadcast(parts: list[Dims | None]) -> Dims | None:
    """The axes an elementwise combination of operands carrying *parts* has: a scalar takes the other's, equal axes stay, and a trailing subset (numpy's alignment, by name) takes the longer; anything else is unknown."""
    if any(p is None for p in parts):
        return None
    out: Dims = ()
    for p in parts:
        if len(p) > len(out):
            out, p = p, out
        if p != out[len(out) - len(p) :]:
            return None
    return out


@dataclass(frozen=True)
class Unlabelled:
    """The labels of an axis of *size* entries that no coordinate labels: an input axis that carries none, or an axis whose entries left the places their labels name (``sort``)."""

    size: int


class _StandIn:
    """The labels of the length-one axis an operand is given where it lacks an axis the others carry, which broadcasts and so labels nothing."""

    def __repr__(self):
        return "STAND_IN"


STAND_IN = _StandIn()


Axes = tuple[tuple[str, object], ...]
"""Each axis of a value by name, with its labels: the coordinate values along it (an array), :class:`Unlabelled`, :data:`STAND_IN`, or ``None`` where they cannot be followed. :func:`expression_dims` reads only the names."""


def axis_names(axes: Axes) -> Dims:
    """The names of *axes* in order."""
    return tuple(name for name, _ in axes)


def axis_size(labels) -> int | None:
    """How many positions an axis with *labels* has: ``None`` where its labels are unknown."""
    if labels is None:
        return None
    if labels is STAND_IN:
        return 1
    return labels.size if isinstance(labels, Unlabelled) else len(labels)


LABEL_RTOL = 1e-12
"""The relative difference, of a label or of the axis' largest label, within which two float labels name the same entry: stamps computed two ways (``1.44`` and ``1.4400000000000002``) differ by roundoff only."""


LABEL_EPSILONS = 16
"""How many machine epsilons of the coarser float labels two labels may differ by, where that is more than :data:`LABEL_RTOL`, and name the same entry: a stamp stored in float32 lies within a few of its epsilons of the same stamp in float64."""


def _label_rtol(a: np.ndarray, b: np.ndarray) -> float | None:
    """The relative difference within which labels of *a* and *b* name the same entry, :data:`LABEL_RTOL` or :data:`LABEL_EPSILONS` epsilons of the coarser float dtype, whichever is wider; ``None`` where one holds no float and they are compared exactly, or either holds no number."""
    eps = [np.finfo(x.dtype).eps for x in (a, b) if np.issubdtype(x.dtype, np.floating)]
    if not eps or not all(np.issubdtype(x.dtype, np.number) for x in (a, b)):
        return None
    return max(LABEL_RTOL, LABEL_EPSILONS * max(eps))


def same_labels(a, b) -> bool:
    """Whether *a* and *b* are the same labels: float labels within :func:`_label_rtol` of the axis' largest label, any other exactly."""
    if a is b:
        return True
    if isinstance(a, (Unlabelled, _StandIn)) or isinstance(b, (Unlabelled, _StandIn)) or np.shape(a) != np.shape(b):
        return False
    a, b = np.asarray(a), np.asarray(b)
    if np.array_equal(a, b):
        return True
    rtol = _label_rtol(a, b)
    if rtol is None:
        return False
    scale = max(np.abs(a).max(initial=0), np.abs(b).max(initial=0))
    return np.allclose(a, b, rtol=rtol, atol=rtol * scale)


def labels_agree(arrays, dim: str) -> bool:
    """Whether the labelled *arrays* label *dim* alike (:func:`same_labels`, which tolerates roundoff), or hold as many entries along it where none of them labels it; one that labels it beside one that does not is no match."""
    labels = [v[dim].values if dim in v.coords else v.sizes[dim] for v in arrays]
    return all(same_labels(labels[0], other) for other in labels[1:])


def matching_labels(held, wanted) -> tuple[np.ndarray, np.ndarray]:
    """For each label of *wanted*, how many labels of *held* it names and the position in *held* of the first of them: a float label within :func:`_label_rtol` times the largest finite absolute label of the two, the tolerance :func:`same_labels` compares two axes at, so that 0.0 names an axis' roundoff zero, any other label exactly. A label within roundoff of two held labels names both, and NaN names nothing. Labels of kinds that sort together are looked up in *held* sorted, so the cost grows with the two lengths and not their product; any others are compared pairwise."""
    held, wanted = np.ravel(held), np.ravel(wanted)
    kinds = {held.dtype.kind, wanted.dtype.kind}
    if not (kinds <= set("biuf") or len(kinds) == 1 and "O" not in kinds):
        hits = wanted[:, None] == held[None, :]
        return hits.sum(axis=1), hits.argmax(axis=1)
    order = np.argsort(held, kind="stable")
    ordered = held[order]
    low = high = wanted
    rtol = _label_rtol(held, wanted)
    if rtol is not None:
        magnitudes = np.abs(np.concatenate([held, wanted]).astype(float))
        scale = magnitudes[np.isfinite(magnitudes)].max(initial=0)
        tolerance = np.where(np.isfinite(wanted), rtol * (scale + np.abs(wanted)), 0)
        low, high = wanted - tolerance, wanted + tolerance
    first = np.searchsorted(ordered, low, "left")
    counts = np.searchsorted(ordered, high, "right") - first
    if rtol is not None:
        counts[np.isnan(wanted)] = 0
    return counts, order[np.minimum(first, len(order) - 1)] if len(order) else first


def _neighbours(a, b) -> bool:
    """Whether labels *a* and *b* are one axis' labels offset by one entry, as the two slices of a difference of neighbours are."""
    return len(a) == len(b) > 1 and (same_labels(a[1:], b[:-1]) or same_labels(b[1:], a[:-1]))


def merge_labels(name: str, seen: list):
    """The labels of axis *name* of an elementwise combination: a length-one axis that carries no labels (:data:`STAND_IN`) broadcasts and takes the longer operand's labels, and equal labels stay; an operand's axis that carries none leaves the axis :class:`Unlabelled`. Operands that label it with different labels, a length-one labelled axis beside a longer one among them, are refused, naming both label lists (:func:`tvbo.specify.elaboration.connections.labels_offered`), since numpy would pair them by position where xarray pairs them by label."""
    if any(labels is None for labels in seen):
        return None
    real = [labels for labels in seen if labels is not STAND_IN] or [STAND_IN]
    labelled = [labels for labels in real if not isinstance(labels, (Unlabelled, _StandIn))]
    clash = next((labels for labels in labelled[1:] if not same_labels(labelled[0], labels)), None)
    if clash is not None:
        way_out = (
            f"; a difference of neighbouring entries is `diff(x, 1, {name})`, later minus earlier, which keeps the later labels"
            if _neighbours(labelled[0], clash)
            else ""
        )
        from tvbo.specify.elaboration.connections import labels_offered

        first, other = np.asarray(labelled[0]).tolist(), np.asarray(clash).tolist()
        raise ValueError(
            f"the operands label `{name}` differently, [{labels_offered(other, first)}] and [{labels_offered(first, other)}], so they would be paired by position; select or order one onto the other's labels{way_out}."
        )
    longer = [labels for labels in real if axis_size(labels) != 1] or real
    if len({axis_size(labels) for labels in longer}) > 1:
        return None
    return Unlabelled(axis_size(longer[0])) if any(isinstance(labels, Unlabelled) for labels in longer) else longer[0]


def merge(parts: list[Axes | None]) -> Axes | None:
    """The axes of an elementwise combination of operands carrying *parts*, aligned by name as :func:`broadcast` aligns them, each labelled by :func:`merge_labels`."""
    if any(p is None for p in parts):
        return None
    names = broadcast([axis_names(p) for p in parts])
    if names is None:
        return None
    return tuple((name, merge_labels(name, [dict(p)[name] for p in parts if name in axis_names(p)])) for name in names)
