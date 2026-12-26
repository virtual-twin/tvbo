"""The range a colour scale spans."""

from __future__ import annotations

from tvbo.report.figures.containers import _triangle_cells, heatmap_orientation, load_layer, spanned_values


def _colour_limits(values, opts, symmetric_default: bool):
    """``(vmin, vmax)`` for a brain map, from whichever of them the panel did not declare.

    A declared end is a fixed scale to honour, so each is filled independently. ``symmetric`` centres the range on zero, for a map of signed deviations that an off-centre scale would misread; ``percentile`` clips the range so one outlier region cannot wash the map out, at the ``100 - percentile`` and ``percentile`` percentiles, and it applies whether or not the range is centred — a one-sided quantity has outliers too. Ends that leave no range over values that have one, as a percentile of 50 or below with neither end declared or a declared ``vmin`` above the clipped top, are refused.
    """
    import numpy as _np

    vmin, vmax = opts.get("vmin"), opts.get("vmax")
    if values is None or (vmin is not None and vmax is not None):
        return vmin, vmax
    finite = _np.asarray(values)[_np.isfinite(values)]
    if not finite.size:
        return vmin, vmax
    percentile = float(opts.get("percentile", 100.0))
    if opts.get("symmetric", symmetric_default):
        lim = float(_np.percentile(_np.abs(finite), percentile)) or 1.0
        lo, hi = -lim, lim
    elif percentile < 100.0:
        lo, hi = (float(v) for v in _np.percentile(finite, [100.0 - percentile, percentile]))
    else:
        return vmin, vmax
    lo, hi = (lo if vmin is None else vmin), (hi if vmax is None else vmax)
    if lo >= hi and finite.min() < finite.max():
        raise ValueError(
            f"`percentile: {percentile:g}` and the declared ends leave the colour scale no range: it would run from {lo:g} to {hi:g} over values from {finite.min():g} to {finite.max():g}; clip at a higher percentile or change a declared end."
        )
    return lo, hi


def _limits_source(layers, values):
    """The values a brain map's colour limits are read from.

    A map that animates takes them from the WHOLE animated range rather than from the frame on screen, because limits recomputed per frame make the same colour mean a different number in every frame — an animation that looks like activity spreading when nothing but the scale moved. A still figure has one frame, so this is what it draws.
    """
    import numpy as _np

    layer = layers[0] if layers else None
    if not layer or layer.get("frame_dim") is None or layer.get("frame_pos") is None:
        return values
    return _np.asarray(load_layer({**layer, "frame_pos": None}).values, dtype=float)


def spanned_limits(values, opts):
    """``(vmin, vmax)`` of a colour bar's scale over *values*: :func:`_colour_limits`, not centred unless *opts* say ``symmetric``, with an end it leaves open spanning the finite values — public API, imported by the emitted plot script, which scales a heatmap by the same rule."""
    import numpy as _np

    vmin, vmax = _colour_limits(values, opts, False)
    finite = values[_np.isfinite(values)]
    if finite.size:
        vmin = float(finite.min()) if vmin is None else vmin
        vmax = float(finite.max()) if vmax is None else vmax
    return vmin, vmax


def _painted_on_disk(layer: dict):
    """The values a resolved *layer*'s colour scale spans, flat: its whole array, or the cells a ``triangle`` keeps of every frame's matrix as the mesh orients it (:func:`_triangle_cells`, :func:`heatmap_orientation`) unless ``color_range: whole`` scales it over that matrix, the values off every frame's diagonal under ``color_range: off_diagonal`` (:func:`off_diagonal`), or those that are not zero under ``color_range: nonzero``. Nothing while its container is not on disk."""
    import numpy as _np

    try:
        da = load_layer(layer)
    except FileNotFoundError:
        return _np.empty(0)
    values = _np.asarray(da.values, dtype=float)
    color_range = layer.get("color_range")
    if color_range == "off_diagonal" or (layer.get("triangle") and not color_range):
        n = values.shape[-1]
        values = heatmap_orientation(da, values, layer["x"], layer["y"], n, n)
        if not color_range:
            return values[..., _triangle_cells(values.shape[-2:], layer["triangle"])]
    return spanned_values(values, color_range)


def shared_colour_limits(layers: list, scale: dict) -> dict:
    """The scale every member of one ``share_color`` group is drawn at — public API, imported by the emitted plot script.

    *layers* are the resolved layers the group draws and *scale* what its members declare (:func:`_colour_groups`). The values the layers paint are pooled and scaled by the rule one colour bar follows (:func:`spanned_limits`), and the ``cmap`` and ``center`` a member declares come with the two ends, so map and bar draw each value in one colour. A layer whose container is not on disk adds nothing (:func:`_painted_on_disk`): its panel falls back to its placeholder alone, and a group with nothing on disk leaves each member the ends it declares. Each layer is read whole, since the script hands over the layers as they were resolved, bound to no frame: an animated group keeps one scale on every frame, as :func:`_limits_source` keeps one map's.
    """
    import numpy as _np

    vmin, vmax = spanned_limits(_np.concatenate([_painted_on_disk(layer) for layer in layers]), scale)
    return {**{a: scale[a] for a in ("cmap", "center") if a in scale}, "vmin": vmin, "vmax": vmax}
