"""Colormaps a figure can name that the plotting stack does not ship.

A replication reproduces a published figure's colour convention, and the convention is usually whatever the authors' tool defaulted to. Where that map exists in matplotlib or in bsplot's catalogue (the Scientific Colour Maps, colorcet) the spec just names it; where neither ships it, every study otherwise carries its own copy of the same anchor table — so the tables live here once and :func:`resolve` turns any declared name into something the backend accepts.

Adding a map here is a format-support decision, not a styling one: it makes a NAME resolvable, and which map a figure uses stays entirely in the spec.

``parula`` is MATLAB's default since R2014b, and so the colour convention of a large share of published neuroimaging figures. Neither matplotlib nor bsplot ships it, and bsplot's ``fake_parula`` is a visibly different map — it starts violet (0.267, 0.033, 0.619) where parula starts blue — so a figure reproduced with the lookalike is off from its original at every value.
"""

from __future__ import annotations

PARULA = [  # MathWorks' published 64-anchor table (MATLAB's default since R2014b)
    (0.2081, 0.1663, 0.5292),
    (0.2116, 0.1898, 0.5777),
    (0.2123, 0.2138, 0.6270),
    (0.2081, 0.2386, 0.6771),
    (0.1959, 0.2645, 0.7279),
    (0.1707, 0.2919, 0.7792),
    (0.1253, 0.3242, 0.8303),
    (0.0591, 0.3598, 0.8683),
    (0.0117, 0.3875, 0.8820),
    (0.0060, 0.4086, 0.8828),
    (0.0165, 0.4266, 0.8786),
    (0.0329, 0.4430, 0.8720),
    (0.0498, 0.4586, 0.8641),
    (0.0629, 0.4737, 0.8554),
    (0.0723, 0.4887, 0.8467),
    (0.0779, 0.5040, 0.8384),
    (0.0793, 0.5200, 0.8312),
    (0.0749, 0.5375, 0.8263),
    (0.0641, 0.5570, 0.8240),
    (0.0488, 0.5772, 0.8228),
    (0.0343, 0.5966, 0.8199),
    (0.0265, 0.6137, 0.8135),
    (0.0239, 0.6287, 0.8038),
    (0.0231, 0.6418, 0.7913),
    (0.0228, 0.6535, 0.7768),
    (0.0267, 0.6642, 0.7607),
    (0.0384, 0.6743, 0.7436),
    (0.0590, 0.6838, 0.7254),
    (0.0843, 0.6928, 0.7062),
    (0.1133, 0.7015, 0.6859),
    (0.1453, 0.7098, 0.6646),
    (0.1801, 0.7177, 0.6424),
    (0.2178, 0.7250, 0.6193),
    (0.2586, 0.7317, 0.5954),
    (0.3022, 0.7376, 0.5712),
    (0.3482, 0.7424, 0.5473),
    (0.3953, 0.7459, 0.5244),
    (0.4420, 0.7481, 0.5033),
    (0.4871, 0.7491, 0.4840),
    (0.5300, 0.7491, 0.4661),
    (0.5709, 0.7485, 0.4494),
    (0.6099, 0.7473, 0.4337),
    (0.6473, 0.7456, 0.4188),
    (0.6834, 0.7435, 0.4044),
    (0.7184, 0.7411, 0.3905),
    (0.7525, 0.7384, 0.3768),
    (0.7858, 0.7356, 0.3633),
    (0.8185, 0.7327, 0.3498),
    (0.8507, 0.7299, 0.3360),
    (0.8824, 0.7274, 0.3217),
    (0.9139, 0.7258, 0.3063),
    (0.9450, 0.7261, 0.2886),
    (0.9739, 0.7314, 0.2666),
    (0.9938, 0.7455, 0.2403),
    (0.9990, 0.7653, 0.2164),
    (0.9955, 0.7861, 0.1967),
    (0.9880, 0.8066, 0.1794),
    (0.9789, 0.8271, 0.1633),
    (0.9697, 0.8481, 0.1475),
    (0.9626, 0.8705, 0.1309),
    (0.9589, 0.8949, 0.1132),
    (0.9598, 0.9218, 0.0948),
    (0.9661, 0.9514, 0.0755),
    (0.9763, 0.9831, 0.0538),
]

TABLES = {"parula": PARULA}

_CACHE: dict[str, object] = {}


def resolve(name):
    """A declared colormap name as something every plotting call accepts (public API).

    A name matplotlib's registry knows is passed through untouched. A name only bsplot's catalogue knows, such as the Scientific Colour Maps (``batlow``, ``davos``, ``turku``), comes back as the matplotlib colormap bsplot builds for it: the surface renderer looks a string up in bsplot's catalogue, but a matplotlib mark (``pcolormesh``, ``hexbin``) looks it up in matplotlib's registry alone. :data:`TABLES` fills what neither ships. A list of colours, which a theme's colormap key may hold, comes back as the map ramping between them. ``None`` and a colormap object pass through as they are.

    Raises:
        ValueError: If no catalogue knows the name, here rather than at whichever mark first draws with it.
    """
    import matplotlib

    if isinstance(name, (list, tuple)):
        from tvbo.plot.palette import _as_colormap

        return _as_colormap(list(name), "colormap")
    if not isinstance(name, str) or (name not in TABLES and name in matplotlib.colormaps):
        return name
    if name not in _CACHE:
        import bsplot.colors

        _CACHE[name] = (
            bsplot.colors.Colormap.from_colors(TABLES[name], name=name) if name in TABLES else bsplot.colors.get_cmap(name)
        )
    return _CACHE[name]
