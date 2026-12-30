"""The panels and the transforms a study brings along, by the name its figures ask for them."""

from __future__ import annotations

from tvbo.specify.sources.array_transforms import TRANSFORMS

CUSTOM_PANELS: dict = {}  # name -> fn(fig, ax, ctx)   bespoke `custom` panel drawers


def register_transform(name):
    """Register a presentation-only layer transform ``fn(da) -> da`` under *name* (decorator)."""

    def deco(fn):
        TRANSFORMS[name] = fn
        return fn

    return deco


def register_panel(name):
    """Register a ``custom``-panel callable ``fn(fig, ax, ctx)`` under *name* (decorator)."""

    def deco(fn):
        CUSTOM_PANELS[name] = fn
        return fn

    return deco
