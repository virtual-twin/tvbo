"""Named reductions of an array, registered once and shared by data references and figure layers."""

from __future__ import annotations

TRANSFORMS: dict = {}  # name -> fn(da) -> da       presentation-only layer reductions


def registered(registry, name, kind):
    """Look a spec-declared name up in a registry, or raise an actionable error (public API).

    Shared by the adapter and the emitted plot.py, which imports it, so both report a miss the same way. The registries are empty until a figure's code_modules are imported and their register_* decorators run, so a miss almost always means code_modules is missing the module, or importing it failed.
    """
    try:
        return registry[name]
    except KeyError:
        known = ", ".join(sorted(registry)) or "none — no code_modules registered anything"
        raise KeyError(
            f"{kind} {name!r} is not registered (registered: {known}). Declare the module "
            f"that defines it in the figure's code_modules; it must be importable from here."
        ) from None


def apply_transform(da, name: str | None):
    """Apply a named ``fn(da) -> da`` reduction, or return ``da`` unchanged for no transform.

    Resolves the name against the shared ``bsplot`` transform registry — the same one a figure ``Layer.transform`` and a study's ``code_modules`` use — so a sourced array and a figure layer name the same transforms. Imported lazily to keep this module free of an adapter dependency; a miss raises the registry's actionable "not registered" error.
    """
    if not name:
        return da
    import xarray as xr

    from tvbo.specify.sources.array_transforms import TRANSFORMS, registered

    with xr.set_options(keep_attrs=False):
        return registered(TRANSFORMS, name, "transform")(da)
