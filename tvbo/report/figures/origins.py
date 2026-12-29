"""Where an included figure comes from, and the published image it reproduces."""

from __future__ import annotations

from pathlib import Path


def figure_origins(spec_path: Path) -> dict[str, Path]:
    """``{figure name: study root}`` for every figure the spec pulled in with ``!include``.

    A figure record included from another study names its ``code_modules``, its captured ``source`` and the ``path`` it draws relative to *that* study, and including it somewhere else must not change what those mean. So an included figure renders against the study its fragment lives in, and one written inline renders against the spec, which is what each already says. A fragment that belongs to no study — a spec kept beside the manuscript that includes it — is left out, so it renders against the including spec exactly as if it had been written there.
    """
    from tvbo.specify.records import as_list
    from tvbo.specify.sources import yaml_loader
    from tvbo.specify.sources.study_layout import study_root

    try:
        document = yaml_loader.load_as_dict(str(spec_path))
    except Exception:  # noqa: BLE001 — the model loader below reports a malformed spec far better than this can
        return {}
    origins: dict[str, Path] = {}
    for entry in as_list((document or {}).get("figures")):
        origin = yaml_loader.include_origin(entry)
        name = entry.get("name") if isinstance(entry, dict) else None
        if not origin or not name:
            continue
        try:
            origins[str(name)] = study_root(origin)
        except FileNotFoundError:
            continue  # no study of its own, so the includer's root is the only one its paths can mean
    return origins


def reference_image_for(figure, root: Path) -> Path | None:
    """The published image *figure* reproduces, resolved against *root*.

    Prefers the figure's declared `reference_image:`; otherwise falls back to a file named after the figure. Returns None when neither exists.
    """
    declared = getattr(figure, "reference_image", None)
    if declared:
        candidate = Path(declared)
        return candidate if candidate.is_absolute() else root / candidate
    name = getattr(figure, "name", None) or "figure"
    for suffix in (".png", ".jpg", ".jpeg", ".tif", ".tiff"):
        candidate = root / f"{name}{suffix}"
        if candidate.exists():
            return candidate
    return None
