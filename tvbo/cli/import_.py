"""``tvbo import`` — load a foreign file via the registry's importer dispatch."""

from __future__ import annotations

from pathlib import Path

import typer

from tvbo.generate import formats as _export

from tvbo.cli import _common


def import_(
    path: Path = typer.Argument(..., exists=True, readable=True, help="Input file."),
    format: str = typer.Option(None, "--format", help="Force a format key (otherwise inferred from extension)."),
    output: Path = typer.Option(
        None,
        "-o",
        "--output",
        help="If given, save the loaded object as YAML to this path.",
    ),
) -> None:
    """Load a foreign file via the registry's importer dispatch.

    Picks an importer by `--format` if given, otherwise by file extension.
    Optionally re-saves the loaded object as canonical TVBO YAML.
    """
    if format is None:
        fmt = _export.resolve_by_extension(path.suffix)
    else:
        fmt = _export.resolve(format)

    if fmt.importer is None:
        _common.die(f"Format {fmt.key!r} has no importer.")

    try:
        obj = _export.load(fmt.key, path)
    except (ValueError, FileNotFoundError, ImportError) as e:
        _common.die(f"could not import {path}: {e}")
    _common.info(f"loaded {type(obj).__name__} from {path} via {fmt.key!r}")

    if output is not None:
        if not hasattr(obj, "save"):
            _common.die(f"a {type(obj).__name__} is not saved as YAML here; run `tvbo import` without --output.")
        out_path = obj.save(str(output), format="yaml")
        _common.info(f"wrote {out_path}")
