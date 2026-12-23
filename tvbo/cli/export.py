"""``tvbo export`` — render a SPEC into a target format (no execution)."""

from __future__ import annotations

from pathlib import Path

import typer

from tvbo import export as _export

from . import _common


def export(
    format: str = typer.Argument(..., help="Format key or alias (see `tvbo formats`)."),
    spec: str = typer.Argument(..., help="Path, CURIE, or DB name."),
    output: Path = typer.Option(
        None,
        "-o",
        "--output",
        help="Output file or directory. When omitted, writes to stdout (text formats only).",
    ),
    metadata_only: bool = typer.Option(
        True,
        "--metadata-only/--with-data",
        help="Bundle binary network/data alongside the metadata file.",
    ),
    results: Path = typer.Option(
        None,
        "--results",
        help="openminds: the directory the runs wrote into when `tvbo run -o` redirected them.",
    ),
) -> None:
    """Render *spec* into *format* without executing it.

    Resolves *spec* (file path, CURIE, or DB name) to a TVBO object and writes the rendered output to *--output* or stdout. Use `tvbo formats` to list available format keys.
    """
    kind, obj = _common.resolve_spec(spec)

    fmt = _export.resolve(format)
    options = {name: value for name, value in {"results": results}.items() if value is not None}
    for name in options.keys() - set(fmt.options):
        readers = ", ".join(f"`{f.key}`" for f in _export.list_formats() if name in f.options)
        _common.die(f"the {fmt.key!r} format reads no --{name}; {readers} does.")

    try:
        _write(obj, fmt, output, metadata_only, options)
    except (ValueError, FileNotFoundError, ImportError) as e:
        _common.die(f"could not export {spec} as {fmt.key!r}: {e}")


def _write(obj, fmt, output: Path | None, metadata_only: bool, options: dict) -> None:
    """Render *obj* in *fmt* with the renderer *options* to *output*, or to stdout when *output* is ``None``."""
    if output is None:
        typer.echo(
            obj.render(format=fmt.key, **options) if hasattr(obj, "render") else _export.render(obj, fmt.key, **options)
        )
        return

    if hasattr(obj, "save"):
        out_path = obj.save(str(output), format=fmt.key, metadata_only=metadata_only, **options)
        _common.info(f"wrote {out_path}")
        return

    output = Path(output)
    if output.is_dir() or not output.suffix:
        output.mkdir(parents=True, exist_ok=True)
        output = output / f"{getattr(obj, 'name', 'tvbo')}{fmt.extension}"
    output.parent.mkdir(parents=True, exist_ok=True)
    _export.write(obj, fmt.key, output, **options)
    _common.info(f"wrote {output}")
