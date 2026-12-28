"""``tvbo save`` — alias for ``tvbo export --with-data``."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from tvbo.cli import _common
from tvbo.cli import export as _export_cmd


def save(
    format: Annotated[str, typer.Argument(help="Format key (see `tvbo formats`).")],
    spec: _common.SpecArg,
    output: Path = typer.Option(..., "-o", "--output", help="Output file or directory."),
) -> None:
    """Alias for `tvbo export --with-data` — render *spec* into *format* bundling all data."""
    _export_cmd.export(format=format, spec=spec, output=output, metadata_only=False)
