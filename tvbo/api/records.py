"""What every endpoint that serves records of the database does: load them once and write one out."""

from __future__ import annotations

import functools
import json
from collections.abc import Callable
from pathlib import Path

from fastapi import HTTPException
from fastapi.responses import Response

from tvbo.specify.records import to_dict, to_yaml


@functools.cache
def curated(folder: Path, load: Callable, name: Callable = lambda record, path: path.stem) -> dict:
    """The records *load* reads from the YAML files under *folder*, by *name*, read on the first call. A file that does not load is left out."""
    records = {}
    for path in sorted(folder.rglob("*.yaml")):
        try:
            record = load(path)
        except Exception:
            continue
        records[name(record, path)] = record
    return records


def found(records: dict, name: str, kind: str):
    """The record *name* of *records*, or a 404 that says no *kind* of that name is served."""
    if name not in records:
        raise HTTPException(404, f"{kind} '{name}' not found")
    return records[name]


def written(record, format: str) -> Response:
    """*record* as JSON for the *format* ``json``, else as YAML."""
    if format == "json":
        return Response(json.dumps(to_dict(record), indent=2), media_type="application/json")
    return Response(to_yaml(record), media_type="application/yaml")
