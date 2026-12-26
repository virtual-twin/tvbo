"""Experiment API — serves simulation experiments from the tvbo database.

Endpoints:
  GET /api/v1/experiments              — list available experiments
  GET /api/v1/experiments/formats      — list supported export formats
  GET /api/v1/experiments/{id}/sidecar — LinkML-valid YAML or JSON
  GET /api/v1/experiments/{id}/render  — render experiment in any supported format
  POST /api/v1/experiments/render      — render or save an experiment from a payload
"""

import json
from contextlib import contextmanager

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import Response
from pydantic import BaseModel, Field

from tvbo.explore.database import database_dir
from tvbo.specify.records import to_dict, to_yaml

router = APIRouter(prefix="/api/v1/experiments", tags=["experiments"])

EXPERIMENT_DIR = database_dir("SimulationExperiment")


def _index_experiments() -> dict:
    """Build {id: (SimulationExperiment, yaml_path)} index."""
    from tvbo.specify.datamodel import SimulationExperiment

    experiments = {}
    if not EXPERIMENT_DIR.exists():
        return experiments
    for yaml_path in sorted(EXPERIMENT_DIR.rglob("*.yaml")):
        try:
            exp = SimulationExperiment.from_file(str(yaml_path))
            key = yaml_path.stem
            experiments[key] = (exp, yaml_path)
        except Exception:
            continue
    return experiments


_EXPERIMENTS: dict | None = None


def _get_experiments() -> dict:
    global _EXPERIMENTS
    if _EXPERIMENTS is None:
        _EXPERIMENTS = _index_experiments()
    return _EXPERIMENTS


@router.get("")
def list_experiments():
    """List available simulation experiments."""
    result = []
    for exp_id, (exp, _path) in _get_experiments().items():
        dynamics_name = None
        if exp.dynamics:
            dynamics_name = getattr(exp.dynamics, "name", None)

        result.append(
            {
                "id": exp_id,
                "label": getattr(exp, "label", exp_id),
                "description": getattr(exp, "description", None),
                "dynamics": dynamics_name,
            }
        )
    return result


@router.get("/{experiment_id}/sidecar")
def get_sidecar(experiment_id: str, format: str = Query("yaml")):
    """Download the full experiment record (YAML or JSON)."""
    entry = _get_experiments().get(experiment_id)
    if not entry:
        raise HTTPException(404, f"Experiment '{experiment_id}' not found")
    exp, _path = entry

    if format == "json":
        content = json.dumps(to_dict(exp), indent=2)
        return Response(content, media_type="application/json")
    else:
        content = to_yaml(exp)
        return Response(content, media_type="application/yaml")


# Export format discovery & render endpoints


class RenderExperimentRequest(BaseModel):
    """Request body for rendering or saving an experiment from an inline payload.

    Describes a [`SimulationExperiment`](/api/classes/experiment.qmd) to render (or persist) via the `POST /api/v1/experiments/render` endpoint. The experiment is supplied inline as a mapping rather than referenced by stored id.

    Args:
        experiment: Mapping of `SimulationExperiment` constructor keyword arguments used to build the experiment to render.
        format: Export format key or alias to render into (e.g. `"yaml"`).
        filename: Suggested download filename; falls back to a default derived from the format's extension when omitted.
        save_path: Destination path to persist the rendered experiment to. When set, the experiment is saved there instead of being returned as a download.
        metadata_only: Whether to render only the experiment metadata rather than the fully expanded definition when saving.
        render_kwargs: Extra keyword arguments forwarded to the render or save call.
    """

    experiment: dict
    format: str = "yaml"
    filename: str | None = None
    save_path: str | None = None
    metadata_only: bool = True
    render_kwargs: dict = Field(default_factory=dict)


@contextmanager
def _refused_as(status: int):
    """A ``ValueError`` raised inside, a request the format registry or the experiment refuses, answered with *status* and the reason, and an ``ImportError``, a format whose optional package this server lacks, with 501."""
    try:
        yield
    except ValueError as e:
        raise HTTPException(status, str(e)) from e
    except ImportError as e:
        raise HTTPException(501, str(e)) from e


def _resolve_format(fmt: str):
    from tvbo.generate import formats as _export

    with _refused_as(400):
        return _export.resolve(fmt)


def _render_response(content: str, fmt, filename: str | None) -> Response:
    fname = filename or f"experiment{fmt.extension}"
    headers = {"Content-Disposition": f'attachment; filename="{fname}"'}
    return Response(content, media_type=fmt.media_type, headers=headers)


@router.get("/formats")
def get_export_formats():
    """Return supported export formats for UI dropdowns."""
    from tvbo.generate import formats as _export

    return _export.list_format_dicts()


@router.get("/{experiment_id}/render")
def render_experiment(
    experiment_id: str,
    format: str = Query("yaml"),
    filename: str | None = Query(None),
    metadata_only: bool = Query(True),
):
    """Render a stored experiment in the requested format."""
    entry = _get_experiments().get(experiment_id)
    if not entry:
        raise HTTPException(404, f"Experiment '{experiment_id}' not found")
    exp, yaml_path = entry

    fmt = _resolve_format(format)

    # YAML: return source file directly to avoid numpy serialization errors
    if fmt.key == "yaml":
        with open(yaml_path, encoding="utf-8") as f:
            content = f.read()
    else:
        with _refused_as(422):
            content = exp.render(format=fmt.key)

    return _render_response(content, fmt, filename)


@router.post("/render")
def render_experiment_payload(request: RenderExperimentRequest):
    """Render or save an experiment described by an inline payload."""
    from tvbo.specify.datamodel import SimulationExperiment

    fmt = _resolve_format(request.format)
    exp = SimulationExperiment(**request.experiment)

    with _refused_as(422):
        if request.save_path:
            saved = exp.save(
                request.save_path,
                format=fmt.key,
                metadata_only=request.metadata_only,
                **request.render_kwargs,
            )
            return {"status": "saved", "path": saved}

        content = exp.render(format=fmt.key, **request.render_kwargs)
    return _render_response(content, fmt, request.filename)
