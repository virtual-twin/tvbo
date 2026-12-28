"""Dynamics model API — serves neural mass models from the tvbo database.

Endpoints:
  GET /api/v1/dynamics              — list available models (filterable) GET /api/v1/dynamics/{id}/sidecar — LinkML-valid YAML or JSON
"""

from fastapi import APIRouter, Query

from tvbo.api.records import curated, found, written
from tvbo.explore.database import database_dir

router = APIRouter(prefix="/api/v1/dynamics", tags=["dynamics"])

MODEL_DIR = database_dir("Dynamics")


def _name(model, path) -> str:
    return model.name


def _models() -> dict:
    from tvbo.specify.datamodel import Dynamics

    return curated(MODEL_DIR, Dynamics.from_file, _name)


@router.get("")
def list_dynamics(
    system_type: str | None = Query(None),
    name: str | None = Query(None),
):
    """List available dynamics models."""
    result = []
    for model_name, d in _models().items():
        st = getattr(d, "system_type", None)
        if system_type and st and system_type.lower() not in str(st).lower():
            continue
        if name and name.lower() not in model_name.lower():
            continue

        n_sv = len(d.state_variables) if d.state_variables else 0
        n_params = len(d.parameters) if d.parameters else 0

        result.append(
            {
                "id": model_name,
                "name": model_name,
                "label": getattr(d, "label", model_name),
                "system_type": str(st) if st else None,
                "autonomous": getattr(d, "autonomous", None),
                "number_of_modes": getattr(d, "number_of_modes", 1),
                "n_state_variables": n_sv,
                "n_parameters": n_params,
                "description": getattr(d, "description", None),
            }
        )
    return result


@router.get("/{model_id}/sidecar")
def get_sidecar(model_id: str, format: str = Query("yaml")):
    """Download the full model record (YAML or JSON)."""
    return written(found(_models(), model_id, "Dynamics model"), format)
