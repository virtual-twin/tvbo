import pytest

# The REST API surface ships in the optional ``tvbo[api]`` extra (fastapi). Skip the whole module cleanly when it is not installed instead of failing collection.
pytest.importorskip("fastapi", reason="requires the 'api' extra (pip install tvbo[api])")

from fastapi import FastAPI
from fastapi.testclient import TestClient

from tvbo.api.experiment_api import _get_experiments
from tvbo.api.experiment_api import router as experiment_router


@pytest.fixture
def client() -> TestClient:
    app = FastAPI()
    app.include_router(experiment_router)
    return TestClient(app)


def _first_experiment_id(client: TestClient) -> str:
    resp = client.get("/api/v1/experiments")
    assert resp.status_code == 200
    experiments = resp.json()
    if not experiments:
        pytest.skip("No experiments available in tvbo database")
    return experiments[0]["id"]


def _experiment_id_tvb_renders(client: TestClient) -> str:
    """The first stored experiment whose render the tvb backend does not refuse, asked of the backend itself, so the choice follows what tvb can compute and no experiment's name."""
    resp = client.get("/api/v1/experiments")
    assert resp.status_code == 200
    for experiment in resp.json():
        stored, _ = _get_experiments()[experiment["id"]]
        try:
            stored.render(format="tvb")
        except NotImplementedError:
            continue
        return experiment["id"]
    pytest.skip("No stored experiment renders on tvb")


def test_experiment_export_formats_endpoint(client: TestClient):
    resp = client.get("/api/v1/experiments/formats")
    assert resp.status_code == 200

    formats = {item["format"] for item in resp.json()}
    assert "yaml" in formats
    assert "neuroml" in formats
    assert "lems" in formats
    assert "openminds" in formats
    assert "tvb" in formats
    assert "tvboptim" in formats


def test_a_format_whose_package_is_missing_is_answered_with_the_reason(client: TestClient, monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "openminds", None)
    resp = client.post("/api/v1/experiments/render", json={"experiment": {}, "format": "openminds"})
    assert resp.status_code == 501
    assert "tvbo[openminds]" in resp.json()["detail"]


def test_render_stored_experiment_yaml(client: TestClient):
    experiment_id = _first_experiment_id(client)

    resp = client.get(f"/api/v1/experiments/{experiment_id}/render", params={"format": "yaml"})
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("application/yaml")
    assert "id:" in resp.text


def test_render_stored_experiment_tvb(client: TestClient):
    experiment_id = _experiment_id_tvb_renders(client)

    resp = client.get(f"/api/v1/experiments/{experiment_id}/render", params={"format": "tvb"})
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/x-python")
    assert "define_simulation" in resp.text
