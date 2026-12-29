"""The dynamics endpoint serves every curated model by its name."""

import pytest

pytest.importorskip("fastapi")

from tvbo.api import dynamics_api


def test_the_curated_models_are_read_once_and_served_by_name():
    models = dynamics_api._models()
    assert all(name == model.name for name, model in models.items()) and "JansenRit" in models
    assert dynamics_api._models() is models
