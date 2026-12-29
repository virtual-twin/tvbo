"""A model record states the unit its equations read time in, `dimensionless` where time is a pure number, and what reads the model's units reads it there."""

import pytest
import yaml

from tvbo import Dynamics
from tvbo.specify.records import DECLARING_SLOTS
from tvbo.specify.units import time_unit_of, unit_has_time_dimension
from tvbo.specify.units.check import CONSISTENT, INCONSISTENT, check_units

from .database_corpus import DB

pytestmark = pytest.mark.backend_core

RECORDS = {path.stem: yaml.safe_load(path.read_text()) for path in sorted((DB / "models").rglob("*.yaml"))}
TIMELESS = sorted(name for name, record in RECORDS.items() if record.get("time_unit") == "dimensionless")


def _relaxation(**slots) -> Dynamics:
    """``dx/dt = -x / tau`` with every quantity a pure number."""
    model = Dynamics(name="Relaxation", **slots)
    model.add_parameter(name="tau", value=2.0, unit="dimensionless")
    model.add_state_variable("x", "-x / tau", initial_value=1.0, unit="dimensionless")
    return model


@pytest.mark.parametrize(("name", "unit"), [("JansenRit", "ms"), ("TsodyksMarkram", "s"), ("Lorenz63", "dimensionless")])
def test_a_curated_model_gives_its_time_unit(name, unit):
    assert time_unit_of(Dynamics.from_db(name), default=None) == unit


def test_a_model_without_a_time_unit_is_told_apart_from_one_in_milliseconds():
    assert time_unit_of(Dynamics(name="Unstated"), default=None) is None


@pytest.mark.parametrize("name", TIMELESS)
def test_a_model_whose_time_is_a_pure_number_has_no_quantity_in_time(name):
    record = RECORDS[name]
    timed = {
        quantity: declared["unit"]
        for slot in DECLARING_SLOTS
        for quantity, declared in (record.get(slot) or {}).items()
        if isinstance(declared, dict) and declared.get("unit") and unit_has_time_dimension(declared["unit"])
    }
    assert not timed


@pytest.mark.parametrize(("slots", "status"), [({"time_unit": "dimensionless"}, CONSISTENT), ({}, INCONSISTENT)])
def test_the_unit_check_reads_the_time_unit_of_the_model(slots, status):
    assert [verdict.status for verdict in check_units(_relaxation(**slots))] == [status]
