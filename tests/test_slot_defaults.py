"""A slot whose range is a class states its default through the dialect, and the generated class keeps a value as it was written."""

from __future__ import annotations

import pytest

from tvbo.run.study.overrides import apply_overrides
from tvbo.specify.datamodel import DataRef, Exploration, SimulationExperiment
from tvbo.specify.datamodel.dialect_tables import SLOT_DEFAULTS
from tvbo.specify.sources.origin import as_written


def test_n_parallel_has_one_declared_default():
    assert SLOT_DEFAULTS["Exploration"]["n_parallel"] == "auto"
    assert Exploration.model_fields["n_parallel"].default is None


def test_an_absent_n_parallel_is_auto():
    assert Exploration(name="sweep").n_parallel == "auto"


def test_a_stated_width_stays_an_integer():
    assert Exploration(name="sweep", n_parallel=8).n_parallel == 8


def test_an_experiment_handle_keeps_its_type():
    assert DataRef(experiment=3, output="x").experiment == 3
    assert DataRef(experiment="exp_a", output="x").experiment == "exp_a"


def test_an_experiment_that_declares_neither_carries_a_network_and_an_integrator_as_written():
    with as_written():
        first, second = SimulationExperiment(label="a"), SimulationExperiment(label="b")
    assert (first.integration.method, first.network.distance_unit) == ("Heun", "mm")
    assert first.network is not second.network
    assert SLOT_DEFAULTS["SimulationExperiment"] == {"integration": {}, "network": {}}


@pytest.mark.parametrize("slot", ["integration", "network"])
def test_a_null_set_on_a_built_experiment_takes_the_schema_default(slot):
    experiment = SimulationExperiment(dynamics={"iri": "tvbo:Generic2dOscillator"})
    apply_overrides(experiment, [(slot, None)])
    assert getattr(experiment, slot) == getattr(SimulationExperiment(), slot)
    assert getattr(experiment.elaborate(), slot) is not None
