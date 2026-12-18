"""`plan` derives the values of one run from the elaborated experiment, one frozen part per concern, each the shared answer the backends read.

Every curated experiment plans, and planning leaves it as it was. A plan cannot be written to: its parts are frozen, and its keyed parts and its arrays are read-only.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest

from tvbo import SimulationExperiment
from tvbo.adapters.base import BaseAdapter, dense_matrix
from tvbo.semantics import plan
from tvbo.semantics.coupling import Feed

EXPERIMENTS = sorted((Path(__file__).resolve().parents[1] / "tvbo/database/experiments").glob("*.yaml"))
DELAYED = next(path for path in EXPERIMENTS if path.stem == "Delay_Speed_Synchronization")


@pytest.mark.parametrize("path", EXPERIMENTS, ids=[path.stem for path in EXPERIMENTS])
def test_every_curated_experiment_plans_and_is_left_as_it_was(path):
    experiment = SimulationExperiment.from_file(str(path))
    before = experiment.model_dump()
    planned = plan(experiment)
    assert experiment.model_dump() == before
    info = BaseAdapter(experiment.elaborate()).get_integration_info()
    assert (planned.window.step, planned.window.n_measured, planned.solver.method) == (
        info["dt"],
        info["n_measured"],
        info["method"],
    )


def test_a_plan_cannot_be_written_to():
    planned = plan(SimulationExperiment.from_file(str(DELAYED)))
    with pytest.raises(dataclasses.FrozenInstanceError):
        planned.window.step = 1.0
    with pytest.raises(TypeError):
        planned.couplings["another"] = planned.couplings["DelayedKuramotoCoupling"]
    with pytest.raises(ValueError, match="read-only"):
        planned.connectivity.weights[0, 0] = 1.0


def test_the_plan_states_the_shared_answers():
    experiment = SimulationExperiment.from_file(str(DELAYED))
    planned = plan(experiment)
    elaborated = experiment.elaborate()
    assert np.array_equal(planned.connectivity.weights, dense_matrix(elaborated.network, "weight"))
    assert planned.connectivity.n_nodes == len(planned.connectivity.labels) == planned.connectivity.weights.shape[0]
    assert planned.delays.longest == pytest.approx(elaborated.max_delay)
    assert planned.delays.horizon == elaborated.horizon
    assert np.array_equal(planned.noise.sigma, elaborated.noise_sigma_array)


def test_a_coupling_is_bound_to_the_states_it_gathers():
    coupling = plan(SimulationExperiment.from_file(str(DELAYED))).couplings["DelayedKuramotoCoupling"]
    assert coupling.gathered == ("theta",)
    assert (coupling.source, coupling.target) == (("theta",), ("theta",))
    assert (coupling.pre, coupling.post, dict(coupling.parameters).keys() >= {"G"}) == (
        "sin(theta_j - theta_i)",
        "G * gx",
        True,
    )
    assert coupling.delayed is True


def test_the_plan_states_which_coupling_feeds_each_input():
    """Epileptor's two global inputs each take the row of the one coupling that carries the state they name; its local input is fed by none."""
    experiment = SimulationExperiment(
        dynamics={"name": "Epileptor", "iri": "tvbo:models/Epileptor"},
        network={"number_of_nodes": 3, "coupling": {"Linear": {"iri": "tvbo:coupling_functions/Linear"}}},
    )
    assert dict(plan(experiment).inputs) == {"c_glob0": Feed("Linear", "x1", 0), "c_glob1": Feed("Linear", "x2", 1)}
