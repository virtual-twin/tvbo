"""Every curated tvboptim fit can be fitted: its loss reaches each free parameter.

One gradient of the generated loss on a shortened simulation answers that, so no fit is run here; rendering the documentation covers the full workflows. The virtual CPU devices come from ``conftest``, which owns ``XLA_FLAGS`` for the whole run: a module that rewrote it at import would change the device count and drop conftest's other flags for every test collected after it.
"""

import numpy as np
import pytest

pytest.importorskip("tvboptim", reason="tvboptim not installed")

import jax
from tvboptim.optim.optax import OptaxOptimizer
from tvboptim.types.stateutils import combine_state, partition_state

from tvbo import SimulationExperiment, database_path
from tvbo.specify.records import as_list

DURATIONS = {
    "EI_Tuning_FIC_EIB_Optimization": 40000.0,
    "JR_MEG_FrequencyGradient_Optimization": 1000.0,
    "RWW_BOLD_FC_Optimization": 40000.0,
    "TBPTT_JansenRit_FC_Optimization": 30000.0,
}
"""Simulated time per fit in ms: with a BOLD signal, enough volumes for a connectivity matrix past the 20 s haemodynamic kernel."""

SETTLE = 1000.0


def _shortened(name):
    """The curated experiment without its parameter sweep, on a short simulation, each tuning algorithm at one iteration."""
    experiment = SimulationExperiment.from_file(str(database_path / "experiments" / f"{name}.yaml"))
    experiment.explorations = {}
    for owner in (experiment, *experiment.optimizations.values()):
        if owner.integration is not None:
            owner.integration.duration, owner.integration.transient_time = DURATIONS[name], SETTLE
    for algorithm in (experiment.algorithms or {}).values():
        algorithm.n_iterations = 1
    return experiment


def _declared(experiment):
    """The names of the free parameters of each fit stage, in the order the stages run."""
    stages = [stage for fit in experiment.optimizations.values() for stage in as_list(fit.stages) or [fit]]
    return [{str(free.parameter).rsplit(".", 1)[-1] for free in as_list(stage.free_parameters)} for stage in stages]


@pytest.fixture
def gradients(monkeypatch):
    """The loss gradient of every fit stage by parameter name, taken where the stage starts; the stage then takes one step."""
    recorded = []
    run = OptaxOptimizer.run

    def spy(self, state, max_steps=1, mode="rev", **kwargs):
        free, fixed = partition_state(state)
        differentiate = jax.grad if mode == "rev" else jax.jacfwd
        gradient = differentiate(lambda values: self.loss(combine_state(values, fixed)))(free)
        leaves = jax.tree_util.tree_leaves_with_path(gradient)
        recorded.append({path[-2].key: np.asarray(leaf) for path, leaf in leaves})
        return run(self, state, max_steps=1, mode=mode, **kwargs)

    monkeypatch.setattr(OptaxOptimizer, "run", spy)
    return recorded


@pytest.mark.parametrize("name", DURATIONS)
def test_the_loss_reaches_every_free_parameter(name, gradients):
    """Each stage's gradient is finite and non-zero in every element of every declared free parameter, a region's connection to itself aside."""
    experiment = _shortened(name)
    experiment.run("tvboptim", mode="all")

    assert [set(stage) for stage in gradients] == _declared(experiment)
    for stage in gradients:
        for parameter, gradient in stage.items():
            assert np.isfinite(gradient).all(), f"{parameter}: the gradient is not finite"
            reached = gradient != 0
            if gradient.ndim == 2:
                np.fill_diagonal(reached, True)
            assert reached.all(), (
                f"{parameter}: the loss does not depend on {np.count_nonzero(~reached)} of {gradient.size} values"
            )
