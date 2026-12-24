"""An adapter called directly, as the documentation calls `ModelingToolkitAdapter`, refuses what its backend's record does not list before it renders or runs anything."""

import pytest

from tvbo import SimulationExperiment
from tvbo.adapters.brian2 import Brian2Adapter
from tvbo.adapters.diffeq import DiffEqAdapter
from tvbo.adapters.modelingtoolkit import ModelingToolkitAdapter
from tvbo.adapters.neuroml import NeuroMLAdapter
from tvbo.semantics import features

DYNAMICS = """
label: Called directly
dynamics:
  name: Relax
  parameters: {k: {value: 0.5}}
  state_variables:
    x: {equation: {rhs: "k - x"}, initial_value: 0.0}
integration: {method: euler, step_size: 1.0, duration: 10.0}
"""
OBSERVED = DYNAMICS + "observations:\n  m: {source: [x], aggregation: mean}\n"
COUNTED = DYNAMICS + "network: {number_of_nodes: 3}\n"
TWO_AMPLITUDES = """
label: Two amplitudes
dynamics:
  name: Pair
  state_variables:
    x: {equation: {rhs: "-x"}, noise: {parameters: {sigma: {value: 0.1}}%s}}
    y: {equation: {rhs: "-y"}, noise: {parameters: {sigma: {value: 0.2}}%s}}
integration: {method: euler, step_size: 1.0, duration: 10.0}
"""


@pytest.mark.parametrize("adapter", [ModelingToolkitAdapter, DiffEqAdapter])
@pytest.mark.parametrize(("spec", "capability"), [(OBSERVED, "Observations"), (COUNTED, "NetworkSimulation")])
def test_a_direct_render_refuses_what_the_record_does_not_list(adapter, spec, capability):
    adapter(SimulationExperiment.from_string(DYNAMICS)).render_code()
    with pytest.raises(NotImplementedError, match=f"does not support {capability}"):
        adapter(SimulationExperiment.from_string(spec)).render_code()


@pytest.mark.backend_brian2
def test_a_direct_brian2_run_refuses_a_timing_record():
    pytest.importorskip("brian2")
    timed = SimulationExperiment.from_string(DYNAMICS + "execution: {timing: {repeats: 2}}\n")
    with pytest.raises(NotImplementedError, match="brian2 backend does not support RunTiming"):
        Brian2Adapter(timed).run()


@pytest.mark.parametrize("render", [lambda e: e.render_code("lems"), lambda e: NeuroMLAdapter(e).render_code()])
def test_lems_refuses_nodes_declared_by_a_count(render):
    """Rendered, they would be one population."""
    with pytest.raises(NotImplementedError, match="declares its 3 nodes by a matrix, a generator or a count"):
        render(SimulationExperiment.from_string(COUNTED))


def test_only_a_covariance_over_the_states_folds_the_amplitudes_in():
    """`correlated_over: state` with no covariance mixes nothing, so the two amplitudes stay the backend's to apply."""
    mixed = ", correlated_over: state, covariance: {name: covariance, value: [[1.0, 0.0], [0.0, 1.0]]}"
    assert "NoisePerState" in features(SimulationExperiment.from_string(TWO_AMPLITUDES % (("", ""))))
    assert "NoisePerState" in features(SimulationExperiment.from_string(TWO_AMPLITUDES % ((", correlated_over: state",) * 2)))
    assert "NoisePerState" not in features(SimulationExperiment.from_string(TWO_AMPLITUDES % ((mixed,) * 2)))
