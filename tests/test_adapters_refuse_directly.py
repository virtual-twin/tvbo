"""An adapter called directly, as the documentation calls `ModelingToolkitAdapter`, refuses what its backend's record does not list before it renders or runs anything."""

import pytest

from tvbo import SimulationExperiment
from tvbo.generate.backends.brian2.adapter import Brian2Adapter
from tvbo.generate.backends.julia.diffeq import DiffEqAdapter
from tvbo.generate.backends.modelingtoolkit.adapter import ModelingToolkitAdapter
from tvbo.specify.elaboration.features import features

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
def test_a_direct_brian2_render_refuses_a_timing_record():
    pytest.importorskip("brian2")
    timed = SimulationExperiment.from_string(DYNAMICS + "execution: {timing: {repeats: 2}}\n")
    with pytest.raises(NotImplementedError, match="brian2 backend does not support RunTiming"):
        Brian2Adapter(timed).render_code()


def test_only_a_covariance_over_the_states_folds_the_amplitudes_in():
    """`correlated_over: state` with no covariance mixes nothing, so the two amplitudes stay the backend's to apply."""
    mixed = ", correlated_over: state, covariance: {name: covariance, value: [[1.0, 0.0], [0.0, 1.0]]}"
    assert "NoisePerState" in features(SimulationExperiment.from_string(TWO_AMPLITUDES % (("", ""))))
    assert "NoisePerState" in features(SimulationExperiment.from_string(TWO_AMPLITUDES % ((", correlated_over: state",) * 2)))
    assert "NoisePerState" not in features(SimulationExperiment.from_string(TWO_AMPLITUDES % ((mixed,) * 2)))


NODES = (
    DYNAMICS
    + """network:
  nodes:
    - {id: 0, label: first, parameters: {k: {value: 0.5}}, state: {x: {value: 0.0}}}
    - {id: 1, label: second, parameters: {k: {value: %s}}, state: {x: {value: %s}}}
"""
)


@pytest.mark.parametrize("backend", ["rateml", "lems", "neuroml"])
@pytest.mark.parametrize("values", [("0.7", "0.0"), ("0.5", "2.0")])
def test_an_export_that_writes_one_model_for_all_nodes_refuses_values_of_a_node(backend, values):
    """A node that restates its model's values sets nothing for itself."""
    SimulationExperiment.from_string(NODES % ("0.5", "0.0")).render_code(backend)
    with pytest.raises(NotImplementedError, match="second"):
        SimulationExperiment.from_string(NODES % values).render_code(backend)


def test_the_pyrates_circuit_states_the_values_of_a_node():
    circuit = SimulationExperiment.from_string(NODES % ("0.7", "2.0")).to_yaml(format="pyrates")
    assert "Relax_op_1:" in circuit and "Relax_op: {k: 0.7, x: 2.0}" in circuit
    assert "first: Relax\n" in circuit and "second: Relax_op_1\n" in circuit
