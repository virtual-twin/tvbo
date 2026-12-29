"""The generated tvboptim dynamics declares each coupling input with the channel count of the coupling the network wires to it.

tvboptim checks a coupling's output channels against the dynamics' ``COUPLING_INPUTS`` when it builds the network. Under the mode fold a coupling that reads a multi-mode coupling variable emits one channel per mode, while the dynamics declared each input by its ``dimension`` alone, so every curated multi-mode model raised on a tvboptim with that check. The test reads both numbers from the rendered experiment, so it needs no tvboptim and holds on every release.
"""

from __future__ import annotations

import re

import numpy as np
import pytest

from tvbo import Coupling, Dynamics, Network, SimulationExperiment

MODE_MODELS = ["ReducedSetHindmarshRose", "ReducedSetFitzHughNagumo", "StefanescuJirsa2D", "StefanescuJirsa3D"]


def _declared(code, block):
    """``{name: int}`` from the first ``<block> = {...}`` literal in *code*."""
    body = code[code.index(f"{block} = {{") : code.index("}", code.index(f"{block} = {{"))]
    return {name: int(n) for name, n in re.findall(r"['\"](\w+)['\"]:\s*(\d+)", body)}


def _n_output_states(code, cls):
    """The ``N_OUTPUT_STATES`` the coupling class *cls* declares in *code*."""
    return int(re.search(rf"class {cls}\(.*?N_OUTPUT_STATES = (\d+)", code, re.S).group(1))


@pytest.mark.parametrize("name", MODE_MODELS)
def test_each_wired_input_declares_its_coupling_channels(name):
    """Every coupling input the network wires declares the ``N_OUTPUT_STATES`` of the coupling class it is wired to."""
    experiment = SimulationExperiment(dynamics=Dynamics.from_db(name), integration={"duration": 1.0, "step_size": 0.1})
    code = experiment.render("tvboptim")
    declared = _declared(code, "COUPLING_INPUTS")
    wired = dict(re.findall(r"coupling_dict\[['\"](\w+)['\"]\] = (\w+)\(", code))
    assert wired, f"{name}: the render wires no coupling"
    produced = {ci: _n_output_states(code, cls) for ci, cls in wired.items()}
    assert {ci: declared[ci] for ci in wired} == produced


def test_a_delayed_coupling_reads_each_mode_as_an_undelayed_one_does():
    pytest.importorskip("tvboptim")

    def trajectory(delayed, length):
        network = Network.from_matrix(np.array([[0, 1, 0.5], [0.2, 0, 1], [1, 0.3, 0]]), lengths=np.full((3, 3), length))
        network.coupling["c"] = Coupling(
            name="c", delayed=delayed, pre_expression={"rhs": "x_j"}, post_expression={"rhs": "0.02*gx"}
        )
        experiment = SimulationExperiment(
            dynamics=Dynamics.from_db("ReducedSetFitzHughNagumo"),
            network=network,
            integration={"method": "Heun", "step_size": 0.05, "duration": 5.0},
        )
        return np.asarray(experiment.run("tvboptim").integration.data)

    undelayed = trajectory(False, 0.0)
    np.testing.assert_array_equal(trajectory(True, 0.0), undelayed)
    assert not np.allclose(trajectory(True, 30.0), undelayed)


def test_each_input_of_a_multi_mode_model_reads_the_state_it_names():
    pytest.importorskip("tvboptim")
    states = {
        name: {"equation": {"rhs": f"-{name} + mode_sum(c_{name})"}, "initial_value": start, "coupling_variable": True}
        for name, start in (("x", 1.0), ("y", 2.0))
    }

    def final(backend):
        experiment = SimulationExperiment(
            dynamics={
                "name": "TwoModes",
                "number_of_modes": 2,
                "state_variables": states,
                "coupling_inputs": {"c_y": {"state": "y"}, "c_x": {"state": "x"}},
            },
            network={"number_of_nodes": 2, "edges": [{"source": 0, "target": 1, "parameters": {"weight": 1.0}}]},
            integration={"method": "Euler", "step_size": 0.1, "duration": 0.3},
        )
        return np.asarray(experiment.run(backend).integration.data)[-1].squeeze()

    on_jax = final("jax")
    assert on_jax.shape == (2, 2, 2) and not np.allclose(on_jax[0], on_jax[1])
    np.testing.assert_allclose(final("tvboptim").reshape(on_jax.shape), on_jax, rtol=1e-5)
