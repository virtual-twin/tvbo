"""A coupling input is fed by the coupling its `source` names, and tvboptim holds each coupling once, with as many channels as the rows its inputs read.

The network wiring and the coupling class read one pairing of coupling functions to coupling inputs (`coupling_input_wiring`). A coupling that feeds one input is held under that input's name, one that feeds several under its own key, and every input reads its row of that one instance, so a parameter of the coupling that is swept or fitted reaches every input it feeds.
"""

from __future__ import annotations

import re

import numpy as np
import pytest

from tvbo import SimulationExperiment

_SPEC = """
dynamics:
  name: TwoInputs
  parameters:
    tau: {name: tau, value: 10.0}
  coupling_inputs:
INPUTS
  state_variables:
    x:
      equation: {lhs: "Derivative(x, t)", rhs: "(-x + XDRIVE) / tau"}
      initial_value: 0.1
      coupling_variable: true
      variable_of_interest: true
    y:
      equation: {lhs: "Derivative(y, t)", rhs: "(-y + YDRIVE) / tau"}
      initial_value: 0.2
      coupling_variable: true
      variable_of_interest: true
  output: [x, y]
network:
  number_of_nodes: 2
  nodes:
    - {id: 0, label: r0}
    - {id: 1, label: r1}
  edges:
    - {source: 0, target: 1, weight: 0.5}
    - {source: 1, target: 0, weight: 0.5}
  coupling:
COUPLINGS
integration:
  method: Euler
  duration: 5.0
  step_size: 0.1
"""

_SCALAR = """    {name}:
      incoming_states: [{state}]
      pre_expression: {{rhs: "{state}_j"}}
      post_expression: {{rhs: "gx"}}
"""

_PAIR = """    {name}:
      incoming_states: [x]
      outsym: [{rows}]
      pre_expression: {{rhs: "[x_j, 2 * x_j]"}}
      post_expression: {{rhs: "gx"}}
"""


def _experiment(inputs, couplings, xdrive, ydrive):
    spec = _SPEC.replace("INPUTS", inputs).replace("COUPLINGS", couplings).replace("XDRIVE", xdrive).replace("YDRIVE", ydrive)
    return SimulationExperiment.from_string(spec)


def _declared(code):
    """``{input: channels}`` from the dynamics' ``COUPLING_INPUTS`` literal in *code*."""
    start = code.index("COUPLING_INPUTS = {")
    body = code[start : code.index("}", start)]
    return {name: int(n) for name, n in re.findall(r"['\"](\w+)['\"]:\s*(\d+)", body)}


def _wired(code):
    """``{input: coupling class}`` from the network's coupling dict in *code*."""
    return dict(re.findall(r"coupling_dict\[['\"](\w+)['\"]\] = (\w+)\(", code))


def _n_output_states(code, cls):
    """The ``N_OUTPUT_STATES`` the coupling class *cls* declares in *code*."""
    return int(re.search(rf"class {cls}\(.*?N_OUTPUT_STATES = (\d+)", code, re.S).group(1))


def _swapped():
    """Inputs ``a_e`` and ``a_i``, the two rows of ``Cy``, and ``b`` from ``Cx``: the sources pair them against the couplings' declaration order."""
    inputs = "    a_e: {source: Cy}\n    a_i: {source: Cy}\n    b: {source: Cx}\n"
    couplings = _SCALAR.format(name="Cx", state="y") + _PAIR.format(name="Cy", rows="a_e, a_i")
    return _experiment(inputs, couplings, "a_e + b", "a_i")


def _broadcast():
    """One coupling ``C`` of two rows and four inputs, two on each row, none naming a source: ``C`` feeds them all."""
    inputs = "    a_e: {state: e}\n    a_i: {state: i}\n    b_e: {state: e}\n    b_i: {state: i}\n"
    return _experiment(inputs, _PAIR.format(name="C", rows="e, i"), "a_e + b_i", "a_i + b_e")


def test_an_input_is_wired_to_the_coupling_its_source_names():
    """``Cy`` feeds ``a_e`` and ``a_i`` and is held under its own key, ``Cx`` feeds ``b`` and is held under ``b``, as the sources say, not the couplings in declaration order."""
    code = _swapped().render_code("tvboptim")
    assert _wired(code) == {"Cy": "Cy", "b": "Cx"}
    assert 'a_i = jnp.atleast_1d(coupling.Cy)[1] if hasattr(coupling, "Cy") else 0.0' in code


@pytest.mark.parametrize(
    ("build", "channels"), [(_swapped, {"Cy": 2, "b": 1}), (_broadcast, {"C": 2})], ids=["swapped-sources", "broadcast"]
)
def test_each_coupling_is_held_once_with_the_channels_its_class_emits(build, channels):
    """The dynamics declares each coupling once, with the channels the coupling class wired under that key emits, however many inputs read it."""
    code = build().render_code("tvboptim")
    declared, wired = _declared(code), _wired(code)
    assert declared == channels == {key: _n_output_states(code, cls) for key, cls in wired.items()}


@pytest.mark.parametrize("build", [_swapped, _broadcast], ids=["swapped-sources", "broadcast"])
def test_the_paired_couplings_run_on_tvboptim(build):
    """The tvboptim run builds the network, checking each coupling's channels against ``COUPLING_INPUTS``, and integrates it."""
    pytest.importorskip("tvboptim")

    result = build().run("tvboptim")
    data = np.asarray(result.integration.data)
    assert data.size and np.isfinite(data).all()


def test_a_swept_parameter_of_a_coupling_reaches_every_input_it_feeds():
    """Epileptor's two inputs read the two rows of one `Linear` instance, so the one place a sweep writes `Linear.a` is the coupling both read."""
    experiment = SimulationExperiment(
        dynamics={"iri": "tvbo:models/Epileptor"},
        network={"number_of_nodes": 3, "coupling": {"Linear": {"iri": "tvbo:coupling_functions/Linear"}}},
        explorations={"sweep": {"space": {"Linear.a": {"domain": {"lo": 0.1, "hi": 0.2, "n": 2}}}}},
    )
    code = experiment.render_code("tvboptim")
    assert _wired(code) == {"Linear": "Linear"}
    assert "grid_state.coupling.Linear.a = " in code
    assert [row for row in re.findall(r"c_x[12] = \(?\s*jnp\.atleast_1d\(coupling\.Linear\)\[(\d)\]", code)] == ["0", "1"]


def test_dynamics_passed_in_take_the_one_coupling_of_the_network_at_their_one_input():
    pytest.importorskip("tvboptim")
    pull = {"pre_expression": {"rhs": "x_j"}, "post_expression": {"rhs": "gx"}, "incoming_states": ["x"], "delayed": False}
    experiment = SimulationExperiment(
        dynamics={
            "name": "Leaky",
            "state_variables": {"x": {"equation": {"rhs": "-x + c"}, "coupling_variable": True}},
            "coupling_inputs": {"c": {}},
        },
        network={
            "nodes": [{"id": 0}, {"id": 1}],
            "edges": [{"source": 0, "target": 1, "directed": True, "parameters": {"weight": 1.0}}],
            "coupling": {"pull": pull},
        },
    )
    network = experiment.network.execute("tvboptim", dynamics=experiment.dynamics.execute("tvboptim"))
    assert list(network.dynamics.COUPLING_INPUTS) == ["c"]


@pytest.mark.parametrize(
    ("inputs", "coupling"),
    [
        ({"c_y": {}, "c_x": {}}, {"post_expression": {"rhs": "gx_0 + 2*gx_1"}}),
        ({"c_y": {}, "c_x": {}}, {"local_states": ["x"], "post_expression": {"rhs": "gx_0 + gx_1 - x_i"}}),
        ({"c_y": {"state": "b"}, "c_x": {"state": "a"}}, {"outsym": ["a", "b"], "post_expression": {"rhs": "[gx_0, 2*gx_1]"}}),
    ],
    ids=["combined into one row", "combined with the target's state", "one named row each"],
)
@pytest.mark.parametrize("backend", ["jax", "tvboptim"])
def test_a_list_coupling_feeds_each_input_as_the_python_backend_does(backend, inputs, coupling):
    pytest.importorskip(backend)
    listed = {"pre_expression": {"rhs": "[x_j[0], x_j[1]]"}, "incoming_states": ["x", "y"], "delayed": False, **coupling}

    def final(on):
        experiment = SimulationExperiment(
            dynamics={
                "name": "Two",
                "state_variables": {
                    "x": {"equation": {"rhs": "-x + c_x"}, "initial_value": 1.0},
                    "y": {"equation": {"rhs": "-y + c_y"}, "initial_value": 2.0},
                },
                "coupling_inputs": inputs,
            },
            network={
                "number_of_nodes": 3,
                "edges": [{"source": s, "target": t, "parameters": {"weight": w}} for s, t, w in ((0, 1, 1.0), (1, 2, 2.0))],
                "coupling": {"both": listed},
            },
            integration={"method": "Euler", "step_size": 0.1, "duration": 0.4},
        )
        return np.asarray(experiment.run(on).integration.data)[-1].squeeze()

    np.testing.assert_allclose(final(backend), final("python"), rtol=1e-5)


@pytest.mark.parametrize("backend", ["jax", "tvb", "rateml"])
def test_an_input_the_one_coupling_does_not_feed_reads_zero_whatever_the_coupling_is_named(backend):
    pull = {"name": "Pull", "pre_expression": {"rhs": "x_j"}, "post_expression": {"rhs": "gx"}, "incoming_states": ["x"]}
    code = SimulationExperiment(
        dynamics={
            "name": "Two",
            "state_variables": {"x": {"equation": {"rhs": "-x + c_x"}}, "y": {"equation": {"rhs": "-y + c_y"}}},
            "coupling_inputs": {"c_x": {"source": "k"}, "c_y": {}},
        },
        network={"number_of_nodes": 2, "coupling": {"k": pull}},
    ).render_code(backend)
    fed, unfed = (re.search(rf"^ *{name} = (.+)$", code, re.MULTILINE)[1] for name in ("c_x", "c_y"))
    assert "[0" in fed and float(unfed) == 0
