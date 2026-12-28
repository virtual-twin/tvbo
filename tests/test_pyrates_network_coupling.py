"""A network on the PyRates backend: its coupling function, its delays and the history they open on."""

import numpy as np
import pytest

from tvbo import SimulationExperiment

pytestmark = pytest.mark.backend_pyrates

WEIGHTS = np.array([[0.0, 0.6, 0.2], [0.1, 0.0, 0.9], [0.4, 0.3, 0.0]])
STEP, STEPS, OPENING, GAIN, OFFSET = 0.02, 200, 0.5, 0.7, 0.1


def _experiment(delay=0.0, coupling=None, model=None, **network):
    """Three leaky nodes ``x' = -x + c``, or of *model*, coupled through `WEIGHTS`, every connection *delay* long."""
    linear = {
        "pre_expression": {"rhs": "tanh(s * x_j)"},
        "post_expression": {"rhs": "a * gx + b"},
        "parameters": {"s": 2.0, "a": GAIN, "b": OFFSET},
    }
    edges = [
        {"source": j, "target": i, "directed": True, "parameters": {"weight": float(WEIGHTS[i, j]), "delay": delay}}
        for i in range(3)
        for j in range(3)
        if i != j
    ]
    model = model or _leaky()
    return SimulationExperiment(
        dynamics=model,
        network={
            "nodes": [{"id": i} for i in range(3)],
            "edges": edges,
            "coupling": coupling or {"pull": {**linear, "delayed": delay > 0}},
            **network,
        },
        integration={"method": "Heun", "step_size": STEP, "duration": STEP * STEPS},
    )


def _leaky(state="x", rhs="-{x} + c", inputs=("c",), marked=True, **model):
    """One leaky state named *state*, marked a coupling variable where *marked*."""
    variable = {"equation": {"rhs": rhs.format(x=state)}, "initial_value": OPENING, "coupling_variable": marked}
    return {"name": "Leaky", "state_variables": {state: variable}, "coupling_inputs": {name: {} for name in inputs}, **model}


def _run(experiment, solver="heun", **kwargs):
    return np.asarray(experiment.run("pyrates", solver=solver, **kwargs).integration.data).squeeze()


def _exact(delay):
    """The network integrated ten times finer, from a history held at the opening, after each `STEP`."""
    fine, lag = STEP / 10, round(10 * delay / STEP)
    x = np.full((10 * STEPS + lag + 1, 3), OPENING)
    for n in range(lag, len(x) - 1):
        slope = -x[n] + GAIN * WEIGHTS @ np.tanh(2.0 * x[n - lag]) + OFFSET
        ahead = (
            -(x[n] + fine * slope) + GAIN * WEIGHTS @ np.tanh(2.0 * (x[n - lag + 1] if lag else x[n] + fine * slope)) + OFFSET
        )
        x[n + 1] = x[n] + fine / 2 * (slope + ahead)
    return x[lag + 10 :: 10]


@pytest.mark.parametrize(
    ("method", "delay", "tolerance"),
    [("Heun", 0.0, 1e-5), ("Heun", 1.0, 2e-4), ("RungeKutta4thOrder", 0.0, 1e-7), ("Euler", 0.0, 1e-2), ("Euler", 1.0, 1e-2)],
)
def test_a_network_is_integrated_with_its_coupling_function_its_delays_and_their_history(method, delay, tolerance):
    """A delayed coupling is held for the step, so it is of first order under every method."""
    pytest.importorskip("pyrates")
    experiment = _experiment(delay)
    experiment.integration.coupling_evaluation = "per_stage"
    assert np.abs(_run(experiment, method) - _exact(delay)).max() < tolerance


def test_an_undelayed_coupling_reads_no_tract_length():
    pytest.importorskip("pyrates")
    tracts = _experiment(parameters={"conduction_speed": {"value": 1.0}})
    for edge in tracts.network.edges:
        edge.parameters["length"] = type(edge.parameters["weight"])(name="length", value=1.0)
    np.testing.assert_array_equal(_run(tracts), _run(_experiment()))


@pytest.mark.parametrize(
    ("coupling", "named"),
    [
        ({"pull": {"pre_expression": {"rhs": "x_j - x_i"}, "post_expression": {"rhs": "gx"}}}, "x_i"),
        (
            {
                "pull": {
                    "pre_expression": {"rhs": "x_j"},
                    "post_expression": {"rhs": "a*gx"},
                    "parameters": {"a": [0.1, 0.2, 0.3]},
                }
            },
            "one value per node",
        ),
        (
            {name: {"pre_expression": {"rhs": "x_j"}, "post_expression": {"rhs": "gx"}} for name in ("near", "far")},
            "near, far",
        ),
    ],
)
def test_a_coupling_an_edge_cannot_carry_is_refused(coupling, named):
    with pytest.raises(NotImplementedError, match=named):
        _experiment(coupling=coupling).to_yaml(format="pyrates")


@pytest.mark.parametrize("delay", [0.0, 1.0])
@pytest.mark.parametrize(
    "model",
    [
        _leaky("E"),
        _leaky("I"),
        _leaky(marked=False),
        _leaky(rhs="-{x} + (c + d) / 2", inputs=("c", "d")),
        _leaky(rhs="-{x} + c + local_coupling", inputs=("c", "local_coupling")),
    ],
    ids=["a state named E", "a state named I", "no marked state", "two inputs", "a local input"],
)
def test_every_global_input_receives_the_sum_of_the_first_transmitted_state(model, delay):
    pytest.importorskip("pyrates")
    np.testing.assert_allclose(_run(_experiment(delay, model=model)), _run(_experiment(delay)), atol=1e-12)


@pytest.mark.parametrize("delay", [0.0, 1.0])
@pytest.mark.parametrize("unreached", [False, True])
def test_inputs_that_read_different_states_each_receive_their_own(delay, unreached, monkeypatch):
    """Two uncoupled states, each driven by its own row of one coupling, run as the two models of one state do, also where a node receives no connection."""
    pytest.importorskip("pyrates")
    if unreached:
        monkeypatch.setattr(f"{__name__}.WEIGHTS", WEIGHTS * [[0.0], [1.0], [1.0]])
    alone = [_leaky(), _leaky("y", rhs="-0.5*{x} + c")]
    both = _leaky(inputs=())
    both["state_variables"] |= {"y": {**alone[1]["state_variables"]["y"], "equation": {"rhs": "-0.5*y + c_y"}}}
    both["state_variables"]["x"]["equation"] = {"rhs": "-x + c_x"}
    both["coupling_inputs"] = {"c_x": {"state": "x"}, "c_y": {"state": "y"}}
    ran = _experiment(delay, model=both).run("pyrates", solver="heun").integration.data
    for state, model in zip(("x", "y"), alone, strict=True):
        np.testing.assert_allclose(
            np.asarray(ran.sel(variable=state)).squeeze(), _run(_experiment(delay, model=model)), atol=1e-12
        )


def test_a_coupling_without_a_pre_expression_sends_the_state():
    pytest.importorskip("pyrates")
    couplings = [
        {"pull": {**pre, "post_expression": {"rhs": "0.7*gx"}}}
        for pre in ({}, {"pre_expression": {"rhs": "x_j"}}, {"pre_expression": {"rhs": "local_states"}})
    ]
    runs = [_run(_experiment(coupling=coupling)) for coupling in couplings]
    np.testing.assert_array_equal(runs[0], runs[1])
    np.testing.assert_array_equal(runs[0], runs[2])


def test_the_adaptive_solver_refuses_delayed_connections():
    pytest.importorskip("pyrates")
    assert np.abs(_run(_experiment(), "scipy") - _exact(0.0)).max() < 1e-3
    with pytest.raises(NotImplementedError, match="adaptive solver"):
        _run(_experiment(0.4), "scipy")


def test_a_coarser_sampling_keeps_every_sample_after_the_opening():
    pytest.importorskip("pyrates")
    fine, coarse = _run(_experiment()), _run(_experiment(), sampling_step_size=5 * STEP)
    np.testing.assert_allclose(coarse, fine[4::5], atol=1e-12)


def test_a_signal_on_a_coupling_input_adds_to_the_coupling():
    pytest.importorskip("pyrates")
    signal = {"node_0/Leaky_op/c": np.full(STEPS, 0.3)}
    drive = _leaky(rhs="-{x} + c + drive", parameters={"drive": {"value": 0.0}})
    driven = _run(_experiment(), inputs=signal)
    np.testing.assert_allclose(
        driven, _run(_experiment(model=drive), inputs={"node_0/Leaky_op/drive": np.full(STEPS, 0.3)}), atol=1e-12
    )
    assert driven[-1, 0] > _run(_experiment())[-1, 0] + 0.1


def test_an_export_writes_the_edges_a_network_holds_as_matrices():
    listed = _experiment()
    stored = _experiment()
    coupling = stored.network.coupling
    stored.network = type(stored.network).from_matrix(WEIGHTS)
    stored.network.coupling = coupling

    def edges(experiment):
        return sorted(
            line.split("null")[0]
            for line in experiment.to_yaml(format="pyrates").splitlines()
            if line.lstrip().startswith("- [")
        )

    assert len(edges(stored)) == np.count_nonzero(WEIGHTS)
    assert edges(stored) == edges(listed)


def test_a_graph_runner_exports_with_its_one_coupling():
    from tvbo.codegen.pyrates import network_operator

    experiment = _experiment()
    coupling = next(iter(experiment.network.coupling.values()))
    runner = type("Runner", (), {"coupling": coupling})()
    assert network_operator(experiment.dynamics, runner)[1] == network_operator(experiment.dynamics, experiment.network)[1]


def test_a_sender_without_a_coupling_input_still_drives_its_targets():
    pytest.importorskip("pyrates")

    def driven(**sender):
        sending = {**_leaky(rhs="-0.1*{x}" + sender.pop("read", ""), **sender), "name": "Sender"}
        network = {
            "nodes": [{"id": 0, "dynamics": "Sender"}, {"id": 1, "dynamics": "Leaky"}],
            "edges": [{"source": 0, "target": 1, "directed": True, "parameters": {"weight": 1.0}}],
            "dynamics": {"Sender": sending, "Leaky": _leaky()},
            "coupling": {"pull": {"pre_expression": {"rhs": "x_j"}, "post_expression": {"rhs": "0.7*gx"}, "delayed": False}},
        }
        return _run(SimulationExperiment(network=network, integration=_experiment().integration))

    np.testing.assert_allclose(driven(inputs=()), driven(read=" + 0*c"), atol=1e-12)


def test_a_connection_that_states_no_delay_beside_delayed_ones_has_none():
    pytest.importorskip("pyrates")
    mixed, zero = _experiment(1.0), _experiment(1.0)
    del mixed.network.edges[0].parameters["delay"]
    zero.network.edges[0].parameters["delay"].value = 0.0
    run = _run(mixed)
    assert np.isfinite(run).all()
    np.testing.assert_array_equal(run, _run(zero))


@pytest.mark.parametrize(("lengths", "delays"), [(None, {"0.0"}), ([[0.0, np.nan], [6.0, 0.0]], {"0.0", "2.0"})])
def test_an_export_of_matrices_writes_no_delay_where_no_tract_is_stated(lengths, delays):
    from tvbo import Network

    network = Network.from_matrix(np.array([[0.0, 1.0], [1.0, 0.0]]), None if lengths is None else np.array(lengths))
    exported = SimulationExperiment(dynamics=_leaky(), network=network).to_yaml(format="pyrates")
    assert {line.split("delay: ")[1].rstrip("}]") for line in exported.splitlines() if "delay: " in line} == delays


def test_an_export_before_a_run_carries_the_coupling_the_run_applies():
    experiment = _experiment()
    experiment.network.coupling = {}
    before = experiment.to_yaml(format="pyrates")
    assert "coupling_sent" in before and before == experiment.elaborate().to_yaml(format="pyrates")


@pytest.mark.parametrize("named", ["I", "I_"])
def test_a_signal_reaches_a_renamed_coupling_input_under_either_name(named):
    pytest.importorskip("pyrates")
    signal = np.full(STEPS, 0.3)
    renamed = _experiment(model=_leaky(rhs="-{x} + I", inputs=("I",)))
    np.testing.assert_allclose(
        _run(renamed, inputs={f"node_0/Leaky_op/{named}": signal}),
        _run(_experiment(), inputs={"node_0/Leaky_op/c": signal}),
        atol=1e-12,
    )


@pytest.mark.parametrize("vectorize", [True, False])
@pytest.mark.parametrize("weights", [[[0.0, 0.0], [1.0, 0.0]], [[0, 1, 1, 1], [1, 0, 1, 1], [1, 1, 0, 1], [0, 0, 0, 0]]])
@pytest.mark.parametrize("delay", [0.0, 0.4])
def test_a_node_without_incoming_connections_leaves_the_others_coupled_at_once(weights, delay, vectorize):
    pytest.importorskip("pyrates")
    weights = np.array(weights, dtype=float)
    edges = [
        {"source": int(j), "target": int(i), "directed": True, "parameters": {"weight": weights[i, j], "delay": delay}}
        for i, j in np.argwhere(weights)
    ]
    coupled = _experiment(delay, nodes=[{"id": i} for i in range(len(weights))], edges=edges)
    fine, lag = STEP / 10, round(10 * delay / STEP)
    x = np.full((10 * STEPS + lag + 1, len(weights)), OPENING)
    for n in range(lag, len(x) - 1):
        slope = -x[n] + GAIN * weights @ np.tanh(2.0 * x[n - lag]) + OFFSET
        x[n + 1] = x[n] + fine * slope
    assert np.abs(_run(coupled, vectorize=vectorize) - x[lag + 10 :: 10]).max() < 2e-3


def test_a_coupling_named_for_one_input_feeds_that_input_alone():
    pytest.importorskip("pyrates")
    linear = {"pre_expression": {"rhs": "x_j"}, "post_expression": {"rhs": "0.7*gx"}, "delayed": False}
    two = _leaky(rhs="-{x} + c - 0.5*d", inputs=("c", "d"))
    np.testing.assert_allclose(
        _run(_experiment(model=two, coupling={"c": linear})), _run(_experiment(coupling={"c": linear})), atol=1e-12
    )


@pytest.mark.parametrize("name", ["summed", "coupling_sent", "c_driven"])
def test_a_model_that_declares_a_name_the_coupling_takes_is_refused(name):
    with pytest.raises(ValueError, match=f"'Leaky' declares '{name}'"):
        _experiment(model=_leaky(rhs="-{x} + c + " + name, parameters={name: {"value": 5.0}})).render_code("pyrates-yaml")


def _split_names_run(network):
    """A PyRates run over *network* of one model whose state variable ``x_1`` carries an underscore."""
    model = _leaky("x_1", "-{x}", inputs=(), marked=False)
    model["state_variables"]["y"] = {"equation": {"rhs": "x_1 - y"}, "initial_value": 0.0}
    return (
        SimulationExperiment(dynamics=model, integration=_experiment().integration, **network).run("pyrates").integration.data
    )


def test_a_node_label_opening_another_keeps_both_nodes_apart():
    """``V1_x_1`` is the state ``x_1`` of node ``V1``, not a state ``1`` of the node ``V1_x`` beside it."""
    data = _split_names_run({"network": {"nodes": [{"id": 0, "label": "V1"}, {"id": 1, "label": "V1_x"}]}})
    assert data.coords["node"].values.tolist() == ["V1", "V1_x"]
    assert data.coords["variable"].values.tolist() == ["x_1", "y"]
    np.testing.assert_array_equal(data.sel(node="V1").values, data.sel(node="V1_x").values)


@pytest.mark.parametrize(
    "network, node",
    [
        ({}, "node_0"),
        ({"network": {"nodes": [{"id": 0, "label": "V1"}]}}, "V1"),
        ({"network": {"nodes": [{"id": 0, "label": "x"}]}}, "x"),
    ],
    ids=["model-alone", "one-labelled-node", "label-opening-a-variable-name"],
)
def test_one_model_returns_one_node(network, node):
    """A run of one model is one node, whatever its state variables are named: an underscore in a name splits off no node."""
    data = _split_names_run(network)
    assert (data.sizes["node"], data.coords["node"].values.tolist()) == (1, [node])
    assert data.coords["variable"].values.tolist() == ["x_1", "y"]
    decay = data.sel(variable="x_1").values.squeeze()
    np.testing.assert_allclose(decay[1:] / decay[:-1], 1 - STEP + STEP**2 / 2, rtol=1e-9)


@pytest.mark.parametrize(
    "network", [{}, {"network": {"nodes": [{"id": 0, "label": "V1"}]}}], ids=["model-alone", "one-labelled-node"]
)
def test_a_derived_output_of_one_node_is_computed_from_its_states(network):
    """A derived output reads the node's states, its scalar and derived parameters, the time, another derived variable, and a coupling input nothing feeds as zero."""
    pytest.importorskip("pyrates")
    model = _leaky(
        parameters={"g": {"value": 3.0}},
        derived_parameters={"h": {"equation": {"rhs": "g / 2"}}},
        derived_variables={
            "half": {"equation": {"rhs": "x / 2"}},
            "rate": {"equation": {"rhs": "g * half + c"}},
            "scaled": {"equation": {"rhs": "h * t * x"}},
        },
        output=["rate", "scaled"],
        autonomous=False,
    )
    experiment = SimulationExperiment(dynamics=model, integration=_experiment().integration, **network)
    data = experiment.run("pyrates").integration.data
    assert data.sizes["node"] == 1
    np.testing.assert_allclose(data.sel(variable="rate"), 1.5 * data.sel(variable="x"), rtol=1e-12)
    np.testing.assert_allclose(data.sel(variable="scaled"), 1.5 * data.time * data.sel(variable="x"), rtol=1e-9)
    assert float(abs(data.sel(variable="rate")).max()) > 0.1


SEEN = {"derived_variables": {"seen": {"equation": {"rhs": "x + c"}}}, "output": ["x", "seen"]}


def test_an_output_that_reads_the_coupling_is_computed_from_what_the_nodes_send():
    pytest.importorskip("pyrates")
    data = _experiment(model=_leaky(**SEEN)).run("pyrates").integration.data
    x, seen = (data.sel(variable=name).values for name in ("x", "seen"))
    np.testing.assert_allclose(seen, x + GAIN * np.tanh(2.0 * x) @ WEIGHTS.T + OFFSET, rtol=1e-12)


def test_an_output_that_reads_a_driven_input_is_computed_with_the_signal():
    pytest.importorskip("pyrates")
    signal = {"node_0/Leaky_op/c": np.full(STEPS, 0.3)}
    data = _experiment(model=_leaky(**SEEN)).run("pyrates", inputs=signal).integration.data
    x, seen = (data.sel(variable=name).values for name in ("x", "seen"))
    np.testing.assert_allclose(seen, x + GAIN * np.tanh(2.0 * x) @ WEIGHTS.T + OFFSET + [0.3, 0.0, 0.0], rtol=1e-12)


def test_an_output_of_what_a_delayed_edge_brings_between_two_samples_is_nan_with_a_warning():
    pytest.importorskip("pyrates")
    with pytest.warns(UserWarning, match="output 'seen' of node 'node_0' is NaN"):
        data = _experiment(1.0, model=_leaky(**SEEN)).run("pyrates", sampling_step_size=3 * STEP).integration.data
    assert np.isnan(data.sel(variable="seen", node="node_0")).all()
    assert np.isfinite(data.sel(variable="x")).all()


@pytest.mark.parametrize("directed", [{}, {"directed": True}], ids=["unstated", "directed"])
def test_an_output_receives_over_the_edges_the_circuit_holds(directed):
    """What an output reads as received is what the run fed the node, as the slope of its state says, whichever way the edge is stated and with no coupling declared."""
    pytest.importorskip("pyrates")
    received = _leaky(derived_variables={"seen": {"equation": {"rhs": "c"}}}, output=["x", "seen"])
    network = {
        "nodes": [{"id": i, "dynamics": "Leaky"} for i in range(2)],
        "edges": [{"source": 0, "target": 1, "parameters": {"weight": 2.0}, **directed}],
        "dynamics": {"Leaky": received},
    }
    integration = {"method": "Heun", "step_size": STEP, "duration": STEP * STEPS, "coupling_evaluation": "per_stage"}
    data = SimulationExperiment(network=network, integration=integration).run("pyrates").integration.data
    x, seen = (data.sel(variable=name).values for name in ("x", "seen"))
    slope = (x[2:] - x[:-2]) / (2 * STEP)
    np.testing.assert_allclose(seen[1:-1], slope + x[1:-1], atol=1e-3)
    assert seen[:, 1].min() > 0.01


def test_an_output_that_reads_a_sent_value_a_signal_drives_is_computed_with_the_signal():
    """Over a network of two models that declares no coupling, a node sends its first output, here ``r = x + I_ext``; a signal that drives ``I_ext`` is part of what it sends."""
    pytest.importorskip("pyrates")
    sender = _leaky(
        inputs=(),
        rhs="-0.1*{x}",
        parameters={"I_ext": {"value": 1.0}},
        derived_variables={"r": {"equation": {"rhs": "x + I_ext"}}},
        output=["r"],
    )
    network = {
        "nodes": [{"id": 0, "dynamics": "Sender"}, {"id": 1, "dynamics": "Leaky"}],
        "edges": [{"source": 0, "target": 1, "directed": True, "parameters": {"weight": 1.0}}],
        "dynamics": {"Sender": {**sender, "name": "Sender"}, "Leaky": _leaky(**SEEN)},
    }
    experiment = SimulationExperiment(network=network, integration=_experiment().integration)
    data = experiment.run("pyrates").integration.data
    x, sent = data.sel(variable="x", node="node_1"), data.sel(variable="r", node="node_0")
    np.testing.assert_allclose(data.sel(variable="seen", node="node_1"), x + sent, rtol=1e-12)
    driven = experiment.run("pyrates", inputs={"node_0/Sender_op/I_ext": np.full(STEPS, 5.0)}).integration.data
    x, sent = driven.sel(variable="x", node="node_1"), driven.sel(variable="r", node="node_0")
    np.testing.assert_allclose(driven.sel(variable="seen", node="node_1"), x + sent, rtol=1e-12)
    assert float(abs(sent - data.sel(variable="r", node="node_0")).max()) > 1.0


@pytest.mark.parametrize("outputs", [{"first": "node_0/Leaky_op/x"}, ["node_0/Leaky_op/x"]], ids=["named", "paths"])
def test_a_caller_chooses_which_states_are_recorded(outputs):
    """The declared outputs of a node whose states the caller left out are NaN, and those of a recorded one are computed."""
    pytest.importorskip("pyrates")
    derived = {"seen": {"equation": {"rhs": "2 * x"}}, "side": {"equation": {"rhs": "where(x > 0, 1, -1)"}}}
    own = {"derived_variables": derived, "output": ["x", *derived]}
    with pytest.warns(UserWarning, match="output 'seen' of node 'node_1' is NaN: it reads x"):
        data = _experiment(model=_leaky(**own)).run("pyrates", outputs=outputs).integration.data
    full = _experiment(model=_leaky(**own)).run("pyrates").integration.data
    np.testing.assert_allclose(data.sel(node="node_0"), full.sel(node="node_0"), rtol=1e-12)
    assert np.isnan(data.sel(node="node_1")).all()
