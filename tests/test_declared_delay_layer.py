"""A network's delays are an edge layer of their own, and a run integrates the layer the network declares.

Unless declared, a connection's delay is its tract length over the conduction speed. A network may declare it instead: as a stored ``delay`` layer in a time unit, or by a ``transforms:`` entry on ``delay`` whose equation rewrites the derived delay, where ``dt`` names the integration step. A declared delay is what every reader gets: the run, the longest delay the history is sized by, a frozen copy. A backend that derives its delays from tract lengths itself refuses a network that declares them, and a network that declares none renders the code it rendered before.

Each run is compared with the same network whose tract lengths were set so that length over speed gives the declared delays, or with a forward Euler written out here in which every edge reads its source a whole number of steps before the current state.
"""

import copy
import re
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("tvboptim")
pytestmark = pytest.mark.backend_tvboptim

from tvbo import SimulationExperiment

N, DT, SPEED, N_STEPS = 5, 1.0, 2.0, 40
TAU, DRIVE, GAIN, START = 8.0, 0.3, 1.5, 0.1
RENDERS = Path(__file__).parent / "reference_data" / "declared_delay_layer"

SPEC = {
    "id": 1,
    "label": "declared delay layer",
    "dynamics": {
        "name": "Leaky",
        "parameters": {"tau": {"value": TAU}, "I": {"value": DRIVE}},
        "coupling_inputs": {"c": {"name": "c"}},
        "state_variables": {
            "x": {
                "equation": {"lhs": "Derivative(x, t)", "rhs": "(-x + I + c) / tau"},
                "coupling_variable": True,
                "variable_of_interest": True,
                "initial_value": START,
            }
        },
        "output": ["x"],
        "number_of_modes": 1,
    },
    "network": {
        "number_of_nodes": N,
        "nodes": [{"id": i, "label": f"r{i}"} for i in range(N)],
        "parameters": {"conduction_speed": {"name": "conduction_speed", "value": SPEED, "unit": "mm_per_ms"}},
        "coupling": {
            "lin": {
                "label": "lin",
                "delayed": True,
                "parameters": {"G": {"name": "G", "value": GAIN}},
                "pre_expression": {"rhs": "x_j"},
                "post_expression": {"rhs": "G * gx"},
                "incoming_states": ["x"],
            }
        },
    },
    "integration": {"method": "euler", "duration": N_STEPS * DT, "step_size": DT, "transient_time": 0.0},
}
"""Five leaky nodes that start equal and are driven apart by unequal incoming weights, under a linear coupling declared delayed."""

HALF_UP = "(Max(floor(delay / dt + 0.5), 1) - 1) * dt"
"""The delay of a ring buffer of ``max(round(delay / dt), 1)`` steps that is read before the step writes to it: one step shorter, and none at all where the buffer holds a single step."""


def _connectome(every_pair=False):
    """Weights with unequal row sums and each connection's delay as a whole number of steps from one to six; with *every_pair* no off-diagonal weight is zero."""
    i, j = np.indices((N, N))
    weights = 0.05 + 0.03 * ((3 * i + 5 * j) % 7)
    if not every_pair:
        weights[(i + 2 * j) % 4 == 0] = 0.0
    weights[i == j] = 0.0
    steps = 1 + (2 * i + 3 * j) % 6
    steps[i == j] = 0
    return weights, steps


PATHS = {"some pairs unconnected": False, "every pair connected": True}
"""Under three quarters of the entries connected, the rendered coupling visits the stored edges; above, it takes tvboptim's own path over all pairs."""


def _declared(form, steps):
    """What the network declares under *form*, and the whole steps each connection is then delayed by."""
    if form == "a stored delay layer":
        other = np.where(steps > 0, 8 - steps, 0)
        return {"delay": other * DT}, other
    if form == "a transform that doubles the delay":
        return {"transforms": [{"name": "delay", "equation": {"rhs": "delay * 2"}}]}, 2 * steps
    return {"transforms": [{"name": "delay", "equation": {"rhs": HALF_UP}}]}, np.maximum(steps, 1) - 1


FORMS = ("a stored delay layer", "a transform that doubles the delay", "a transform that reads the integration step")


def _experiment(weights, lengths=None, delay=None, transforms=None, edge_delay=None, explorations=None, spec=None, **network):
    """The experiment *spec* (`SPEC` unless given) over *weights* with tract lengths, a ``delay`` layer, transforms, per-edge delays, explorations and further network slots as given."""
    spec = copy.deepcopy(spec or SPEC)
    spec["network"].update(network)
    if explorations:
        spec["explorations"] = explorations
    if transforms:
        spec["network"]["transforms"] = transforms
    if edge_delay is not None:
        spec["network"]["edges"] = [
            {
                "source": int(j),
                "target": int(i),
                "directed": True,
                "parameters": {"weight": {"value": float(weights[i, j])}, "delay": {"value": float(edge_delay[i, j])}},
            }
            for i, j in np.argwhere(weights != 0)
        ]
        return SimulationExperiment(**spec)
    exp = SimulationExperiment(**spec)
    exp.network.set_matrix("weight", weights)
    if lengths is not None:
        exp.network.set_matrix("length", lengths)
    if delay is not None:
        exp.network.set_matrix("delay", delay)
    return exp


def _run(exp, backend="tvboptim"):
    """The integrated state as ``(time, node)``, its first row the state after one step."""
    return np.asarray(exp.run(format=backend).integration.data).reshape(-1, N)


def _by_length(weights, steps):
    """The run of the network whose tract lengths give *steps* at its conduction speed."""
    return _run(_experiment(weights, steps * SPEED * DT))


def _euler(weights, steps):
    """Forward Euler with every edge reading its source *steps* steps before the current state, on a history held at the start value; rows as `_run` returns them."""
    source = np.arange(N)[None, :].repeat(N, axis=0)
    states = [np.full(N, START)]
    for n in range(N_STEPS):
        past = np.stack(states)[np.clip(n - steps, 0, None), source]
        states.append(states[-1] + DT * (-states[-1] + DRIVE + GAIN * (weights * past).sum(axis=1)) / TAU)
    return np.stack(states[1:])


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("form", FORMS)
def test_a_run_integrates_the_delays_the_network_declares(form, path):
    weights, steps = _connectome(PATHS[path])
    declaration, declared_steps = _declared(form, steps)
    run = _run(_experiment(weights, steps * SPEED * DT, **declaration))
    undeclared = _by_length(weights, steps)
    assert np.abs(_by_length(weights, declared_steps) - undeclared).max() > 1e-3, "the declared delays move the run"
    assert np.abs(run - undeclared).max() > 1e-3, f"with {form} the run is the one of tract length over speed"
    np.testing.assert_allclose(run, _by_length(weights, declared_steps), rtol=0, atol=1e-12)


@pytest.mark.parametrize("beside", ["no tract lengths", "tract lengths that give other delays"])
@pytest.mark.parametrize("representation", ["dense", "sparse"])
def test_a_stored_delay_layer_delays_the_coupling_on_either_graph(representation, beside):
    weights, steps = _connectome()
    other = _declared("a stored delay layer", steps)[1]
    lengths = None if beside == "no tract lengths" else steps * SPEED * DT
    exp = _experiment(weights, lengths, delay=other * DT, graph_representation=representation)
    np.testing.assert_allclose(_run(exp), _euler(weights, other), rtol=0, atol=1e-12)


def test_a_delay_layer_stored_sparse_is_integrated_as_the_dense_one():
    from scipy import sparse

    weights, steps = _connectome()
    other = _declared("a stored delay layer", steps)[1]
    exp = _experiment(weights, steps * SPEED * DT)
    exp.network.set_matrix("delay", sparse.csr_matrix(other * DT))
    assert exp.max_delay == pytest.approx(other.max() * DT)
    np.testing.assert_allclose(_run(exp), _euler(weights, other), rtol=0, atol=1e-12)


CARRIERS = ("tract lengths", "per-edge delays", "a stored delay layer", "a transform that reads the integration step")


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("carrier", CARRIERS)
def test_an_edge_delayed_by_no_step_reads_the_current_state(carrier, path):
    weights, steps = _connectome(PATHS[path])
    shorter = np.maximum(steps, 1) - 1
    assert ((shorter == 0) & (weights != 0)).any() and shorter.max() > 0, (
        "some connected edges have no delay and some have one"
    )
    if carrier == "tract lengths":
        exp = _experiment(weights, shorter * SPEED * DT)
    elif carrier == "per-edge delays":
        exp = _experiment(weights, edge_delay=shorter * DT)
    elif carrier == "a stored delay layer":
        exp = _experiment(weights, steps * SPEED * DT, delay=shorter * DT)
    else:
        exp = _experiment(weights, steps * SPEED * DT, **_declared(carrier, steps)[0])
    np.testing.assert_allclose(_run(exp), _euler(weights, shorter), rtol=0, atol=1e-12)


def test_jax_reads_the_delays_stated_on_the_edges():
    weights, steps = _connectome()
    run = _run(_experiment(weights, edge_delay=(steps - 1).clip(0) * DT), "jax")
    np.testing.assert_allclose(run, _euler(weights, (steps - 1).clip(0)), rtol=0, atol=1e-6)


@pytest.mark.parametrize("form", FORMS)
def test_the_longest_delay_is_the_longest_declared_one(form):
    weights, steps = _connectome()
    declaration, declared_steps = _declared(form, steps)
    exp = _experiment(weights, steps * SPEED * DT, **declaration)
    assert exp.max_delay == pytest.approx(declared_steps.max() * DT)


def test_a_delay_layer_is_read_in_the_time_unit_it_declares():
    weights, steps = _connectome()
    other = _declared("a stored delay layer", steps)[1]
    exp = _experiment(weights, steps * SPEED * DT, delay=other * DT / 1000.0, edges=[{"label": "delay", "unit": "s"}])
    np.testing.assert_allclose(_run(exp), _by_length(weights, other), rtol=0, atol=1e-12)


def test_a_delay_layer_in_a_unit_that_is_no_time_is_refused():
    weights, steps = _connectome()
    exp = _experiment(weights, steps * SPEED * DT, delay=steps * DT, edges=[{"label": "delay", "unit": "mm"}])
    with pytest.raises(ValueError, match="delay"):
        exp.render("tvboptim")


@pytest.mark.parametrize("form", (*FORMS, "per-edge delays"))
def test_a_script_run_on_its_own_stops_before_it_loads_a_network_without_the_delays_it_states(form, tmp_path):
    """Run as ``python script.py`` the script could only load weights and tract lengths, so it stops up front instead of failing inside `run_experiment` or integrating no delay."""
    weights, steps = _connectome()
    if form == "per-edge delays":
        exp = _experiment(weights, edge_delay=steps * DT)
    else:
        exp = _experiment(weights, steps * SPEED * DT, **_declared(form, steps)[0])
    code = exp.render("tvboptim")
    script = tmp_path / "script.py"
    with pytest.raises(SystemExit, match="states its delays itself"):
        exec(compile(code, str(script), "exec"), {"__name__": "__main__", "__file__": str(script)})


@pytest.mark.parametrize("form", ("no declaration", *FORMS))
def test_a_frozen_copy_integrates_the_delays_of_its_source(form, tmp_path):
    weights, steps = _connectome()
    declaration, declared_steps = ({}, steps) if form == "no declaration" else _declared(form, steps)
    exp = _experiment(weights, steps * SPEED * DT, **declaration)
    (tmp_path / "experiment.yaml").write_text(exp.freeze_yaml(tmp_path))
    frozen = SimulationExperiment.from_file(str(tmp_path / "experiment.yaml"))
    np.testing.assert_allclose(_run(frozen), _by_length(weights, declared_steps), rtol=0, atol=1e-12)


REFUSED = "DeclaredDelays, needed by the delays the network declares|declares its delays itself"
"""What a reader of its own delays says: the capability check on an experiment, or the reader of a network alone."""


def _refusals(exp):
    """The calls by which a backend that derives its delays from tract lengths meets a declaration, by name."""
    return {
        "the jax render": lambda: exp.render("jax"),
        "the tvb render": lambda: exp.render("tvb"),
    }


@pytest.mark.parametrize("backend", ["the jax render", "the tvb render"])
@pytest.mark.parametrize("form", FORMS[:2])
def test_a_backend_that_reads_tract_lengths_refuses_a_declared_delay(form, backend):
    weights, steps = _connectome()
    _refusals(_experiment(weights, steps * SPEED * DT))[backend]()
    declaration, _ = _declared(form, steps)
    with pytest.raises(NotImplementedError, match=REFUSED):
        _refusals(_experiment(weights, steps * SPEED * DT, **declaration))[backend]()


SPEED_AXIS = {
    "sweep": {
        "name": "sweep",
        "mode": "product",
        "space": [{"parameter": "network.conduction_speed", "explored_values": [1.0, 2.0]}],
    }
}
"""A sweep of the conduction speed, which moves the delays of a network that derives them from its tract lengths and nothing in one that stores them."""


def test_a_conduction_speed_axis_over_a_stored_delay_layer_is_refused():
    weights, steps = _connectome()
    _experiment(weights, steps * SPEED * DT, explorations=SPEED_AXIS).run(format="tvboptim")
    with pytest.raises((ValueError, NotImplementedError), match="conduction_speed"):
        _experiment(weights, steps * SPEED * DT, delay=steps * DT, explorations=SPEED_AXIS).run(format="tvboptim")


def _undeclared(case):
    """A network that declares no delay of its own, by how its delays arise."""
    weights, steps = _connectome()
    if case == "tract_lengths":
        return _experiment(weights, steps * SPEED * DT)
    if case == "per_edge_delays":
        return _experiment(weights, edge_delay=steps * DT)
    exp = _experiment(weights)
    for coupling in exp.network.coupling.values():
        coupling.delayed = False
    return exp


@pytest.mark.parametrize("case", ["tract_lengths", "per_edge_delays", "undelayed"])
def test_a_network_that_declares_no_delay_renders_the_code_it_rendered(case):
    assert _undeclared(case).render("tvboptim") == (RENDERS / f"{case}.py.txt").read_text()


def test_a_delay_layer_on_a_network_without_tract_lengths_is_not_the_undelayed_run():
    weights, steps = _connectome()
    run = _run(_experiment(weights, delay=steps * DT))
    assert np.abs(run - _euler(weights, np.zeros_like(steps))).max() > 1e-3, "the run is the undelayed network's"
    np.testing.assert_allclose(run, _euler(weights, steps), rtol=0, atol=1e-12)


def _declaring(form, listed_edges=False):
    """The network of `_connectome` with a declaration of *form* on it, its connections stored as matrices with tract lengths or, with *listed_edges*, listed one by one with a delay each."""
    weights, steps = _connectome()
    declaration, _ = _declared(form, steps)
    if not listed_edges:
        return _experiment(weights, steps * SPEED * DT, **declaration)
    exp = _experiment(weights, edge_delay=steps * DT, transforms=declaration.get("transforms"))
    if "delay" in declaration:
        exp.network.set_matrix("delay", declaration["delay"])
    return exp


READERS = {
    "the tvb run": (False, "tvb", lambda exp: exp.run(format="tvb")),
    "the jax run": (False, None, lambda exp: exp.run(format="jax")),
    "the rateml-cuda render": (False, None, lambda exp: exp.render("rateml-cuda")),
    "the rateml-driver render": (False, None, lambda exp: exp.render("rateml-driver")),
    "the ModelingToolkit render": (False, None, lambda exp: exp.render("modelingtoolkit")),
    "the Brian2 render": (False, None, lambda exp: exp.render("brian2")),
    "the Brian2 run": (False, "brian2", lambda exp: exp.run(format="brian2")),
    "the NeuroML render": (True, None, lambda exp: exp.render("neuroml")),
    "the LEMS render": (True, None, lambda exp: exp.render("lems")),
    "the PyRates YAML": (False, None, lambda exp: exp.render("pyrates-yaml")),
    "the PyRates network YAML": (False, None, lambda exp: exp.network.render("pyrates-yaml")),
}
"""Every further reader that takes a delay from tract lengths or per-edge values in its own code: whether it is asked over listed edges, the only delays NeuroML reads, the package its call imports before it reads the network, and the call."""


@pytest.mark.parametrize("reader", READERS)
@pytest.mark.parametrize("form", FORMS[:2])
def test_a_reader_of_its_own_delays_names_the_declaration_it_would_drop(form, reader):
    listed_edges, package, read = READERS[reader]
    if package:
        pytest.importorskip(package)
    with pytest.raises(NotImplementedError, match=REFUSED) as refusal:
        read(_declaring(form, listed_edges))
    assert "tvboptim" in str(refusal.value) and "pyrates" in str(refusal.value)


WITHOUT_LENGTHS = {
    "the jax render": (None, lambda exp: exp.render("jax")),
    "the tvb render": (None, lambda exp: exp.render("tvb")),
    **{name: (package, read) for name, (listed_edges, package, read) in READERS.items() if not listed_edges},
}
"""Every reader of tract lengths, asked over a network that stores its delays and measures no tract length."""


@pytest.mark.parametrize("reader", WITHOUT_LENGTHS)
def test_a_reader_names_the_declaration_before_the_tract_lengths_it_would_ask_for(reader):
    package, read = WITHOUT_LENGTHS[reader]
    if package:
        pytest.importorskip(package)
    weights, steps = _connectome()
    with pytest.raises(NotImplementedError, match=REFUSED):
        read(_experiment(weights, delay=steps * DT))


LEAVES = {
    "an exploration axis on the conduction speed": {"explorations": SPEED_AXIS},
    "an exploration axis on the tract lengths": {
        "explorations": {
            "sweep": {
                "name": "sweep",
                "mode": "product",
                "space": [{"parameter": "network.edges.length", "explored_values": [1.0, 2.0]}],
            }
        }
    },
    "a fitted conduction speed": {
        "optimizations": {"fit": {"name": "fit", "free_parameters": [{"parameter": "network.conduction_speed"}]}}
    },
}
"""What moves the delays of a network that derives them from tract lengths while a run is under way, and nothing in one that declares them."""


@pytest.mark.parametrize("leaf", LEAVES)
@pytest.mark.parametrize("form", FORMS)
def test_a_declared_delay_leaves_no_speed_or_length_to_sweep_or_fit(form, leaf):
    weights, steps = _connectome()
    exp = _experiment(weights, steps * SPEED * DT, spec={**SPEC, **LEAVES[leaf]}, **_declared(form, steps)[0])
    with pytest.raises(NotImplementedError, match="conduction_speed"):
        exp.render("tvboptim")


@pytest.mark.parametrize("form", FORMS)
def test_a_declared_delay_on_a_network_built_anew_for_each_trial_is_refused(form):
    weights, steps = _connectome()
    exp = _experiment(weights, steps * SPEED * DT, realisation="trial", **_declared(form, steps)[0])
    with pytest.raises(NotImplementedError, match="realisation: trial"):
        exp.render("tvboptim")


def test_a_network_built_anew_for_each_trial_that_declares_no_delay_renders():
    weights, steps = _connectome()
    assert _experiment(weights, steps * SPEED * DT, realisation="trial").render("tvboptim")


@pytest.mark.parametrize("asked", [{"realisation": "trial"}, {"explorations": SPEED_AXIS}])
def test_a_declared_delay_that_no_coupling_reads_refuses_nothing(asked):
    weights, steps = _connectome()
    exp = _experiment(weights, steps * SPEED * DT, delay=steps * DT, **asked)
    for coupling in exp.network.coupling.values():
        coupling.delayed = False
    assert exp.render("tvboptim")


def _interpolating(**declaration):
    """The network of `_connectome` with tract lengths and *declaration*, its coupling reading between two stored steps of the history."""
    weights, steps = _connectome()
    exp = _experiment(weights, steps * SPEED * DT, **declaration)
    for coupling in exp.network.coupling.values():
        coupling.interpolate_delays = True
    return exp


def test_an_interpolated_delay_over_a_function_on_the_delay_is_refused():
    with pytest.raises(NotImplementedError, match="interpolate_delays"):
        _interpolating(transforms=[{"name": "delay", "equation": {"rhs": HALF_UP}}]).render("tvboptim")


def test_an_interpolated_delay_reads_a_stored_delay_layer():
    weights, steps = _connectome()
    other = _declared("a stored delay layer", steps)[1]
    np.testing.assert_allclose(_run(_interpolating(delay=other * DT)), _euler(weights, other), rtol=0, atol=1e-9)


def test_an_interpolated_delay_over_a_function_is_refused_where_a_graph_is_built_outside_a_render():
    from tvbo.generate.backends.tvboptim.adapter import to_tvboptim

    function = _interpolating(transforms=[{"name": "delay", "equation": {"rhs": HALF_UP}}])
    with pytest.raises(NotImplementedError, match="interpolate_delays"):
        to_tvboptim(function.network, return_type="graph", interpolate_delays=True, dt=DT)
    _, steps = _connectome()
    other = _declared("a stored delay layer", steps)[1]
    graph = to_tvboptim(_interpolating(delay=other * DT).network, return_type="graph", interpolate_delays=True, dt=DT)
    np.testing.assert_allclose(np.asarray(graph.delays), other * DT, rtol=0, atol=1e-6)


def test_a_function_that_names_the_integration_step_is_refused_without_one():
    weights, steps = _connectome()
    network = _experiment(weights, steps * SPEED * DT, transforms=[{"name": "delay", "equation": {"rhs": HALF_UP}}]).network
    with pytest.raises(ValueError, match="integration step"):
        network.calculate_delays()
    with pytest.raises(ValueError, match="integration step"):
        network.matrix("delay")
    shorter = (np.maximum(steps, 1) - 1) * DT
    np.testing.assert_allclose(np.asarray(network.calculate_delays(dt=DT)), shorter, rtol=0, atol=1e-12)
    np.testing.assert_allclose(np.asarray(network.matrix("delay", dt=DT)), shorter, rtol=0, atol=1e-12)
    np.testing.assert_allclose(np.asarray(network.matrix("delay", apply_transforms=False)), steps * DT, rtol=0, atol=1e-12)


def test_a_delay_layer_declared_without_values_is_refused():
    weights, steps = _connectome()
    exp = _experiment(weights, steps * SPEED * DT, edges=[{"label": "delay", "unit": "ms"}])
    with pytest.raises(ValueError, match="carries no values"):
        exp.network.calculate_delays()
    with pytest.raises(ValueError, match="carries no values"):
        exp.render("tvboptim")


@pytest.mark.parametrize("spelling", ["delay", "delays"])
def test_the_delay_answers_to_either_spelling(spelling):
    weights, steps = _connectome()
    other = _declared("a stored delay layer", steps)[1]
    exp = _experiment(weights, steps * SPEED * DT, transforms=[{"name": spelling, "equation": {"rhs": f"{spelling} * 2"}}])
    exp.network.set_matrix(spelling, other * DT)
    assert exp.network.declares_delays() and exp.network.carries("delay") and exp.network.carries("delays")
    for asked in ("delay", "delays"):
        np.testing.assert_allclose(np.asarray(exp.network.matrix(asked)), 2 * other * DT, rtol=0, atol=1e-12)
    np.testing.assert_allclose(_run(exp), _euler(weights, 2 * other), rtol=0, atol=1e-12)


def test_a_stored_delay_layer_converts_to_the_unit_asked_for():
    weights, steps = _connectome()
    other = _declared("a stored delay layer", steps)[1]
    exp = _experiment(weights, steps * SPEED * DT, delay=other * DT)
    np.testing.assert_allclose(np.asarray(exp.network.calculate_delays(output_unit="s")), other * DT / 1000.0, rtol=1e-12)


def _seconds(weights, lengths=None, spec=None, **kwargs):
    """`_experiment` on an integration clock of seconds: step, duration and the node's time constant are a thousandth of their millisecond numbers, so the run takes the steps of the millisecond one."""
    spec = copy.deepcopy(spec or SPEC)
    spec["integration"].update({"time_unit": "s", "step_size": DT / 1000.0, "duration": N_STEPS * DT / 1000.0})
    spec["dynamics"]["parameters"]["tau"]["value"] = TAU / 1000.0
    return _experiment(weights, lengths, spec=spec, **kwargs)


def _in_another_unit(case):
    """An experiment whose network states its delays in a unit that is not the integration's clock, and the whole steps each connection is delayed by."""
    weights, steps = _connectome()
    other = _declared("a stored delay layer", steps)[1]
    lengths, in_ms = steps * SPEED * DT, [{"label": "delay", "unit": "ms"}]
    half_up = [{"name": "delay", "equation": {"rhs": HALF_UP}}]
    if case == "a layer in ms on a network in seconds":
        return _experiment(weights, lengths, delay=other * DT, edges=in_ms, time_unit="s"), other
    if case == "a layer in the seconds of its network":
        return _experiment(weights, lengths, delay=other * DT / 1000.0, time_unit="s"), other
    if case == "a layer in ms on a clock of seconds":
        return _seconds(weights, lengths, delay=other * DT, edges=in_ms), other
    if case == "a layer without a unit on a clock of seconds":
        return _seconds(weights, lengths, delay=other * DT / 1000.0), other
    if case == "a function over tract lengths on a clock of seconds":
        return _seconds(weights, lengths, transforms=half_up), np.maximum(steps, 1) - 1
    return _experiment(weights, edge_delay=steps * DT / 1000.0, transforms=half_up, time_unit="s"), np.maximum(steps, 1) - 1


UNIT_CASES = (
    "a layer in ms on a network in seconds",
    "a layer in the seconds of its network",
    "a layer in ms on a clock of seconds",
    "a layer without a unit on a clock of seconds",
    "a function over tract lengths on a clock of seconds",
    "a function over per-edge delays in the seconds of their network",
)


@pytest.mark.parametrize("case", UNIT_CASES)
def test_a_delay_stated_in_another_unit_is_integrated_on_the_integrations_clock(case):
    exp, expected = _in_another_unit(case)
    weights, _ = _connectome()
    assert exp.max_delay == pytest.approx(expected.max() * float(exp.integration.step_size))
    run = _run(exp)
    assert np.abs(run - _euler(weights, np.zeros_like(expected))).max() > 1e-3, "the run is the undelayed network's"
    np.testing.assert_allclose(run, _euler(weights, expected), rtol=0, atol=1e-9)


@pytest.mark.parametrize("home", ["a network in seconds", "a network that declares no time unit"])
@pytest.mark.parametrize("source", ["a stored delay layer", "per-edge delays", "tract lengths"])
def test_the_delays_come_back_in_the_unit_asked_for_whatever_their_source(source, home):
    weights, steps = _connectome()
    connected = weights != 0
    stated, declared = (steps * DT / 1000.0, {"time_unit": "s"}) if home == "a network in seconds" else (steps * DT, {})
    if source == "a stored delay layer":
        network = _experiment(weights, delay=stated, **declared).network
    elif source == "per-edge delays":
        network = _experiment(weights, edge_delay=stated, **declared).network
    else:
        network = _experiment(weights, steps * SPEED * DT, **declared).network
    for unit, per_ms in (("ms", 1.0), ("s", 1e-3)):
        delays = np.asarray(network.calculate_delays(output_unit=unit))
        np.testing.assert_allclose(delays[connected], steps[connected] * DT * per_ms, rtol=1e-12, err_msg=unit)


def test_a_graph_built_outside_a_render_is_built_on_the_clock_it_is_given():
    from tvbo.generate.backends.tvboptim.adapter import _build_graph

    exp, expected = _in_another_unit("a layer in ms on a network in seconds")
    graph = _build_graph(exp.network, dt=DT, time_unit="ms")
    np.testing.assert_allclose(np.asarray(graph.delays), expected * DT, rtol=0, atol=1e-6)


def test_a_network_names_the_source_its_delays_are_read_from():
    weights, steps = _connectome()
    doubled = [{"name": "delay", "equation": {"rhs": "delay * 2"}}]
    assert _experiment(weights, steps * SPEED * DT, delay=steps * DT).network.delay_source() == "layer"
    assert _experiment(weights, edge_delay=steps * DT).network.delay_source() == "edges"
    assert _experiment(weights, steps * SPEED * DT).network.delay_source() == "lengths"
    assert _experiment(weights, steps * SPEED * DT, transforms=doubled).network.delay_source() == "lengths"
    assert _experiment(weights).network.delay_source() is None
    stating = (_experiment(weights, delay=steps * DT), _experiment(weights, edge_delay=steps * DT), _declaring(FORMS[1]))
    assert all(exp.network.states_delays() for exp in stating)
    assert not _experiment(weights, steps * SPEED * DT).network.states_delays()


def test_a_network_reports_whether_and_how_it_declares_its_delays():
    weights, steps = _connectome()
    assert _experiment(weights, steps * SPEED * DT).network.delay_declaration() is None
    assert not _experiment(weights, edge_delay=steps * DT).network.declares_delays()
    assert _declaring(FORMS[0]).network.delay_declaration() == "a `delay` layer"
    assert _declaring(FORMS[1]).network.delay_declaration() == "a transform on `delay`"
    both = _experiment(weights, delay=steps * DT, transforms=[{"name": "delay", "equation": {"rhs": "delay * 2"}}])
    assert both.network.delay_declaration() == "a `delay` layer and a transform on `delay`"
    assert not _experiment(weights, steps * SPEED * DT).network.carries("delay"), "tract lengths are carried as length"


def test_a_delay_derived_from_tract_lengths_is_not_materialised_as_a_layer():
    weights, steps = _connectome()
    with pytest.raises(KeyError, match="delay"):
        _experiment(weights, steps * SPEED * DT).network.materialize("delay")
    stored = _experiment(weights, steps * SPEED * DT, delay=steps * DT).network.materialize("delay")
    assert stored.declares_delays()


def test_the_report_states_the_delays_a_run_integrates():
    from tvbo.report.document.experiments import experiment_facts

    weights, steps = _connectome()
    assert experiment_facts(_experiment(weights, steps * SPEED * DT))["Delays"] == "2 mm/ms"
    assert experiment_facts(_declaring(FORMS[0]))["Delays"] == "a `delay` layer"
    assert experiment_facts(_declaring(FORMS[1]))["Delays"] == "2 mm/ms, then a transform on `delay`"
    assert experiment_facts(_declaring(FORMS[1], listed_edges=True))["Delays"] == "1 ms-6 ms, then a transform on `delay`"


@pytest.mark.parametrize("delayed", [True, False], ids=["delayed", "undelayed"])
def test_the_report_states_the_speed_of_a_network_whose_lengths_an_analysis_gives(delayed):
    """Lengths read through a reference have no values before a run binds it, and the settings of the experiment name the conduction speed all the same, unless no coupling is delayed."""
    from tvbo.report.document.experiments import settings_sentence

    weights, _ = _connectome()
    exp = _experiment(weights, edges=[{"label": "length", "used": {"analysis": "mean_length", "output": "mean_length"}}])
    exp.network.coupling["lin"].delayed = delayed
    assert exp.network.delay_source() is None
    assert ("conduction speed 2 mm/ms" in settings_sentence(exp)) is delayed


ABSENT = {
    "a misspelt weight": {"name": "wieght", "equation": {"rhs": "wieght / 2"}},
    "a length on a network without tract lengths": {"name": "length", "equation": {"rhs": "length / 2"}},
    "a delay on a network without lengths or delays": {"name": "delay", "equation": {"rhs": "delay * 2"}},
    "a matrix the network does not hold": {"name": "fc", "equation": {"rhs": "fc * 2"}},
}
"""A transform whose target names no layer of a network that holds weights only."""


@pytest.mark.parametrize("target", ABSENT)
def test_a_transform_on_a_layer_the_network_lacks_is_refused_before_a_run_or_a_render(target):
    weights, _ = _connectome()
    exp = _experiment(weights, transforms=[ABSENT[target]])
    for coupling in exp.network.coupling.values():
        coupling.delayed = False
    with pytest.raises(ValueError, match="has no layer of that name"):
        exp = exp.elaborate()
    with pytest.raises(ValueError, match="has no layer of that name"):
        exp.render("tvboptim")
    with pytest.raises(ValueError, match="has no layer of that name"):
        exp.run(format="tvboptim")


def test_reading_a_matrix_does_not_look_for_transforms_without_a_layer(monkeypatch):
    """The check scans every declared transform and edge, so it runs where an experiment is configured or rendered and not on each read."""
    from tvbo import Network

    weights, steps = _connectome()
    exp = _experiment(weights, steps * SPEED * DT, transforms=[{"name": "length", "equation": {"rhs": "length * weight"}}])
    monkeypatch.setattr(Network, "refuse_transforms_without_a_layer", lambda self: pytest.fail("checked on a read"))
    exp.network.matrix("length")
    exp.network.calculate_delays()


def test_a_length_computed_from_the_delay_derived_from_it_is_refused_by_name():
    weights, steps = _connectome()
    reads_delay = [{"name": "length", "equation": {"rhs": "length + delay"}}]
    derived = _experiment(weights, steps * SPEED * DT, transforms=reads_delay)
    for read in (lambda: derived.network.matrix("length"), derived.network.calculate_delays, lambda: _run(derived)):
        with pytest.raises(
            ValueError, match="computed from itself.*length → delay → length|computed from itself.*delay → length → delay"
        ):
            read()
    stored = _experiment(weights, steps * SPEED * DT, delay=steps * DT, transforms=reads_delay)
    np.testing.assert_allclose(np.asarray(stored.network.matrix("length")), steps * SPEED * DT + steps * DT, rtol=1e-12)


def test_two_layers_computed_from_each_other_are_refused_by_name():
    weights, steps = _connectome()
    each_other = [
        {"name": "weight", "equation": {"rhs": "weight * length"}},
        {"name": "length", "equation": {"rhs": "length * weight"}},
    ]
    exp = _experiment(weights, steps * SPEED * DT, transforms=each_other)
    with pytest.raises(ValueError, match="computed from itself.*weight → length → weight"):
        exp.network.matrix("weight")


IDENTITY = [{"name": "delay", "equation": {"rhs": "delay"}}]
"""A transform on ``delay`` that changes no value, which makes a network one that declares its delays."""


METRES = {
    "distance_unit": "m",
    "parameters": {"conduction_speed": {"name": "conduction_speed", "value": SPEED, "unit": "m_per_s"}},
}
"""Network slots that state tract lengths in m and the conduction speed in m/s, whose quotient is in seconds."""


@pytest.mark.parametrize("home", [{}, {"time_unit": "s"}])
@pytest.mark.parametrize("units", ["mm over mm/ms", "m over m/s"])
def test_declaring_a_delay_that_changes_no_value_changes_no_delay(units, home):
    """On a clock of seconds the delays of a network are the same numbers whether it declares them or not, whatever unit length over speed gives."""
    weights, steps = _connectome()
    lengths, slots = (
        (steps * SPEED * DT, home) if units == "mm over mm/ms" else (steps * SPEED * DT / 1000.0, {**METRES, **home})
    )
    plain = _seconds(weights, lengths, **slots)
    declaring = _seconds(weights, lengths, transforms=IDENTITY, **slots)
    np.testing.assert_allclose(np.asarray(plain.network_delays()), steps * DT / 1000.0, rtol=1e-12)
    np.testing.assert_array_equal(np.asarray(plain.network_delays()), np.asarray(declaring.network_delays()))
    assert plain.max_delay == declaring.max_delay
    np.testing.assert_allclose(_run(plain), _run(declaring), rtol=0, atol=1e-9)


def test_tract_length_over_speed_is_integrated_on_the_integrations_clock():
    """The same network on a clock of ms and on one of s: delays a thousandfold apart in number, the same steps, and the run of the delays in steps."""
    weights, steps = _connectome()
    lengths = steps * SPEED * DT
    in_ms, in_s = _experiment(weights, lengths), _seconds(weights, lengths)
    np.testing.assert_allclose(np.asarray(in_ms.network_delays()), steps * DT, rtol=1e-12)
    np.testing.assert_allclose(np.asarray(in_s.network_delays()), np.asarray(in_ms.network_delays()) / 1000.0, rtol=1e-12)
    assert in_s.max_delay == pytest.approx(in_ms.max_delay / 1000.0)
    assert in_s.horizon == in_ms.horizon
    run = _run(in_s)
    assert np.abs(run - _euler(weights, np.zeros_like(steps))).max() > 1e-3, "the run is the undelayed network's"
    np.testing.assert_allclose(run, _run(in_ms), rtol=0, atol=1e-9)


def test_a_graph_built_from_tract_lengths_holds_delays_on_the_clock_it_is_given():
    from tvbo.generate.backends.tvboptim.adapter import _build_graph

    weights, steps = _connectome()
    network = _experiment(weights, steps * SPEED * DT).network
    in_ms, in_s = (_build_graph(network, dt=dt, time_unit=unit) for dt, unit in ((DT, "ms"), (DT / 1000.0, "s")))
    np.testing.assert_allclose(np.asarray(in_s.delays), np.asarray(in_ms.delays) / 1000.0, rtol=1e-6)
    assert float(in_s.speed) == float(in_ms.speed) == SPEED


def _in_unit(unit, value=SPEED):
    """Network slots whose conduction speed is *value* in *unit*."""
    return {"conduction_speed": {"name": "conduction_speed", "value": value, "unit": unit}}


def test_units_of_length_and_speed_that_give_no_time_are_refused_by_name():
    weights, steps = _connectome()
    with pytest.raises(ValueError, match="in mm over mV, which is not a time and cannot be brought into ms"):
        _experiment(weights, steps * SPEED * DT, parameters=_in_unit("mV")).network_delays()
    with pytest.raises(ValueError, match="cannot be brought into ms"):
        _experiment(weights, steps * SPEED * DT, parameters=_in_unit("mV")).run(format="tvboptim")
    with pytest.raises(ValueError, match="cannot be brought into ms"):
        _ = _experiment(weights, steps * SPEED * DT, parameters=_in_unit("mV")).max_delay
    with pytest.raises(ValueError, match="to be read in parsec, and parsec is not a unit tvbo knows"):
        _experiment(weights, steps * SPEED * DT).network.derived_delay_clock_factor("parsec")


def test_tract_lengths_convert_onto_every_clock_a_stored_delay_converts_onto():
    """One unit table serves every source, so a clock of minutes converts tract length over speed as it converts a stored layer."""
    weights, steps = _connectome()
    by_length = _experiment(weights, steps * SPEED * DT).network
    stored = _experiment(weights, delay=steps * DT, edges=[{"label": "delay", "unit": "ms"}]).network
    assert by_length.derived_delay_clock_factor("min") == pytest.approx(1 / 60000)
    for network in (by_length, stored):
        np.testing.assert_allclose(
            np.nan_to_num(np.asarray(network.integrated_delays(None, "min"))), steps * DT / 60000, rtol=1e-12
        )


def _jax_length_factor(code):
    """The factor the JAX kernel scales tract lengths by, as rendered, or None where it scales them by none."""
    found = re.search(r"lengths_matrix\s*\*\s*([0-9.e+-]+)\s*/\s*state\.network\.conduction_speed", code)
    return None if found is None else float(found.group(1))


NO_TRACT = {
    "no tract lengths": None,
    "tract lengths of zero": np.zeros((N, N)),
    "no number where there is no tract": np.where(np.eye(N) > 0, 0.0, np.nan),
}


@pytest.mark.parametrize("lengths", NO_TRACT)
def test_units_that_give_no_time_stop_no_network_without_a_tract(lengths):
    """A network that holds no tract length above zero integrates no delay from one, so units of length and speed that give no time are not an error: it is read, rendered before it is configured, and run."""
    weights, _ = _connectome()

    def fresh():
        return _experiment(weights, NO_TRACT[lengths], parameters=_in_unit("mV"))

    assert fresh().max_delay == 0.0 and fresh().network.derived_delay_clock_factor("s") == 1.0
    assert "distances = distances *" not in fresh().render("tvboptim")
    assert _jax_length_factor(fresh().render("jax")) is None
    fresh().network.create_graph(time_unit="parsec")
    assert _run(fresh()).shape == (N_STEPS, N)
    if NO_TRACT[lengths] is not None:
        pytest.importorskip("tvb")
        fresh().network.execute("tvb")


def test_the_jax_kernel_scales_the_lengths_by_the_factor_the_units_give():
    """The kernel reads its tract lengths at run time, so it scales them by the factor of the units whatever lengths the network held when it was rendered."""
    weights, steps = _connectome()
    for lengths in (steps * SPEED * DT, np.zeros((N, N)), None):
        assert _jax_length_factor(_seconds(weights, lengths).render("jax")) == 0.001
    assert _jax_length_factor(_experiment(weights, steps * SPEED * DT).render("jax")) is None


def test_a_lengths_axis_over_units_that_give_no_time_is_refused_also_without_a_tract():
    """An axis writes the lengths the run integrates, so the units of a network that holds none yet are asked all the same."""
    weights, _ = _connectome()
    axis = {"sweep": {"space": {"network.edges.length": {"domain": {"lo": 1.0, "hi": 2.0, "n": 2}}}}}
    with pytest.raises(ValueError, match="in mm over mV, which is not a time"):
        _experiment(weights, parameters=_in_unit("mV"), explorations=axis).render("tvboptim")


def test_a_tvb_script_scales_the_lengths_it_loads_whatever_the_network_holds():
    """The script run on its own reads its tract lengths from a file, so it scales them by the factor the units give also where the network it was rendered from holds none; only units that give no factor leave them as they are."""
    weights, _ = _connectome()
    zeros = np.zeros((N, N))
    assert "tract_lengths=lengths * 0.001," in _seconds(weights, zeros).render(format="tvb")
    assert "tract_lengths=lengths," in _experiment(weights, zeros, parameters=_in_unit("mV")).render(format="tvb")


def test_per_edge_delays_are_integrated_whatever_the_units_of_length_and_speed():
    """Delays stated on the edges are read, run and written to the PyRates circuit without the units of a tract length nobody divides; a distance stated beside a delay is not used."""
    import yaml

    weights, steps = _connectome()
    by_edge = _experiment(weights, edge_delay=steps * DT, parameters=_in_unit("mV"))
    assert by_edge.max_delay == steps.max() * DT
    np.testing.assert_allclose(_run(by_edge), _euler(weights, steps), rtol=0, atol=1e-9)
    by_edge.network.create_graph(time_unit="ms")
    for edge in by_edge.network.edges:
        edge.parameters["distance"] = type(edge.parameters["delay"])(name="distance", value=7.0)
    circuit = yaml.safe_load(by_edge.render("pyrates-yaml"))["tvbo_circuit"]
    assert {values["delay"] for *_, values in circuit["edges"]} == set(np.unique(steps[weights != 0] * DT))


def test_configure_reads_delays_it_cannot_convert_only_for_a_coupling_that_is_delayed():
    """With every coupling undelayed, `configure` leaves tract lengths in units that give no time alone and tvboptim runs; the longest delay of such a network still has no value, so `max_delay` raises."""
    weights, steps = _connectome()
    undelayed = copy.deepcopy(SPEC)
    undelayed["network"]["coupling"]["lin"]["delayed"] = False
    exp = _experiment(weights, steps * SPEED * DT, spec=undelayed, parameters=_in_unit("mV"))
    exp = exp.elaborate()
    assert _run(exp).shape == (N_STEPS, N)
    with pytest.raises(ValueError, match="cannot be brought into ms"):
        _ = exp.max_delay


def _half_steps(weights, **declaration):
    """An experiment on a clock of seconds whose every connection is delayed by one and a half steps of its integration."""
    spec = copy.deepcopy(SPEC)
    spec["integration"].update({"time_unit": "s", "step_size": 1e-4, "duration": 40e-4})
    spec["dynamics"]["parameters"]["tau"]["value"] = TAU / 1000.0
    lengths = np.where(weights != 0, 0.45, 0.0)
    return _experiment(weights, lengths, spec=spec, parameters=_in_unit("mm_per_ms", 3.0), **declaration)


def test_every_numpy_reader_holds_one_number_for_a_delay_between_two_steps():
    """Each reader scales the lengths and then divides by the speed, so the plain read, the read of a network that declares the same delays, the longest delay and TVB's connectivity hold one float for a delay that falls between two steps. tvboptim's length graph divides in JAX and agrees to rounding."""
    from tvbo.generate.backends.tvboptim.adapter import _build_graph

    weights, _ = _connectome()
    exp, step = _half_steps(weights), 1e-4
    delays = np.asarray(exp.network_delays())
    assert delays.max() == 0.45 * 0.001 / 3.0
    np.testing.assert_array_equal(np.asarray(_half_steps(weights, transforms=IDENTITY).network_delays()), delays)
    assert exp.max_delay == delays.max()
    graph = _build_graph(exp.network, dt=step, time_unit="s")
    np.testing.assert_allclose(np.asarray(graph.delays), delays, rtol=1e-6)
    pytest.importorskip("tvb")
    np.testing.assert_array_equal(np.asarray(exp.network.execute("tvb", time_unit="s").delays), delays)


def test_a_tvb_connectivity_exported_on_its_own_is_on_tvbs_clock():
    """Without a clock the connectivity is in ms whatever time unit the network states for itself, so its lengths stay in the network's distance unit; a run passes its own clock."""
    pytest.importorskip("tvb")
    weights, steps = _connectome()
    lengths = steps * SPEED * DT
    in_s = _experiment(weights, lengths, time_unit="s").network
    np.testing.assert_array_equal(in_s.execute("tvb").tract_lengths, lengths)
    np.testing.assert_allclose(in_s.execute("tvb").delays, steps * DT, rtol=1e-12)
    np.testing.assert_allclose(in_s.execute("tvb", time_unit="s").delays, steps * DT / 1000.0, rtol=1e-12)
    np.testing.assert_array_equal(in_s.execute("tvb", time_unit=None).tract_lengths, lengths)


def test_tvb_integrates_tract_length_over_speed_on_the_integrations_clock():
    """TVB derives its delays from the connectivity alone, so the connectivity a run is handed holds tract lengths scaled onto the run's clock, whatever time unit the network states for itself."""
    pytest.importorskip("tvb")
    weights, steps = _connectome()
    lengths = steps * SPEED * DT
    in_ms, in_s = _experiment(weights, lengths), _seconds(weights, lengths)
    on_s = in_s.network.execute("tvb", time_unit="s")
    on_s.set_idelays(DT / 1000.0)
    np.testing.assert_array_equal(on_s.idelays, steps)
    assert float(on_s.speed[0]) == SPEED

    def run(exp):
        return np.asarray(exp.run(format="tvb").integration.data).reshape(-1, N)

    assert np.abs(run(in_s) - _euler(weights, np.zeros_like(steps))).max() > 1e-3, "the run is the undelayed network's"
    np.testing.assert_allclose(run(in_s), run(in_ms), rtol=0, atol=1e-9)
    script = in_s.render(format="tvb")
    assert "tract_lengths=lengths * 0.001," in script and f"speed=np.array([{SPEED}])," in script
    assert "tract_lengths=lengths," in in_ms.render(format="tvb")


def test_an_experiment_whose_label_holds_a_quote_renders_for_jax():
    weights, steps = _connectome()
    exp = _experiment(weights, steps * SPEED * DT)
    exp.label = "relaxation on the subject's own connectome"
    compile(exp.render("jax"), "<jax>", "exec")
    assert exp.run("jax").name == exp.label


def test_the_jax_run_integrates_tract_length_over_speed_on_the_integrations_clock():
    weights, steps = _connectome()
    lengths = steps * SPEED * DT

    def run(exp):
        return np.asarray(exp.run(format="jax").integration.data).reshape(-1, N)

    in_s = run(_seconds(weights, lengths))
    assert np.abs(in_s - _euler(weights, np.zeros_like(steps))).max() > 1e-3, "the run is the undelayed network's"
    np.testing.assert_allclose(in_s, run(_experiment(weights, lengths)), rtol=0, atol=1e-9)


def test_a_delay_stated_on_an_edge_reaches_the_pyrates_circuit_and_the_graph_on_the_clock():
    """A per-edge delay is in the network's time unit and a per-edge distance in its distance unit; the circuit and the graph, which read the edges one by one, hold both as `integrated_delays` converts them."""
    import yaml

    weights, steps = _connectome()
    exp = _seconds(weights, edge_delay=steps * DT, time_unit="ms")
    expected = np.asarray(exp.network_delays())
    np.testing.assert_allclose(np.nan_to_num(expected)[weights != 0], (steps * DT / 1000.0)[weights != 0], rtol=1e-12)
    graph = exp.network.create_graph(dt=float(exp.integration.step_size), time_unit="s")
    for source, target, data in graph.edges(data=True):
        assert data["delay"] == pytest.approx(steps[target, source] * DT / 1000.0)
    assert exp.network.edge_delay_clock_factor("s") == pytest.approx(1e-3)

    def written(experiment):
        """The delay of every edge of the PyRates circuit, keyed by its (source, target) node labels."""
        circuit = yaml.safe_load(experiment.render("pyrates-yaml"))["tvbo_circuit"]
        return {
            (source.split("/")[0], target.split("/")[0]): values["delay"] for source, target, _, values in circuit["edges"]
        }

    placed = written(exp)
    assert len(placed) == np.count_nonzero(weights)
    for (source, target), delay in placed.items():
        assert delay == pytest.approx(steps[int(target[1:]), int(source[1:])] * DT / 1000.0)
    by_distance = _seconds(weights, edge_delay=np.zeros_like(weights), time_unit="ms")
    for edge in by_distance.network.edges:
        edge.parameters["distance"] = type(edge.parameters["delay"])(
            name="distance", value=float(steps[edge.target, edge.source] * SPEED * DT)
        )
    for (source, target), delay in written(by_distance).items():
        assert delay == pytest.approx(steps[int(target[1:]), int(source[1:])] * DT / 1000.0)


def test_the_pyrates_export_writes_the_delays_of_tract_lengths_stated_on_edges():
    """An edge that states its `length` is delayed in the circuit by that length over the conduction speed, as in every run."""
    import yaml

    weights, steps = _connectome()
    exp = _experiment(weights, edge_delay=np.zeros_like(weights))
    for edge in exp.network.edges:
        length = float(steps[edge.target, edge.source] * SPEED * DT)
        edge.parameters["length"] = type(edge.parameters["delay"])(name="length", value=length)
    circuit = yaml.safe_load(exp.render("pyrates-yaml"))["tvbo_circuit"]
    for source, target, _, values in circuit["edges"]:
        assert values["delay"] == pytest.approx(steps[int(target.split("/")[0][1:]), int(source.split("/")[0][1:])] * DT)


def test_a_write_to_the_tract_lengths_is_scaled_onto_the_clock_as_the_built_lengths_are():
    """The lengths tvboptim is built with are scaled onto the clock, and an axis that writes the leaf afterwards is scaled by the same factor, also over a network that holds no lengths yet; on the network's own clock nothing is scaled."""
    weights, steps = _connectome()
    axis = {"sweep": {"space": {"network.edges.length": {"domain": {"lo": 1.0, "hi": 2.0, "n": 2}}}}}
    for lengths in (steps * SPEED * DT, None):
        assert "_lengths_on_clock = lambda _v: _v * 0.001" in _seconds(weights, lengths, explorations=axis).render("tvboptim")
    assert "_lengths_on_clock" not in _experiment(weights, steps * SPEED * DT, explorations=axis).render("tvboptim")


@pytest.mark.parametrize("source_point", ["branch", "endpoint"])
def test_a_tract_length_axis_restarted_over_a_recorded_branch_writes_the_lengths_unscaled(source_point):
    """A restart over another experiment's recorded branch sets the leaf to each branch value as stated, as a warm-started scan does, so it is named among the writers the clock factor refuses; a grid seeded from an endpoint is scaled."""
    from types import SimpleNamespace

    from tvbo.generate.backends.tvboptim.graph import _unscaled_writers

    exp = SimpleNamespace(
        explorations={"sweep": SimpleNamespace(space={"network.edges.length": {}})},
        optimizations=None,
        initial_state=SimpleNamespace(method="from_experiment", source_point=source_point),
    )
    named = ["the exploration axis network.edges.length of sweep"] if source_point == "branch" else []
    assert _unscaled_writers(exp, "lengths") == named


def test_a_transform_on_a_layer_the_network_holds_is_read():
    weights, steps = _connectome()
    exp = _experiment(weights, steps * SPEED * DT, transforms=[{"name": "fc", "equation": {"rhs": "fc * 2"}}])
    exp.network.set_matrix("fc", weights)
    np.testing.assert_allclose(np.asarray(exp.network.matrix("fc")), 2 * weights, rtol=0, atol=1e-12)
    declared = _experiment(weights, transforms=[{"name": "fc", "equation": {"rhs": "fc * 2"}}], edges=[{"label": "fc"}])
    declared.network.refuse_transforms_without_a_layer()


def test_a_generated_network_is_not_asked_for_its_layers_before_it_is_built():
    from tvbo import Network

    ring = Network(
        number_of_nodes=8,
        graph_generator={"name": "ring", "type": "Cycle"},
        transforms=[{"name": "length", "equation": {"rhs": "length * 2"}}],
    )
    ring.refuse_transforms_without_a_layer()


def test_a_graph_built_outside_a_render_holds_the_declared_delays():
    from tvbo.generate.backends.tvboptim.adapter import _build_graph

    weights, steps = _connectome()
    for form in FORMS:
        declaration, declared_steps = _declared(form, steps)
        graph = _build_graph(_experiment(weights, steps * SPEED * DT, **declaration).network, dt=DT)
        np.testing.assert_allclose(np.asarray(graph.delays), declared_steps * DT, rtol=0, atol=1e-6, err_msg=form)


def test_rendered_code_refuses_to_build_a_declared_network_without_its_delays():
    weights, _ = _connectome()
    module = _declaring(FORMS[0]).execute("tvboptim")
    with pytest.raises(ValueError, match="create_network: this network states its delays itself"):
        module.create_network(weights)
    with pytest.raises(ValueError, match="run_experiment: this network states its delays itself"):
        module.run_experiment(weights)


OSCILLATORS = {
    "dynamics": {"name": "Generic2dOscillator", "iri": "tvbo:Generic2dOscillator"},
    "network": {
        "number_of_nodes": N,
        "nodes": [{"id": i} for i in range(N)],
        "parameters": {"conduction_speed": {"name": "conduction_speed", "value": SPEED, "unit": "mm_per_ms"}},
        "coupling": {
            "Linear": {
                "name": "Linear",
                "iri": "tvbo:Linear",
                "delayed": True,
                "parameters": {"a": {"name": "a", "value": 0.3}, "b": {"name": "b", "value": 0.05}},
            }
        },
    },
    "integration": {"method": "Heun", "step_size": 0.25, "duration": 20.0},
}
"""Curated oscillators under the curated linear coupling declared delayed, which the Python graph runner integrates."""


def _graph_run(lengths, step, **declaration):
    """The Python graph runner's trace of `OSCILLATORS` over the weights of `_connectome`, tract *lengths* and *declaration*, as ``(time, variable × node)``."""
    spec = {**OSCILLATORS, "integration": {**OSCILLATORS["integration"], "step_size": step}}
    data = _experiment(_connectome()[0], lengths, spec=spec, **declaration).run(format="python").integration.data
    return np.asarray(data).reshape(data.shape[0], -1)


@pytest.mark.parametrize("form", FORMS)
def test_the_python_graph_runner_integrates_the_declared_delays(form):
    step = 0.25
    _, steps = _connectome()
    declaration, declared_steps = _declared(form, steps)
    if "delay" in declaration:
        declaration["delay"] = declared_steps * step
    undeclared = _graph_run(steps * SPEED * step, step)
    run = _graph_run(steps * SPEED * step, step, **declaration)
    assert np.abs(run - undeclared).max() > 1e-6, f"with {form} the run is the one of tract length over speed"
    np.testing.assert_allclose(run, _graph_run(declared_steps * SPEED * step, step), rtol=0, atol=1e-12)


def test_the_python_graph_runner_reads_a_delay_layer_in_the_unit_it_states():
    step = 0.25
    _, steps = _connectome()
    other = _declared("a stored delay layer", steps)[1]
    in_seconds = {"delay": other * step / 1000.0, "edges": [{"label": "delay", "unit": "s"}]}
    run = _graph_run(steps * SPEED * step, step, **in_seconds)
    np.testing.assert_allclose(run, _graph_run(other * SPEED * step, step), rtol=0, atol=1e-12)


def _pyrates_run(exp, **kwargs):
    """The PyRates trace of *exp* as ``(time, node)``."""
    data = exp.run(format="pyrates", **kwargs).integration.data
    return np.asarray(data).reshape(len(data), -1)


def test_pyrates_integrates_a_stored_delay_layer():
    pytest.importorskip("pyrates")
    weights, steps = _connectome()
    other = _declared("a stored delay layer", steps)[1]
    run = _pyrates_run(_experiment(weights, steps * SPEED * DT, delay=other * DT))

    def by_length(delays):
        return _pyrates_run(_experiment(weights, delays * SPEED * DT))

    assert np.abs(run - by_length(steps)).max() > 1e-3, "the run is the one of tract length over speed"
    np.testing.assert_allclose(run, by_length(other), rtol=0, atol=1e-12)


LANES = {
    "functions": {"node_mean": {"source_code": "jnp.mean(data[:, 0, :], axis=0)", "arguments": {"data": {}}}},
    "events": {
        "drive": {
            "event_type": "stimulus",
            "equation": {"rhs": "amplitude"},
            "parameters": {"amplitude": {"shape": "(n_nodes,)", "value": 0.0}},
            "target_variable": "x",
        }
    },
    "observations": {
        "level": {
            "source": ["x"],
            "dims": ["node"],
            "pipeline": [{"function": "node_mean", "arguments": {"data": {"value": "integration.result"}}}],
        }
    },
}
"""A per-node drive and the time mean of every node, which `tvbo.run.lanes` runs once per row of drive amplitudes."""


def _lane(weights, lengths=None, **carrier):
    """The time mean of every node in the one lane that drives node 0 alone, over *weights* with the delays as given."""
    import xarray as xr

    from tvbo.run import lanes

    exp = _experiment(weights, lengths, spec={**SPEC, **LANES}, **carrier)
    drive = xr.Dataset({"x.amplitude": (("programme", "node"), np.eye(N)[:1])}, coords={"node": [f"r{i}" for i in range(N)]})
    return np.asarray(lanes.run_lanes(exp, drive, baseline=False)["level"].values[0])


@pytest.mark.parametrize("carrier", ["per-edge delays", "a delay layer in seconds", *FORMS])
def test_a_lane_integrates_the_delays_of_its_network(carrier):
    weights, steps = _connectome()
    if carrier == "per-edge delays":
        given, lane = steps, _lane(weights, edge_delay=steps * DT)
    elif carrier == "a delay layer in seconds":
        given = _declared("a stored delay layer", steps)[1]
        lane = _lane(weights, steps * SPEED * DT, delay=given * DT / 1000.0, edges=[{"label": "delay", "unit": "s"}])
    else:
        declaration, given = _declared(carrier, steps)
        lane = _lane(weights, steps * SPEED * DT, **declaration)
    assert np.abs(lane - _lane(weights, np.zeros_like(steps) * DT)).max() > 1e-4, "the lane is the undelayed network's"
    np.testing.assert_allclose(lane, _lane(weights, given * SPEED * DT), rtol=1e-6)


def test_a_lane_integrates_the_tract_lengths_its_network_gives():
    weights, steps = _connectome()
    lane = _lane(weights, steps * SPEED * DT, transforms=[{"name": "length", "equation": {"rhs": "length * 2"}}])
    assert np.abs(lane - _lane(weights, steps * SPEED * DT)).max() > 1e-4, "the lane is the one of the lengths as stored"
    np.testing.assert_allclose(lane, _lane(weights, 2 * steps * SPEED * DT), rtol=1e-6)


LAST = {**SPEC, "observations": {"x_last": {"label": "Final x", "source": ["x"], "aggregation": "last"}}}
"""`SPEC` with every node's final state observed."""

LENGTH_AXIS = {
    "sweep": {
        "name": "sweep",
        "mode": "product",
        "space": [{"parameter": "network.edges.length", "explored_values": [2 * SPEED * DT, 5 * SPEED * DT]}],
    }
}
"""A sweep of the tract lengths, written across the edges, that delays every connection by two steps and then by five."""


def test_a_tract_length_axis_on_a_clock_of_seconds_sweeps_the_delays_of_the_millisecond_one():
    """The axis states lengths in the network's own unit, and the run brings them onto its clock as it brings the network's own, so the sweep on a clock of seconds integrates the delays of the one on ms, and its history holds the longest of them."""
    weights, steps = _connectome()

    def final_states(clock):
        result = clock(weights, steps * SPEED * DT, spec=LAST, explorations=LENGTH_AXIS).run(format="tvboptim")
        return np.asarray(result.explorations["sweep"].observations["x_last"]).reshape(2, -1)

    in_ms, in_s = final_states(_experiment), final_states(_seconds)
    assert np.abs(in_ms[0] - in_ms[1]).max() > 1e-6, "the two lengths gave one run"
    np.testing.assert_allclose(in_s, in_ms, rtol=0, atol=1e-9)


DELAY_AXIS = {
    "sweep": {
        "name": "sweep",
        "mode": "product",
        "space": [{"parameter": "network.edges.delay", "explored_values": [2 * DT, 5 * DT]}],
    }
}
"""A sweep of the delays themselves, in ms and written across the edges, that delays every connection by two steps and then by five."""

DELAY_FIT = {
    "optimizations": {
        "fit": {"name": "fit", "free_parameters": [{"parameter": "network.edges.delay", "domain": {"lo": DT, "hi": 9 * DT}}]}
    }
}
"""A fit freeing the delays stated on the edges, within one to nine steps."""


def test_a_delay_axis_on_a_clock_of_seconds_sweeps_the_delays_of_the_millisecond_one():
    """The axis states delays in the network's time unit, and the run brings them onto its clock as it brings the edges' own, so the sweep on a clock of seconds integrates the delays of the one on ms."""
    weights, steps = _connectome()

    def final_states(clock):
        exp = clock(weights, spec=LAST, edge_delay=steps * DT, explorations=DELAY_AXIS, time_unit="ms")
        return np.asarray(exp.run(format="tvboptim").explorations["sweep"].observations["x_last"]).reshape(2, -1)

    in_ms, in_s = final_states(_experiment), final_states(_seconds)
    assert np.abs(in_ms[0] - in_ms[1]).max() > 1e-6, "the two delays gave one run"
    np.testing.assert_allclose(in_s, in_ms, rtol=0, atol=1e-9)


def test_fitted_delays_on_another_clock_are_refused_by_name():
    """The fit would start, bound and report the delays on the integration's clock, a thousandth of the ms the network states them in."""
    weights, steps = _connectome()
    exp = _seconds(weights, spec={**SPEC, **DELAY_FIT}, edge_delay=steps * DT, time_unit="ms")
    with pytest.raises(
        NotImplementedError, match="the free parameter network.edges.delay of fit.*0.001 units of the integration's clock"
    ):
        exp.render("tvboptim")


def test_fitted_delays_size_the_buffer_from_their_upper_bound():
    """The buffer holds the longest delay the fit's domain allows, nine steps, where the edges state at most six."""
    weights, steps = _connectome()
    code = "".join(_experiment(weights, spec={**SPEC, **DELAY_FIT}, edge_delay=steps * DT).render("tvboptim").split())
    assert f"max_delay=max(float(jnp.nanmax(delays)),{9 * DT!r})*(1.0+1e-4)" in code


def _edges_and_lengths(weights, steps, spec=None):
    """The experiment *spec* over the network of `_connectome` with each connection's delay stated on its edge and a distance stated beside it that would give other delays."""
    exp = _experiment(weights, edge_delay=steps * DT, spec=spec)
    for edge in exp.network.edges:
        delay = edge.parameters["delay"]
        edge.parameters["distance"] = type(delay)(name="distance", value=(7.0 - delay.value / DT) * SPEED * DT)
    return exp


def test_per_edge_delays_beside_tract_lengths_are_what_every_reader_integrates():
    """A network that states a delay on its edges and a distance beside it has one source of delays, its edges (`Network.delay_source`): the tvboptim graph, the longest delay, the run and the report all read them, and the distances delay nothing."""
    from tvbo.generate.backends.tvboptim.adapter import _build_graph
    from tvbo.generate.backends.tvboptim.graph import graph_selection
    from tvbo.report.document.experiments import experiment_facts

    weights, steps = _connectome()
    exp = _edges_and_lengths(weights, steps)
    assert exp.network.carries("length") and exp.network.delay_source() == "edges"
    assert graph_selection(exp.network, True) == (False, True)
    assert not hasattr(_build_graph(exp.network, dt=DT, time_unit="ms"), "lengths")
    assert exp.max_delay == steps.max() * DT
    assert experiment_facts(exp)["Delays"] == "1 ms-6 ms"
    np.testing.assert_allclose(_run(_edges_and_lengths(weights, steps)), _euler(weights, steps), rtol=0, atol=1e-9)


@pytest.mark.parametrize("leaf", LEAVES)
def test_per_edge_delays_beside_tract_lengths_leave_no_speed_or_length_to_sweep_or_fit(leaf):
    """The run integrates the delays the edges state, so a conduction speed or tract length swept or fitted beside them would move nothing and is refused by name."""
    weights, steps = _connectome()
    with pytest.raises(NotImplementedError, match="by a delay on its edges"):
        _edges_and_lengths(weights, steps, spec={**SPEC, **LEAVES[leaf]}).render("tvboptim")
