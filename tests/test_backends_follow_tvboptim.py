"""Every backend integrates the network, the stimulus and the clock an experiment declares as tvboptim does, step for step."""

import numpy as np
import pytest

from tvbo import SimulationExperiment

pytestmark = [pytest.mark.backend_pyrates, pytest.mark.backend_tvboptim]
pytest.importorskip("pyrates")
pytest.importorskip("tvboptim")

STEP, STEPS = 0.1, 20
WEIGHTS = np.array([[0.0, 0.6, 0.2], [0.1, 0.0, 0.9], [0.4, 0.3, 0.0]])
DELAYS = {"none": 0 * WEIGHTS, "one step": 1 + 0 * WEIGHTS, "zero to five steps": np.array([[0, 0, 3], [1, 0, 2], [2, 5, 0]])}
PULSE = {
    "event_type": "stimulus",
    "equation": {"rhs": "Piecewise((height, (t >= onset) & (t < onset + 0.5)), (0.0, True))"},
    "parameters": {"height": {"value": 2.0}, "onset": {"value": 0.7}},
}
METHODS = ("Euler", "Heun", "RungeKutta4thOrder")


def _experiment(
    method="Heun", rhs="-a*x + c", steps=DELAYS["none"], events=None, transient=0.0, model=None, opening="x", **top
):
    """Three nodes, each with its own rate and opening, coupled through `WEIGHTS` with delays of *steps* integration steps."""
    edges = [
        {
            "source": int(j),
            "target": int(i),
            "directed": True,
            "parameters": {"weight": WEIGHTS[i, j], "delay": float(steps[i, j]) * STEP},
        }
        for i, j in np.argwhere(WEIGHTS)
    ]
    nodes = [
        {"id": i, "label": f"n{i}", "state": {opening: {"value": value}}, "parameters": {"a": {"value": rate}}}
        for i, (value, rate) in enumerate([(1.0, 0.5), (2.0, 1.0), (-1.0, 2.0)])
    ]
    integration = {"method": method, "step_size": STEP, "duration": STEPS * STEP, "transient_time": transient}
    coupling = {"pre_expression": {"rhs": "tanh(x_j)"}, "post_expression": {"rhs": "0.7*gx"}, "delayed": bool(steps.any())}
    return SimulationExperiment(
        dynamics={
            "name": "Leaky",
            "parameters": {"a": {"value": 1.0}},
            "state_variables": {"x": {"equation": {"rhs": rhs}, "initial_value": 0.5, "coupling_variable": True}},
            "coupling_inputs": {"c": {}},
            **(model or {}),
        },
        network={"nodes": nodes, "edges": edges, "coupling": {"c": coupling}},
        integration=integration | top.pop("integration", {}),
        execution={"precision": "float64"},
        events=events or {},
        **top,
    )


def _agree(experiment, atol=1e-12, backend="pyrates"):
    pytest.importorskip({"tvb": "tvb.simulator", "python": "numpy"}.get(backend, backend))
    runs = [experiment.run(name).integration.data for name in (backend, "tvboptim")]
    ours, reference = (np.asarray(run, dtype=float).reshape(STEPS, -1) for run in runs)
    np.testing.assert_allclose(ours, reference, rtol=0, atol=atol)
    np.testing.assert_allclose(runs[0].time, runs[1].time, atol=1e-9)
    return ours


@pytest.mark.parametrize("evaluation", ["per_step", "per_stage"])
@pytest.mark.parametrize("delays", DELAYS)
@pytest.mark.parametrize("method", METHODS)
def test_a_delayed_network(method, delays, evaluation):
    _agree(_experiment(method, steps=DELAYS[delays], integration={"coupling_evaluation": evaluation}))


@pytest.mark.parametrize("backend", ["python", "jax", "tvb", "pyrates"])
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize(
    ("rhs", "event"),
    [
        ("-a*x + c + drive", PULSE),
        ("-a*x + c + drive", {**PULSE, "nodes": [2, 0], "weights": [0.5, 2.0]}),
        ("-a*x + c", {**PULSE, "target_variable": "x"}),
        ("-a*x + c", {**PULSE, "target_variable": "c"}),
        ("-a*x + c + b", {**PULSE, "target_variable": "b", "nodes": [0, 1, 2], "weights": [3.0, 3.0, 3.0]}),
    ],
    ids=["at every node", "at two nodes", "on a state", "on a coupling input", "on a parameter"],
)
def test_a_stimulus_after_a_transient(method, rhs, event, backend):
    """A stimulus adds to a state's derivative and to what the network sends, and is any other name an equation reads."""

    def run(events):
        model = {"parameters": {"a": {"value": 1.0}, "b": {"value": 0.0}}}
        return _agree(_experiment(method, rhs, events=events, transient=0.5, model=model), backend=backend)

    driven = run({"pulse": event} if "target_variable" in event else {"drive": event})
    if "drive" not in rhs:
        assert np.abs(driven - run({})).max() > 0.1


def test_two_stimuli_on_one_variable_add_up():
    halves = {name: {**PULSE, "target_variable": "x", "weights": [0.5] * 3} for name in ("first", "second")}
    whole = _experiment(events={"pulse": {**PULSE, "target_variable": "x"}}).run("tvboptim").integration.data
    np.testing.assert_allclose(_experiment(events=halves).run("python").integration.data, whole, atol=1e-12)
    with pytest.raises(NotImplementedError, match="several stimuli drive x"):
        _experiment(events=halves).run("tvboptim")


INPUT = {"parameters": {"a": {"value": 1.0}, "b": {"value": 0.0}}}


@pytest.mark.parametrize("backend", ["python", "jax", "tvb", "pyrates"])
def test_two_stimuli_on_one_parameter_add_up(backend):
    each = {f"node{k}": {**PULSE, "target_variable": "b", "nodes": [k]} for k in (0, 1)}
    both = {"both": {**PULSE, "target_variable": "b", "nodes": [0, 1]}}
    ours = _experiment(rhs="-a*x + c + b", events=each, model=INPUT).run(backend).integration.data
    whole = _experiment(rhs="-a*x + c + b", events=both, model=INPUT).run("tvboptim").integration.data
    np.testing.assert_allclose(np.ravel(ours), np.ravel(whole), rtol=0, atol=1e-12)


@pytest.mark.parametrize("backend", ["python", "jax", "tvb", "pyrates"])
@pytest.mark.parametrize(
    ("rhs", "event", "top"),
    [
        ("-a*x + c", {"parameters": {"height": {"value": 2.0}, "onset": {"value": 0.7}, "weight": {"value": 2.0}}}, {}),
        ("-a*x + c", {"parameters": {"height": {"value": 2.0}, "onset": {"value": 0.7}, "signal": {"value": 2.0}}}, {}),
        ("-a*x + c", {"equation": {"rhs": "0", "conditionals": [{"condition": "t >= onset", "expression": "height"}]}}, {}),
        (
            "-a*x + c",
            {"equation": {"rhs": "square(t)*height"}, "parameters": {"height": {"value": 2.0}}},
            {"functions": {"square": {"arguments": {"z": {}}, "equation": {"rhs": "z**2"}}}},
        ),
        ("-a*x + c + f(x)", {"target_variable": "b"}, {}),
    ],
    ids=["a parameter named weight", "a parameter named signal", "conditionals", "a function it calls", "read in a function"],
)
def test_a_stimulus_is_the_one_its_event_states(rhs, event, top, backend):
    extra = [name for name in event.get("parameters", {}) if name in ("weight", "signal")]
    stated = {**PULSE, "target_variable": "x", "nodes": [0, 2], "weights": [0.5, 2.0], **event}
    if extra:
        stated["equation"] = {"rhs": PULSE["equation"]["rhs"].replace("height", f"height*{extra[0]}")}
    model = INPUT | {"functions": {"f": {"arguments": {"y": {}}, "equation": {"rhs": "0*y + b"}}}}
    _agree(_experiment(rhs=rhs, events={"drive": stated}, model=model, **top), backend=backend)


def test_a_stimulus_on_a_variable_the_model_computes_is_refused():
    model = {"parameters": {"a": {"value": 1.0}}, "derived_variables": {"d": {"equation": {"rhs": "0.3*x"}}}}
    with pytest.raises(ValueError, match="drives a variable 'Leaky' computes by an equation of its own"):
        _experiment(rhs="-a*x + c + d", events={"drive": {**PULSE, "target_variable": "d"}}, model=model).run("python")


@pytest.mark.parametrize("target", ["rateml", "rateml-cuda"])
def test_rateml_refuses_an_equation_that_reads_the_time(target):
    model = {"name": "Clocked", "state_variables": {"x": {"equation": {"rhs": "sin(t) - x"}}}}
    with pytest.raises(NotImplementedError, match="evaluates a model without the time"):
        SimulationExperiment(dynamics=model).render_code(target)


def test_pyrates_refuses_a_sweep_over_a_parameter_no_model_has():
    axis = {"parameter": "drive.height", "explored_values": [1.0, 2.0]}
    experiment = _experiment(
        events={"drive": {**PULSE, "target_variable": "x"}}, explorations={"heights": {"space": {"drive.height": axis}}}
    )
    with pytest.raises(NotImplementedError, match="is no parameter of a model"):
        experiment.run("pyrates")


def test_nodes_run_one_by_one_with_and_without_a_delay():
    """A network PyRates does not vectorize gives each edge a line of its own, and one without a delay beside a delayed one reads the variable itself."""
    experiment = _experiment("Euler", steps=DELAYS["zero to five steps"])
    alone, together = (experiment.run("pyrates", vectorize=vectorize).integration.data for vectorize in (False, True))
    np.testing.assert_allclose(alone, together, atol=1e-12)


@pytest.mark.parametrize("state", ["x", "voltage"])
def test_a_stimulus_reaches_a_state_in_its_own_evaluation_whatever_its_name(state):
    """PyRates orders what it computes by the length of the names."""
    equation = {"rhs": f"-a*{state} + c"}
    model = {"state_variables": {state: {"equation": equation, "initial_value": 0.5, "coupling_variable": True}}}
    _agree(_experiment(model=model, events={"drive": {**PULSE, "target_variable": state}}, opening=state))


def test_an_input_given_in_the_call_names_no_state():
    with pytest.raises(ValueError, match="has no place for an input"):
        _experiment().run("pyrates", inputs={"n0/Leaky_op/x": np.ones(STEPS)})


@pytest.mark.parametrize("steps", [13, 20])
def test_a_coarser_sampling_keeps_every_third_state(steps):
    integration = {"duration": steps * STEP}
    fine, coarse = (
        _experiment(integration=integration).run("pyrates", **sampling).integration.data
        for sampling in ({}, {"sampling_step_size": 3 * STEP})
    )
    np.testing.assert_allclose(coarse.time, 3 * STEP * np.arange(1, steps // 3 + 1))
    np.testing.assert_allclose(coarse, fine[2::3], atol=1e-12)


@pytest.mark.parametrize("method", METHODS)
def test_an_equation_that_reads_the_time(method):
    _agree(_experiment(method, "-a*x + c + sin(t)", transient=0.5))


@pytest.mark.parametrize(
    "single",
    [{"rhs": "-a*x + c + b"}, {"rhs": "-a*x + c + b + drive + sin(t)", "events": {"drive": PULSE}, "transient": 0.5}],
    ids=["alone", "under a stimulus and the clock"],
)
def test_a_sweep(single):
    """Each cell of a sweep is the run of the experiment that declares its value."""

    def with_offset(value, **top):
        return _experiment(model={"parameters": {"a": {"value": 1.0}, "b": {"value": value}}}, **single, **top)

    space = {"Leaky.b": {"parameter": "Leaky.b", "domain": {"lo": 0.0, "hi": 1.0, "n": 2}}}
    swept = with_offset(0.0, explorations={"offsets": {"space": space}}).run("pyrates").explorations["offsets"].results
    for cell, value in zip(np.asarray(swept), (0.0, 1.0), strict=True):
        alone = np.asarray(with_offset(value).run("pyrates").integration.data).reshape(STEPS, -1)
        np.testing.assert_allclose(cell.reshape(alone.shape), alone, atol=1e-12)


@pytest.mark.parametrize("delays", DELAYS)
def test_an_output_that_reads_the_network_input(delays):
    """An output is evaluated from what each node receives, by the weights and delays of its connections and its own parameters."""
    model = {"derived_variables": {"flow": {"equation": {"rhs": "a * c + x"}}}, "output": ["x", "flow"]}
    data = _experiment(model=model, steps=DELAYS[delays], transient=0.5).run("pyrates").integration.data
    x, flow = (np.asarray(data.sel(variable=name)).reshape(STEPS, -1) for name in ("x", "flow"))
    longest = int(DELAYS[delays].max())
    arrived = np.zeros((STEPS - longest, 3))
    for i, j in np.argwhere(WEIGHTS):
        sent = longest - int(DELAYS[delays][i, j])
        arrived[:, i] += WEIGHTS[i, j] * np.tanh(x[sent : sent + len(arrived), j])
    np.testing.assert_allclose(flow[longest:], [0.5, 1.0, 2.0] * (0.7 * arrived) + x[longest:], atol=1e-12)
