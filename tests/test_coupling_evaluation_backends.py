"""Each Python backend integrates the ``coupling_evaluation`` and method a recipe declares, or refuses the declaration by name.

``per_stage`` and ``per_step`` integrate different systems only for a multi-stage method over more than one node (`coupling_evaluation_in_effect`). tvboptim's native solvers honour both and are the reference here: the jax backend re-evaluates an undelayed coupling at each stage's state and must follow tvboptim under either declaration, while TVB and the Python graph runner compute the coupling once per step and refuse ``per_stage``. The graph runner steps each node by the declared method's own update expressions.
"""

import numpy as np
import pytest
import xarray as xr

from tvbo import SimulationExperiment

W = np.array([[0.0, 1.0, 0.0, 4.0], [0.0, 0.0, 2.0, 0.0], [3.0, 0.0, 0.0, 5.0], [0.0, 6.0, 0.0, 0.5]]) / 4.0
"""Source-by-target: ``W[i, j]`` is the weight of the edge ``i → j``."""


def _experiment(method="Heun", evaluation=None, delayed=False, scale=1.0, duration=5.0):
    """Four Generic2dOscillator nodes from the model's initial values, coupled by Linear through `W` times *scale*; every edge declares a length, which the jax backend reads, and a delayed coupling runs at speed 1."""
    edges = [
        {
            "source": i,
            "target": j,
            "directed": True,
            "parameters": {
                "weight": {"name": "weight", "value": float(W[i, j] * scale)},
                "length": {"name": "length", "value": 2.0 if delayed else 0.0},
            },
        }
        for i in range(4)
        for j in range(4)
        if W[i, j]
    ]
    coupling = {
        "Linear": {
            "name": "Linear",
            "iri": "tvbo:Linear",
            "delayed": delayed,
            "parameters": {"a": {"name": "a", "value": 0.3}, "b": {"name": "b", "value": 0.0}},
        }
    }
    network = {
        "number_of_nodes": 4,
        "nodes": [{"id": k} for k in range(4)],
        "edges": edges,
        "coupling": coupling,
        "parameters": {"conduction_speed": {"name": "conduction_speed", "value": 1.0}},
    }
    integration = {"method": method, "step_size": 0.05, "duration": duration}
    if evaluation:
        integration["coupling_evaluation"] = evaluation
    return SimulationExperiment(
        dynamics={"name": "Generic2dOscillator", "iri": "tvbo:Generic2dOscillator"}, network=network, integration=integration
    )


def _states(experiment, backend):
    """*experiment*'s states on *backend* as ``(step, variable, node)``, the k-th row the state after the k-th step."""
    result = experiment.run(format=backend)
    data = next(
        d
        for c in (result, getattr(result, "integration", None))
        for d in (c, getattr(c, "data", None))
        if isinstance(d, xr.DataArray)
    )
    return np.stack([data.sel(variable=v).values.reshape(data.sizes["time"], -1) for v in ("V", "W")], axis=1)


def _gap(a, b):
    n = min(len(a), len(b))
    return float(np.max(np.abs(a[:n] - b[:n])))


def test_tvb_refuses_per_stage_where_it_changes_the_system():
    with pytest.raises(NotImplementedError, match="TVB's simulator computes it once per step"):
        _experiment("Heun", "per_stage").render_code(format="tvb")


def test_tvb_renders_per_stage_where_a_single_stage_makes_it_per_step():
    assert "def define_simulation" in _experiment("Euler", "per_stage").render_code(format="tvb")


@pytest.mark.parametrize(("evaluation", "restaged"), [("per_step", False), ("per_stage", True)])
def test_jax_reevaluates_the_coupling_at_each_stage_under_per_stage(evaluation, restaged):
    code = _experiment("RungeKutta4thOrder", evaluation).render_code(format="jax")

    assert all((f"cX{k} = jax.vmap(cfun" in code) is restaged for k in (1, 2, 3))
    stages = {1: "t + 0.5 * dt", 2: "t + 0.5 * dt", 3: "t + 1.0 * dt"}
    assert all((f"dX{k} = dfun(X{k}, {time}, cX{k}, params_dfun)" in code) is restaged for k, time in stages.items())


def test_jax_refuses_per_stage_over_a_delayed_coupling():
    with pytest.raises(NotImplementedError, match="reads the delayed coupling Linear off its history buffer"):
        _experiment("Heun", "per_stage", delayed=True).render_code(format="jax")


@pytest.mark.backend_jax
@pytest.mark.backend_tvboptim
@pytest.mark.parametrize("method", ["Heun", "RungeKutta4thOrder"])
def test_jax_follows_tvboptim_under_each_coupling_evaluation(method):
    """Both backends start from the model's initial values; the two declarations differ by far more than either pair does."""
    pytest.importorskip("tvboptim")
    runs = {(e, b): _states(_experiment(method, e), b) for e in ("per_step", "per_stage") for b in ("jax", "tvboptim")}

    for evaluation in ("per_step", "per_stage"):
        assert _gap(runs[evaluation, "jax"], runs[evaluation, "tvboptim"]) < 1e-12
    assert _gap(runs["per_step", "jax"], runs["per_stage", "jax"]) > 1e-6


def test_the_graph_runner_refuses_per_stage_and_a_method_with_no_update_expression():
    with pytest.raises(NotImplementedError, match="the Python graph runner computes each node's input once per step"):
        _experiment("Heun", "per_stage", duration=0.2).run(format="python")
    with pytest.raises(NotImplementedError, match="and not by Dopri5"):
        _experiment("Dopri5", duration=0.2).run(format="python")


@pytest.mark.backend_tvboptim
def test_the_graph_runner_steps_by_the_declared_method():
    """Uncoupled, so each node follows its own model and the runner's coupling path is out of the comparison: the runner matches tvboptim step for step under each method and not under another."""
    pytest.importorskip("tvboptim")
    runs = {
        m: (_states(_experiment(m, scale=0.0), "python"), _states(_experiment(m, scale=0.0), "tvboptim"))
        for m in ("Euler", "Heun", "RungeKutta4thOrder")
    }

    for python, tvboptim in runs.values():
        assert _gap(python, tvboptim) < 1e-12
    assert _gap(runs["Heun"][0], runs["Euler"][1]) > 1e-6


@pytest.mark.backend_tvboptim
@pytest.mark.parametrize("delayed", [False, True], ids=["instantaneous", "delayed"])
@pytest.mark.parametrize("method", ["Dopri5", "Tsit5"])
def test_tvboptim_integrates_by_the_adaptive_method_declared(method, delayed):
    """An adaptive method lands on the declared step grid, on the states a fourth-order method of the same coupling evaluation reaches there: over an undelayed coupling both evaluations are honoured, and a delayed one, read from the history of whole steps, is the same under either."""
    adaptive = _states(_experiment(method, "per_stage", delayed), "tvboptim")
    assert adaptive.shape[0] == 100
    assert _gap(adaptive, _states(_experiment("RungeKutta4thOrder", "per_stage", delayed), "tvboptim")) < 1e-7
    held = _gap(adaptive, _states(_experiment(method, "per_step", delayed), "tvboptim"))
    assert held == 0.0 if delayed else held > 1e-6


@pytest.mark.backend_tvboptim
def test_an_adaptive_method_integrates_to_the_tolerances_declared():
    """Over steps of 20 ms the method takes its own substeps: at the default tolerances it reaches the states of a fourth-order run at 0.05 ms, and at declared ones of 1e-2 it departs from them."""

    def states(method, step, **tolerances):
        experiment = _experiment(method, "per_stage", scale=5.0, duration=40.0)
        experiment.integration.step_size = step
        for slot, value in tolerances.items():
            setattr(experiment.integration, slot, value)
        return _states(experiment, "tvboptim")

    reference = states("RungeKutta4thOrder", 0.05)[399::400]
    assert _gap(states("Dopri5", 20.0), reference) < 1e-6
    assert _gap(states("Dopri5", 20.0, abs_tol=1e-2, rel_tol=1e-2), reference) > 1e-3


def _single(rhs, method, step=0.1, duration=10.0, value=1.0, **experiment):
    """One state ``x`` from 1 under *rhs*, whose parameter ``a`` is *value*."""
    dynamics = {
        "name": "Single",
        "parameters": {"a": {"value": value}},
        "state_variables": {"x": {"equation": {"rhs": rhs}, "initial_value": 1.0}},
    }
    return SimulationExperiment(
        dynamics=dynamics, integration={"method": method, "step_size": step, "duration": duration}, **experiment
    )


@pytest.mark.backend_tvboptim
def test_an_adaptive_method_keeps_the_step_at_single_precision():
    """At single precision a step late in a run is as long as the first: 100 000 steps of 0.01 under ``x' = -a * (x - 1) + a * cos(a * t)`` stay on the fourth-order run, where a step taken between two rounded times drifts off it."""
    states = [
        _single("a * cos(a * t)", method, 0.01, 1000.0, 0.01, execution={"precision": "float32"})
        .run("tvboptim")
        .integration.data.values
        for method in ("Dopri5", "RungeKutta4thOrder")
    ]
    assert float(np.max(np.abs(states[0] - states[1]))) < 1e-4


@pytest.mark.backend_tvboptim
@pytest.mark.parametrize("precision", ["float32", "float64"])
@pytest.mark.parametrize("method", ["Dopri5", "Tsit5"])
def test_a_trial_that_overflows_is_shortened(method, precision):
    """A first trial over the whole step of ``x' = a - exp(20 * x)`` overflows; the method shortens it and integrates on, at the default tolerances of either precision, to the rest state ``x = 0``."""
    run = _single("a - exp(20 * x)", method, 1.0, 5.0, execution={"precision": precision}).run("tvboptim")
    assert float(run.integration.data.values[-1].squeeze()) == pytest.approx(0.0, abs=1e-5)


@pytest.mark.backend_tvboptim
def test_a_step_that_fails_returns_nan_and_leaves_the_rest_of_a_sweep():
    """``x' = a * x**2`` leaves every bound at ``t = 1 / a``: the run that reaches it is NaN from there on, and the decaying one beside it is exact."""
    exploration = {"space": {"a": {"explored_values": [-1.0, 5.0]}}, "mode": "product"}
    result = _single("a * x**2", "Dopri5", value=-1.0, explorations={"rate": exploration}).run("tvboptim")
    cells = np.asarray(result.explorations["rate"].results).reshape(2, -1)
    assert cells[0, -1] == pytest.approx(1 / 11, abs=1e-9)
    assert np.isnan(cells[1, -1])


@pytest.mark.backend_tvboptim
def test_an_adaptive_step_differentiates_in_both_modes():
    """Forward and reverse mode through the adaptive step agree on the derivative of ``exp(-a * t)`` by ``a``, so an optimisation, a gradient and a Lyapunov analysis take either."""
    import jax
    import jax.numpy as jnp

    from tvbo.common.precision import enable_x64
    from tvbo.generate.backends.tvboptim.solver_wrappers import adaptive_solver

    solver = adaptive_solver("Dopri5", abs_tol=1e-10, rel_tol=1e-10)()

    def end(rate):
        return solver.step(lambda t, x, a: -a * x, 0.0, jnp.ones((1, 1)), 0.5, rate)[0].sum()

    with enable_x64():
        for derivative in (jax.jacfwd, jax.jacrev):
            assert float(derivative(end)(2.0)) == pytest.approx(-0.5 * np.exp(-1.0), abs=1e-9)
