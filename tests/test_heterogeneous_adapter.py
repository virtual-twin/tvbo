"""Heterogeneous-network tvboptim adapter (``tvbo.generate.backends.tvboptim.adapter``).

Covers the P1 interoperability path: a network with different dynamics per node is lowered to a tvboptim ``HeterogeneousNetwork`` (nodes partitioned into ``NodeGroup``s, edges collapsed into a ``SignalRoute``) and run in process via ``exp.run("tvboptim")``.

The module runs only where the installed tvboptim ships the engine it exercises; :func:`tests.tvboptim_capabilities.require_heterogeneous_engine` owns that judgement and names in the skip reason whatever is missing, and the names it checks are exactly the ones ``tvbo.generate.backends.tvboptim.adapter`` imports.
"""

import numpy as np
import pytest
import yaml

from .tvboptim_capabilities import require_heterogeneous_engine

pytest.importorskip("jax")
pytest.importorskip("tvboptim")
require_heterogeneous_engine()

from tvbo import Dynamics, Network, SimulationExperiment  # noqa: E402
from tvbo.generate.backends.base import BaseAdapter  # noqa: E402
from tvbo.generate.backends.tvboptim.adapter import (  # noqa: E402
    to_heterogeneous_network,
    to_tvboptim,
)


def test_single_group_equivalence():
    """The heterogeneous engine reproduces the homogeneous engine exactly on a degenerate one-group partition (same model on every node).

    This is the strongest guard: if the segmented pack/route/scatter machinery were subtly wrong it would show up as a nonzero difference here.
    """
    from tvboptim.experimental.network_dynamics import prepare, solve
    from tvboptim.experimental.network_dynamics.coupling import LinearCoupling
    from tvboptim.experimental.network_dynamics.solvers import Heun

    model = Dynamics.from_string(
        "name: Decay\n"
        "parameters: {k: {value: 0.5}}\n"
        "state_variables:\n"
        "  x: {equation: {rhs: '-k*x + c_in'}, initial_value: 0.7}\n"
        "coupling_inputs: {c_in: {}}"
    )
    network = Network(
        **yaml.safe_load(
            """
            label: Homo2
            number_of_nodes: 2
            nodes: [{id: 0, label: A, dynamics: Decay}, {id: 1, label: B, dynamics: Decay}]
            edges:
              - {source: 0, target: 1, parameters: {weight: {value: 0.3}}, source_var: x_out, target_var: c_in, directed: true}
              - {source: 1, target: 0, parameters: {weight: {value: 0.2}}, source_var: x_out, target_var: c_in, directed: true}
            """
        )
    )
    network.dynamics["Decay"] = model
    assert not BaseAdapter(SimulationExperiment(network=network)).is_heterogeneous()  # one dynamics -> homogeneous

    solver = Heun(block_size=100)
    kw = dict(t0=0.0, t1=50.0, dt=0.1)

    net_h = to_tvboptim(
        network,
        dynamics=model.execute("tvboptim"),
        coupling={"c_in": LinearCoupling(incoming_states="x")},
    )
    ys_h = np.asarray(solve(net_h, solver, **kw).ys)

    het = to_heterogeneous_network(network)
    simulate, config = prepare(het, solver, **kw)
    ys_e = np.asarray(simulate(config).ys["Decay"])

    assert ys_h.shape == ys_e.shape
    assert np.max(np.abs(ys_h - ys_e)) < 1e-9


def _hetero_experiment():
    driver = Dynamics.from_string(
        "name: SlowDriver\n"
        "parameters: {a: {value: 0.5}, omega: {value: 0.3}}\n"
        "state_variables:\n"
        "  x: {equation: {rhs: 'a*x - omega*z - x*(x**2 + z**2) + c_in'}, initial_value: 1.0}\n"
        "  z: {equation: {rhs: 'omega*x + a*z - z*(x**2 + z**2)'}, initial_value: 0.0}\n"
        "coupling_inputs: {c_in: {}}"
    )
    fhn = Dynamics.from_string(
        "name: Excitable\n"
        "parameters: {a: {value: 0.7}, b: {value: 0.8}, tau: {value: 12.5}, I_ext: {value: 0.3}}\n"
        "state_variables:\n"
        "  v: {equation: {rhs: 'v - v**3/3 - w + I_ext + c_in'}, initial_value: -1.0}\n"
        "  w: {equation: {rhs: '(v + a - b*w)/tau'}, initial_value: -0.5}\n"
        "coupling_inputs: {c_in: {}}"
    )
    vdp = Dynamics.from_string(
        "name: Relaxation\n"
        "parameters: {mu: {value: 2.0}}\n"
        "state_variables:\n"
        "  x: {equation: {rhs: 'mu*(x - x**3/3 - w) + c_in'}, initial_value: -1.5}\n"
        "  w: {equation: {rhs: 'x/mu'}, initial_value: 0.0}\n"
        "coupling_inputs: {c_in: {}}"
    )
    network = Network(
        **yaml.safe_load(
            """
            label: HeterogeneousModulation
            number_of_nodes: 3
            nodes:
              - {id: 0, label: Driver, dynamics: SlowDriver}
              - {id: 1, label: Excitable, dynamics: Excitable}
              - {id: 2, label: Relaxation, dynamics: Relaxation}
            edges:
              - {source: 0, target: 1, parameters: {weight: {value: 0.8}}, source_var: x_out, target_var: c_in, directed: true}
              - {source: 0, target: 2, parameters: {weight: {value: -0.6}}, source_var: x_out, target_var: c_in, directed: true}
              - {source: 1, target: 2, parameters: {weight: {value: 0.1}}, source_var: v_out, target_var: c_in, directed: true}
              - {source: 2, target: 1, parameters: {weight: {value: 0.1}}, source_var: x_out, target_var: c_in, directed: true}
            """
        )
    )
    network.dynamics["SlowDriver"] = driver
    network.dynamics["Excitable"] = fhn
    network.dynamics["Relaxation"] = vdp
    exp = SimulationExperiment(network=network)
    exp.integration.duration = 300.0
    exp.integration.step_size = 0.1
    return exp


def test_adapter_partitions_and_routes():
    """to_heterogeneous_network builds one group per dynamics and one route."""
    exp = _hetero_experiment()
    assert BaseAdapter(exp).is_heterogeneous()
    het = to_heterogeneous_network(exp.network)
    assert set(het.group_names) == {"SlowDriver", "Excitable", "Relaxation"}
    assert het.group_nodes["SlowDriver"] == (0,)
    assert het.route_names == ("coupling",)
    route = het.routes["coupling"]
    # every group emits; only the two driven nodes receive
    assert set(route.source) == {"SlowDriver", "Excitable", "Relaxation"}
    assert set(route.target) == {"Excitable", "Relaxation"}


def test_heterogeneous_run_regions_and_union():
    """exp.run('tvboptim') integrates the heterogeneous network; per-region / per-variable indexing works and a node holds NaN for variables it lacks."""
    exp = _hetero_experiment()
    res = exp.run("tvboptim")

    assert np.asarray(res.time).shape == (3000,)
    for region, var in [("Driver", "x"), ("Excitable", "v"), ("Relaxation", "x")]:
        d = np.asarray(res.get_region(region).get_state_variable(var).data).squeeze()
        assert d.shape == (3000,)
        assert np.all(np.isfinite(d))

    # union variable axis: the Driver group has no 'v', so its column is NaN
    driver_v = np.asarray(res.get_region("Driver").get_state_variable("v").data)
    assert np.all(np.isnan(driver_v))


def test_heterogeneous_run_cuts_the_declared_settle():
    """`transient_time` is integrated ahead of `duration` in the same scan, on the measurement clock: the settle ends at t = 0 and stays on `.transient`, `.data` opens one step later on the measured window alone, and together they are the trajectory a settle-free run of the same total length integrates."""
    settled = _hetero_experiment()
    settled.integration.duration, settled.integration.transient_time = 200.0, 100.0
    sim = settled.run("tvboptim").integration
    reference = _hetero_experiment().run("tvboptim").integration.data

    assert sim.data.sizes["time"] == 2000 and float(sim.data.time[0]) == pytest.approx(0.1, abs=1e-4)
    assert sim.transient.data.sizes["time"] == 1000 and float(sim.transient.data.time[-1]) == pytest.approx(0.0, abs=1e-4)
    np.testing.assert_allclose(sim.full.values, reference.values, rtol=1e-6, equal_nan=True)


@pytest.mark.parametrize("owner", ["explorations", "optimizations", "algorithms", "inferences"])
def test_heterogeneous_run_refuses_what_it_would_leave_out(owner):
    exp = _hetero_experiment()
    member = {"space": [{"parameter": "Relaxation.mu", "explored_values": [1.0, 2.0]}]} if owner == "explorations" else {}
    setattr(exp, owner, {"rates": member})
    with pytest.raises(NotImplementedError, match=f"runs no {owner} in-process, and .* declares rates"):
        exp.run("tvboptim")


@pytest.mark.parametrize("method", ["Dopri5", "Tsit5"])
def test_heterogeneous_run_integrates_by_an_adaptive_method(method):
    """A network of several models integrates by an adaptive method as by a fourth-order one, group by group, on the declared step grid."""

    def states(method):
        experiment = _hetero_experiment()
        experiment.integration.method, experiment.integration.duration, experiment.integration.step_size = method, 20.0, 0.02
        return experiment.run("tvboptim").integration.data.values

    np.testing.assert_allclose(states(method), states("RungeKutta4thOrder"), atol=1e-5, equal_nan=True)


@pytest.mark.parametrize("method", ["Heun", "Dopri5"])
def test_heterogeneous_run_honours_the_coupling_evaluation(method):
    """The coupling re-evaluated at every stage converges on the solution faster than the one held over the step."""

    def states(method, step, evaluation):
        experiment = _hetero_experiment()
        integration = experiment.integration
        integration.method, integration.duration, integration.step_size = method, 20.0, step
        integration.coupling_evaluation = evaluation
        return experiment.run("tvboptim").integration.data.values[round(1.0 / step) - 1 :: round(1.0 / step)]

    exact = states("RungeKutta4thOrder", 0.02, "per_stage")
    held, staged = (np.nanmax(np.abs(states(method, 0.05, evaluation) - exact)) for evaluation in ("per_step", "per_stage"))
    assert staged < 0.5 * held


def _two_groups(sigmas=None, noise=None):
    """Two nodes on two models that share the state variables ``x`` and ``y``, coupled through ``x`` alone, so a noise on ``y`` never reaches ``x``; *sigmas* sets each state variable's own amplitude on the first model, *noise* the integration's."""
    from tvbo.specify.datamodel import Noise

    fast, slow = (
        Dynamics.from_string(
            f"name: {name}\n"
            "state_variables:\n"
            f"  x: {{equation: {{rhs: '-{rate}*x + c_in'}}, initial_value: 1.0}}\n"
            f"  y: {{equation: {{rhs: '-{rate}*y'}}, initial_value: 0.5}}\n"
            "coupling_inputs: {c_in: {}}"
        )
        for name, rate in (("Fast", 1.0), ("Slow", 0.5))
    )
    for name, sigma in (sigmas or {}).items():
        fast.state_variables[name].noise = Noise(parameters={"sigma": {"value": sigma}})
    network = Network(
        **yaml.safe_load(
            """
            label: TwoGroups
            number_of_nodes: 2
            nodes: [{id: 0, label: A, dynamics: Fast}, {id: 1, label: B, dynamics: Slow}]
            edges:
              - {source: 0, target: 1, parameters: {weight: {value: 0.3}}, source_var: x_out, target_var: c_in, directed: true}
              - {source: 1, target: 0, parameters: {weight: {value: 0.2}}, source_var: x_out, target_var: c_in, directed: true}
            """
        )
    )
    network.dynamics["Fast"], network.dynamics["Slow"] = fast, slow
    exp = SimulationExperiment(network=network)
    exp.integration.duration, exp.integration.step_size = 20.0, 0.1
    exp.integration.noise = noise
    return exp


@pytest.mark.parametrize("targets", [["y"], None], ids=["targets-y", "no-targets"])
def test_an_integration_noise_drives_the_targeted_state_variables_of_every_group(targets):
    """The integration's noise drives in each group the state variables it targets: with ``targets: [y]`` both groups' ``x`` integrates exactly as without noise and ``y`` departs from it; naming no target, both depart."""
    from tvbo.specify.datamodel import Noise

    def run(noise):
        data = _two_groups(noise=noise).run("tvboptim").integration.data
        return {name: np.asarray(data.sel(variable=name)) for name in ("x", "y")}

    quiet = run(None)
    noisy = run(Noise(parameters={"sigma": {"value": 0.05}}, **({} if targets is None else {"targets": targets})))
    departs = {name: not np.allclose(noisy[name], quiet[name], rtol=0.0, atol=1e-12) for name in ("x", "y")}
    assert departs == {"x": targets is None, "y": True}


def test_a_group_driven_at_different_amplitudes_is_refused():
    """The `AdditiveNoise` of a tvboptim group takes one sigma, so a group whose state variables declare different amplitudes is refused, as the codegen templates refuse it, rather than drive both at one of them."""
    with pytest.raises(NotImplementedError, match="NoisePerState, needed by the noise 0.01 on x, 0.02 on y"):
        _two_groups(sigmas={"x": 0.01, "y": 0.02}).run("tvboptim")
