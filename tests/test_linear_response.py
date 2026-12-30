"""Regression tests for ``tvbo.specify.elaboration.linear_response`` and its codegen partials.

The linear-response path builds the network Jacobian ``A`` from a model's dfun metadata and solves the Lyapunov equation ``A P + P A^T + Q = 0`` for the stationary covariance.
Two things about that are metadata-driven and were not, until these tests, pinned:

* ``Q`` must come from the noise each state variable DECLARES. A model whose noise enters two of six equations — synaptic gating plus a haemodynamic cascade that is *driven*, not forced — gets noise injected into its haemodynamics under a uniform ``Q``.
* the covariance that comes out must be of the DECLARED observable, which may be a derived variable at the end of an observation cascade (a BOLD signal), not only the first state block.

Both are checked against a NumPy/scipy reference, and the pre-existing uniform-``Q``, first-state-block behaviour is pinned so it cannot drift.
"""

from __future__ import annotations

import numpy as np
import pytest

from tvbo import Dynamics
from tvbo.specify.elaboration.linear_response import (
    _coupling_source,
    core_variables,
    linear_response_context,
    network_jacobian,
    noise_terms,
    observable_terms,
)

pytestmark = pytest.mark.usefixtures("jax_float64")

_SPEC = """
name: LRProbe
output: [x]
parameters:
  a: {value: 1.7}
  b: {value: 0.9}
  k: {value: 2.5}
  m: {value: -0.4}
coupling_inputs:
  c_glob: {}
derived_variables:
  drive: {equation: {rhs: "m * x"}}
  obs: {equation: {rhs: "k * y + drive"}}
state_variables:
  x:
    equation: {rhs: "-a * x + c_glob"}
    initial_value: 0.0
    coupling_variable: true
    noise:
      additive: true
      parameters: {sigma: {value: 0.02}}
  y:
    equation: {rhs: "b * (x - y)"}
    initial_value: 0.0
number_of_modes: 1
"""


def _model(spec=_SPEC):
    from tvbo.specify.sources.yaml_loader import load_as_dict

    return Dynamics(**load_as_dict(spec))


def _weights():
    return np.array([[0.0, 0.3, 0.1], [0.3, 0.0, 0.2], [0.1, 0.2, 0.0]])


def _render(defname, **kwargs):
    from tvbo.common import templates

    return templates.lookup.get_template("_linear_response.py.mako").get_def(defname).render(**kwargs)


def test_noise_terms_reads_the_declared_per_state_amplitudes():
    assert noise_terms(_model()) == [0.02, 0.0]


def test_noise_terms_is_none_when_no_state_declares_noise():
    spec = _SPEC.replace(
        """    noise:
      additive: true
      parameters: {sigma: {value: 0.02}}
""",
        "",
    )
    assert noise_terms(_model(spec)) is None


def test_observable_terms_unfolds_a_derived_variable_chain():
    """``obs = k*y + drive`` with ``drive = m*x`` differentiates to ``[m, k]``."""
    terms = observable_terms(_model(), "obs")
    assert [str(e) for e in terms["Hloc"]] == ["m", "k"]
    assert terms["Hcpl"].shape == (1, 1) and terms["Hcpl"][0, 0] == 0


def test_observable_terms_accepts_a_state_variable():
    terms = observable_terms(_model(), "y")
    assert [float(e) for e in terms["Hloc"]] == [0.0, 1.0]


def test_observable_terms_rejects_an_undeclared_name():
    with pytest.raises(KeyError):
        observable_terms(_model(), "not_a_variable")


def test_one_value_of_a_parameter_that_may_differ_per_node_holds_for_every_node():
    """A parameter declared ``heterogeneous`` and given one number is that number at each node, as in the simulation, and gives the Jacobian the same number spelled out per node gives."""
    model = _model()
    name = next(iter(model.parameters))
    model.parameters[name].heterogeneous = True
    _, shared, _, params = _exec_rendered(model, 0.02, None)
    _, spelled, _, _ = _exec_rendered(model, 0.02, None, **{name: np.full(3, params[name])})
    np.testing.assert_array_equal(shared, spelled)


def _exec_rendered(model, sigma, obs_name, **per_node):
    """Render and execute the partials, returning the covariance function's value."""
    jax = pytest.importorskip("jax")
    jnp = jax.numpy

    ctx = linear_response_context(model)
    W = _weights()
    fp = np.zeros((ctx["n_sv"], W.shape[0]))
    params = {p.name: p.value for p in model.parameters.values()} | per_node

    src = _render("lr_vf", ctx=ctx) + _render("lr_jacobian", ctx=ctx)
    if obs_name is not None:
        src += _render("lr_observable", ctx=ctx, name="_H_t", terms=observable_terms(model, obs_name))
    src += _render(
        "lr_covariance", ctx=ctx, name="_cov_t", sigma=sigma, return_="covariance", obs_fn="_H_t" if obs_name else None
    )

    import types as _types

    ns = {
        "jnp": jnp,
        "jax": jax,
        "_lr_fp": jnp.asarray(fp),
        "_lr_weights": jnp.asarray(W),
        "_lr_params": _types.SimpleNamespace(**params),
    }
    exec(compile(src, "<lr>", "exec"), ns)
    A = np.asarray(ns["_lr_jacobian"](jnp.asarray(fp), jnp.asarray(W), ns["_lr_params"]))
    return np.asarray(ns["_cov_t"](A)), A, ctx, params


def test_covariance_through_a_declared_observation_cascade():
    """``H Sigma H^T`` with a per-state ``Q``, against a scipy Lyapunov solve.

    The symbolic Jacobian is checked against a finite difference elsewhere; here the NumPy oracle assembles the same ``A``, so the test isolates ``Q`` and ``H``.
    """
    scipy_linalg = pytest.importorskip("scipy.linalg")
    model = _model()
    P, A, ctx, params = _exec_rendered(model, sigma=None, obs_name="obs")

    N = _weights().shape[0]
    A_ref = network_jacobian(model, _weights(), np.zeros((2, N)), params)
    assert np.allclose(A, A_ref, atol=1e-12)

    Q = np.diag(np.concatenate([np.full(N, s**2) for s in ctx["noise"]]))
    sigma_full = scipy_linalg.solve_continuous_lyapunov(A_ref, -Q)
    H = np.hstack([params["m"] * np.eye(N), params["k"] * np.eye(N)])
    assert np.allclose(P, H @ sigma_full @ H.T, rtol=1e-9, atol=1e-14)


def test_declared_noise_does_not_leak_into_an_unforced_state():
    """A state variable that declares no noise contributes no ``Q`` of its own.

    Under the uniform ``Q`` this test would fail: the unforced second state would be driven at the same amplitude as the first, inflating the observable's variance.
    """
    scipy_linalg = pytest.importorskip("scipy.linalg")
    model = _model()
    P_declared, A, ctx, params = _exec_rendered(model, sigma=None, obs_name="obs")

    N = _weights().shape[0]
    Q_uniform = (0.02**2) * np.eye(2 * N)
    H = np.hstack([params["m"] * np.eye(N), params["k"] * np.eye(N)])
    P_uniform = H @ scipy_linalg.solve_continuous_lyapunov(A, -Q_uniform) @ H.T
    assert not np.allclose(P_declared, P_uniform, rtol=1e-3)
    assert np.all(np.diag(P_declared) < np.diag(P_uniform))


def test_uniform_sigma_still_returns_the_first_state_block():
    """The pre-existing contract: an explicit ``sigma`` means a uniform Q, first block out."""
    scipy_linalg = pytest.importorskip("scipy.linalg")
    model = _model()
    P, A, _, _ = _exec_rendered(model, sigma=0.02, obs_name=None)

    N = _weights().shape[0]
    Q = (0.02**2) * np.eye(2 * N)
    assert P.shape == (N, N)
    assert np.allclose(P, scipy_linalg.solve_continuous_lyapunov(A, -Q)[:N, :N], rtol=1e-9, atol=1e-14)


@pytest.mark.parametrize("dt,expected", [(1.0, 0.1), (0.1, 0.1), (0.001, 0.001), (None, 0.1)])
def test_settle_step_never_exceeds_the_recipes_own_integration_step(dt, expected):
    """A settle step is in MODEL time units, so a fixed one is right for only one time unit.

    0.1 is a tenth of a millisecond for a millisecond model and a hundred milliseconds for a second-based one — past the stability boundary of a 10 ms inhibitory time constant, which makes the operating point diverge rather than settle. Capping at the recipe's own step leaves every millisecond-unit recipe exactly where it was.
    """
    from tvbo.generate.backends.tvboptim.analyses import _lr_analysis_spec

    spec = _lr_analysis_spec({}, _model(), {}, None, 1.0, dt)
    assert spec["settle_dt"] == expected


def test_the_network_input_reads_the_state_it_names_at_the_source():
    states = {name: {"equation": {"rhs": rhs}, "coupling_variable": True} for name, rhs in (("x", "-x + c"), ("y", "-y"))}
    model = Dynamics(name="Named", state_variables=states, coupling_inputs={"c": {"state": "y"}})
    assert _coupling_source(model) == "y"


def _settled(rate, x0, n_settle=200000):
    """The fixed point the emitted settle finds for one node of ``dx/dt = rate(x)``, and the steps it took."""
    import types as _types

    jax = pytest.importorskip("jax")
    jnp = jax.numpy
    steps = []
    body = _render("lr_fixed_point", out="_fp", p="None", vf="_vf", jac="_jac", dt=0.1, n_settle=n_settle, n_newton=8)
    lax = _types.SimpleNamespace(**{name: getattr(jax.lax, name) for name in ("scan", "fori_loop")})
    lax.while_loop = lambda *args: steps.append(out := jax.lax.while_loop(*args)) or out
    ns = {
        "jnp": jnp,
        "jax": _types.SimpleNamespace(lax=lax),
        "_lr_x0": jnp.array([[x0]]),
        "_lr_weights": None,
        "_vf": lambda x, _w, _p: rate(x),
        "_jac": lambda x, _w, _p: jax.vmap(jax.grad(rate))(x[0])[None],
    }
    exec(compile(body, "<settle>", "exec"), ns)
    return float(ns["_fp"][0, 0]), int(steps[-1][1])


def test_the_settle_ends_once_the_state_is_at_rest():
    fixed_point, steps = _settled(lambda x: 3.0 - x, x0=0.0)
    assert fixed_point == pytest.approx(3.0, abs=1e-12)
    assert steps == 1000


def test_a_state_that_only_slows_down_is_not_taken_for_a_fixed_point():
    """Next to a fold that has just vanished the state all but stops at 0 for thousands of steps, then moves on to the one fixed point there is, near 10."""
    fixed_point, steps = _settled(lambda x: 1e-6 + x**2 - 0.1 * x**3, x0=-1.0)
    assert fixed_point == pytest.approx(10.0, abs=1e-4)
    assert 30000 < steps < 200000


def test_the_settle_takes_its_full_length_where_nothing_comes_to_rest():
    _, steps = _settled(lambda x: 1.0 + 0.0 * x, x0=0.0, n_settle=5000)
    assert steps == 5000


def test_a_state_next_to_an_unstable_fixed_point_settles_on_until_it_has_left_it():
    """The state opens a billionth away from the unstable fixed point 0, which it leaves at the rate 0.01, for the stable one at 1."""
    fixed_point, steps = _settled(lambda x: 0.01 * (x - x**3), x0=1e-9)
    assert fixed_point == pytest.approx(1.0, abs=1e-9)
    assert steps > 1000


@pytest.mark.parametrize(
    ("rhs", "constraint", "core"),
    [
        (["c - x", "x - y", "y - z"], None, [0]),
        (["c - x - y", "x - y", "y - z"], None, [0, 1]),
        (["c - x - z", "x - y", "y - z"], None, [0, 1, 2]),
        (["-x", "c - y", "y - z"], None, [0]),
        (["Piecewise((c - x, y > 1), (-x, True))", "x - y", "y - z"], None, [0, 1]),
        (["c - x", "x - y", "y - z"], "c + y", [0, 1]),
    ],
    ids=["cascade", "two-state core", "loop", "coupling drives", "threshold feeds back", "constrained"],
)
def test_the_core_holds_the_variables_the_operating_point_depends_on(rhs, constraint, core):
    import sympy as sp

    states, coupling = sp.symbols("x y z"), sp.symbols("c")
    constraint = None if constraint is None else sp.sympify(constraint)
    assert core_variables(sp.sympify(rhs), states, [coupling], 0, constraint) == core


def _observations(state_variables, observations, weights, target=None, **dynamics):
    """The linear-response observations of a model whose state `x` couples the nodes linearly through `weights`, given as name to (analysis type, settings). `target` holds the derived variable `current` there by tuning the parameter `J`."""
    pytest.importorskip("tvboptim")
    from tvbo import SimulationExperiment

    state_variables["x"]["coupling_variable"] = True
    algorithm = {
        "objective": {"type": "activity_target", "target_variable": "current", "target_value": target},
        "update_rules": [{"name": "step", "target_parameter": {"name": "J"}, "equation": {"rhs": "J"}}],
        "n_iterations": 1,
        "simulation_period": 0.5,
    }
    experiment = SimulationExperiment(
        label="Linear response of a small network",
        dynamics={"name": "Small", "coupling_inputs": {"c_glob": {}}, "state_variables": state_variables, **dynamics},
        network={
            "number_of_nodes": len(weights),
            "edges": [
                {
                    "source": int(j),
                    "target": int(i),
                    "directed": True,
                    "parameters": {"weight": {"value": float(weights[i][j])}},
                }
                for i, j in zip(*np.nonzero(weights), strict=True)
            ],
            "coupling": {"c_glob": {"iri": "tvbo:coupling_functions/Linear", "delayed": False, "incoming_states": ["x"]}},
        },
        integration={"method": "Heun", "step_size": 0.05, "duration": 0.5},
        observations={
            name: {
                "analysis": {"type": kind, "parameters": {setting: {"value": value} for setting, value in settings.items()}}
            }
            for name, (kind, settings) in observations.items()
        },
        **({} if target is None else {"algorithms": {"tune": algorithm}}),
    )
    return experiment.run("tvboptim", mode="simulation").integration.observations


def _noise(sigma):
    return {"additive": True, "parameters": {"sigma": {"value": sigma}}}


_PER_SECOND = 1000.0
"""The models here run in milliseconds, and the linear response is per second."""


@pytest.mark.parametrize(
    ("constrained", "start"), [(False, 0.0), (True, 0.0), (True, 40.0)], ids=["free", "constrained", "constrained from afar"]
)
def test_a_driven_cascade_solved_after_its_core_equals_the_whole_system(constrained, start):
    """Fixed point, tuned parameter, linearisation and Lyapunov solution against scipy on all twelve states at once, wherever the tuned parameter starts. `f` and `v` read the core states `x` and `u` and feed neither, and are declared around them, so the solution must return to the declared order."""
    optimize, linalg = pytest.importorskip("scipy.optimize"), pytest.importorskip("scipy.linalg")
    weights, target = _weights(), 0.7

    def current(z):
        _, x, _, u, j = z.reshape(5, 3)
        return 1.0 + 0.8 * x + 0.6 * weights @ x - j * u

    def rates(z):
        f, x, v, u, _ = z.reshape(5, 3)
        return np.stack([x - f**3, -x + 0.9 * np.tanh(current(z)), 2 * f - v - 0.5 * f * v, 3 * (0.2 + x - u)]).ravel()

    def signal(z):
        f, _, v, _, _ = z.reshape(5, 3)
        return 2 * v - f * v

    def residual(z):
        return np.concatenate([rates(z), current(z) - target if constrained else z.reshape(5, 3)[4]])

    def slope(function, z, h=1e-6):
        return np.stack([(function(z + h * e) - function(z - h * e)) / (2 * h) for e in np.eye(z.size)[:12]], axis=1)

    fixed = optimize.fsolve(residual, np.full(15, 0.7), xtol=1e-14)
    noise = np.diag(np.repeat([0.0, 0.02**2, 0.0, 0.0], 3))
    readout = slope(signal, fixed)
    expected = readout @ linalg.solve_continuous_lyapunov(slope(rates, fixed), -noise) @ readout.T
    computed = _observations(
        {
            "f": {"equation": {"rhs": "x - f**3"}, "initial_value": 1.0},
            "x": {"equation": {"rhs": "-x + 0.9 * tanh(current)"}, "initial_value": 0.5, "noise": _noise(0.02)},
            "v": {"equation": {"rhs": "2.0 * f - v - 0.5 * f * v"}, "initial_value": 0.5},
            "u": {"equation": {"rhs": "3.0 * (0.2 + x - u)"}, "initial_value": 0.5},
        },
        {"covariance": ("covariance", {"observable": "signal"})},
        weights,
        target if constrained else None,
        parameters={
            "w": {"value": 0.8},
            "g": {"value": 0.6},
            "J": {"value": start, "heterogeneous": True, "shape": "(n_nodes,)"},
        },
        derived_variables={
            "current": {"equation": {"rhs": "1.0 + w * x + g * c_glob - J * u"}},
            "signal": {"equation": {"rhs": "2.0 * v - f * v"}},
        },
    ).covariance
    np.testing.assert_allclose(np.asarray(computed) * _PER_SECOND, expected, rtol=1e-6)


def test_a_constrained_point_lies_where_the_declared_state_flows_to():
    """Under the constraint `x` has the stable states -1 and 1 and starts on the side of 1; with the parameter at its declared start it would flow to the other one. The observable is flat at -1 and has slope 2 at 1."""
    covariance = _observations(
        {
            "x": {"equation": {"rhs": "x - x**3 + current"}, "initial_value": 0.4, "noise": _noise(0.02)},
            "u": {"equation": {"rhs": "1.0 - u + 0.0 * c_glob"}, "initial_value": 0.5},
        },
        {"covariance": ("covariance", {"observable": "side"})},
        np.ones((2, 2)) - np.eye(2),
        0.0,
        parameters={"J": {"value": 3.0, "heterogeneous": True, "shape": "(n_nodes,)"}},
        derived_variables={
            "current": {"equation": {"rhs": "1.0 - J * u"}},
            "side": {"equation": {"rhs": "x + 0.5 * x**2"}},
        },
    ).covariance
    np.testing.assert_allclose(np.asarray(covariance) * _PER_SECOND, 0.02**2 * np.eye(2), atol=1e-10)


def test_a_driven_state_next_to_an_unstable_fixed_point_leaves_it():
    """The driven `b` starts beside its unstable fixed point 0 and flows to 1, where it decays at the rate 0.02."""
    covariance = _observations(
        {
            "x": {"equation": {"rhs": "-x + 0.1 * c_glob"}, "initial_value": 0.1},
            "b": {"equation": {"rhs": "0.01 * (b - b**3) + x"}, "initial_value": 0.01, "noise": _noise(0.02)},
        },
        {"covariance": ("covariance", {"observable": "b"})},
        np.ones((2, 2)) - np.eye(2),
    ).covariance
    np.testing.assert_allclose(np.asarray(covariance) * _PER_SECOND, 0.02**2 / 0.04 * np.eye(2), rtol=1e-6, atol=1e-10)


@pytest.mark.parametrize("strength", [0.1, -0.1], ids=["in phase", "travelling"])
def test_the_leading_mode_its_frequency_and_a_linear_spectrum(strength):
    """A ring of three damped oscillators. A positive coupling feeds the uniform mode most; a negative one damps it, and the mode that decays slowest then travels around the ring, with the same amplitude everywhere and a third of a cycle between neighbours."""
    weights = np.array([[0.0, 0.7, 0.3], [0.3, 0.0, 0.7], [0.7, 0.3, 0.0]])
    observations = _observations(
        {
            "x": {"equation": {"rhs": "-a * x - w * y + k * c_glob"}, "initial_value": 0.1, "noise": _noise(0.02)},
            "y": {"equation": {"rhs": "w * x - a * y"}, "initial_value": 0.0},
        },
        {
            "growth_rate": ("stability", {}),
            "frequency": ("stability", {"return": "frequency"}),
            "pattern": ("stability", {"return": "mode"}),
            "amplitude": ("stability", {"return": "amplitude"}),
            "spectrum": ("psd", {"sigma": 0.02, "f_lo": 1.0, "f_hi": 9.0, "n_freq": 5, "spacing": "linear"}),
        },
        weights,
        parameters={"a": {"value": 0.2}, "w": {"value": 0.08}, "k": {"value": strength}},
    )
    jacobian = np.block([[-0.2 * np.eye(3) + strength * weights, -0.08 * np.eye(3)], [0.08 * np.eye(3), -0.2 * np.eye(3)]])
    rates = np.linalg.eigvals(jacobian * _PER_SECOND)
    leading = rates[np.argmax(rates.real)]
    assert float(observations.growth_rate) == pytest.approx(leading.real)
    assert float(observations.frequency) == pytest.approx(abs(leading.imag) / (2 * np.pi), abs=1e-9)
    np.testing.assert_allclose(np.asarray(observations.amplitude), np.ones(3), atol=1e-9)
    in_phase = np.ones(3) if strength > 0 else [-0.5, -0.5, 1.0]
    np.testing.assert_allclose(np.sort(np.asarray(observations.pattern)), in_phase, atol=1e-9)
    response = [np.linalg.inv(2j * np.pi * f * np.eye(6) - jacobian * _PER_SECOND)[:3] for f in (1.0, 3.0, 5.0, 7.0, 9.0)]
    np.testing.assert_allclose(
        np.asarray(observations.spectrum), [0.02**2 * (np.abs(r) ** 2).sum(1) for r in response], rtol=1e-9
    )


def test_a_leading_mode_below_the_core_is_seen_through_an_observable_of_it():
    """The slowest mode sits in the driven `f` of the second node, whose input is weakest, and `x` takes no part in it."""
    observations = _observations(
        {
            "x": {"equation": {"rhs": "1.0 - x"}, "initial_value": 0.1},
            "f": {"equation": {"rhs": "x - 0.01 * c_glob * f"}, "initial_value": 0.1},
        },
        {"core": ("stability", {"return": "mode"}), "cascade": ("stability", {"return": "mode", "observable": "f"})},
        np.array([[0.0, 1.0, 1.0], [1.0, 0.0, 0.0], [2.0, 1.0, 0.0]]),
    )
    np.testing.assert_array_equal(np.asarray(observations.core), np.zeros(3))
    np.testing.assert_allclose(np.asarray(observations.cascade), [0.0, 1.0, 0.0], atol=1e-9)


@pytest.mark.parametrize(("kind", "setting"), [("stability", "return"), ("psd", "spacing")])
def test_a_setting_an_analysis_cannot_take_is_refused(kind, setting):
    import types as _types

    from tvbo.generate.backends.tvboptim.analyses import _lr_analysis_spec

    analysis = _types.SimpleNamespace(type=kind, parameters={setting: "nonsense"})
    with pytest.raises(ValueError, match=f"'probe'.*{setting}: nonsense"):
        _lr_analysis_spec({"probe": _types.SimpleNamespace(analysis=analysis)}, _model(), {}, None, 1.0, 0.1)


def test_a_cascade_whose_stages_decay_at_one_rate_has_its_covariance():
    """Two equal rates in a chain leave the driven block with a single eigenvector."""
    linalg, weights = pytest.importorskip("scipy.linalg"), _weights()
    computed = _observations(
        {
            "x": {"equation": {"rhs": "-x + 0.3 * c_glob"}, "initial_value": 0.1, "noise": _noise(0.02)},
            "p": {"equation": {"rhs": "x - 0.5 * p"}, "initial_value": 0.1},
            "q": {"equation": {"rhs": "p - 0.5 * q"}, "initial_value": 0.1},
        },
        {"covariance": ("covariance", {"observable": "q"})},
        weights,
    ).covariance
    one, none = np.eye(3), np.zeros((3, 3))
    jacobian = np.block([[0.3 * weights - one, none, none], [one, -0.5 * one, none], [none, one, -0.5 * one]])
    expected = linalg.solve_continuous_lyapunov(jacobian, -np.diag(np.repeat([0.02**2, 0.0, 0.0], 3)))[6:, 6:]
    np.testing.assert_allclose(np.asarray(computed) * _PER_SECOND, expected, rtol=1e-9)


def test_a_driven_state_settles_where_the_core_pushes_it_on_its_way():
    """`b` has two stable states and opens on the side of the lower one; `x`, decaying from 5 to 0, carries it to the upper one before it rests."""
    covariance = _observations(
        {
            "x": {"equation": {"rhs": "-x + 0.1 * c_glob"}, "initial_value": 5.0},
            "b": {"equation": {"rhs": "b - b**3 + 0.1 + x"}, "initial_value": -0.5, "noise": _noise(0.02)},
        },
        {"covariance": ("covariance", {"observable": "b"})},
        np.ones((2, 2)) - np.eye(2),
    ).covariance
    upper = np.roots([-1.0, 0.0, 1.0, 0.1]).real.max()
    np.testing.assert_allclose(
        np.asarray(covariance) * _PER_SECOND, 0.02**2 / (2 * (3 * upper**2 - 1)) * np.eye(2), rtol=1e-6, atol=1e-10
    )
