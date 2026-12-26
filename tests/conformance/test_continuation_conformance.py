"""Every continuation backend against normal forms whose diagrams are known in closed form.

The cusp ``x' = h + r x - x^3`` folds at ``h = ±2 (r/3)^(3/2)`` and its equilibrium is stable where ``3 x^2 > r``. The Hopf form ``z' = (m + i) z - |z|^2 z`` leaves its equilibrium at ``m = 0`` for stable cycles of radius ``sqrt(m)`` and period ``2 pi``.
"""

from __future__ import annotations

import os

import numpy as np
import pytest

from tvbo import SimulationExperiment

LONG = "excitatory_population_rate"
"""A state variable with a longer name than the 13 characters AUTO-07p prints of one."""

CUSP = {
    "name": "Cusp",
    "parameters": {"h": {"value": -1.0}, "r": {"value": 1.0}},
    "state_variables": {"x": {"equation": {"rhs": "h + r*x - x**3"}, "initial_value": -1.3247179572447460}},
}
HOPF = {
    "name": "Hopf",
    "parameters": {"growth_of_the_oscillation": {"value": -1.0}},
    "state_variables": {
        LONG: {"equation": {"rhs": f"growth_of_the_oscillation*{LONG} - y - {LONG}*({LONG}**2 + y**2)"}, "initial_value": 0.0},
        "y": {"equation": {"rhs": f"{LONG} + growth_of_the_oscillation*y - y*({LONG}**2 + y**2)"}, "initial_value": 0.0},
    },
}
DECAYING = {
    f"decaying{k}": {"equation": {"rhs": f"{k} - {k + 1}*decaying{k}"}, "initial_value": k / (k + 1)} for k in range(7)
}
"""Seven states that settle at ``k / (k + 1)``, which bring a model past the six states AUTO-07p prints."""

STEPS = {
    "ds": 0.01,
    "ds_min": 1e-4,
    "ds_max": 0.05,
    "max_steps": 400,
    "newton_tol": 1e-9,
    "detect_bifurcation": 3,
    "n_inversion": 12,
}
"""The steps of every run; BifurcationKit locates a special point to within a step halved ``n_inversion`` times."""
BACKENDS = [
    pytest.param("auto-07p", marks=pytest.mark.slow),
    pytest.param("pyrates-bifurcation", marks=[pytest.mark.slow, pytest.mark.backend_pyrates]),
    pytest.param("bifurcationkit", marks=[pytest.mark.slow, pytest.mark.julia, pytest.mark.backend_julia]),
]


def _free(name, lo, hi):
    return {"name": name, "domain": {"lo": lo, "hi": hi}}


def _continue(backend, model, free, branch, tmp_path, monkeypatch):
    """The diagram of *model* in the parameter *free* on *backend*, with one *branch*."""
    if backend == "bifurcationkit":
        pytest.importorskip("juliacall")
    elif not os.environ.get("AUTO_DIR"):
        pytest.skip("AUTO_DIR is not set")
    if backend == "pyrates-bifurcation":
        pytest.importorskip("pycobi")
    monkeypatch.chdir(tmp_path)
    continuation = {"free_parameters": [free], "initial_state": {"method": "given"}, "branches": {"branch": branch}, **STEPS}
    return SimulationExperiment(dynamics=model, continuations={"diagram": continuation}).run(backend).continuations["diagram"]


def _at(branch, label) -> np.ndarray:
    """The parameter at each point of *branch* labelled *label*, as the backend located it."""
    located = branch["sp_param"] if "sp_param" in branch else branch["param"]
    return located.values[branch["specialpoint"].values == label]


@pytest.mark.parametrize("backend", BACKENDS)
def test_the_folds_of_the_cusp_and_the_curve_through_them(backend, tmp_path, monkeypatch):
    folds = {
        "source_point": "fold:1",
        "continuation": {
            "name": "folds",
            "free_parameters": [_free("h", -1.5, 1.5), _free("r", -0.5, 2.0)],
            "bothside": True,
            **STEPS,
        },
    }
    result = _continue(backend, CUSP, _free("h", -1.5, 1.5), folds, tmp_path, monkeypatch)
    h, x = (result.branch[name].values for name in ("param", "x"))
    np.testing.assert_allclose(h + x - x**3, 0, atol=1e-6)
    np.testing.assert_allclose(sorted(_at(result.branch, "fold")), np.array([-2, 2]) / 27**0.5, atol=1e-3)
    away = abs(3 * x**2 - 1) > 1e-3
    np.testing.assert_array_equal(result.branch["stable"].values[away], (3 * x**2 > 1)[away])

    (curve,) = result.codim2_curves
    h, r = (curve.branch[name].values for name in ("param", "param2"))
    np.testing.assert_allclose(h**2, 4 * r**3 / 27, atol=1e-6)
    assert r.min() == pytest.approx(0, abs=0.01) and r.max() == pytest.approx(2, abs=0.01)
    assert h.min() < -1 and h.max() > 1


@pytest.mark.parametrize("backend", BACKENDS)
def test_the_cycles_that_leave_a_hopf_point(backend, tmp_path, monkeypatch):
    free = _free("growth_of_the_oscillation", -1.0, 1.0)
    cycles = {
        "source_point": "hopf:1",
        "discretization": {"mesh_intervals": 30},
        "continuation": {"name": "cycles", "free_parameters": [free], **STEPS, "max_steps": 100},
    }
    model = {**HOPF, "state_variables": {**HOPF["state_variables"], **DECAYING}}
    result = _continue(backend, model, free, cycles, tmp_path, monkeypatch)
    m = result.branch["param"].values
    np.testing.assert_allclose(result.branch[LONG], 0, atol=1e-8)
    np.testing.assert_allclose(result.branch["decaying6"], 6 / 7, atol=1e-8)
    np.testing.assert_allclose(_at(result.branch, "hopf"), 0, atol=1e-3)
    away = abs(m) > 1e-3
    np.testing.assert_array_equal(result.branch["stable"].values[away], (m < 0)[away])

    (orbits,) = result.periodic_orbits
    m = orbits.branch["param"].values
    radius = np.sqrt(m.clip(0))
    np.testing.assert_allclose(orbits.branch[f"max_{LONG}"], radius, atol=5e-3)
    np.testing.assert_allclose(orbits.branch[f"min_{LONG}"], -radius, atol=5e-3)
    np.testing.assert_allclose(orbits.branch["period"], 2 * np.pi, rtol=1e-4)
    assert orbits.branch["stable"].values[m > 1e-2].all() and m.max() == pytest.approx(1, abs=0.05)
    assert orbits.orbit_profiles.shape[0] == orbits.n_steps > 10


@pytest.mark.parametrize("backend", BACKENDS[:2])
def test_a_run_of_more_steps_than_auto_numbers(backend, tmp_path, monkeypatch):
    """AUTO-07p numbers a saved solution in four digits; ``x = r`` is followed to the end of its domain in more steps than those count."""
    model = {
        "name": "Follows",
        "parameters": {"r": {"value": -1.0}},
        "state_variables": {"x": {"equation": {"rhs": "r - x"}, "initial_value": -1.0}},
    }
    fine = {**STEPS, "ds": 1e-4, "ds_min": 1e-5, "ds_max": 1.5e-4, "max_steps": 12000}
    monkeypatch.setitem(globals(), "STEPS", fine)
    branch = _continue(backend, model, _free("r", -1.0, 0.2), {"source_point": "hopf:all"}, tmp_path, monkeypatch).branch
    np.testing.assert_allclose(branch["x"], branch["param"], atol=1e-6)
    assert branch["param"].values.max() == pytest.approx(0.2, abs=1e-3)
    assert branch["stable"].values.all()


@pytest.mark.parametrize("name", ["period", "stable"])
def test_a_state_named_like_a_column_of_the_result_is_refused(name):
    model = {"name": "M", "parameters": {"r": {"value": 0.0}}, "state_variables": {name: {"equation": {"rhs": f"r - {name}"}}}}
    continuation = {"free_parameters": [_free("r", -1, 1)], **STEPS}
    with pytest.raises(ValueError, match=f"'{name}'.*a column of every continuation result"):
        SimulationExperiment(dynamics=model, continuations={"c": continuation}).run("auto-07p")
