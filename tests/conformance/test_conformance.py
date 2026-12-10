"""Every backend against the hand-computed meaning of each conformance fixture.

A fixture is a recipe of one to three nodes (256 for the stochastic ones) that exercises one concern of the specification, and `conformance_reference` states what it must produce. The backends are those that integrate a rate model on this machine's CPU; Brian2, NeuroML, RateML and the PDE and continuation backends integrate other things. A backend passes a fixture in one of two ways: its result equals the reference, or it refuses the recipe with a `NotImplementedError` or a `ValueError`. Returning other numbers, and failing with any other exception, are defects.

`REFUSES` lists the fixtures a backend is known to refuse. `DEFECTS` lists the known defects, each a strict expected failure, so that the entry has to be removed in the commit that repairs it.
"""

from __future__ import annotations

from pathlib import Path

import conformance_reference as reference
import numpy as np
import pytest

FIXTURES = Path(__file__).parent / "fixtures"

BACKENDS = {
    "python": (pytest.mark.backend_core, None),
    "tvboptim": (pytest.mark.backend_tvboptim, "tvboptim"),
    "jax": (pytest.mark.backend_jax, "jax"),
    "tvb": (pytest.mark.backend_tvb, "tvb.simulator"),
    "pyrates": (pytest.mark.backend_pyrates, "pyrates"),
    "networkdynamics": (pytest.mark.backend_networkdynamics, "juliacall"),
    "modelingtoolkit": (pytest.mark.backend_mtk, "juliacall"),
    "julia": (pytest.mark.backend_julia_diffeq, "juliacall"),
}
NETWORK_FIXTURES = (
    "coupling_linear",
    "coupling_undeclared_states",
    "coupling_local_state",
    "delay",
    "per_node",
    "two_inputs",
    "noise_per_variable",
    "noise_integration",
)

REFUSES = {
    *(("observations", backend) for backend in ("python", "tvb", "pyrates", "networkdynamics", "modelingtoolkit", "julia")),
    *(("stimulus", backend) for backend in ("networkdynamics", "modelingtoolkit", "julia")),
    *((fixture, backend) for fixture in NETWORK_FIXTURES for backend in ("modelingtoolkit", "julia")),
    ("delay", "networkdynamics"),
}

DEFECTS = {
    ("coupling_linear", "python"): "fails with a SyntaxError on a coupling that declares its pre-expression",
    ("coupling_undeclared_states", "python"): "fails with a SyntaxError on a coupling that declares its pre-expression",
    ("coupling_local_state", "python"): "fails with a SyntaxError on a coupling that declares its pre-expression",
    ("delay", "python"): "fails with a SyntaxError on a coupling that declares its pre-expression",
    ("two_inputs", "python"): "fails with a SyntaxError on a coupling that declares its pre-expression",
    ("stimulus", "python"): "integrates without the stimulus and returns the undriven trajectory",
    ("noise_per_variable", "python"): "integrates without the noise and returns the deterministic trajectory",
    ("noise_integration", "python"): "integrates without the noise and returns the deterministic trajectory",
    ("window", "jax"): "ignores transient_time and returns the first duration of the run",
    ("observations", "jax"): "ignores transient_time and returns the first duration of the run",
    ("coupling_local_state", "jax"): "reads the target state x_i from the source node",
    ("delay", "jax"): "integrates a delayed coupling to other values than tvboptim and tvb",
    ("stimulus", "jax"): "fails with a NameError on a stimulus event",
    ("two_inputs", "jax"): "fails with an AttributeError on a second coupling input",
    ("coupling_local_state", "tvb"): "fails with a NameError on a pre-expression that reads the target state",
    ("stimulus", "tvb"): "fails with a NameError on a stimulus event",
    ("two_inputs", "tvb"): "fails with an IndexError on a second coupling input",
    ("window", "pyrates"): "ignores transient_time and returns the states before each step, from the initial one",
    ("solver_heun", "pyrates"): "returns the states before each step and integrates another scheme than Heun",
    ("solver_rk4", "pyrates"): "refuses the spelling rk4, which the schema admits",
    ("coupling_linear", "pyrates"): "ignores per-node initial states and the coupling's expressions",
    ("coupling_undeclared_states", "pyrates"): "ignores per-node initial states and the coupling's expressions",
    ("coupling_local_state", "pyrates"): "ignores per-node initial states and the coupling's expressions",
    ("per_node", "pyrates"): "ignores per-node parameters and initial states",
    ("delay", "pyrates"): "ignores per-node initial states and the coupling's expressions",
    ("stimulus", "pyrates"): "fails with a KeyError on a stimulus event",
    ("two_inputs", "pyrates"): "ignores per-node initial states and the coupling's expressions",
    ("noise_per_variable", "pyrates"): "ignores transient_time and integrates another noise amplitude",
    ("noise_integration", "pyrates"): "ignores transient_time and integrates another noise amplitude",
    ("window", "networkdynamics"): "ignores transient_time and returns the initial state as a first sample",
    ("solver_heun", "networkdynamics"): "returns the initial state as a first sample",
    ("solver_rk4", "networkdynamics"): "returns the initial state as a first sample",
    ("coupling_linear", "networkdynamics"): "returns the initial state as a first sample",
    ("coupling_undeclared_states", "networkdynamics"): "returns the initial state as a first sample",
    ("coupling_local_state", "networkdynamics"): "fails with a JuliaError on a pre-expression that reads the target state",
    ("two_inputs", "networkdynamics"): "returns the initial state as a first sample and feeds the couplings to other inputs",
    ("per_node", "networkdynamics"): "fails with a JuliaError on a network that declares no coupling",
    ("noise_per_variable", "networkdynamics"): "fails with a JuliaError on a network that declares no coupling",
    ("noise_integration", "networkdynamics"): "fails with a JuliaError on a network that declares no coupling",
    ("window", "modelingtoolkit"): "ignores transient_time and returns the initial state as a first sample",
    ("solver_heun", "modelingtoolkit"): "returns the initial state as a first sample",
    ("solver_rk4", "modelingtoolkit"): "returns the initial state as a first sample",
}


def _cases():
    for fixture in sorted(reference.EXPECTED):
        for backend, (mark, module) in BACKENDS.items():
            marks = [mark, pytest.mark.julia] if module == "juliacall" else [mark]
            if (fixture, backend) in DEFECTS:
                marks.append(pytest.mark.xfail(strict=True, reason=DEFECTS[fixture, backend]))
            yield pytest.param(fixture, backend, marks=marks, id=f"{fixture}-{backend}")


def _rows(series, variable: str | None = None) -> np.ndarray:
    """*series* as ``[time, node]``, one state variable of it when *variable* is named."""
    selected = series.sel(variable=variable) if variable is not None else series
    values = np.asarray(selected.data, dtype=float)
    return values.reshape(len(values), -1)


def _assert_series(series, expected: np.ndarray, time: np.ndarray, variable: str | None = None) -> None:
    values = _rows(series, variable)
    assert values.shape == expected.shape
    np.testing.assert_allclose(values, expected, rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(np.asarray(series.time, dtype=float), time, rtol=1e-12)


def _assert_moments(series, expected: reference.ExpectedMoments) -> None:
    """The pooled mean within six standard errors of zero, the pooled variance within 3 % of the stationary one (five standard errors at 256 nodes and 2048 samples)."""
    values = _rows(series, expected.state)
    assert values.shape == (2048, 256)
    assert abs(values.mean() - expected.mean) < 0.012
    assert values.var() == pytest.approx(expected.variance, rel=0.03)


@pytest.mark.parametrize(("fixture", "backend"), list(_cases()))
def test_backend_produces_the_reference_or_refuses(fixture: str, backend: str):
    module = BACKENDS[backend][1]
    if module is not None:
        pytest.importorskip(module)
    from tvbo import SimulationExperiment

    experiment = SimulationExperiment.from_file(str(FIXTURES / f"{fixture}.yaml"))
    if (fixture, backend) in REFUSES:
        with pytest.raises((NotImplementedError, ValueError)):
            experiment.run(backend)
        return
    result = experiment.run(backend).integration
    expected = reference.EXPECTED[fixture]()
    if isinstance(expected, reference.ExpectedMoments):
        _assert_moments(result, expected)
        return
    for variable, values in expected.states.items():
        _assert_series(result, values, expected.time, variable)
    for name, (values, time) in expected.observations.items():
        _assert_series(result.observations[name], values, time)
