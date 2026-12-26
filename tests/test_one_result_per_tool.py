"""One experiment gives one result whatever tool runs it: the same axes, labels, units, settle and, by the same method, the same numbers (`tvbo.run.results.build`)."""

from __future__ import annotations

import copy

import numpy as np
import pytest

from tvbo import SimulationExperiment

NETWORK = {
    "label": "probe",
    "dynamics": {
        "name": "M",
        "parameters": {"a": {"value": 1.0}},
        "state_variables": {
            "x": {"equation": {"rhs": "-a*x + c"}, "initial_value": 0.5, "coupling_variable": True, "unit": "mV"},
            "y": {"equation": {"rhs": "x - 2*y"}, "initial_value": 0.1},
        },
        "coupling_inputs": {"c": {}},
    },
    "network": {
        "nodes": [{"id": 0, "label": "A"}, {"id": 1, "label": "B"}],
        "edges": [{"source": 0, "target": 1, "directed": True, "parameters": {"weight": {"value": 0.5}}}],
        "coupling": {
            "L": {"pre_expression": {"rhs": "x_j"}, "post_expression": {"rhs": "gx"}, "incoming_states": ["x"]},
        },
    },
    "integration": {"method": "Heun", "step_size": 0.1, "duration": 2.0, "transient_time": 1.0},
}
"""Two labelled nodes joined by one connection, behind a settle."""


def _alone(method="Heun"):
    """The model of `NETWORK` by itself."""
    spec = copy.deepcopy(NETWORK)
    del spec["network"], spec["dynamics"]["coupling_inputs"]
    spec["dynamics"]["state_variables"]["x"]["equation"]["rhs"] = "-a*x"
    spec["integration"]["method"] = method
    return spec


def _tool(backend, *marks, module=None):
    """*backend* under its own marker and *marks*, with the *module* it needs."""
    return pytest.param(backend, module, marks=[getattr(pytest.mark, mark) for mark in marks], id=backend)


def _assert_the_same_result(spec, backend, tolerance=1e-6):
    """*backend* and tvbo's own integrator report the same result of *spec*."""
    ours, theirs = (SimulationExperiment(**copy.deepcopy(spec)).run(tool) for tool in ("python", backend))
    assert theirs.name == ours.name == spec["label"]
    assert theirs.integration.units == ours.integration.units == {"x": "mV"}
    series = ((run.integration, run.integration.transient) for run in (ours, theirs))
    for expected, got in zip(*series, strict=True):
        expected, got = expected.data, got.data
        assert got.dims == expected.dims
        for axis in ("variable", "node"):
            assert got.coords[axis].values.tolist() == expected.coords[axis].values.tolist()
        np.testing.assert_allclose(got.time, expected.time, atol=1e-6)
        np.testing.assert_allclose(got.values, expected.values, atol=tolerance)


@pytest.mark.parametrize(
    "backend, module",
    [
        _tool("tvboptim", "backend_tvboptim", module="tvboptim"),
        _tool("jax", "backend_jax", module="jax"),
        _tool("tvb", "backend_tvb", module="tvb"),
        _tool("pyrates", "backend_pyrates", module="pyrates"),
        _tool("networkdynamics", "julia", "backend_networkdynamics", module="juliacall"),
    ],
)
def test_a_network(backend, module):
    pytest.importorskip(module)
    _assert_the_same_result(NETWORK, backend)


@pytest.mark.parametrize(
    "backend, module, method",
    [
        pytest.param("julia", "juliacall", "Heun", marks=[pytest.mark.julia, pytest.mark.backend_julia_diffeq]),
        pytest.param("modelingtoolkit", "juliacall", "Heun", marks=[pytest.mark.julia, pytest.mark.backend_mtk]),
        pytest.param("neuroml", "pyneuroml", "Euler", marks=pytest.mark.backend_neuroml),
    ],
)
def test_a_model_by_itself(backend, module, method):
    pytest.importorskip(module)
    _assert_the_same_result(_alone(method), backend)
