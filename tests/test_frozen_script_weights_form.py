"""A script frozen while its couplings were delayed runs once the bound network turns out to have no delays.

A kit freezes its backend script with `render`, which reads the delays the network holds at freeze time, and ``tvbo run --rendered`` runs that script on the experiment the run elaborates. When the bound network gives every edge a zero delay (tract lengths that read a reference no run had bound at freeze time), `elaborate()` turns every coupling's `delayed` off, and the run path hands the script its weights in the form the graph it would emit now takes: a BCOO when the network stores them sparse. The script builds a dense length graph, and ``jnp.array`` walked the BCOO element by element (about 1.4 h on a 1000-node connectome) before raising ``setting an array element with a sequence``.

The frozen script stands in for one rendered before the references were bound: it is rendered at a conduction speed fast enough that every delay rounds to zero steps and slow enough that `elaborate()` keeps the couplings delayed, and run on the same network at an infinite conduction speed, whose delays all vanish. The reference renders and runs the fast experiment in one go, on the dense weights the run path hands a delayed graph.
"""

from __future__ import annotations

import copy

import numpy as np
import pytest
from scipy import sparse

pytest.importorskip("tvboptim")

from tvbo import SimulationExperiment

from .test_codegen_style_contract import _lint, _ruff

N = 6
WEIGHTS = sparse.csr_matrix(0.5 * np.roll(np.eye(N), 1, axis=1) + 0.3 * np.roll(np.eye(N), -1, axis=1))
"""A ring with unequal weights each way, stored csr, so the run path hands a graph without delays a BCOO."""
LENGTHS = 40.0 * (WEIGHTS.toarray() > 0)
"""Tract lengths in mm on the ring's edges."""
FAST = 4000.0
"""A conduction speed in mm/ms whose delays (0.01 ms) lie above the zero tolerance of `elaborate()` and round to zero steps of 0.5 ms."""

SPEC = {
    "id": 1,
    "label": "six phase oscillators at an infinite conduction speed",
    "dynamics": {
        "name": "Kuramoto",
        "parameters": {"omega": {"value": 0.0628}},
        "coupling_inputs": {"c": {"name": "c"}},
        "state_variables": {
            "theta": {
                "equation": {"lhs": "Derivative(theta, t)", "rhs": "omega + c"},
                "variable_of_interest": True,
                "coupling_variable": True,
                "distribution": {"name": "Uniform", "domain": {"lo": 0.0, "hi": 6.283185307179586}},
            }
        },
        "output": ["theta"],
    },
    "network": {
        "number_of_nodes": N,
        "parameters": {"conduction_speed": {"name": "conduction_speed", "value": float("inf")}},
        "coupling": {
            "KuramotoCoupling": {
                "delayed": True,
                "parameters": {"a": {"value": 0.2}, "N": {"value": 1.0}},
                "pre_expression": {"rhs": "sin(theta_j - theta_i)"},
                "post_expression": {"rhs": "a * gx / N"},
                "incoming_states": ["theta"],
                "local_states": ["theta"],
            }
        },
    },
    "integration": {"method": "RungeKutta4thOrder", "step_size": 0.5, "duration": 40.0, "transient_time": 0.0},
    "execution": {"random_seed": 0, "precision": "float64"},
}
"""Koller2024's zero-delay control in miniature: a Kuramoto coupling declared delayed on a network whose conduction speed is infinite."""


def _experiment(speed=float("inf"), **fields):
    spec = copy.deepcopy(SPEC) | fields
    spec["network"]["parameters"]["conduction_speed"]["value"] = speed
    exp = SimulationExperiment(**spec)
    exp.network.set_matrix("weight", WEIGHTS)
    exp.network.set_matrix("length", LENGTHS)
    return exp


def test_the_case_is_a_dense_script_handed_a_bcoo_against_a_delayed_reference():
    """The frozen script builds a dense length graph, and the run path hands it a BCOO once the delays vanish."""
    from jax.experimental.sparse import BCOO

    from tvbo.generate.backends.tvboptim.adapter import solver_weights

    assert "DenseLengthGraph(" in _experiment(FAST).render("tvboptim")
    assert isinstance(solver_weights(_experiment().elaborate().network), BCOO)


def test_a_frozen_script_runs_on_a_network_whose_delays_vanish():
    """The script frozen with the couplings delayed runs on the BCOO the run path hands it, and integrates what its delayed twin integrates in one go."""
    frozen = _experiment().run("tvboptim", rendered_code=_experiment(FAST).render("tvboptim"))
    reference = _experiment(FAST).run("tvboptim")
    data, expected = np.asarray(frozen.integration.data), np.asarray(reference.integration.data)
    assert data.shape == expected.shape
    assert np.ptp(expected[-1]) > 1e-3, "the phases must differ for the comparison to mean anything"
    np.testing.assert_allclose(data, expected, rtol=0, atol=1e-9)


def test_a_script_spells_an_infinite_speed_it_integrates():
    """A script whose couplings stay delayed at an infinite conduction speed, as where a sweep writes the tract lengths, names the speed `jnp.inf`; Python prints it `inf`, a name the script does not define."""
    sweep = {"sweep": {"space": {"network.edges.length": {"domain": {"lo": 1.0, "hi": 2.0, "n": 2}}}}}
    code = _experiment(explorations=sweep).render("tvboptim")
    assert "_speed = jnp.inf" in code
    assert "F821" not in _lint(code, _ruff())
