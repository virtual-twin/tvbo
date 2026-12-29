"""An event the experiment declares changes the trajectory or is refused by name; none is dropped.

A stimulus that is an equation of time runs on every backend that integrates (`tvbo.specify.elaboration.stimuli`). Any other event needs a backend whose record lists its capability.
"""

from __future__ import annotations

import copy

import numpy as np
import pytest

from tvbo import SimulationExperiment

from .refusals import lacking, refuses
from .test_initial_state_distribution import ONE_VARIABLE

DRIVE = {
    "event_type": "stimulation",
    "equation": {"rhs": "amp"},
    "parameters": {"amp": {"name": "amp", "value": 1.0}},
    "target_variable": "x",
}
RECORDED = {"event_type": "stimulus", "dataLocation": "recording.npy", "target_variable": "x"}
CROSSING = {
    "event_type": "continuous",
    "condition": {"rhs": "x - 0.5"},
    "condition_states": ["x"],
    "affect": {"rhs": "exp(-tau)"},
    "target_variable": "x",
}
LISTED = {"event_type": "preset_time", "trigger_times": [1.0]}


def _driven(rhs="0 * x", event=DRIVE, **top):
    """G240's one-variable recipe as one node, ``dx/dt = rhs``, with *event* declared as ``drive``."""
    spec = copy.deepcopy(ONE_VARIABLE)
    del spec["network"]
    spec["dynamics"]["state_variables"]["x"]["equation"]["rhs"] = rhs
    return SimulationExperiment(**spec, events={"drive": copy.deepcopy(event)}, **top)


@pytest.mark.parametrize(
    ("event", "capability", "needs"),
    [
        (RECORDED, "Stimuli", "event 'drive', whose signal is no equation of time"),
        (CROSSING, "ExperimentEvents", "event 'drive'"),
        (LISTED, "PresetTimeEvents", "event 'drive'"),
    ],
)
@pytest.mark.parametrize("backend", ["python", "jax", "tvb", "pyrates", "brian2", "julia", "modelingtoolkit"])
def test_an_event_that_is_no_equation_of_time_is_refused(backend, event, capability, needs):
    assert backend in lacking(capability)
    refuses(lambda: _driven(event=event), backend, capability, needs)


@pytest.mark.parametrize("backend", ["bifurcationkit", "pyrates-bifurcation", "numcont"])
def test_a_continuation_refuses_a_stimulus(backend):
    """It continues an equilibrium, where a stimulus has no place."""
    refuses(_driven, backend, "Stimuli", "event 'drive'")


def test_an_event_at_listed_times_is_refused_by_tvboptim():
    refuses(lambda: _driven(event=LISTED), "tvboptim", "PresetTimeEvents", "event 'drive'")


def test_the_stimulation_slot_is_refused_outside_tvb():
    refuses(lambda: _driven(stimulation={"equation": {"rhs": "1.0"}}), "python", "Stimulation", "`stimulation`")


@pytest.mark.backend_tvb
@pytest.mark.parametrize("signal", ["amp", "amp * sin(3 * t)"])
def test_tvb_adds_a_declared_stimulation_to_the_state_at_its_regions(signal):
    """TVB holds its own stimulus over each step, which under Euler is the same signal written into the equation."""
    pytest.importorskip("tvb.simulator")

    def states(rhs, **top):
        spec = copy.deepcopy(ONE_VARIABLE) | top
        spec["dynamics"]["state_variables"]["x"]["equation"]["rhs"] = rhs
        return SimulationExperiment(**spec).run("tvb").integration.data.squeeze("variable")

    drive = {"equation": {"rhs": signal}, "parameters": {"amp": {"value": 1.0}}, "regions": [1]}
    driven, written = states("-a * x", stimulation=drive), states(f"-a * x + {signal.replace('amp', '1.0')}")
    np.testing.assert_allclose(driven.isel(node=1), written.isel(node=1), rtol=1e-6)
    assert np.abs(written.isel(node=1)).max() > 0.05
    assert not driven.isel(node=0).any()


@pytest.mark.parametrize("backend", ["tvboptim", "python", "jax", "tvb", "pyrates"])
def test_a_constant_stimulus_raises_the_state(backend):
    """The control: ``dx/dt = drive`` with a constant drive of 1 rises, where the unstimulated model stays at 0."""
    pytest.importorskip({"tvb": "tvb.simulator", "python": "numpy"}.get(backend, backend))
    assert np.asarray(_driven().run(backend).integration.data).ravel()[-1] > 0.5


def test_a_stimulus_nothing_reads_is_refused():
    unread = {**DRIVE, "target_variable": None}
    with pytest.raises(ValueError, match="'drive' drives nothing"):
        _driven(event=unread).elaborate()


def test_a_weight_per_node_is_needed():
    with pytest.raises(ValueError, match="2 weights and targets 1 node"):
        _driven(event={**DRIVE, "nodes": [0], "weights": [1.0, 2.0]}).elaborate()
