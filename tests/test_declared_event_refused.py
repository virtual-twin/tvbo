"""A backend with no stimulus path refuses an event the experiment declares, by name, rather than run the unstimulated model.

A backend has a stimulus path when its record lists `ExperimentEvents`; the continuation backends, which continue an equilibrium where a stimulus has no place, do not. Every backend whose record does not list it refuses through a public path: rendering (`render_code`, which renders through the export registry) where a format renders it, else `run`. An event the dynamics reads by name is refused as well, before it can reach a render as a free symbol. Every backend whose record lists it passes the check; tvboptim, tvb and jax render the stimulus, python and pyrates run it, and tvboptim still runs the event.
"""

from __future__ import annotations

import copy

import numpy as np
import pytest

from tvbo import SimulationExperiment
from tvbo.semantics import refuse_unsupported

from .refusals import lacking, listing, refuses
from .test_initial_state_distribution import ONE_VARIABLE

DRIVE = {
    "event_type": "stimulation",
    "equation": {"rhs": "amp"},
    "parameters": {"amp": {"name": "amp", "value": 1.0}},
    "target_variable": "x",
}


def _driven(rhs="-a * x", event=DRIVE):
    """G240's one-variable recipe as one node, ``dx/dt = rhs``, with *event* declared as ``drive``."""
    spec = copy.deepcopy(ONE_VARIABLE)
    del spec["network"]
    spec["dynamics"]["state_variables"]["x"]["equation"]["rhs"] = rhs
    spec["events"] = {"drive": copy.deepcopy(event)}
    return SimulationExperiment(**spec)


@pytest.mark.parametrize("backend", lacking("ExperimentEvents"))
def test_a_backend_with_no_stimulus_path_refuses_a_declared_event(backend):
    """The refusal names the backend, the capability it lacks and the event, before it reads any model or continuation."""
    refuses(_driven, backend, "ExperimentEvents", "event 'drive'")


@pytest.mark.parametrize("backend", listing("ExperimentEvents"))
def test_a_backend_that_lists_experiment_events_passes_the_check(backend):
    refuse_unsupported(_driven(), backend)


def test_an_event_the_dynamics_reads_by_name_is_refused_at_render():
    """An event the equation names, with no target, is refused when the Julia renders rather than reaching it as a free symbol."""
    referenced = {"event_type": "stimulation", "equation": {"rhs": "sin(t)"}}
    refuses(lambda: _driven(rhs="-a * x + drive", event=referenced), "julia", "ExperimentEvents", "event 'drive'")


@pytest.mark.parametrize("backend", ["tvboptim", "tvb", "jax"])
def test_a_render_that_integrates_a_stimulus_passes(backend):
    """tvboptim, tvb and jax render the declared stimulus."""
    assert _driven().render_code(backend)


@pytest.mark.parametrize("backend", ["python", "pyrates"])
def test_a_run_only_backend_that_integrates_a_stimulus_passes(backend):
    """The run-only python and pyrates, which no format registers, evaluate a stimulus and run."""
    assert _driven().run(backend).integration is not None


def test_tvboptim_still_runs_the_event():
    """The control: ``dx/dt = drive`` with a constant drive of 1 rises on tvboptim, where the unstimulated model would stay at 0."""
    data = _driven(rhs="0 * x").run("tvboptim").integration.data
    final = float(np.asarray(data.sel(variable="x")).ravel()[-1])
    assert final > 0.5, final
