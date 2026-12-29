"""A parameter declared with `axis: time` is refused by name on every backend that does not list its kind as one it draws at every step; tvboptim still draws a dynamics parameter and a stimulus's one such parameter.

A backend lists what it draws per step among the capabilities of its record: a dynamics parameter (`ParameterStartTime`), the one such parameter of a stimulus that is an equation of time (`ParameterStartStimulusTime`), a coupling parameter (`ParameterStartCouplingTime`) or any other event's (`ParameterStartEventTime`). Every backend whose record does not list the kind refuses through a public path, the render where a format renders it, else the run; every backend whose record lists it passes the check, and the tvboptim control runs.
"""

from __future__ import annotations

import copy

import numpy as np
import pytest

from tvbo import SimulationExperiment
from tvbo.specify.elaboration.features import refuse_unsupported

from .refusals import lacking, listing, per_backend, refuses
from .test_initial_state_distribution import ONE_VARIABLE, SEED
from .test_parameter_start_from_distribution import EDGE

OVER_TIME = "distribution: {name: Uniform, domain: {lo: 0.0, hi: 2.0}, axis: time}"
DRAWN_OVER_TIME = {"name": "Uniform", "domain": {"lo": 0.0, "hi": 2.0}, "axis": "time"}
OVER_TIME_HELD = r" \(a distribution sampled over time\)"
KINDS = {
    "dynamics": ("ParameterStartTime", "parameter 'a' of dynamics 'Leak'" + OVER_TIME_HELD),
    "coupling": ("ParameterStartCouplingTime", "parameter 'w' of coupling 'LinearCoupling'" + OVER_TIME_HELD),
}
"""Each kind of parameter drawn over time: the capability a backend lists to draw it, and what the refusal says needs it."""


def _over_time(kind):
    """The coupled leak of `EDGE`, without its observation, whose dynamics parameter ``a`` or coupling parameter ``w`` (*kind*) is drawn over time."""
    w = "        w: {value: 1.0" + (f", {OVER_TIME}" if kind == "coupling" else "") + "}"
    spec = EDGE.format(parameters=w, pre="x_j * w", seed=SEED).split("observations:")[0]
    if kind == "dynamics":
        spec = spec.replace("a: {value: -0.3}", f"a: {{value: -0.3, {OVER_TIME}}}")
    return SimulationExperiment.from_string(spec)


def _with_event(name, event):
    """G240's one-variable recipe as one node, with *event* declared under *name*."""
    spec = copy.deepcopy(ONE_VARIABLE)
    del spec["network"]
    spec["events"] = {name: event}
    return SimulationExperiment(**spec)


def _drawn(*names):
    """Event parameters *names*, each drawn over time."""
    return {name: {"name": name, "value": 0.0, "distribution": dict(DRAWN_OVER_TIME)} for name in names}


STIMULUS = {"event_type": "stimulation", "equation": {"rhs": "u"}, "parameters": _drawn("u"), "target_variable": "x"}
STATE_TRIGGERED = {
    "event_type": "continuous",
    "condition": {"rhs": "x - 1"},
    "affect": {"rhs": "u"},
    "parameters": _drawn("u"),
    "target_variable": "x",
}
TWO_DRAWS = {"event_type": "stimulation", "equation": {"rhs": "u + v"}, "parameters": _drawn("u", "v"), "target_variable": "x"}


@pytest.mark.parametrize("kind, backend", per_backend(KINDS, lacking))
def test_a_backend_that_draws_no_such_parameter_per_step_refuses_one_drawn_over_time(kind, backend):
    """The refusal names the backend, the capability and the parameter, and the backends that draw it; none draws a coupling parameter."""
    capability, held = KINDS[kind]
    refuses(lambda: _over_time(kind), backend, capability, held)


@pytest.mark.parametrize("kind, backend", per_backend(KINDS, listing))
def test_a_backend_that_draws_the_parameter_per_step_passes_the_check(kind, backend):
    refuse_unsupported(_over_time(kind), backend)


@pytest.mark.parametrize("backend", lacking("ParameterStartStimulusTime"))
def test_a_stimulus_parameter_drawn_over_time_is_refused_where_no_step_draws_it(backend):
    """A stimulus's one parameter drawn over time is refused by name on every backend that evaluates a stimulus at its parameters' values or has no stimulus path."""
    refuses(lambda: _with_event("u", STIMULUS), backend, "ParameterStartStimulusTime", "parameter 'u' of event 'u'")


@pytest.mark.parametrize("backend", lacking("ParameterStartEventTime"))
@pytest.mark.parametrize(
    "name, event, held",
    [
        ("trigger", STATE_TRIGGERED, "parameter 'u' of event 'trigger'"),
        ("s", TWO_DRAWS, r"parameter 'u' of event 's' \(a distribution sampled over time\); parameter 'v' of event 's'"),
    ],
    ids=["state-triggered", "two-on-one-event"],
)
def test_an_event_parameter_no_step_draws_is_refused(backend, name, event, held):
    """Only the one parameter drawn over time of a stimulus that is an equation of time is drawn per step: a state-triggered event's is refused, and so are both of two on one event, since which one was drawn would rest on declaration order."""
    refuses(lambda: _with_event(name, event), backend, "ParameterStartEventTime", held)


@pytest.mark.parametrize("backend", listing("ParameterStartStimulusTime"))
def test_a_backend_that_draws_the_stimulus_parameter_per_step_passes_the_check(backend):
    """The control for events: the check passes the stimulus parameter a backend lists as drawn per step."""
    refuse_unsupported(_with_event("u", STIMULUS), backend)


def test_tvboptim_still_draws_a_dynamics_parameter_at_every_step():
    """The control: on tvboptim ``dx/dt = a`` under Euler advances by the step size times that step's draw of ``a``, so the rates vary from step to step and stay within the declared bounds."""
    spec = copy.deepcopy(ONE_VARIABLE)
    del spec["network"]
    spec["dynamics"]["state_variables"]["x"]["equation"]["rhs"] = "a"
    spec["dynamics"]["parameters"]["a"]["distribution"] = dict(DRAWN_OVER_TIME)
    data = SimulationExperiment(**spec).run("tvboptim").integration.data
    rates = np.diff(np.asarray(data.sel(variable="x")).ravel()) / spec["integration"]["step_size"]
    assert np.all((rates > -1e-9) & (rates < 2.0 + 1e-9)), rates
    assert np.unique(rates.round(9)).size > 1, rates
