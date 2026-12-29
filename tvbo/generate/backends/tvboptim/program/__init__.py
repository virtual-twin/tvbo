"""What a tvboptim program is written from: every name its templates lay out, resolved from the experiment.

A topic of the program is one function, which takes by name what it reads of the topics before it (all of them as ``known``) and returns the names it adds.
"""

from __future__ import annotations

import inspect
from types import SimpleNamespace
from typing import Any

from tvbo.generate.backends.tvboptim.program import (
    cells,
    derived,
    fits,
    functions,
    inputs,
    layout,
    model,
    monitors,
    observed,
    parameters,
    posteriors,
    settings,
    sweeps,
    tuning,
    wiring,
)

_TOPICS = (
    layout.printers,
    layout.state_layout,
    settings.solver_settings,
    settings.noise_settings,
    settings.network_settings,
    settings.network_files,
    settings.window_settings,
    settings.execution_settings,
    wiring.wiring,
    wiring.coupling_classes,
    wiring.graph_settings,
    model.dynamics_class,
    inputs.external_inputs,
    inputs.input_classes,
    observed.observations_by_kind,
    observed.analyses_read,
    observed.observations_from_network,
    observed.reductions_and_axes,
    monitors.monitors,
    derived.derived_observations,
    parameters.dynamics_parameters,
    parameters.starting_points,
    parameters.drawn_starts,
    parameters.built_parameters,
    fits.declared_fits,
    fits.operating_point,
    functions.declared_functions,
    functions.objective,
    functions.loss_solve,
    fits.fit_stages,
    posteriors.inference_priors,
    posteriors.population_monte_carlo,
    fits.fitted_delays,
    fits.fit_settings,
    tuning.tunings,
    fits.moves_the_linear_response_follows,
    sweeps.sweeps,
    sweeps.trial_networks,
    cells.cells,
    fits.fits_from_a_front,
    fits.kept_opening,
    fits.fit_from_several_starts,
)
"""The topics of the program, each after those it reads."""


def program_context(**given: Any) -> dict[str, Any]:
    """The names the experiment template reads: *given* and what each topic adds to them."""
    context = dict(given)
    for topic in _TOPICS:
        wanted = inspect.signature(topic).parameters
        added = topic(**{name: SimpleNamespace(**context) if name == "known" else context[name] for name in wanted})
        if given_twice := context.keys() & added.keys():
            raise KeyError(f"{topic.__name__} gives {sorted(given_twice)} again, which an earlier topic gave")
        context |= added
    return context
