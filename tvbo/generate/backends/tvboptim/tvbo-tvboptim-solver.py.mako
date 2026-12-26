# -*- coding: utf-8 -*-
<%doc>
TVB-Optim Solver/Integration Template
=====================================

Generates solver configuration for tvboptim.experimental.network_dynamics.

This template generates a `get_solver()` function that returns a properly configured
solver instance. If state variables have bounds, the solver is wrapped in BoundedSolver.

Context Variables:
- experiment: SimulationExperiment instance (optional, provides model + integration)
- integration: Integration instance (required if no experiment)
- model: Dynamics instance (optional, provides state variable bounds)

Output:
- Solver imports
- get_solver() function
- Module-level solver constant
</%doc>
<%namespace name="events" file="/model-events.mako"/>\
<%
import jax.numpy as jnp

from tvbo.generate.backends.tvboptim.adapter import solver_source
from tvbo.specify.elaboration.events import post_step_resets

# Get integration and model from context
if 'experiment' in context.keys():
    integration = experiment.integration
    model = experiment.dynamics
else:
    integration = context.get('integration')
    model = context.get('model', None)

from tvbo.specify.elaboration.integration import integration_method
method = integration_method(integration.method if integration and integration.method else 'euler')
solver_import, solver_class = solver_source(method, integration)
dt = float(integration.step_size) if integration and integration.step_size else 0.1

# Extract state variable bounds for BoundedSolver
from tvbo.specify.elaboration.values import get_state_bounds
from tvbo.generate.backends.tvboptim.literals import format_bounds_array
from tvbo.generate.backends.tvboptim.analyses import resolve_solver_kwargs
from tvbo.generate.backends.tvboptim.noise import get_noise_covariance
state_bounds_lo, state_bounds_hi, has_state_bounds = get_state_bounds(model)

# A declared covariance wraps the solver in CorrelatedNoiseSolver, so every scan shape reaches it through `solver.step`.
noise_cov = get_noise_covariance(model, context.get('experiment'))
state_bounds_lo_str = format_bounds_array(state_bounds_lo, 'jax')
state_bounds_hi_str = format_bounds_array(state_bounds_hi, 'jax')

# Differentiation strategy -> native-solver kwargs, shared with the experiment template.
solver_kwargs_str = resolve_solver_kwargs(integration, dt)

# The model's events act after each step through ModelEventSolver.
model_resets = post_step_resets(model, 'tvboptim')
%>
${solver_import}
% if has_state_bounds:
from tvboptim.experimental.network_dynamics.solvers import BoundedSolver
% endif
% if noise_cov:
from tvbo.generate.backends.tvboptim.correlated_noise import CorrelatedNoiseSolver, covariance_factor
% endif
% if model_resets:
import jax.numpy as jnp

from tvbo.generate.backends.tvboptim.solver_wrappers import ModelEventSolver
% endif


% if noise_cov and noise_cov['lazy']:
def _load_covariance(path, key):
    """Read the declared noise covariance from its content-addressed artifact.

    A sourced or produced covariance is materialised at codegen time and read here, so
    an operator of any size costs nothing in the generated source. Read once when the
    solver is built, never per step.

    A packed kit stages this artifact into its own ``constants/`` dir, so when the author's
    absolute path is absent (a frozen kit run on another machine) the file is resolved by
    basename under ``$TVBO_CONSTANTS_DIR`` or the run dir's ``constants/``."""
    from tvbo.specify.sources.companion_store import LazyArrayStore
    from tvbo.specify.sources.matrix_io import resolve_staged_path

    return LazyArrayStore(resolve_staged_path(path), {}).read_dataset(key)


% endif
% if model_resets:
${events.apply_model_events(model, model_resets)}

% endif
def get_solver(block_size=None):
    """Get configured solver instance.

    Returns the solver specified in integration metadata.

    ``block_size`` sets the nested-block-scan granularity so a
    streaming reduction (``prepare(reduce=...)``) folds the observable in-carry instead
    of materializing the trajectory; ``None`` keeps the default single scan.
% if has_state_bounds:
    Wrapped in BoundedSolver to enforce state variable domain constraints:
    % for i, sv_name in enumerate(model.state_variables.keys()):
    - ${sv_name}: [${state_bounds_lo[i]}, ${state_bounds_hi[i]}]
    % endfor
% endif
    """
    _solver_kwargs = dict(${solver_kwargs_str})
    if block_size is not None:
        _solver_kwargs['block_size'] = block_size
    base_solver = ${solver_class}(**_solver_kwargs)
% if has_state_bounds:
    # Wrap solver with BoundedSolver to enforce state variable domain constraints
    # Shape (n_states, 1) broadcasts with state array (n_states, n_nodes)
    base_solver = BoundedSolver(
        base_solver,
        low=jnp.array(${state_bounds_lo_str})[:, None],
        high=jnp.array(${state_bounds_hi_str})[:, None]
    )
% endif
% if model_resets:
    base_solver = ModelEventSolver(base_solver, _apply_model_events)
% endif
% if noise_cov:
    # Factorise the declared covariance (correlated_over: ${noise_cov['axis']}) once here, not per step.
% if noise_cov['lazy']:
    _covariance = _load_covariance(${repr(noise_cov['lazy'][0])}, ${repr(noise_cov['lazy'][1])})
% else:
    _covariance = ${repr(noise_cov['value'])}
% endif
    base_solver = CorrelatedNoiseSolver(
        base_solver, covariance_factor(_covariance), axis=${repr(noise_cov['axis'])}
    )
% endif
    return base_solver


# Module-level solver instance (use get_solver() for fresh instance)
solver = get_solver()
DT = ${dt}
