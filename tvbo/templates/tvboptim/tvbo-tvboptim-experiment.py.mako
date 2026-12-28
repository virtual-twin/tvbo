# -*- coding: utf-8 -*-
<%doc>TVB-Optim Experiment Template. Context: experiment (SimulationExperiment).</%doc>
<%namespace name="fn" file="/base/function-def.mako"/>
<%namespace name="const" file="/base/constants.mako"/>
<%namespace name="search" file="tvbo-tvboptim-search.py.mako"/>
<%namespace name="inference" file="tvbo-tvboptim-inference.py.mako"/>\
<%namespace name="sweep" file="tvbo-tvboptim-sweep.py.mako"/>
<%namespace name="lyap" file="tvbo-tvboptim-lyapunov.py.mako"/>\
<%namespace name="compact" file="tvbo-tvboptim-compact-coupling.py.mako"/>\
<%namespace name="delay_carry" file="tvbo-tvboptim-delay-carry.py.mako"/>\
<%namespace name="events" file="/base/model-events.mako"/>\
<%def name="forward_observations(observation_names, network_observation_names, derived_observation_names, traced_observation_names, analysis_observation_names)">\
<% from tvbo.templates.tvboptim.utils import monitor_class_name %>\
        observations = Bunch()
% for obs_name in observation_names:
% if obs_name in network_observation_names:
        observations.${obs_name} = ${obs_name}
% elif obs_name in derived_observation_names:
% elif obs_name in traced_observation_names:
        observations.${obs_name} = _traced_call(_warmed(${monitor_class_name(obs_name)}(), result_transient), result)
% else:
        observations.${obs_name} = _warmed(${monitor_class_name(obs_name)}(), result_transient)(result)
% endif
% endfor

% if analysis_observation_names:
        # Analysis observations operate on the solve or the loss, not on result.data.
        observations.update(compute_analysis_observations(state, network, settle=result_transient))
% endif
        # Seeded with the traced values above, so a derived observation reads what a fit would, not an eager recomputation.
        _all_obs = compute_all_observations(result, state, settle=result_transient, precomputed={_n: observations[_n] for _n in ${repr(sorted(set(traced_observation_names) & set(observation_names) | set(analysis_observation_names)))}})
% for obs_name in sorted(derived_observation_names):
        observations.${obs_name} = _all_obs.${obs_name}
% endfor
</%def>\
<%
import importlib.util as _importlib_util
from tvbo.codegen import render_expression
from tvbo.classes.optimization import fitted_dims as _fitted_dims, fitted_parameters as _fitted_parameters, layout as _layout, optax_optimizer, seed_name
from tvbo.codegen.dims import dynamics_sizes as _dynamics_sizes, shape_code as _shape_code, terms_dims as _terms_dims
from tvbo.templates.base.utils import docstring_text
from tvbo.templates.tvboptim.utils import (
    step_identity, equation_stage_bindings,
    safe_name, iter_parameter_values, as_list, get_attr, is_network_observation, obs_has_all_args,
    get_observation_refs, parse_loss_function,
    parse_exploration, normalize_n_parallel, get_param_info, get_node_param_overrides,
    materialise_lazy_params,
    normalize_coupling_aliases, coupling_input_wiring,
    get_node_state_overrides, render_jax_default, get_mode_layout,
    get_all_observations_from_algo, get_transitive_observations_from_algo, get_include_info, get_all_hyperparams, network_axis_leaf, network_leaf_is_matrix,
    classify_network_obs_inputs, coupling_param_keys,
    initial_conditions_axis_sv, noise_axis_param, axis_scope,
    graph_selection, observation_axes, parameter_keypath,
    has_host_pipeline, pipeline_stage_is_host, observation_closure, data_source_arrays, selection_settings, stage_clock_settings, stage_definitions, monitor_class_name,
    analysis_settings, set_literal, forward_traced_observations, functions_by_name,
    resolve_distribution, distribution_family, draw_expression, initial_condition_draw, initial_state_key, initial_state_distribution,
    stochastic_moments, resolve_parameter_starts, refuse_axis_on_parameter_start, refuse_unknown_axis_parameter, refuse_initial_value_on_parameter_start, free_parameter_ref,
    refuse_seed_outside_key_range, refuse_trial_starts_under_algorithms, resolve_optimization_starts, is_simple_callable,
    kwargs_code, literal_code, spells_literal, called_name, laid_functions,
)
from tvbo.templates.base.utils import samples_over_time
import numpy as np
import re

# Must have experiment
assert 'experiment' in context.keys(), "experiment required for experiment template"

# Direct references to experiment components (LinkML guarantees these exist)
model = experiment.dynamics
integration = experiment.integration
network = experiment.network

# Collect user-defined functions from experiment.functions
# These are functions defined in YAML that need to be recognized by the code printer
exp_functions = experiment.functions or {}
if hasattr(exp_functions, 'items'):
    user_functions = {str(fname): str(fname) for fname in exp_functions.keys()}
else:
    user_functions = {}

# JAX code generation helpers
jaxcode = lambda expr, params=None, dims=None, laid_axes=None: render_expression(expr, format='jax', user_functions=user_functions, parameters=params, dims=dims, laid_axes=laid_axes)
jaxcode_obj = lambda obj: model.render_equation(obj, format='jax')
# Functions inlined so the post-solve aux recompute is self-contained.
realign_render = lambda obj: model.render_equation(obj, format='jax', inline_functions=True)

# Extract key metadata from model. For number_of_modes>1 the per-node mode axis is
# folded into the state axis: state_names is the solver's flat (variable, mode) slot
# ordering, while var_names keeps the original variables (used for the result mode dim).
n_modes, state_names, var_slots = get_mode_layout(model)
var_names = list(model.state_variables.keys())
if n_modes > 1:
    # warnings.warn (dedups per process); CI-filtered in pyproject on number_of_modes=/EXPERIMENTAL, keep in sync.
    import warnings as _warnings
    _warnings.warn(
        f"number_of_modes={n_modes} (mode-coupled model '{getattr(model, 'name', '?')}') "
        "on the tvboptim backend is EXPERIMENTAL: the per-node mode axis is folded into "
        "the state axis (each variable occupies n_modes scalar slots). Validated against "
        "TVB to machine precision for the Stefanescu-Jirsa ReducedSet models; other "
        "multi-mode coupling topologies may not be faithful. Use the tvb backend for "
        "reference results.",
        stacklevel=2,
    )
param_names = [p.name for p in model.parameters.values()]
derived_param_names = [p.name for p in model.in_dependency_order('derived_parameters').values()] if model.derived_parameters else []

# Model output variables (from model.output attribute)
# These are the variables the model defines as its primary output (e.g., v_pyr = y1 - y2)
model_output_vars = getattr(model, 'output', None) or []
if isinstance(model_output_vars, str):
    model_output_vars = [model_output_vars]
has_model_output = bool(model_output_vars)
# Each declared output resolves to its channel in the recorded ordering, so the position follows the layout rather than the kind.
from tvbo.templates.tvboptim.utils import (
    resolve_model_output_indices, format_channel_index, get_recorded_variable_names,
    state_only_recorded_aux, state_only_derived_var_names, get_output_channels,
)
model_output_indices, model_output_names = resolve_model_output_indices(model, experiment)
_, _, _recorded_var_names = get_recorded_variable_names(model, experiment)
# The record=True channels a single run presents, which a sweep cell without an output returns under the same names.
_output_idx, _output_names, _record_subset = get_output_channels(model, experiment)
# State-only recorded derived variables to realign post-solve (single-mode only).
_state_only_aux = state_only_recorded_aux(model, experiment) if n_modes == 1 else []
# Bound as locals in the realign, in dependency order, so a recorded auxiliary can reach the intermediates it is built from.
_state_only_derived = state_only_derived_var_names(model) if _state_only_aux else []
model_output_channel_index = (
    format_channel_index(model_output_indices, len(_recorded_var_names))
    if model_output_indices else ''
)

# Extract state variable bounds (for BoundedSolver)
# Uses SymPy oo so code printers emit the correct backend literal
from tvbo.templates.tvboptim.utils import get_state_bounds, format_bounds_array, get_noise_covariance
state_bounds_lo, state_bounds_hi, has_state_bounds = get_state_bounds(model)
state_bounds_lo_str = format_bounds_array(state_bounds_lo, 'jax')
state_bounds_hi_str = format_bounds_array(state_bounds_hi, 'jax')

# A declared covariance wraps the solver in CorrelatedNoiseSolver, as finite clamped bounds wrap it in BoundedSolver.
noise_cov = get_noise_covariance(model, experiment)

# Build coupling_inputs dict from model.coupling_inputs
coupling_inputs_dict = {}
coupling_keys = {}  # ci_name -> list of key names

if model.coupling_inputs:
    for ci_name, ci in model.coupling_inputs.items():
        coupling_inputs_dict[ci_name] = ci.dimension or 1
        if ci.keys:
            coupling_keys[ci_name] = list(ci.keys)

# First coupling input key (for parameter access) - None for uncoupled models
first_coupling_key = list(coupling_inputs_dict.keys())[0] if coupling_inputs_dict else None
has_coupling = bool(coupling_inputs_dict)

# Resolved by TvboptimAdapter.resolve_couplings, in Python — see tvbo/adapters/tvboptim.py.
all_couplings = context['all_couplings']

# External-input scope keys for the shared dotted-ref resolver AND for exploration/free-parameter axes: a swept or fitted `<event>.<param>` writes to `state.external.<event>.<param>`, where the emitted ExternalInput reads it, not to `state.dynamics`. Resolved here because `parameter_keypath` needs it from its first caller onwards.
from tvbo.templates.tvboptim.utils import active_stimulus_events as _active_stimulus_events
# Every external input also reads an `amplitude` and, where it draws or records several trials, a `trial`, declared or not.
external_input_parameters = {str(ev.name): {'amplitude', 'trial', *map(str, ev.parameters or ())} for ev in _active_stimulus_events(experiment)}
external_input_keys = set(external_input_parameters)

# Which coupling feeds each coupling input (local terms dropped), and the coupling-input key tvboptim's state holds a coupling under.
ci_coupling_map, _to_ci_key = coupling_input_wiring(model, all_couplings)
# The shared dotted-reference resolver, bound to this experiment's couplings and external inputs.
_parameter_keypath = lambda ref: parameter_keypath(ref, couplings=all_couplings, coupling_key=_to_ci_key, external=external_input_keys)
# Each fitted parameter's state keypath to the axes it is fitted on, which label what the result container stores of it.
_parameter_dims = lambda entries: {_parameter_keypath(free_parameter_ref(fp)): _fitted_dims(fp) for fp in entries}

# Check if any coupling has delays
has_delay = any(c.delayed for c in all_couplings.values() if c)
# Differentiable (interpolated) delays are OPT-IN: only experiments whose
# coupling sets `interpolate_delays: true` use the decoupled-max_delay graph
# API (which needs the differentiable-delays tvboptim build). Everything else
# uses the stock delay graph that derives max_delay from the delays.
interpolate_delays = any(bool(getattr(c, 'interpolate_delays', False)) for c in all_couplings.values() if c)

# The graph the network's delays call for (`graph_selection`) and its representation are decided once, in Python, where the run path asks the same question.
from tvbo.templates.tvboptim.utils import emitted_graph as _emitted_graph
use_length_graph, use_delay_graph, _representation = _emitted_graph(network, has_delay)
use_sparse = _representation == "sparse"
# Tract length over conduction speed is brought onto the integration's clock where the emitted code divides the two itself.
from tvbo.templates.tvboptim.utils import length_clock_factor as _length_clock_factor
delay_clock_factor = _length_clock_factor(experiment) if use_length_graph else 1.0
# A delay an axis states for the edges is in the network's time unit and is brought onto the clock the delay graph holds.
from tvbo.templates.tvboptim.utils import edge_delay_clock_factor as _edge_delay_clock_factor
_leaf_clock_factor = {'lengths': delay_clock_factor, 'delays': _edge_delay_clock_factor(experiment) if use_delay_graph else 1.0}


def _max_of(terms):
    """The emitted expression for the largest of *terms*, each an emitted expression: the one term itself, or ``max(...)`` over several."""
    return f"max({', '.join(terms)})" if len(terms) > 1 else terms[0]


def _times(factor):
    """The emitted suffix that scales a value by *factor*, empty at 1."""
    return "" if factor == 1.0 else f" * {factor!r}"

# Collect all coupling parameters (for optimization)
all_coupling_params = {}  # (coupling_key, param_name) -> param_obj
all_coupling_param_shapes = {}  # (coupling_key, param_name) -> shape_str
coupling_param_names = set()  # Simple set of param names for quick lookup
for ck, cobj in all_couplings.items():
    if cobj and cobj.parameters:
        for p in cobj.parameters.values():
            all_coupling_params[(_to_ci_key(ck), p.name)] = p
            coupling_param_names.add(p.name)
            if p.shape and 'n_nodes' in str(p.shape):
                all_coupling_param_shapes[(_to_ci_key(ck), p.name)] = str(p.shape)

# Integration metadata
from tvbo.adapters.base import post_step_resets
from tvbo.adapters.tvboptim import solver_source
method = integration.method or 'euler'
solver_import, solver_class = solver_source(method, integration)
dt = settle['dt']
# Seconds per model time unit, which puts analytic-frequency diagnostics on a physical Hz axis.
from tvbo.utils.units import time_unit_of, unit_to_si_factor
time_unit = time_unit_of(integration, experiment)
time_si_factor = unit_to_si_factor(time_unit)

# Differentiation strategy -> native-solver kwargs, resolved in the tvboptim Python layer (shared with the solver template) rather than duplicated across mako blocks.
from tvbo.templates.tvboptim.utils import resolve_solver_kwargs, resolve_optimizer_mode, render_analysis_observations, render_recorded_observable, render_inference, sampler_name, resolve_population_monte_carlo, linear_responses, refuse_unread_by_linear_response, render_adiabatic_signal, settled_rollout_call, resolve_reductions, streaming_block_size, streaming_post_eval_plan, edge_label, edge_const, node_label, node_const, used_const, one_noise_sigma
solver_kwargs_str = resolve_solver_kwargs(integration, dt)
# A forward scan honours coupling_evaluation but not the gradient kwargs, so only this one is passed.
_ce = getattr(integration, 'coupling_evaluation', None) if integration else None
warmstart_solver_kwargs = 'recompute_coupling_per_stage=True' if str(_ce) == 'per_stage' else ''
opt_mode = resolve_optimizer_mode(integration)

# The standard deviation of each state's per-step Wiener increment, from the experiment's one reader of amplitudes and targets; the driven states are those with a positive one.
noise_sigma_per_state = experiment.noise_sigma_array.tolist()
noise_driven = experiment.noise_driven
noise_sigma_targeted = list(noise_driven.values())
has_noise = bool(noise_driven)

# Over the state axis the amplitude varies along the mixed axis, where `L diag(sigma)` is not the declared `diag(sigma) C diag(sigma)`, so fold the amplitudes in and drive every state at unit amplitude.
noise_cov_fold = bool(noise_cov) and str(noise_cov['axis']) == 'state'
if noise_cov_fold:
    noise_sigma_value, noise_targets = 1.0, list(model.state_variables)
else:
    noise_sigma_value, noise_targets = one_noise_sigma(noise_driven), list(noise_driven)

# Network metadata
n_nodes = N_nodes = getattr(network, 'number_of_nodes', None) or getattr(network, 'number_of_regions', 1)
_cs = getattr(network, 'conduction_speed', None)
_cs_value = float(_cs.value if hasattr(_cs, 'value') else _cs) if _cs is not None else 1.0
# The speed as the emitted code spells it: Python prints an infinite one as `inf`, a name the emitted module does not define.
conduction_speed = 'jnp.inf' if _cs_value == float('inf') else _cs_value

# `transforms:` -> JAX, applied in create_network on the RAW weights, so the kit is self-contained.
from tvbo.templates.tvboptim.utils import weight_transform_codegen as _weight_transform_codegen
weight_transform_jax, weight_transform_const_env, weight_transform_needs_lengths, weight_transform_needs_network = _weight_transform_codegen(network)
has_weight_transforms = bool(weight_transform_jax)
weight_transform_distances_arg = "distances=distances, " if weight_transform_needs_lengths else ""
weight_transform_network_arg = "transform_network=transform_network, " if weight_transform_needs_network else ""
weight_transform_reads_run_data = bool(network.sourced_transform_arguments("weight")) if hasattr(network, "sourced_transform_arguments") else False

# Simulation parameters
assert integration.duration, "integration.duration required in YAML"
# The window, resolved once by BaseAdapter.get_integration_info and carried in the render context. Recomputing it here is what let two backends disagree about whether `duration` includes the settle.
t1_default = settle['duration']
transient_time = settle['transient_time']
has_transient = transient_time > 0
# Where a measured scan opens. The settle is its own scan over (-transient_time, 0] and hands its endpoint on, so a measured scan opens at t=0 on a settled state and never carries the settle on its gradient tape. The base run and every scan at the base run's parameters share one settle; a swept cell runs its own, at its own values.
scan_t0 = 0.0
n_transient = settle['n_transient']
block_size = int(integration.block_size) if getattr(integration, 'block_size', None) else 1000
# `noise_draw` selects the realization, because blocking is what selects it in tvboptim: a block grain regenerates each block's noise from (key, block_idx), no grain draws the whole tensor at once. A streamed observable folds block by block whatever this says; `blocked` is how a recipe puts the whole run on that same grain.
noise_draw = str(getattr(integration, 'noise_draw', 'fused') or 'fused')
solver_block = repr(block_size) if noise_draw == 'blocked' else 'None'

# Execution config
exec_config = experiment.execution
n_workers = int(exec_config.n_workers) if exec_config and exec_config.n_workers else 1
n_threads = int(exec_config.n_threads) if exec_config and exec_config.n_threads else -1
precision = str(exec_config.precision) if exec_config and exec_config.precision else 'float64'
accelerator = str(exec_config.accelerator) if exec_config and exec_config.accelerator else 'auto'
# accelerator -> JAX_PLATFORMS: 'auto' delegates to JAX's own device detection (None here).
from tvbo.templates.tvboptim.utils import jax_platform as _jax_platform_of
jax_platform = _jax_platform_of(accelerator)
enable_x64 = precision == 'float64'
settle_seed = getattr(getattr(integration, 'noise', None), 'settle_seed', None)
# execution.timing: a timed part is evaluated through the run's record (`tvbo.run.timing.RunTiming`), warmup + repeats times; unset, its call is emitted as it is.
timing = getattr(exec_config, 'timing', None)
def timed(part, call, read=''):
    return f"_TIMING.run({part!r}, lambda: {call}{read})" if timing else call

# experiment.observations minus the ones with their own path: `analysis` diagnostics and cross-trial `reduce: trials` reductions are not raw/network monitors.
observations_dict = {n: o for n, o in experiment.observations.items()
                     if getattr(o, 'analysis', None) is None
                     and str(getattr(o, 'reduce', '') or '') != 'trials'} if experiment.observations else {}

# Categorize observations using utils
network_observation_names, observation_names = get_observation_refs(observations_dict)

## The class the dfun template emits, read from the one declaration so they cannot differ.
from tvbo.codegen.templater import entry_point_name
dynamics_class = entry_point_name(model, 'tvboptim')

from tvbo.utils import initial_value as _initial_value

# Dynamics parameter info (shared utility)
dyn_param_names, dyn_param_defaults, dyn_param_shapes = get_param_info(model.parameters)
dyn_sizes = _dynamics_sizes(model, experiment)
dyn_param_names = [name for name in dyn_param_names if name not in dyn_sizes]
dyn_param_lazy = materialise_lazy_params(model.parameters, experiment)
# Couplings resolve their sourced/produced parameters the same way, hoisted here because the `_load_param` helper is emitted from this scope and a coupling-only lazy parameter must still get it.
coupling_param_lazy = {k: materialise_lazy_params(getattr(c, 'parameters', None), experiment) for k, c in all_couplings.items()}
any_coupling_lazy = any(coupling_param_lazy.values())

# Per-node parameter overrides from network.nodes[].parameters
# If nodes define e.g. B=17.6 on node 1, auto-promote B to heterogeneous array
node_param_overrides = get_node_param_overrides(network, n_nodes, dyn_param_defaults)
for _np_name in node_param_overrides:
    if _np_name not in dyn_param_shapes:
        dyn_param_shapes[_np_name] = '(n_nodes,)'

# Per-node initial state overrides from node ``state:`` entries
# e.g. nodes[0].state = {theta: 0.8} → overrides default initial_value per node
_default_init = [
    _initial_value(sv)
    for sv in model.state_variables.values()
    for _ in range(n_modes)  # one entry per (variable, mode) solver slot
]
node_state_overrides = get_node_state_overrides(network, n_nodes, state_names, _default_init)

# A warm-start ramp that seeds this run's IC from its settled endpoint, each step settling for the experiment's own transient.
from_working_point = None
_ini = getattr(experiment, 'initial_state', None)
if _ini is not None and str(getattr(_ini, 'method', '') or '') == 'from_working_point':
    _rax = _ini.ramp
    assert _rax is not None and getattr(_rax, 'parameter', None), \
        "initial_state.method=from_working_point requires ramp.parameter + ramp.domain"
    _rdom = _rax.domain
    _rlo = float(getattr(_rdom, 'lo', 0.0) or 0.0)
    _rhi = float(_rdom.hi)
    _rn = getattr(_rdom, 'n', None)
    _rnpts = int(_rn) if _rn else int(round((_rhi - _rlo) / float(_rdom.step))) + 1
    _rtr = float(getattr(integration, 'transient_time', 0.0) or 0.0)
    from_working_point = {
        'path': _parameter_keypath(_rax.parameter),
        'lo': _rlo, 'hi': _rhi, 'n': _rnpts,
        'settle': _rtr if _rtr > 0 else float(integration.duration),
    }

# The source run's whole recorded branch becomes a per-cell seed, so an analysis restarts at every branch point in parallel and shards, unlike the sequential scan that produced it.
from tvbo.templates.tvboptim.utils import bypasses_grid as _bypasses_grid_of, restarts_over_a_branch as _restarts_over_a_branch
from_experiment_branch = _restarts_over_a_branch(experiment)

# Detect parameters with distribution.axis == 'time' — these are stochastic
# time-varying inputs pre-generated as arrays and indexed per integration step.
# Not regular params: excluded from DEFAULT_PARAMS, trajectories injected after prepare().
stochastic_param_names = set()
stochastic_param_info = {}  # name -> {dist, lo, hi, seed, default}
for pname in list(dyn_param_names):
    p_obj = (model.parameters[pname] if pname in model.parameters else None) if model.parameters else None
    if p_obj and getattr(p_obj, 'distribution', None):
        dist = p_obj.distribution
        if samples_over_time(dist):
            stochastic_param_names.add(pname)
            # The emit sites read the moments of the draw through `stochastic_moments`.
            stochastic_param_info[pname] = {
                **resolve_distribution(dist, random_seed),
                'default': float(p_obj.value) if p_obj.value is not None else 0.0,
                'shape': str(getattr(p_obj, 'shape', '')) if getattr(p_obj, 'shape', None) else '',
            }
# Remove stochastic params from dynamics params (trajectories injected after prepare)
dyn_param_names = [p for p in dyn_param_names if p not in stochastic_param_names]

# Detect state variables with distributions for IC-based trials
# When n_trials > 1 and state variables have distributions, each trial
# samples different initial conditions from those distributions.
sv_distribution_info = {}
for sv_name, sv in model.state_variables.items():
    dist = getattr(sv, 'distribution', None)
    if dist:
        sv_distribution_info[sv_name] = {
            **initial_state_distribution(sv, random_seed),
            'idx': state_names.index(sv_name if n_modes == 1 else f"{sv_name}__mode0"),
        }

# Parameters that declare where their value starts (a distribution over space, or an equation), resolved or refused once here; create_network() and every cell of a seed axis evaluate the same emitted functions.
parameter_start_groups = resolve_parameter_starts(
    experiment, random_seed,
    couplings=all_couplings,
    coupling_inputs={_fn: [_ci for _ci, (_f, _o) in ci_coupling_map.items() if _f == _fn] for _fn in all_couplings},
)
parameter_start_names = {(_g['owner_kind'], _g['owner'] if _g['owner_kind'] == 'coupling' else None): set(_g['names']) for _g in parameter_start_groups}
dyn_start_names = parameter_start_names.get(('dynamics', None), set())
# What a seed axis reseeds without noise: the draws that follow the run's seed.
seeded_parameter_starts = any(_g['seeded'] for _g in parameter_start_groups)
seeded_initial_states = from_working_point is None and any(not _info['own_seed'] for _info in sv_distribution_info.values())
edge_parameter_starts = any(_g['edges'] for _g in parameter_start_groups)
trial_parameter_starts = any(_g['trial'] for _g in parameter_start_groups)
# Handed to every create_network() call the module makes, so a runtime random_seed keys the draws as it keys the noise.
start_seed_arg = "random_seed=kwargs.get('random_seed'), " if parameter_start_groups else ""
# The module casts the run's seed to the uint32 that keys the noise and the drawn starts, and the settle's own seed likewise.
if has_noise or any(_g['run_key'] for _g in parameter_start_groups):
    refuse_seed_outside_key_range(random_seed, 'execution.random_seed')
if has_noise and settle_seed is not None:
    refuse_seed_outside_key_range(settle_seed, 'integration.noise.settle_seed')

# === Events metadata (stimuli and other time-dependent inputs) ===
# Each active stimulus/continuous event becomes an AbstractExternalInput in the dfun; the shared resolver drops fisher-analysis target events, which are linear-response metadata and never integrated.
from tvbo.templates.tvboptim.utils import active_stimulus_events
stimulus_events = active_stimulus_events(experiment)
has_stimulus_events = len(stimulus_events) > 0
from tvbo.templates.tvboptim.utils import is_data_driven_event
has_data_events = any(is_data_driven_event(ev) for ev in stimulus_events)

def _event_is_stochastic(ev):
    """Whether a stimulus event's signal is an iid per-step draw (an event parameter with `distribution.axis: time`), which needs the same step-time freeze as a stochastic dynamics parameter: a multi-stage solver (Heun, RK4) must see one sample per step, not advance the step index at the t+dt sub-evaluation."""
    params = dict(ev.parameters) if getattr(ev, 'parameters', None) else {}
    return any(samples_over_time(getattr(pobj, 'distribution', None)) for pobj in params.values())
has_stochastic_stimulus = any(_event_is_stochastic(ev) for ev in stimulus_events)

# A `subset` weight_distribution pre-samples one random-region mask per trial; the trial ensemble selects a row by writing state.external.<name>.trial.
subset_mask_events = [ev for ev in stimulus_events
                      if getattr(ev, 'weight_distribution', None) is not None
                      and str(getattr(ev.weight_distribution, 'name', '') or '').lower() == 'subset']

# A sourced data-driven stimulus plays one recorded trial per ensemble member: a random-seed axis or a trial ensemble writes state.external.<name>.trial.
trial_bank_events = [ev for ev in stimulus_events
                     if getattr((dict(ev.parameters) if getattr(ev, 'parameters', None) else {}).get('data'), 'used', None) is not None]


# === Optimization metadata ===
# Schema: experiment.optimizations is multivalued dict, opt.stages is inlined_as_list
optim_list = list(experiment.optimizations.values()) if experiment.optimizations else []
has_optimization = len(optim_list) > 0

# === Bayesian inference metadata ===
inference_list = list(experiment.inferences.values()) if getattr(experiment, 'inferences', None) else []
has_inference = len(inference_list) > 0
has_population_monte_carlo = any(sampler_name(_inf) == 'population_monte_carlo' for _inf in inference_list)

# === Algorithm metadata (FIC, etc.) ===
# Schema: experiment.algorithms is multivalued dict
algorithms_list = list(experiment.algorithms.values()) if experiment.algorithms else []
has_algorithms = len(algorithms_list) > 0

# The per-subject target becomes a leading-axis vmap batch rather than one workflow job per subject.
_dataset_on_device = bool(getattr(experiment, 'dataset_on_device', lambda: False)())
_dataset_target_names = set(getattr(experiment, 'dataset_observation_targets', None) or {})
try:
    _cohort_subject_ids = list(experiment.dataset_subject_ids()) if _dataset_on_device else []
except Exception:
    _cohort_subject_ids = []
# dataset.batch_size: subjects per on-device batch (None = size against the memory budget).
_cohort_batch_size = experiment.dataset_batch_size() if _dataset_on_device else None


# =============================================================================
# Parse ALL optimization stages into structured list
# =============================================================================
coupling_keys = set(all_couplings.keys())  # from here on the coupling names, which the analysis and inference renderers resolve references against

optimization_stages = []
for opt in optim_list:
    # Schema: opt.stages is always a list (inlined_as_list: true)
    # If no stages, fall back to optimization-level free_parameters (flat mode)
    stages_raw = opt.stages or []
    if not stages_raw and opt.free_parameters:
        stages_raw = [opt]  # Treat opt itself as a single stage

    for stage in stages_raw:
        # warmup_from only exists on OptimizationStage, not Optimization (flat mode)
        warmup_from = getattr(stage, 'warmup_from', None)
        stage_info = {
            'name': str(stage.name) if stage.name else f'stage_{len(optimization_stages)}',
            'label': str(stage.label) if stage.label else '',
            'algorithm': str(stage.algorithm) if stage.algorithm else 'adam',
            'learning_rate': float(stage.learning_rate) if stage.learning_rate else 0.01,
            'max_iterations': int(stage.max_iterations) if stage.max_iterations else 100,
            'warmup_from': str(warmup_from) if warmup_from else None,
            'free_parameters': [],
            'hyperparameters': {},
            'gradient_clip': float(stage.gradient_clip) if stage.gradient_clip is not None else None,
            'wall_time_budget': float(stage.wall_time_budget) if stage.wall_time_budget is not None else None,
            'save_every': int(stage.save_every) if stage.save_every is not None else None,
        }

        stage_info['free_parameters'] = _fitted_parameters(stage, experiment, all_couplings)
        stage_info['parameter_dims'] = _parameter_dims(stage_info['free_parameters'])

        # Filter out non-optax hyperparameters (has_aux is determined automatically)
        for hp in (stage.hyperparameters or []):
            hp_name = hp.name
            hp_value = hp.value
            # Skip non-optax hyperparameters
            if hp_name in ('has_aux',):
                continue
            if hp_name and hp_value is not None:
                stage_info['hyperparameters'][str(hp_name)] = float(hp_value)
        # What the stage hands `optax_optimizer` beside its name and learning rate: its hyperparameters, then `gradient_clip` when set.
        stage_info['optimizer_kwargs'] = {**stage_info['hyperparameters'], **({'gradient_clip': stage_info['gradient_clip']} if stage_info['gradient_clip'] is not None else {})}
        if _importlib_util.find_spec('optax') is not None:  # without optax the generated script's own call is the check
            try:
                optax_optimizer(stage_info['algorithm'], stage_info['learning_rate'], **stage_info['optimizer_kwargs'])
            except ValueError as _error:
                raise ValueError(f"optimization stage {stage_info['name']!r}: {_error}") from None

        optimization_stages.append(stage_info)
any_gradient_clip = any(st['gradient_clip'] is not None for st in optimization_stages)
refuse_initial_value_on_parameter_start(optimization_stages, parameter_start_groups, _parameter_keypath)

# A fitted conduction speed can step below the build speed, and fitted tract lengths or delays above the built ones, so the static history buffer is sized from the slowest speed and the longest tract or delay their domains allow.
_fitted = {_leaf: [fp for st in optimization_stages for fp in st['free_parameters'] if _parameter_keypath(free_parameter_ref(fp)) == f'graph.{_leaf}'] for _leaf in ('speed', 'lengths', 'delays')}
for _fp in _fitted['speed']:
    if not (_fp.get('lower_bound') or 0) > 0:
        raise ValueError(
            "free parameter 'network.conduction_speed' needs a domain with a positive `lo`: the history buffer is static and holds the longest delay, "
            "the longest tract over the slowest speed the fit can reach, and without a positive lower bound there is none to size it from."
        )
for _fp in _fitted['lengths'] + _fitted['delays']:
    if _fp.get('upper_bound') in (None, float('inf')):
        raise ValueError(
            f"free parameter {free_parameter_ref(_fp)!r} needs a domain with a finite `hi`: the history buffer is static and holds the longest delay "
            "the fit can reach, and without an upper bound there is none to size it from."
        )
_speed_floor = min([_cs_value, *(_fp['lower_bound'] for _fp in _fitted['speed'])])

def _fitted_bound(base, leaf):
    """The emitted longest value of the graph's *leaf* the fit can reach: the built *base* or a fitted parameter's upper bound."""
    return _max_of([base, *(repr(_fp['upper_bound']) for _fp in _fitted[leaf])])


fitted_max_delay_arg = f"max_delay={_fitted_bound('float(jnp.max(distances))', 'lengths')}{_times(delay_clock_factor)} / {_speed_floor!r} * (1.0 + 1e-4), " if _fitted['speed'] or _fitted['lengths'] else ""
fitted_delay_max_arg = f"max_delay={_fitted_bound('float(jnp.nanmax(delays))', 'delays')} * (1.0 + 1e-4), " if _fitted['delays'] else ""

# For single-stage or default case, extract settings from first stage
optimizer_name = optimization_stages[0]['algorithm'] if optimization_stages else 'adam'
learning_rate = optimization_stages[0]['learning_rate'] if optimization_stages else 0.01
max_steps = optimization_stages[0]['max_iterations'] if optimization_stages else 100
optimizer_hyperparams = optimization_stages[0]['hyperparameters'] if optimization_stages else {}

# The integration of the fit's own solves, None where it runs the experiment's.
opt_integration = experiment.fit_integration(optim_list[0]) if optim_list else None
if opt_integration is not None:
    opt_dt, opt_t1 = float(opt_integration.step_size), float(opt_integration.duration)
    opt_solver_import, opt_solver_class = solver_source(opt_integration.method, opt_integration)
    opt_solver = f"get_solver(block_size={solver_block}, solver_kwargs=dict({resolve_solver_kwargs(opt_integration, opt_dt)}), solver_class={opt_solver_class})"
    opt_mode = resolve_optimizer_mode(opt_integration)

# The model's events act after each step of every solve through ModelEventSolver in get_solver().
model_resets = post_step_resets(model, 'tvboptim')

# Check if optimization depends on an algorithm (copy that algorithm's result state)
# If no depends_on, optimization starts from FRESH network defaults (not algorithm results)
opt_depends_on = None
if optim_list:
    opt_depends_on = getattr(optim_list[0], 'depends_on', None)

# Schema provides ifabsent defaults, so these should always be populated
# Only assert if optimization is requested but values somehow missing
if has_optimization:
    assert optimizer_name, "optimization.algorithm not found (schema default: 'adam')"
    assert learning_rate is not None, "optimization.learning_rate not found (schema default: 0.001)"
    assert max_steps is not None, "optimization.max_iterations not found (schema default: 100)"

# === Observations metadata ===
# Split experiment.observations into raw vs derived views based on
# whether each Observation's `source` references another observation
# in the same experiment.
from tvbo.codegen.templater import canonical_observation_ref as _canonical_observation_ref, is_derived as _is_derived
_all_observations = dict(experiment.observations) if experiment.observations else {}
# Analysis observations operate on the solve/loss (gradient, finite-difference,
# Lyapunov, ...) — handled by a dedicated path, not the raw/derived pipelines.
analysis_observations_dict = {n: o for n, o in _all_observations.items() if getattr(o, 'analysis', None) is not None}
analysis_observation_names = set(analysis_observations_dict.keys())
has_lyapunov = any(str(getattr(o.analysis, 'type', '') or '') == 'lyapunov' for o in analysis_observations_dict.values())

def _lyap_meta(_rn, _ctx):
    """Resolve a recorded Lyapunov analysis observation to backend-agnostic metadata.

    Shared by the two per-cell restart paths — the warm-start scan's post-scan pass and the from_experiment:branch restart — which read its settings through utils.analysis_settings, as the analysis-observation renderer does. ``_ctx`` names the caller for the error message.
    """
    _an = analysis_observations_dict[_rn].analysis
    _atype = str(getattr(_an, 'type', '') or '')
    assert _atype == 'lyapunov', (
        f"{_ctx} records analysis observation '{_rn}' of type '{_atype}'; only 'lyapunov' "
        "is restartable per branch point (it is seeded from each point's settled state).")
    return {'name': _rn, 'type': _atype, **analysis_settings(_an, _rn)}
# `reduce: trials` consumes another observation's TRIAL-STACKED output (n_trials, ...) host-side after the ensemble map, so it is excluded from the per-solve observers.
trial_reduced_dict = {n: o for n, o in _all_observations.items()
                      if str(getattr(o, 'reduce', '') or '') == 'trials'}
trial_reduced_names = set(trial_reduced_dict.keys())
for _trn, _tro in trial_reduced_dict.items():
    # as_list: `source` tolerates the scalar form, and iterating a bare string yields one "source" per character.
    _tr_sources = [str(getattr(_s, 'name', None) or _s) for _s in as_list(getattr(_tro, 'source', None) or [])]
    if not _tr_sources or any(_s not in _all_observations for _s in _tr_sources):
        raise ValueError(
            f"observation {_trn!r} declares reduce: trials, so every `source` must name another "
            f"observation (its per-trial values are what gets stacked); got {_tr_sources!r}. "
            f"Sourcing a raw state variable would stack full trajectories across all trials."
        )
    if len(_tr_sources) != 1 or len(list(getattr(_tro, 'pipeline', None) or [])) != 1:
        raise ValueError(
            f"observation {_trn!r} (reduce: trials) supports exactly one source observation and "
            f"one pipeline stage."
        )

observations = {n: o for n, o in _all_observations.items() if not _is_derived(o, experiment) and n not in analysis_observation_names and n not in trial_reduced_names}
derived_observations_dict = {n: o for n, o in _all_observations.items() if _is_derived(o, experiment) and n not in analysis_observation_names and n not in trial_reduced_names}
derived_observation_names = set(derived_observations_dict.keys())
# The analyses a derived observation reads, evaluated ahead of it, and the derived observations that read them.
sourced_analyses = sorted(observation_closure(_all_observations, derived_observation_names) & analysis_observation_names)
analysis_readers = sorted(n for n in derived_observation_names if observation_closure(_all_observations, [n]) & analysis_observation_names)
hands_network = ', network=network' if sourced_analyses else ''


def asks_for(names):
    """The argument that restricts `compute_all_observations` to what *names* read, so a caller that holds no network reaches no analysis it does not need; empty where no observation reads one."""
    return f", only={set_literal(observation_closure(_all_observations, names))}" if sourced_analyses else ''


# `record: false` marks an observation the recipe computes but does not keep: evaluated per grid point for its dependents, dropped before the sweep stacks the bundle.
unrecorded_observation_names = {n for n, o in _all_observations.items() if getattr(o, 'record', None) is False}

# True when an observation reaches HOST (non-JAX) pipeline code, which the exploration observable can only run outside jit; a jax-native callable traces and must not cost the sweep its vmap (see utils.pipeline_stage_is_host).
has_host_pipeline_obs = has_host_pipeline(list(observations.values()) + list(derived_observations_dict.values()))
# Raw observations a forward run traces under jit, as a loss traces them (see utils.forward_traced_observations).
traced_observation_names = forward_traced_observations(observations, functions_by_name(experiment))

def get_obs(name):
    """Look up observation by name from observations dict."""
    return observations.get(name)

def get_pipeline_output_key(obs_name):
    """Extract the last pipeline step's output key for an observation.

    Returns None if no explicit output is defined (caller should use .data or the value directly).
    """
    # Check regular observations first
    obs_obj = get_obs(obs_name)
    # Also check derived observations
    if not obs_obj:
        obs_obj = derived_observations_dict.get(obs_name)
    if obs_obj and obs_obj.pipeline:
        # Schema: pipeline is always a list (inlined_as_list: true)
        last_step = obs_obj.pipeline[-1]
        if last_step.output:
            # Handle multi-output (comma-separated) - take the last one as the "main" output
            outputs = [o.strip() for o in str(last_step.output).split(',')]
            return outputs[-1]
    # No explicit output - return None so callers use .data or direct value
    return None

# === Exploration metadata ===
exploration_list = list((experiment.explorations or {}).values())
has_explorations = len(exploration_list) > 0

# Parse explorations - uses schema ifabsent defaults
# Schema defaults: n_parallel='auto', mode='product'
explorations = []
# Modules an ExplorationAxis.builder calls by dotted name; imported with the emit.
exploration_builder_modules = set()
for expl in exploration_list:
    assert expl.name, "exploration.name required in YAML"
    exp_info = {
        # Sanitize: name is used as a Python function identifier in generated code.
        'name': safe_name(expl.name),
        'label': expl.label or '',
        # mode has schema ifabsent: string(product)
        'mode': expl.mode or 'product',
        # How many sweep cells the backend vectorises at once: 'auto' defers the width to runtime, an explicit int passes through.
        'n_parallel': normalize_n_parallel(expl),
        # n_trials has schema ifabsent: integer(1)
        'n_trials': int(expl.n_trials) if expl.n_trials is not None else 1,
        # average: 'trials' to average over n_trials, None for individual results
        'average': str(expl.average) if expl.average else None,
        # parallel_mode: vmap | lax_map | pmap | auto. Defaults to auto (=lax_map at codegen).
        'parallel_mode': str(expl.parallel_mode) if getattr(expl, 'parallel_mode', None) else 'auto',
        'parallel_batch_size': int(expl.parallel_batch_size) if getattr(expl, 'parallel_batch_size', None) else None,
        'block_size': int(expl.block_size) if getattr(expl, 'block_size', None) else None,   # streaming-fold block granularity → get_solver(block_size=); bounds the per-block batched update's memory
        'axes': [],
        # Observations to compute + stack per grid point (derived + `analysis` diagnostics).
        # NOTE: this block duplicates utils.parse_exploration — should be consolidated onto it.
        'record': [str(r) for r in (getattr(expl, 'record', None) or [])],
    }
    # Schema: space is keyed by parameter (optional for trial-only explorations)
    axes_list = as_list(expl.space)
    from tvbo.utils import range_point_count as _resolve_n
    from tvbo.behaviour.experiment import axis_values as _axis_values
    for axis in axes_list:
        domain = axis.domain
        explored_values = axis.explored_values
        _el_domains = getattr(axis, 'element_domains', None) or []
        _builder = getattr(axis, 'builder', None)
        _values = _axis_values(axis)
        # Collapses the axis by a statistic instead of keeping it as a grid dim, carried into the axis metadata so the result knows which dim to reduce and how.
        _reduce = getattr(axis, 'reduce', None)
        _reduce_stat = (str(getattr(_reduce, 'statistic', None) or 'mean')
                        if _reduce is not None else None)
        # element_domains satisfy the axis with either explored_values or lo/hi/n bounds, the expansion below reading either.
        assert domain or explored_values or _el_domains or _builder is not None or _values is not None or from_experiment_branch, \
            f"exploration axis requires domain, explored_values, values, element_domains, or builder for {axis.parameter} (or initial_state source_point='branch', which supplies the axis values)"
        pname = str(axis.parameter)
        # Dotted reference (== the Exploration.space key); the ExplorationResult axis
        # label uses this so grid coords are named consistently across backends, while
        # the grid state path below uses the bare `pname`.
        _axis_label = pname
        # The scope the axis binds in, by the one rule a pin of the axis reads too, so a kit pins every axis this grid sweeps.
        _scope, _scope_prefix, _scope_leaf = axis_scope(pname, couplings=all_couplings, external=external_input_keys, model=model)
        source_key = None
        is_coupling_param = False
        is_external_param = False
        is_network_param = False
        graph_leaf = None
        is_ic = False
        ic_row = None
        is_noise_param = False
        if _scope == 'noise':
            # `noise.sigma` binds the amplitude leaf on the noise object directly — no wrapper, and `_axis_label` keeps the declared path so grid coords stay named as written.
            is_noise_param = True
            pname = noise_axis_param(pname)
            if not has_noise:
                raise ValueError(
                    f"exploration axis '{axis.parameter}': this experiment declares no "
                    f"noise, so there is no amplitude to sweep. Declare a noise sigma on "
                    f"a state variable (or on the integration) to sweep it."
                )
            if len(set(noise_sigma_targeted)) > 1:
                raise ValueError(
                    f"exploration axis '{axis.parameter}': this experiment declares a "
                    f"HETEROGENEOUS noise amplitude ({noise_sigma_per_state}), and one swept "
                    f"scalar would overwrite that whole per-state profile — every targeted "
                    f"state would be driven at the same amplitude, silently answering a "
                    f"different question than the one declared. Sweep a scale factor, or "
                    f"declare one sigma shared by every targeted state variable."
                )
        elif _scope == 'network':
            # Split on the first dot so the remainder stays a full attribute path; rsplit would leave a prefix that no longer matches the scope and fall through as a wrong-scope write.
            is_network_param = True
            graph_leaf = network_axis_leaf(pname)
            # `pname` only names the axis' override kwarg, so sanitize it to an identifier; `_axis_label` keeps the declared dotted path for the grid coords.
            pname = re.sub(r'\W', '_', pname[len('network.'):])
        elif _scope == 'initial_conditions':
            # A deterministic IC ensemble, one trajectory per swept value, distinct from the stochastic n_trials ensemble.
            is_ic = True
            _ic_sv = initial_conditions_axis_sv(axis.parameter)
            _ic_state_key = _ic_sv if n_modes == 1 else f"{_ic_sv}__mode0"
            assert _ic_state_key in state_names, (
                f"exploration axis '{axis.parameter}': unknown state variable "
                f"'{_ic_sv}' (state variables: {', '.join(state_names)})."
            )
            # A distributed SV is resampled every run, which would overwrite the swept value and degenerate the ensemble.
            if _ic_sv in sv_distribution_info:
                raise ValueError(
                    f"exploration axis '{axis.parameter}': state variable '{_ic_sv}' "
                    f"also declares a distribution, which resamples its initial value "
                    f"per run and would overwrite the swept value. Drop the distribution "
                    f"to sweep the initial condition deterministically, or drop the axis "
                    f"to keep the stochastic n_trials ensemble."
                )
            ic_row = state_names.index(_ic_state_key)
            pname = re.sub(r'\W', '_', _ic_sv)
        elif '.' in pname:
            prefix, pname = _scope_prefix, _scope_leaf
            is_coupling_param = _scope == 'coupling'
            is_external_param = _scope == 'external'
            # An unrecognised scope would fall through to the dynamics path with the prefix DISCARDED, so `nosie.sigma` silently sweeps a model's own `sigma` instead of the noise.
            if _scope is None:
                raise ValueError(
                    f"exploration axis '{axis.parameter}': unknown scope '{prefix}'. The reserved "
                    f"scopes are 'noise.', 'network.', 'initial_conditions.' and "
                    f"'execution.random_seed'; otherwise a dotted parameter names this experiment's "
                    f"dynamics ('{model.name}'), one of its couplings "
                    f"({', '.join(sorted(all_couplings)) if all_couplings else 'none declared'}), "
                    f"or one of its external inputs "
                    f"({', '.join(sorted(external_input_keys)) if external_input_keys else 'none declared'})."
                )
            source_key = _to_ci_key(prefix) if is_coupling_param else prefix
        # Which grid sub-object this axis binds on and the leaf within it, stated ONCE for every append site below, so two axis shapes cannot disagree about scope.
        _scope_keys = {
            'is_coupling': is_coupling_param,
            'is_network': is_network_param,
            'graph_leaf': graph_leaf,
            'is_noise': is_noise_param,
            'is_external': is_external_param,
            'coupling_key': source_key if is_coupling_param else None,
            'external_key': source_key if is_external_param else None,
            'dynamics_key': source_key if (not is_coupling_param and not is_network_param and not is_external_param and source_key) else None,
            'element_idx': None,
            'reduce': _reduce_stat,
        }
        if is_coupling_param:
            refuse_unknown_axis_parameter(str(axis.parameter), f"coupling '{prefix}'", pname, (p.name for p in (all_couplings[prefix].parameters or {}).values()))
        elif is_external_param:
            refuse_unknown_axis_parameter(str(axis.parameter), f"external input '{prefix}'", pname, external_input_parameters[prefix])
        elif source_key == 'execution':
            refuse_unknown_axis_parameter(str(axis.parameter), "the execution", pname, ("random_seed",))
        elif not (is_network_param or is_noise_param or is_ic):
            refuse_unknown_axis_parameter(str(axis.parameter), f"the dynamics '{model.name}'", pname, param_names)
        # A parameter that declares its start is written from it at build time and in every seed cell, so an axis on it, or on what its equation reads, is refused.
        if is_coupling_param:
            refuse_axis_on_parameter_start(str(axis.parameter), 'coupling', prefix, pname, parameter_start_groups)
        elif not (is_network_param or is_noise_param or is_external_param or is_ic or source_key == 'execution'):
            refuse_axis_on_parameter_start(str(axis.parameter), 'dynamics', None, pname, parameter_start_groups)
        if is_network_param and graph_leaf == 'weights' and edge_parameter_starts:
            raise ValueError(
                f"exploration axis '{axis.parameter}': a parameter of this experiment draws one value per connection on the network's edges, "
                f"and a swept weight matrix could change which entries are edges from cell to cell. Drop the axis, or declare the parameter without a distribution."
            )
        # The values come from the source run's recorded branch rather than a domain here, so the analysis restarts on exactly the points that were computed.
        if from_experiment_branch and not (domain or explored_values or _el_domains or _builder is not None or _values is not None):
            exp_info['axes'].append({
                'name': pname,
                'label': _axis_label,
                'is_branch': True,
                **_scope_keys,
            })
            continue
        # Before the builder branch: a seed axis bakes its integers into the grid at CODEGEN, and the generic parameter path would leave every cell identical under a real-looking ensemble dimension.
        if source_key == 'execution' and pname == 'random_seed' and _builder is not None:
            _bc = getattr(_builder, 'callable', None)
            _bargs = dict(_builder.arguments.items()) if getattr(_builder, 'arguments', None) else {}
            _deferred = [str(_n) for _n, _a in _bargs.items()
                         if getattr(_a, 'used', None) is not None
                         or (isinstance(getattr(_a, 'value', _a), str)
                             and 'observations.' in str(getattr(_a, 'value', _a)))]
            if _deferred:
                raise ValueError(
                    "exploration axis 'execution.random_seed' has a builder whose "
                    "argument(s) %s resolve at run time, but the seed values are baked "
                    "into the grid at codegen. Give the builder literal arguments, or "
                    "state the seeds with `explored_values:`/`domain:`." % _deferred
                )
            import importlib as _importlib
            import json as _json
            _bkwargs = {}
            for _an, _arg in _bargs.items():
                _av = _arg.value if hasattr(_arg, 'value') else _arg
                try:
                    _bkwargs[str(_an)] = _json.loads(_json.dumps(_av))
                except Exception:
                    _bkwargs[str(_an)] = _av
            explored_values = [int(_v) for _v in
                               getattr(_importlib.import_module(_bc.module), _bc.name)(**_bkwargs)]
            _builder = None

        # Referenced values and a callable's stacked values materialise at runtime, routed through the normal grid path as a DataAxis so they inherit sharding and batching with no special case.
        if _values is not None:
            exp_info['axes'].append({
                'name': pname,
                'label': _axis_label,
                'builder_expr': "_bdv(%r)" % str(axis.parameter),
                'referenced': True,
                **_scope_keys,
            })
            continue
        if _builder is not None:
            _bc = getattr(_builder, 'callable', None)
            assert _bc is not None and getattr(_bc, 'module', None) and getattr(_bc, 'name', None), \
                f"builder for exploration axis '{axis.parameter}' requires callable: {{name, module}}"
            import json as _json
            _arg_strs = []
            for _an, _arg in (_builder.arguments.items() if getattr(_builder, 'arguments', None) else []):
                # Resolved on the Python side and looked up at runtime, so a cross-experiment argument is never inlined into the code.
                if getattr(_arg, 'used', None) is not None:
                    _arg_strs.append("%s=_bdv(%r)" % (str(_an), "%s::%s" % (str(axis.parameter), str(_an))))
                    continue
                _av = _arg.value if hasattr(_arg, 'value') else _arg
                if isinstance(_av, str) and 'observations.' in _av:
                    _arg_strs.append("%s=_bov(%r)" % (str(_an), _av.split('observations.', 1)[1]))
                else:
                    _arg_strs.append("%s=%r" % (str(_an), _av))
            exploration_builder_modules.add(_bc.module)
            exp_info['axes'].append({
                'name': pname,
                'label': _axis_label,
                'builder_expr': "%s.%s(%s)" % (_bc.module, _bc.name, ", ".join(_arg_strs)),
                **_scope_keys,
            })
            continue
        # Each cell reseeds the solver's PRNG key, so a random-seed sweep is a real per-trial noise ensemble rather than a no-op parameter.
        if source_key == 'execution' and pname == 'random_seed':
            # With no noise, or a strategy whose body never reaches the grid binding, every cell comes out identical under a genuine-looking ensemble dimension, so fail rather than ship a fake one.
            _bypasses_grid = _bypasses_grid_of(experiment, expl)
            # A parameter or an initial state drawn under the run's seed is a consumer too: every cell draws its own.
            _seed_unread = not has_noise and not seeded_parameter_starts and not seeded_initial_states
            if _seed_unread or _bypasses_grid:
                _why = (
                    "this experiment's integration declares no noise (every state's "
                    "sigma is 0) and draws no parameter or initial state under the run's seed" if _seed_unread else
                    "this exploration's body (strategy %r) never reaches the per-cell grid "
                    "binding that applies the seed" % str(getattr(expl, 'strategy', None) or 'grid')
                )
                raise ValueError(
                    "exploration axis 'execution.random_seed' has no consumer in "
                    "exploration %r: the seed keys the solver's noise and every draw that "
                    "follows the run's seed, but %s, so every cell would produce an identical result. Either "
                    "make the seed reachable (give the integration noise, and use the "
                    "default grid strategy), or drop the axis and vary the ensemble "
                    "through a mechanism that does apply here (e.g. Exploration.n_trials "
                    "with a StateVariable.distribution for an initial-condition "
                    "ensemble)."
                    % (str(getattr(expl, 'name', None) or '<unnamed>'), _why)
                )
            if explored_values:
                _seed_vals = [int(v) for v in explored_values]
            else:
                _slo = int(domain.lo) if (domain and domain.lo is not None) else 0
                _seed_vals = [_slo + _i for _i in range(_resolve_n(domain))]
            for _seed_val in _seed_vals:
                refuse_seed_outside_key_range(_seed_val, "exploration %r: execution.random_seed" % str(getattr(expl, 'name', None) or '<unnamed>'))
            exp_info['axes'].append({
                'name': 'random_seed',
                'label': _axis_label,
                'is_seed': True,
                'is_coupling': False,
                'coupling_key': None,
                'element_idx': None,
                'values': _seed_vals,
                'n': len(_seed_vals),
                'reduce': _reduce_stat,
            })
            continue
        # The grid binding writes the value into a dummy slot and the wrapper injects it into the state variable's row, so each cell starts from its own IC.
        if is_ic:
            if explored_values:
                _ic_vals = [float(v) for v in explored_values]
                exp_info['axes'].append({
                    'name': pname, 'label': _axis_label,
                    'is_ic': True, 'ic_row': ic_row,
                    'values': _ic_vals, 'n': len(_ic_vals),
                    'is_coupling': False, 'element_idx': None,
                    'reduce': _reduce_stat,
                })
            else:
                assert domain and domain.lo is not None and domain.hi is not None, \
                    (f"initial_conditions axis '{axis.parameter}' requires explored_values "
                     f"or a domain with lo/hi")
                _ic_n = _resolve_n(domain)
                exp_info['axes'].append({
                    'name': pname, 'label': _axis_label,
                    'is_ic': True, 'ic_row': ic_row,
                    'lo': float(domain.lo), 'hi': float(domain.hi), 'n': _ic_n,
                    'is_coupling': False, 'element_idx': None,
                    'reduce': _reduce_stat,
                })
            continue
        # A per-node dynamics parameter fans out to one element axis per node (K → K_el0…); a SCOPED axis never does, since its leaf lives on the graph, the noise or an external input, not on the model that happens to declare the same name.
        is_hetero_param = (not is_coupling_param and not is_network_param and not is_noise_param
                           and not is_external_param
                           and pname in dyn_param_shapes
                           and 'n_nodes' in dyn_param_shapes[pname])
        if is_hetero_param:
            _n = n_nodes
            _el_domains = getattr(axis, 'element_domains', None) or []
            # Build element→domain lookup: keyed by Range.element if set, else positional
            _el_dom_map = {}
            for _edi, _ed in enumerate(_el_domains):
                _ek = getattr(_ed, 'element', None)
                _ek = _ek if _ek is not None else _edi
                _el_dom_map[_ek] = _ed
            for _ei in range(_n):
                # An element with no domain of its own and no shared one is not swept: it keeps the parameter's declared value.
                if _el_dom_map.get(_ei) is None and not explored_values and domain is None:
                    continue
                ax_entry = {
                    'name': pname,
                    'label': _axis_label,
                    'is_coupling': False,
                    'coupling_key': None,
                    'dynamics_key': source_key if source_key else None,
                    'element_idx': _ei,
                    'reduce': _reduce_stat,
                }
                # Per-element explored_values from element_domains override shared ones
                _dom_ei = _el_dom_map.get(_ei, None)
                _el_ev = getattr(_dom_ei, 'explored_values', None) if _dom_ei else None
                if _el_ev:
                    vals = [float(v) for v in _el_ev]
                    ax_entry['values'] = vals
                    ax_entry['n'] = len(vals)
                elif explored_values:
                    vals = [float(v) for v in explored_values]
                    ax_entry['values'] = vals
                    ax_entry['n'] = len(vals)
                else:
                    # Use per-element domain if available (by element key), else shared domain
                    _dom = _el_dom_map.get(_ei, domain)
                    assert _dom.lo is not None, f"domain.lo required for {axis.parameter}[{_ei}]"
                    assert _dom.hi is not None, f"domain.hi required for {axis.parameter}[{_ei}]"
                    n = _resolve_n(_dom)
                    ax_entry['lo'] = float(_dom.lo)
                    ax_entry['hi'] = float(_dom.hi)
                    ax_entry['n'] = n
                exp_info['axes'].append(ax_entry)
        else:
            if explored_values:
                vals = [float(v) for v in explored_values]
                exp_info['axes'].append({
                    'name': pname,
                    'label': _axis_label,
                    'values': vals,
                    'n': len(vals),
                    **_scope_keys,
                })
            else:
                assert domain.lo is not None, f"domain.lo required for {axis.parameter}"
                assert domain.hi is not None, f"domain.hi required for {axis.parameter}"
                n = _resolve_n(domain)
                if getattr(domain, 'log_scale', False):
                    # Honor log_scale: emit explicit log-spaced values (DataAxis).
                    import numpy as _np
                    _lo, _hi = float(domain.lo), float(domain.hi)
                    assert _lo > 0, f"log_scale requires domain.lo > 0 for {axis.parameter}"
                    _vals = [float(v) for v in _np.logspace(_np.log10(_lo), _np.log10(_hi), n)]
                    exp_info['axes'].append({
                        'name': pname,
                        'label': _axis_label,
                        'values': _vals,
                        'n': n,
                        **_scope_keys,
                    })
                else:
                    exp_info['axes'].append({
                        'name': pname,
                        'label': _axis_label,
                        'lo': float(domain.lo),
                        'hi': float(domain.hi),
                        'n': n,
                        **_scope_keys,
                    })
    observable = expl.observable
    if observable:
        # FunctionCall: function attribute references the function
        func = observable.function
        func_name = func.name if hasattr(func, 'name') else str(func) if func else None
        args = observable.arguments or {}

        if args:
            from tvbo.templates.tvboptim.utils import parse_observable_args

            exp_info['observable_type'] = 'function_call'
            exp_info['observable_func'] = func_name
            exp_info['observable_args'] = parse_observable_args(args)
        else:
            # Simple observation reference (function: obs_name, no arguments)
            exp_info['observable_type'] = 'observation'
            exp_info['observable'] = func_name
            exp_info['output_key'] = get_pipeline_output_key(func_name) if func_name else None

    # Algorithms explicitly wired to this exploration (Exploration.algorithms).
    # Each runs AT EACH sweep point (sequentially) before the observable is
    # computed — e.g. FIC re-tuning J_i at every E/I ratio. Fully declarative:
    # name + n_iterations + hyperparameters are read from experiment.algorithms.
    exp_info['algorithms'] = []
    _exp_algos = dict(experiment.algorithms.items()) if experiment.algorithms else {}
    for _alg_name in (list(expl.algorithms) if getattr(expl, 'algorithms', None) else []):
        _alg = _exp_algos.get(_alg_name) or _exp_algos.get(safe_name(_alg_name))
        assert _alg is not None, f"exploration '{exp_info['name']}' wires unknown algorithm '{_alg_name}'"
        _hp = {}
        for _h in (getattr(_alg, 'hyperparameters', None) or []):
            _hp[str(_h.name)] = float(_h.value) if getattr(_h, 'value', None) is not None else 0.0
        _nit = getattr(_alg, 'n_iterations', None)
        assert _nit is not None, f"algorithm '{_alg_name}' missing n_iterations"
        # Classified as the flat path does, so the exploration call site forwards the same inputs.
        _alg_inp, _alg_netobs = classify_network_obs_inputs(get_all_observations_from_algo(_alg, _exp_algos), observations_dict)
        _sp = getattr(_alg, 'simulation_period', None)
        if _sp is None:
            raise ValueError(f"Algorithm '{_alg_name}' requires 'simulation_period' in YAML")
        # Every update rule's target with the coupling it lives on (None = dynamics), so each cell records the value its tuning reached.
        _tgt_cp2k = coupling_param_keys(getattr(getattr(experiment, 'network', None), 'coupling', None), _to_ci_key)
        _tgt_algos = [_alg] + [_exp_algos.get(str(getattr(_inc, 'algorithm', _inc))) for _inc in (getattr(_alg, 'includes', None) or [])]
        _targets = []
        for _ta in [_a for _a in _tgt_algos if _a is not None]:
            for _rule in (getattr(_ta, 'update_rules', None) or []):
                _tpn = str(getattr(_rule.target_parameter, 'name', _rule.target_parameter))
                if _tpn not in [_t[0] for _t in _targets]:
                    _targets.append((_tpn, _tgt_cp2k.get(_tpn)))
        exp_info['algorithms'].append({
            'name': safe_name(_alg_name),
            'n_iterations': int(_nit),
            'hyperparams': _hp,
            'input_names': _alg_inp,
            'network_obs_inputs': _alg_netobs,
            'simulation_period': float(_sp),
            'targets': _targets,
        })

    # Search strategy: 'grid' (default, exhaustive) or 'nsga2' (pymoo multi-objective).
    exp_info['strategy'] = str(getattr(expl, 'strategy', None) or 'grid')
    exp_info['objectives'] = [str(o) for o in (getattr(expl, 'objectives', None) or [])]
    # from_previous seeds each point from the preceding point's settled state, and sweep_direction sets the traversal order.
    exp_info['sweep_seeding'] = str(getattr(expl, 'sweep_seeding', None) or 'independent')
    exp_info['sweep_direction'] = str(getattr(expl, 'sweep_direction', None) or 'up')
    if exp_info['strategy'] == 'nsga2':
        assert exp_info['objectives'], f"nsga2 exploration '{exp_info['name']}' requires objectives"
        # Resolve each decision axis to a tvboptim state path (+ optional log10 decode).
        _nsga_axes = []
        for _axis in axes_list:
            _adom = _axis.domain
            assert _adom is not None and _adom.lo is not None and _adom.hi is not None, \
                f"nsga2 axis '{_axis.parameter}' requires domain lo/hi"
            _apath = _parameter_keypath(_axis.parameter)
            _nsga_axes.append({
                'path': _apath, 'label': str(_axis.parameter), 'lo': float(_adom.lo), 'hi': float(_adom.hi),
                'transform': str(getattr(_axis, 'transform', None) or 'none'),
            })
        exp_info['nsga2_axes'] = _nsga_axes
        # GA hyperparameters, keyed by name in Exploration.parameters.
        _default_pop = context.get('n_workers', 8)
        _ga = {'population_size': _default_pop, 'num_generations': 40, 'seed': 42,
               'reference_point': [1.0e6] * len(exp_info['objectives'])}
        for _gpn, _gpv in iter_parameter_values(expl.parameters):
            if _gpn == 'reference_point':
                _ga['reference_point'] = [float(v) for v in _gpv]
            elif _gpn in ('population_size', 'num_generations', 'seed'):
                _ga[_gpn] = int(_gpv)
            else:
                _ga[_gpn] = float(_gpv)
        exp_info['ga'] = _ga
    elif exp_info['strategy'] == 'adiabatic_scan':
        # Adiabatic bifurcation scan: one swept axis (from `space`) plus an observed-signal
        # expression and envelope settings carried on Exploration.parameters (Parameter.value
        # accepts strings and numbers). Delegates to tvboptim's adiabatic_scan at codegen.
        assert exp_info['axes'], f"adiabatic_scan exploration '{exp_info['name']}' requires one space axis"
        from tvbo.templates.tvboptim.utils import get_recorded_variable_names as _grvn_adia
        _ap = dict(iter_parameter_values(expl.parameters))
        _asig = _ap.get('signal')
        assert _asig, f"adiabatic_scan '{exp_info['name']}' requires a 'signal' parameter (e.g. signal: {{value: 'y1 - y2'}})"
        _, _, _adia_vars = _grvn_adia(model, experiment)
        exp_info['adiabatic'] = {
            'axis': exp_info['axes'][0],
            'signal_code': render_adiabatic_signal(str(_asig), _adia_vars),
            'segment_time': float(_ap.get('segment_time', 2000.0)),
            'skip': float(_ap.get('transient_time', 1000.0)),
            'bothways': bool(int(float(_ap.get('bothways', 1)))),
        }
        # A preset over the warm-start controls, normalised onto sweep_seeding and sweep_direction so one renderer drives both.
        exp_info['sweep_seeding'] = 'from_previous'
        exp_info['sweep_direction'] = 'bidirectional' if exp_info['adiabatic']['bothways'] else 'up'
    # Each recorded observation must be a single-source, single-step trajectory reduction, becoming a statistic over the settled rollout of its source.
    if exp_info['sweep_seeding'] == 'from_previous' and 'adiabatic' not in exp_info:
        assert len(exp_info['axes']) == 1, \
            f"warm-start '{exp_info['name']}' requires exactly one swept axis"
        assert exp_info['record'], \
            f"warm-start '{exp_info['name']}' (sweep_seeding=from_previous) requires record: [...]"
        _ws_records = []
        _ws_analysis = []
        for _rn in exp_info['record']:
            _obs = _all_observations.get(_rn)
            assert _obs is not None, \
                f"warm-start '{exp_info['name']}' records unknown observation '{_rn}'"
            # Each swept value's carried settled state seeds the analysis solve, so the exponents are measured on the continued branch rather than a cold start.
            if _rn in analysis_observation_names:
                _ws_analysis.append(_lyap_meta(_rn, f"warm-start '{exp_info['name']}'"))
                continue
            _src = [str(s) for s in (getattr(_obs, 'source', None) or [])]
            _pipe = list(getattr(_obs, 'pipeline', None) or [])
            _cal = getattr(_pipe[0], 'callable', None) if _pipe else None
            assert len(_src) == 1 and len(_pipe) == 1 and _cal is not None and getattr(_cal, 'module', None), \
                (f"warm-start record '{_rn}' must be a single-source, single-callable trajectory "
                 "reduction with a module, or an analysis observation (analysis rides the scan as a "
                 "post-scan pass; multi-source pipeline observations are not supported on the scan)")
            _ws_records.append({'name': _rn, 'call': settled_rollout_call(
                f"warm-start '{exp_info['name']}' records '{_rn}'", f"{_cal.module}.{_cal.name}", _pipe[0].arguments, _src[0], var_names, _all_observations)})
        exp_info['warmstart_records'] = _ws_records
        exp_info['warmstart_analysis'] = _ws_analysis
        exp_info['warmstart_segment'] = float(getattr(experiment.integration, 'duration', 1000.0))
        exp_info['warmstart_skip'] = float(getattr(experiment.integration, 'transient_time', 0.0) or 0.0)
    # Each cell restarts the analysis from one branch point, so it shards across array tasks, reusing the warm-start post-scan pass with values from the loaded branch.
    if from_experiment_branch:
        exp_info['branch_seed'] = True
        assert len(exp_info['axes']) == 1 and exp_info['axes'][0].get('is_branch'), \
            (f"branch exploration '{exp_info['name']}' requires exactly one axis whose values are "
             "supplied by the from_experiment branch (declare `space: [{parameter: <the source's "
             "swept parameter>}]` with no domain)")
        assert exp_info['record'], \
            f"branch exploration '{exp_info['name']}' requires record: [...] (the analysis to restart)"
        _b_analysis = []
        for _rn in exp_info['record']:
            assert _rn in analysis_observation_names, \
                (f"branch exploration '{exp_info['name']}' records '{_rn}'; only analysis observations "
                 "(e.g. lyapunov) can be restarted per branch point. Trajectory-reduction observations "
                 "belong on the source scan that produced the branch.")
            _b_analysis.append(_lyap_meta(_rn, f"branch exploration '{exp_info['name']}'"))
        exp_info['warmstart_analysis'] = _b_analysis
    explorations.append(exp_info)

# A network built anew for each trial gives every trial of an ensemble its own weights, and its own tract lengths where they vary, which the run stacks on the host (SimulationExperiment.network_realisations).
from tvbo.classes.network import realised_per_trial as _realised_per_trial
trial_network = _realised_per_trial(network) and any(_x['n_trials'] > 1 for _x in explorations)
if trial_network and use_sparse:
    raise ValueError(
        "network.realisation: trial runs every trial on a dense graph: each trial's weights replace the graph's on one set of edges, which a sparse graph stores once. "
        "Drop `graph_representation: sparse`."
    )
for _x in explorations if trial_network else []:
    if _x['n_trials'] > 1 and _x['algorithms']:
        raise ValueError(
            f"exploration {_x['name']!r} wires an algorithm into an ensemble whose network is built anew for each trial (`realisation: trial`), and the algorithm tunes each cell once on one network. "
            "Run the ensemble without the algorithm, or build the network once per run."
        )
    _replaced = [ax.get('label', ax['name']) for ax in _x['axes'] if ax.get('is_network') and ax.get('graph_leaf') in ('weights', 'lengths')]
    if _x['n_trials'] > 1 and _replaced:
        raise ValueError(
            f"exploration {_x['name']!r} sweeps {_replaced} on a network built anew for each trial (`realisation: trial`), whose trials each replace the weights and tract lengths with their own. "
            "Sweep the generator's or the transform's parameters in experiments of their own, or build the network once per run."
        )

# Optimizations that depend on an Exploration front → per-seed parallel refinement.
# Build the refine metadata (seed axes from the exploration, free-param paths from the
# optimization) so render_refine can emit the ParallelExecution-over-the-front body.
import math as _math
refine_infos = {}
_expl_by_name = {e['name']: e for e in explorations}
for _opt in optim_list:
    _do_name = seed_name(_opt)
    _expl = _expl_by_name.get(safe_name(_do_name)) if _do_name else None
    if not _expl or _expl.get('strategy') != 'nsga2':
        continue
    _seed_axes = [{'path': ax['path'], 'transform': ax['transform'], 'col': _i}
                  for _i, ax in enumerate(_expl['nsga2_axes'])]
    _seed_paths = set(ax['path'] for ax in _seed_axes)
    _fps = []
    for _fp in (_opt.free_parameters or []):
        _fpn = str(_fp.parameter).rsplit('.', 1)[-1]
        _fpath = _parameter_keypath(_fp.parameter)
        _dom = getattr(_fp, 'domain', None)
        def _bnd(v):
            if v is None:
                return None
            fv = float(v)
            return 'jnp.inf' if _math.isinf(fv) and fv > 0 else ('-jnp.inf' if _math.isinf(fv) else fv)
        _fps.append({
            'name': _fpn, 'path': _fpath,
            'hetero': bool(getattr(_fp, 'heterogeneous', False)),
            'lo': _bnd(_dom.lo) if _dom else None,
            'hi': _bnd(_dom.hi) if _dom else None,
            'seeded': _fpath in _seed_paths,
        })
    # Metric observations from the loss arguments (fc-correlation and freq-gradient terms).
    _loss_obs = [str(k) for k in ((getattr(_opt, 'loss', None) and _opt.loss.arguments) or {}).keys()]
    _fc_obs = next((o for o in _loss_obs if 'fc' in o.lower()), _loss_obs[0] if _loss_obs else 'fc_corr_val')
    _freq_obs = next((o for o in _loss_obs if 'freq' in o.lower() or 'grad' in o.lower()),
                     _loss_obs[-1] if _loss_obs else 'freq_grad_corr')
    refine_infos[safe_name(_opt.name)] = {
        'name': safe_name(_opt.name), 'exploration': _expl['name'],
        'seed_axes': _seed_axes, 'free_params': _fps, 'objectives': list(_expl['objectives']),
        'parameter_dims': _parameter_dims(_fitted_parameters(_opt, experiment, all_couplings)),
        'optimizer': optimization_stages[0]['algorithm'] if optimization_stages else 'adam',
        'optimizer_kwargs': optimization_stages[0]['optimizer_kwargs'] if optimization_stages else {},
        'learning_rate': optimization_stages[0]['learning_rate'] if optimization_stages else 0.001,
        'max_steps': optimization_stages[0]['max_iterations'] if optimization_stages else 200,
        'opt_mode': opt_mode, 'n_nodes': n_nodes, 'n_workers': n_workers,
        'fc_obs': _fc_obs, 'freq_obs': _freq_obs, 'state_names': state_names,
    }
# Search-family codegen flags. `has_nsga2` gates the pymoo import + the nsga2 partial;
# a refine optimization (depends_on an Exploration front) replaces the standard
# single-state stage loop with a per-seed parallel sweep over the Pareto front.
has_nsga2 = any(e.get('strategy') == 'nsga2' for e in explorations)
has_warmstart = any(e.get('sweep_seeding') == 'from_previous' for e in explorations)
has_refine = len(refine_infos) > 0
if has_refine and opt_integration is not None:
    raise NotImplementedError(f"optimization {optim_list[0].name!r} refines the points of an exploration, which runs at the experiment's integration, and states an integration of its own. Leave it out.")
refine_info = list(refine_infos.values())[0] if refine_infos else None
if timing:
    from tvbo.templates.tvboptim.utils import refuse_untimed_parts
    refuse_untimed_parts(explorations, forward_run=not has_algorithms)

# A multi-start fit (Optimization.starts), the experiment's one optimization, resolved or refused here; the run emits it in place of the single fit.
starts_info = None
if optim_list and getattr(optim_list[0], 'starts', None) is not None:
    starts_info = resolve_optimization_starts(optim_list[0], optimization_stages[0], _expl_by_name, _parameter_keypath, has_noise)

has_observations = len(observations) > 0

# Parse observations - these only have source (state variable), no derived observations
def _first_source_name(obs):
    src = getattr(obs, 'source', None)
    if not src:
        return None
    if isinstance(src, (list, tuple)):
        src = src[0] if src else None
    if src is None:
        return None
    return src.name if hasattr(src, 'name') and src.name else str(src)

obs_list = []
for obs_name, obs in observations.items():
    obs_info = {
        'name': obs_name,
        'label': obs.label or '',
        'description': obs.description or '',
        'source': _first_source_name(obs),
        'equation': obs.equation.rhs if obs.equation else None,
    }
    obs_list.append(obs_info)

# Modules the emitted code calls by dotted name; nothing else in the emit would pull them in, so an unimported one is a NameError at the first swept cell.
derived_obs_modules = set()
for dobs_name, dobs in list(derived_observations_dict.items()) + list(trial_reduced_dict.items()):
    if dobs.pipeline:
        for stage in dobs.pipeline:
            c = getattr(stage, 'callable', None)
            if c:
                call_module = getattr(c, 'module', None)
                if call_module:
                    derived_obs_modules.add(call_module)
derived_obs_modules |= exploration_builder_modules

# First coupling name for docstring
first_coupling_name = list(all_couplings.keys())[0] if all_couplings else 'None'
%>
"""${dynamics_class} tvboptim Experiment."""
import os
import copy
import functools  # render_expression emits functools.reduce for Min/Max over lists
import logging
import time  # per-phase elapsed in the run log (tuning vs post-tuning wall-time)

# Shares the ``tvbo`` logger hierarchy, so ``TVBO_LOG_LEVEL`` controls it the same way in-process and standalone.
logger = logging.getLogger("tvbo.run")

% if jax_platform:
os.environ.setdefault("JAX_PLATFORMS", "${jax_platform}")  # from execution.accelerator=${accelerator}; 'auto' would let JAX detect
% endif
import jax
## Set on and off, so a run after another in one process does not compute at the precision of the one before.
jax.config.update("jax_enable_x64", ${enable_x64})  # from execution.precision
import jax.numpy as jnp
import jax.scipy.signal
import equinox as eqx
import numpy as np
from typing import Tuple, Dict, Any, Optional, Callable, List

from tvboptim.experimental.network_dynamics import Network, prepare, solve
from tvboptim.experimental.network_dynamics.result import NativeSolution
from tvboptim.experimental.network_dynamics.core.bunch import Bunch
from tvboptim.experimental.network_dynamics.dynamics.base import AbstractDynamics
from tvboptim.experimental.network_dynamics.coupling.base import InstantaneousCoupling, DelayedCoupling
% if has_stimulus_events:
from tvboptim.experimental.network_dynamics.external_input.base import AbstractExternalInput
% endif
% if has_data_events:
from tvboptim.experimental.network_dynamics.external_input.data import DataInput
% endif
% if has_delay:
from tvboptim.experimental.network_dynamics.graph import DenseDelayGraph, DenseLengthGraph, SparseDelayGraph
% else:
from tvboptim.experimental.network_dynamics.graph import DenseGraph, SparseGraph
% endif
% if use_sparse:
from jax.experimental.sparse import BCOO
% endif
${solver_import}
% if opt_integration is not None and opt_solver_import != solver_import:
${opt_solver_import}
% endif
% if has_state_bounds:
from tvboptim.experimental.network_dynamics.solvers import BoundedSolver
% endif
% if noise_cov:
from tvbo.classes.correlated_noise import CorrelatedNoiseSolver, covariance_factor, fold_amplitudes
% endif
% if model_resets:
from tvbo.classes.solver_wrappers import ModelEventSolver
% endif
% if has_noise:
from tvboptim.experimental.network_dynamics.noise import AdditiveNoise
% endif

% if has_optimization:
import optax
from tvboptim.types import Parameter, BoundedParameter
from tvboptim.optim.optax import OptaxOptimizer
from tvboptim.optim.callbacks import MultiCallback, SavingLossCallback, SavingParametersCallback
from tvbo.classes.optimization import optax_optimizer
from tvbo.templates.tvboptim.callbacks import LoggingProgressCallback, WallTimeCallback
% if starts_info:
from tvbo.templates.tvboptim.fitting import fit_lanes, lane_state, select_lane, starts_result, uniform_starts
% endif
% if has_refine:
from tvbo.templates.tvboptim.fitting import seeded_fits_result
% endif
% endif
% if trajectory_observations:
from tvbo.templates.tvboptim.callbacks import resolve_exploration_n_vmap   # saved iterates → vmap width within the memory budget
% endif
% if has_explorations:
from tvboptim.types import Space, GridAxis, DataAxis, AbstractAxis
from tvboptim.execution import ParallelExecution, SequentialExecution
from tvbo.templates.tvboptim.callbacks import cell_coordinates, progress_ticker, resolve_exploration_n_pmap, resolve_exploration_n_vmap, stack_grid_cells, sweep_slice   # each cell's axis values, an array-valued axis by point index; grid-batch progress; n_parallel → vmap width and replica count; grid cells → one stacked pytree; a run's shard or sample → a slice of the sweep
% endif
% if _dataset_on_device:
from tvbo.templates.tvboptim.callbacks import resolve_cohort_batch_size   # dataset.batch_size → subjects per on-device batch
% endif
% if has_nsga2:
# Multi-objective search (Exploration.strategy == 'nsga2') + Pareto-seeded refinement.
import numpy as _np
import xarray as xr
from pymoo.core.problem import Problem as _Problem
from pymoo.algorithms.moo.nsga2 import NSGA2 as _NSGA2
from pymoo.optimize import minimize as _pymoo_minimize
from pymoo.indicators.hv import HV as _HV
from tvbo.templates.tvboptim.callbacks import device_split   # a declared width → pmap replicas on the devices present × vmap lanes
% endif
% if has_warmstart or from_working_point:
# The shared warm-start primitive, also used by from_working_point to ramp to a working point.
from tvboptim.experimental.network_dynamics.analysis import adiabatic_scan as _adiabatic_scan
% endif
% for mod in sorted(derived_obs_modules):
import ${mod}
% endfor

# Result classes from tvbo
from tvbo.data.types import SimulationResult, AlgorithmResult, OptimizationResult, ExplorationResult
% if timing:
from tvbo.run.timing import RunTiming
% endif
% if has_inference:
from tvbo.data.types import InferenceResult
% if has_population_monte_carlo:
from tvbo.templates.tvboptim.population_monte_carlo import population_monte_carlo
% endif
import numpyro
import numpyro.distributions as dist
% endif
% if has_explorations:
from tvbo.data.types import _stacked_to_dataarray as _stacked_to_dataarray
% endif
<% _staged_arrays = getattr(experiment, 'staged_arrays', list)() %>\
% if _staged_arrays:
from tvbo.data.matrix_io import read_staged

# Arrays bound with `used:`, each read from the file it is staged in.
% for _staged in _staged_arrays:
${_staged.name} = read_staged(${repr(_staged.path)}, ${repr(_staged.key)})
% endfor
% endif

% if stochastic_param_info:

def _inject_stochastic_trajectories(state, t1, dt, key=None):
    """Pre-generate stochastic parameter trajectories and inject into state.dynamics.

    Pre-generated arrays are indexed per integration step inside dynamics(),
    avoiding per-step RNG calls. Pure jnp.ndarray — safe for vmap/pmap.
    """
    if key is None:
        key = jax.random.key(0)
    n_steps = int(t1 / dt) + 2  # +2 for rounding safety
    % for sp_name, sp_info in stochastic_param_info.items():
<%
    # Determine noise shape: (n_steps,) for scalar, (n_steps, n_nodes) for per-node
    _sp_shape = sp_info.get('shape', '')
    if _sp_shape and 'n_nodes' in _sp_shape:
        _noise_shape = '(n_steps, n_nodes)'
    else:
        _noise_shape = '(n_steps,)'
    _mu, _sigma = stochastic_moments(sp_info)
    _family = distribution_family(sp_info['dist'])
%>\
    key, _subkey = jax.random.split(key)
    % if _family is None:
    # Unsupported distribution '${sp_info['dist']}', using uniform fallback
    % endif
    state.dynamics._stoch_${sp_name} = ${draw_expression(_family or 'uniform', '_subkey', _noise_shape, lo=sp_info['lo'], hi=sp_info['hi'], mean=_mu, std=_sigma)}
    % endfor
    return state

% endif

% if stochastic_param_info or has_stochastic_stimulus:
def _freeze_step_time(solver):
    """Patch solver to freeze t for all sub-evaluations within a step.

    Multi-stage solvers (RK4, Heun) evaluate dynamics at sub-step times
    (t, t+dt/2, t+dt). Time-indexed stochastic inputs (pre-generated arrays
    indexed by t) should be constant per integration step — the input is
    sampled once per step, not interpolated across sub-steps. This covers
    both stochastic dynamics params and iid per-step stimulus events (whose
    external-input compute also reads the frozen step time).

    This patches the solver's step method so all dynamics evaluations within
    a single step see the same time value (the step-start time t), preventing
    the k4 evaluation at t+dt from reading the next noise sample.
    """
    _original_step = solver.step

    def _frozen_step(dynamics_fn, t, state, dt, params, noise_sample=0.0):
        def frozen_dynamics(t_sub, state_sub, params_sub):
            return dynamics_fn(t, state_sub, params_sub)
        return _original_step(frozen_dynamics, t, state, dt, params, noise_sample)

    solver.step = _frozen_step
    return solver

% endif

% if dyn_param_lazy or any_coupling_lazy or (noise_cov and noise_cov['lazy']):
def _load_param(path, key, device=True):
    """Read a sourced or produced array from its content-addressed artifact.

    Materialised at codegen time so an operator of any size never enters the generated
    source. Read once when the network is built, not per step. ``device=False`` keeps the
    array in NumPy at its stored precision — what a host-side consumer needs, since
    ``jnp.asarray`` silently truncates float64 to float32 whenever x64 is off.

    A packed kit stages these artifacts by basename, so an absent author path is resolved
    against ``$TVBO_CONSTANTS_DIR`` or the run directory's ``constants/``.
    """
    from tvbo.data.matrix_io import LazyArrayStore, resolve_staged_path
    _arr = LazyArrayStore(resolve_staged_path(path), {}).read_dataset(key)
    return jnp.asarray(_arr) if device else _arr


% endif
% if model_resets:
${events.apply_model_events(model, model_resets)}

% endif
def get_solver(block_size=None, solver_kwargs=None, solver_class=${solver_class}):
    """Configured solver, wrapped as every solve of this experiment needs it (a declared clamp, the model's events, a noise covariance). ``block_size`` sets the nested-block-scan granularity so a streaming reduction (``prepare(reduce=...)``) folds the observable in-carry instead of materializing the trajectory; ``None`` keeps the single scan. ``solver_kwargs`` replaces the run's own integrator settings, for a sweep or analysis solve that drops the differentiation window; a fit that states its own integration replaces them and ``solver_class``."""
    _solver_kwargs = dict(${solver_kwargs_str}) if solver_kwargs is None else dict(solver_kwargs)
    if block_size is not None:
        _solver_kwargs['block_size'] = block_size
    base_solver = solver_class(**_solver_kwargs)
% if has_state_bounds:
    solver = BoundedSolver(
        base_solver,
        low=jnp.array(${state_bounds_lo_str})[:, None],
        high=jnp.array(${state_bounds_hi_str})[:, None]
    )
% else:
    solver = base_solver
% endif
% if model_resets:
    solver = ModelEventSolver(solver, _apply_model_events)
% endif
% if noise_cov:
    # Factorise the declared covariance (correlated_over: ${noise_cov['axis']}) once here, not per step.
% if noise_cov['lazy']:
    _covariance = _load_param(${repr(noise_cov['lazy'][0])}, ${repr(noise_cov['lazy'][1])}, device=False)
% else:
    _covariance = ${repr(noise_cov['value'])}
% endif
% if noise_cov_fold:
    # Amplitudes folded in; the increment above is driven at unit amplitude.
    _covariance = fold_amplitudes(_covariance, ${repr(noise_sigma_per_state)})
% endif
    solver = CorrelatedNoiseSolver(
        solver, covariance_factor(_covariance), axis=${repr(noise_cov['axis'])}
    )
% endif
% if stochastic_param_info or has_stochastic_stimulus:
    solver = _freeze_step_time(solver)
% endif
    return solver

<%include file="/tvboptim/tvbo-tvboptim-dfun.py.mako" />

## Bind the dynamics class to an alias now, before the coupling classes are
## defined: a coupling may share the model's name (e.g. TVB's ``Linear`` model
## and ``Linear`` coupling), and the later ``class Linear(...Coupling)`` would
## otherwise shadow the model class so ``dynamics = Linear(**model_params)``
## would wrongly instantiate the coupling.
_TVBO_DYNAMICS_CLS = ${dynamics_class}

<%include file="tvbo-tvboptim-cfun.py.mako" />

% if has_stimulus_events:
<%include file="tvbo-tvboptim-stimulus.py.mako" />
% endif


% if parameter_start_groups:
% if edge_parameter_starts and not has_delay:
import numpy as _np
from tvboptim.experimental.network_dynamics.graph import SparseGraph as _SparseGraph


${compact.render_compact_edge_list()}

% endif
% if trial_parameter_starts:
def _trial_key(key, trial):
    """*key* with the index of a trial folded in, for a start drawn per trial; *key* itself outside a trial ensemble (*trial* None), which is the run's draw."""
    return key if trial is None else jax.random.fold_in(key, trial)


% endif
% for _g in parameter_start_groups:
def ${_g['function']}(_seed, n_nodes, _edges${', _trial=None' if _g['trial'] else ''}):
    """The values the parameters of ${'the dynamics' if _g['owner_kind'] == 'dynamics' else 'coupling ' + _g['owner']} start from under the run seed *_seed*: each declared distribution drawn per node, or per connection on the (target, source) rows of *_edges*, and each declared equation evaluated from them."""
% if _g['run_key']:
    _key = jax.random.key(jnp.asarray(_seed, dtype=jnp.uint32))
% endif
% for _in_name, _in_source in _g['inputs']:
    ${_in_name} = ${_in_source}
% endfor
% for _e in _g['starts']:
    ${_e['name']} = ${_e['code']}
% endfor
    return {${', '.join("'%s': %s" % (_e['name'], _e['name']) for _e in _g['starts'])}}


% endfor
% if (seeded_parameter_starts and any(_ax.get('is_seed') for _x in explorations for _ax in _x['axes'])) or (trial_parameter_starts and any(_x.get('n_trials', 1) > 1 for _x in explorations)):
def _apply_parameter_starts(state, seed, n_nodes, edges${', trial=None' if trial_parameter_starts else ''}):
    """Write into a prepared *state* the parameter starts that follow the run's seed, as create_network() gives them to a network built under *seed*${', and, for a *trial* of an ensemble, the starts drawn per trial as that trial draws them' if trial_parameter_starts else ''}."""
% for _g in parameter_start_groups:
% if _g['seeded'] or _g['trial']:
    _starts = ${_g['function']}(seed, n_nodes, edges${', trial' if _g['trial'] else ''})
% for _e in _g['starts']:
% if (_e['seeded'] or _e['trial']) and _g['owner_kind'] == 'dynamics':
    state.dynamics['${_e['name']}'] = _starts['${_e['name']}']
% elif _e['seeded'] or _e['trial']:
% for _ci in _g['inputs_served']:
    state.coupling['${_ci}']['${_e['name']}'] = _starts['${_e['name']}']
% endfor
% endif
% endfor
% endif
% endfor
    return state


% endif
% endif
${delay_carry.render_delay_history_carry()}
% if weight_transform_needs_network:

_HANDED_NETWORK = "this script's weight transform reads the network; run it through `tvbo run`, which hands it the frozen network"
"""Why the script stops without the tvbo Network its weight transform callable takes: it cannot rebuild that network itself."""

% endif
% if use_delay_graph:

_HANDED_DELAYS = "this script's network states its delays itself, and the network the script loads on its own holds weights and tract lengths only; run it through `tvbo run`, which hands the delays over, or call run_experiment(weights, delays=...)"
_PASS_DELAYS = "this network states its delays itself, so the graph is built from the delay matrix it gives (Network.integrated_delays with the integration step and its unit) and nothing stands in for it; pass delays="
"""Why the script stops without the delays its network states: nothing stands in for them."""

% endif

def create_network(
    weights: jnp.ndarray,
    % if use_length_graph or weight_transform_needs_lengths:
    distances: jnp.ndarray = None,
    % endif
    % if use_delay_graph and not use_length_graph:
    delays: jnp.ndarray = None,
    % endif
    % if weight_transform_needs_network:
    transform_network: Any = None,
    % endif
    region_labels: list = None,
    dynamics_params: dict = None,
    coupling_params: dict = None,
    noise_sigma: float = ${noise_sigma_value},
    % if has_delay:
    max_delay: float = None,
    % endif
    % if parameter_start_groups:
    random_seed: int = None,
    % endif
) -> Network:
% if has_weight_transforms:
    # Declared weight `transforms:` applied to the raw weights (kit stays self-contained).
% if weight_transform_needs_lengths:
    if distances is None:
        # Zero-filling here would silently normalise by the wrong denominator.
        raise ValueError("a declared weight transform reads the tract lengths L; pass distances= to create_network")
% endif
% if weight_transform_needs_network:
    if transform_network is None:
        raise ValueError(f"{_HANDED_NETWORK}, or pass the tvbo Network as create_network(transform_network=...)")
% endif
% for _line in weight_transform_const_env:
    ${_line}
% endfor
% for expr, matrix_env in weight_transform_jax:
% for _line in matrix_env:
    ${_line}
% endfor
    weights = ${expr}
% endfor
% endif

    % if use_delay_graph:
    if delays is None:
        raise ValueError(f"create_network: {_PASS_DELAYS}")
    % endif
    % if use_length_graph:
    # Recomputed each forward pass so speed stays a live graph leaf, with max_delay_bound sizing the static history buffer.
    if distances is None:
        distances = jnp.zeros_like(weights)
    % if delay_clock_factor != 1.0:
    distances = distances * ${repr(delay_clock_factor)}  # length over speed on the integration's clock
    % endif
    _speed = ${conduction_speed}
    # Measured as DenseLengthGraph does, elementwise then max: the other order differs by a float32 ULP and trips its strict bound check.
    _max_delay_bound = max_delay if max_delay is not None else (float(jnp.max(distances / _speed)) * (1.0 + 1e-4) if _speed > 0 else 0.0)
    graph = DenseLengthGraph(weights, distances, speed=_speed, region_labels=region_labels, max_delay_bound=_max_delay_bound)
    % elif use_delay_graph and use_sparse:
    # Weights and delays share one sparsity pattern so the gather runs per edge; non-edge entries arrive as NaN and are zero-filled first.
    delays = jnp.nan_to_num(delays)
    graph = SparseDelayGraph(weights, delays, region_labels=region_labels, max_delay_bound=max_delay)
    % elif use_delay_graph:
    # Per-edge delays used directly; non-edge entries arrive as NaN, so zero-fill first.
    delays = jnp.nan_to_num(delays)
    graph = DenseDelayGraph(weights, delays, region_labels=region_labels, max_delay_bound=max_delay)
    % elif use_sparse:
    # Stored as BCOO so the reduction is an O(nnz) edge-sum rather than a dense NxN matmul.
    graph = SparseGraph(weights, region_labels=region_labels)
    % else:
    graph = DenseGraph(weights, region_labels=region_labels)
    % endif

    n_nodes = weights.shape[0]

    % if parameter_start_groups:
    # The declared parameter starts, drawn under the run's seed (the declared ${random_seed} unless one is passed)${" over the graph's edges" if edge_parameter_starts else ''}.
    _start_seed = ${random_seed} if random_seed is None else random_seed
    % if edge_parameter_starts:
    _start_edges = _compact_edge_list(graph)[0]
    % endif
    % for _g in parameter_start_groups:
    ${_g['variable']} = ${_g['function']}(_start_seed, n_nodes, ${'_start_edges' if _g['edges'] else 'None'})
    % endfor

    % endif
    _dynamics_params = {
        % for name in dyn_param_names:
        % if name in dyn_start_names:
        '${name}': _dynamics_starts['${name}'],
        % elif name in node_param_overrides:
        '${name}': jnp.array([${', '.join(str(v) for v in node_param_overrides[name])}]),
        % elif name in dyn_param_lazy:
        '${name}': _load_param(${repr(dyn_param_lazy[name][0])}, ${repr(dyn_param_lazy[name][1])}),
        % elif name in dyn_param_shapes:
        '${name}': jnp.full(${_shape_code(dyn_param_shapes[name], dyn_sizes) if dyn_sizes else dyn_param_shapes[name]}, ${dyn_param_defaults.get(name, 1.0)}),
        % else:
        '${name}': ${render_jax_default(dyn_param_defaults.get(name, 1.0))},
        % endif
        % endfor
    }
    if dynamics_params:
        _dynamics_params.update(dynamics_params)
    dynamics = _TVBO_DYNAMICS_CLS(**_dynamics_params)

    coupling_dict = {}

    ## Build coupling parameter dicts per function
    % for coupling_key, coupling_obj in all_couplings.items():
<%
    # Class name = coupling key (cleaned), same as in cfun template
    c_class_name = coupling_key.replace(' ', '').replace('-', '')
    c_param_names, c_param_defaults, c_param_shapes = get_param_info(coupling_obj.parameters if hasattr(coupling_obj, 'parameters') else None)
    # A sourced/produced coupling parameter resolves from storage like a dynamics one; without this the `.get(name, 1.0)` fallback below would silently emit a per-edge matrix as jnp.full(shape, 1.0).
    c_param_lazy = coupling_param_lazy.get(coupling_key, {})
%>
    _${coupling_key}_params = {
        % for name in c_param_names:
        % if name in parameter_start_names.get(('coupling', coupling_key), ()):
        '${name}': _${coupling_key}_starts['${name}'],
        % elif name in c_param_lazy:
        '${name}': _load_param(${repr(c_param_lazy[name][0])}, ${repr(c_param_lazy[name][1])}),
        % elif name in c_param_shapes:
        '${name}': jnp.full(${c_param_shapes[name]}, ${c_param_defaults.get(name, 1.0)}),
        % else:
        '${name}': ${render_jax_default(c_param_defaults.get(name, 1.0))},
        % endif
        % endfor
    }
    if coupling_params and '${coupling_key}' in coupling_params:
        _${coupling_key}_params.update(coupling_params['${coupling_key}'])
    % endfor

    ## Assign coupling instances keyed by coupling_input name (tvboptim requirement)
    % for ci_name, (func_name, _ci_obj) in ci_coupling_map.items():
<%  c_class_name = func_name.replace(' ', '').replace('-', '') %>\
    coupling_dict['${ci_name}'] = ${c_class_name}(**dict(_${func_name}_params))
    % endfor
    _DELAY_LINES.update({_k: (list(getattr(_c, "SOURCE_STATE_NAMES", None) or _c.INCOMING_STATE_NAMES), _c.buffer_strategy) for _k, _c in coupling_dict.items() if isinstance(_c, DelayedCoupling)})

    % if has_noise:
    noise = AdditiveNoise(sigma=noise_sigma, apply_to=${noise_targets}, key=jax.random.key(${random_seed})) if noise_sigma > 0 else None
    % else:
    noise = None
    % endif

    % if has_stimulus_events:
    external_input = {
        % for ev in stimulus_events:
        '${ev.name}': ${ev.name}Input(),
        % endfor
    }
    % endif

    return Network(
        dynamics=dynamics,
        coupling=coupling_dict,
        graph=graph,
        noise=noise,
        % if has_stimulus_events:
        external_input=external_input,
        % endif
    )

% if sv_distribution_info:
def _sample_initial_conditions(state, seed=None):
    """Sample initial conditions from state variable distributions.

    Each state variable with a ``distribution`` is redrawn per-node from it, keyed by that distribution's resolved seed (``distribution.seed`` overriding ``execution.random_seed``) with the variable's index folded in, so variables that share a seed still draw independently, which is the same key construction the trial ensemble uses. *seed* stands in for the run's seed, as a cell of a seed axis passes its own: a distribution without a seed of its own draws under it, one with its own keeps its draw.
    """
    ic = state.initial_state.dynamics  # (n_states,) broadcast or (n_states, n_nodes)
    # Ensure per-node shape so sampling produces independent values per node
    if ic.ndim == 1:
        ic = jnp.broadcast_to(ic[:, None], (ic.shape[0], n_nodes)).copy()
% for _si, (_sv_name, _sv_info) in enumerate(sv_distribution_info.items()):
    _k${_si} = jax.random.fold_in(${initial_state_key(_sv_info)}, ${_si})
    ic = ic.at[${_sv_info['idx']}].set(${initial_condition_draw(_sv_info, '_k%d' % _si, '(n_nodes,)')})
% endfor
    state.initial_state.dynamics = ic
    return _refill_history(state)
% endif

% if network_observation_names:
<%
    # Measure-bound observations (network.observations.* / dataset.subject.*) are materialized at run time; a connectome-matrix source is embedded by the observation template and only needs an alias, and every emit site reads both as module-level globals.
    _measure_bound_obs = sorted(n for n in network_observation_names if n in network_obs_measures)

    def _obs_edge_label(_n):
        _o = _all_observations.get(_n)
        for _s in as_list(getattr(_o, 'source', None) or []):
            _lab = edge_label(str(getattr(_s, 'name', None) or _s))
            if _lab:
                return _lab
        return None
    _edge_bound_obs = sorted((n, _obs_edge_label(n)) for n in network_observation_names if n not in network_obs_measures)
    _unbound_obs = [n for n, lab in _edge_bound_obs if lab is None]
    if _unbound_obs:
        raise ValueError(
            f"network observations {_unbound_obs!r} are neither measure-bound "
            f"(network.observations.* / dataset.subject.*) nor a connectome matrix "
            f"(network.weight / network.edges.<label>), so nothing would define them."
        )
%>
# ── Network observations (empirical targets carried by the Network) ──────────
# Declared in YAML via `source: [network.observations.<measure>]`. The name->
# measure mapping is resolved in Python (SimulationExperiment.
# network_observation_measures) and passed in as `network_obs_measures`;
# values are materialized at run_experiment() time from the network (or a
# `network_observations` override).
_NETWORK_OBS_MEASURES = ${dict(network_obs_measures)}
% for _on in _measure_bound_obs:
${_on} = None  # network observation <- ${network_obs_measures[_on]}
% endfor

def _bind_network_observations(network_observations=None):
    """Materialize module-level network-observation constants from the given
    dict (keyed by observation name). Mirrors how `weights`/`distances` flow
    into the experiment; raises a clear error if a declared one is missing."""
    network_observations = network_observations or {}
% for _on in _measure_bound_obs:
    global ${_on}
    if '${_on}' in network_observations and network_observations['${_on}'] is not None:
        ${_on} = jnp.asarray(network_observations['${_on}'])
    if ${_on} is None:
        raise ValueError(
            "Network observation '${_on}' (measure '${network_obs_measures[_on]}') "
            "was not provided. Pass it via "
            "run_experiment(network_observations={'${_on}': <matrix>}), or ensure "
            "the network supplies observational_measures=['${network_obs_measures[_on]}']."
        )
% endfor

% endif
<% _ds_recon_idx = context.get('dataset_reconcile_indices') or {} %>
% if _ds_recon_idx:
# Positions of the labels shared with each by_label target, so the loss gathers the simulated observable label for label.
_DATASET_RECON_IDX = {
% for _tname, _idx in _ds_recon_idx.items():
    '${_tname}': jnp.array(${_idx}),
% endfor
}

def _gather2d(matrix, idx):
    """Select the shared nodes on both axes of a (node, node) matrix by index."""
    return matrix[jnp.ix_(idx, idx)]
% endif
<% _ds_arrays = data_source_arrays(experiment) %>
% if _ds_arrays:
# What each `data_source.<key>` pipeline argument points at; `_bind_data_sources` turns it into numbers.
_DATA_SOURCE_SPECS = {
% for _k, _spec in _ds_arrays.items():
    ${repr(_k)}: {'path': ${repr(_spec["path"])}, 'edge': ${repr(_spec["edge"])}},
% endfor
}
_DATA_SOURCES = {}


def _bind_data_sources(spec_dir=None):
    """Load every declared `data_source` array into `_DATA_SOURCES`.

    Bound once, so each array is a traced constant inside the observable and no pipeline step
    opens a file per grid cell. `spec_dir` overrides where the companion networks are looked
    for; by default the `spec/` directory beside this module is used, which is where an emitted
    kit puts them.

    A kit puts the companions in `spec/` beside the script, while a study run execs this module
    with no `__file__` at all and the spec sits under the working directory, so every base is
    tried rather than making the caller know which shape it is in. The declared path is tried
    first, then its bare file name: a spec frozen into a kit carries the bundled name while the
    module beside it may still carry the path the recipe declared.
    """
    import pathlib

    from tvbo.classes.network import Network

    _f = globals().get('__file__')
    _here = pathlib.Path(_f).resolve().parent if _f else pathlib.Path.cwd()
    bases = [pathlib.Path(spec_dir)] if spec_dir else [
        _here / 'spec', pathlib.Path.cwd() / 'spec', _here.parent / 'spec', pathlib.Path.cwd(),
    ]
    for _key, _spec in _DATA_SOURCE_SPECS.items():
        _declared = pathlib.Path(_spec['path'])
        _candidates = [_declared] if _declared.is_absolute() else [b / _declared for b in bases]
        _candidates += [b / _declared.name for b in bases]
        _path = next((c for c in _candidates if c.exists()), _candidates[0])
        if not _path.exists():
            raise FileNotFoundError(
                f"data_source {_spec['path']!r} for '{_key}' was not found "
                f"(looked in {', '.join(str(b) for b in bases)}); re-emit the kit so the "
                "network travels with it, or pass spec_dir."
            )
        _matrix = Network.from_file(str(_path)).matrix(_spec['edge'], format="dense")
        if _matrix is None:
            raise KeyError(f"{_spec['path']!r} carries no {_spec['edge']!r} edge.")
        _DATA_SOURCES[_key] = jnp.asarray(_matrix)


_bind_data_sources()

% endif
# Every IC site builds the same way — sampled defaults, declared per-node overrides, then an optional supplied operating point — applied by name through _STATE_INDEX.
_STATE_INDEX = {${', '.join("'%s': %d" % (n, i) for i, n in enumerate(state_names))}}

def _set_rows(state, name_to_vals):
    """Set per-node values of named state variables in initial_state.dynamics ([n_states, n_nodes]), placing each by its canonical row index _STATE_INDEX[name], and refill the delay lines from the result."""
    for _name, _vals in name_to_vals.items():
        state.initial_state.dynamics = state.initial_state.dynamics.at[_STATE_INDEX[_name]].set(jnp.asarray(_vals))
    return _refill_history(state)

# Per-node initial state declared via node ``state:`` YAML entries, keyed by name.
% if node_state_overrides:
_NODE_STATE_OVERRIDES = {
% for sv_name, sv_vals in node_state_overrides.items():
    '${sv_name}': jnp.array([${', '.join(str(v) for v in sv_vals)}]),
% endfor
}
% else:
_NODE_STATE_OVERRIDES = {}
% endif

def _apply_node_overrides(state):
    return _set_rows(state, _NODE_STATE_OVERRIDES)

# The settled operating point another experiment reached, keyed by state-variable name; None is a no-op.
_SEED_DYNAMICS = None

def _apply_seed_dynamics(state):
    return state if _SEED_DYNAMICS is None else _set_rows(state, _SEED_DYNAMICS)

# The source run's whole recorded branch, which a branch-restart exploration reads for its per-cell value and state pairs; None is a no-op.
_BRANCH_SEED = None

# Model-parameter values from the source run's operating point, keyed by parameter name, holding per-node vectors and per-edge matrices alike.
_SEED_PARAMS = None

# The recordings sourced data-driven stimuli play, keyed by event name and laid out (trial, sample, channel); injected by the caller, never inlined.
_STIMULUS_DATA = None


def _stimulus_samples(name):
    """The recording stimulus ``name`` plays, as handed to run_experiment(stimulus_data=...)."""
    if _STIMULUS_DATA is None or name not in _STIMULUS_DATA:
        raise ValueError(
            f"stimulus {name!r} plays another run's recording, which was not supplied. Experiment.run resolves the "
            f"event's `data` DataRef and passes it as run_experiment(stimulus_data={{{name!r}: array}})."
        )
    return jnp.asarray(_STIMULUS_DATA[name])

% if weight_transform_reads_run_data:


# The arrays the network's weight transforms read through `used:` arguments, keyed by argument name; injected by the caller, never inlined.
_NETWORK_DATA = None


def _network_datum(name):
    """The array the weight-transform argument ``name`` refers to, as handed to run_experiment(network_data=...)."""
    if _NETWORK_DATA is None or name not in _NETWORK_DATA:
        raise ValueError(
            f"the network's weight transform reads {name!r} through a `used:` reference, which was not supplied. Experiment.run "
            f"resolves it and passes it as run_experiment(network_data={{{name!r}: array}})."
        )
    return jnp.asarray(_NETWORK_DATA[name])
% endif
% if trial_network:


# Each trial's realisation of the network, stacked on a leading trial axis by the run (SimulationExperiment.network_realisations); injected by the caller, never inlined.
_NETWORK_REALISATIONS = None
_TRIAL_LEAVES = ${('weights', 'lengths') if use_length_graph else ('weights',)}
"""The graph leaves a trial's realisation replaces: the weights, and the tract lengths on a graph that derives its delays from them."""


def _trial_network_lanes(n_trials, exploration):
    """The realisations of the network for trials ``0 .. n_trials - 1``, as handed to run_experiment(network_realisations=...), keyed by the graph leaf each replaces; tract lengths the realisations share with the run's network are not handed over."""
    if _NETWORK_REALISATIONS is None or len(_NETWORK_REALISATIONS["weights"]) < n_trials:
        raise ValueError(
            f"{exploration}: the network is built anew for each of its {n_trials} trials, which Experiment.run builds on the host and passes as "
            "run_experiment(network_realisations={'weights': (n_trials, n, n), 'lengths': (n_trials, n, n) or None})."
        )
    lanes = {_leaf: jnp.asarray(_NETWORK_REALISATIONS[_leaf][:n_trials]) for _leaf in _TRIAL_LEAVES if _NETWORK_REALISATIONS.get(_leaf) is not None}
% if delay_clock_factor != 1.0:
    if "lengths" in lanes:
        lanes["lengths"] = lanes["lengths"] * ${repr(delay_clock_factor)}  # length over speed on the integration's clock, as create_network scales the network's own
% endif
    return lanes


def _union_graph(graph, lanes):
    """*graph* rebuilt to carry every realisation in *lanes*: weights nonzero on every edge any realisation has, so a coupling compacted on them keeps each trial's edges${', and tract lengths at their longest over the realisations, so the static history buffer holds the longest delay any trial asks for' if use_length_graph else ''}. Each trial writes its own leaves over these (`_on_trial_network`)."""
    weights = jnp.any(lanes["weights"] != 0, axis=0).astype(lanes["weights"].dtype)
% if use_length_graph:
    lengths = jnp.max(lanes["lengths"], axis=0) if "lengths" in lanes else graph.lengths
    # Elementwise then max, as DenseLengthGraph measures it, with the headroom every rebuild here takes.
    _max_delay_bound = float(jnp.max(lengths / ${conduction_speed})) * (1.0 + 1e-4) if ${conduction_speed} > 0 else 0.0
    return DenseLengthGraph(weights, lengths, speed=${conduction_speed}, region_labels=graph.region_labels, max_delay_bound=_max_delay_bound)
% elif use_delay_graph:
    return DenseDelayGraph(weights, graph.delays, region_labels=graph.region_labels)
% else:
    return DenseGraph(weights, region_labels=graph.region_labels)
% endif


def _on_trial_network(state, trial):
    """Write the graph leaves of the network as realised for *trial* onto *state*, from the stacks its exploration keeps in the state's dynamics as ``_network_<leaf>``."""
    for _leaf in _TRIAL_LEAVES:
        if f"_network_{_leaf}" in state.dynamics:
            setattr(state.graph, _leaf, state.dynamics[f"_network_{_leaf}"][trial])
% endif
<%
    _seed_coupling_home = coupling_param_keys(all_couplings, _to_ci_key)
%>\
% if _seed_coupling_home:

# Coupling home for each seedable coupling parameter (dynamics params route to dynamics).
_SEED_PARAM_COUPLING = {
% for _pn, _ck in _seed_coupling_home.items():
    ${repr(_pn)}: ${repr(_ck)},
% endfor
}

def _apply_seed_params(state):
    if _SEED_PARAMS is not None:
        for _name, _vals in _SEED_PARAMS.items():
            _v = jnp.asarray(_vals)
            _ck = _SEED_PARAM_COUPLING.get(_name)
            if _ck is not None:
                setattr(state.coupling[_ck], _name, _v)   # per-edge coupling param (e.g. wLRE)
            else:
                state.dynamics[_name] = _v                 # per-node dynamics param (e.g. g)
    return state
% else:

def _apply_seed_params(state):
    if _SEED_PARAMS is not None:
        for _name, _vals in _SEED_PARAMS.items():
            state.dynamics[_name] = jnp.asarray(_vals)
    return state
% endif

% if _state_only_aux:
def _realign_state_auxiliaries(sol, params):
    """Recompute recorded state-only derived variables from the recorded post-step
    state so they no longer lag it by one step. Coupling-dependent auxiliaries are
    left to the solver.

    ``params`` is the dynamics parameter bunch the run integrated, so a swept cell passes its
    own config and gets its own values rather than the base network's.
    """
    _ys = sol.ys
    _p = params
    t = sol.ts.reshape(-1, 1)
    % for _name in dyn_param_names:
    ${_name} = _p.${_name}
    % endfor
    % for _i, _sname in enumerate(state_names):
    ${_sname} = _ys[:, ${_i}, :]
    % endfor
    % for _dp in (model.in_dependency_order('derived_parameters').values() if model.derived_parameters else []):
    ${_dp.name} = ${realign_render(_dp)}
    % endfor
    ## Bound in dependency order so a recorded auxiliary can reference the intermediates it is built from.
    % for _name in _state_only_derived:
    ${_name} = ${realign_render(model.derived_variables[_name])}
    % endfor
    % for _name, _offset in _state_only_aux:
<%    _ch = len(state_names) + _offset %>\
    _ys = _ys.at[:, ${_ch}, :].set(
        jnp.broadcast_to(jnp.atleast_1d(${_name}), _ys[:, ${_ch}, :].shape))
    % endfor
    return NativeSolution(sol.ts, _ys, dt=sol.dt, variable_names=sol.variable_names)


% endif
<%doc>
    Whether a plain forward simulation folds its observations in-carry instead of materialising the whole trajectory. An observation that reports one sample in k otherwise pays for all of them: a 1,200-frame BOLD slice out of a 1.93M-step trajectory costs about 3 GB.

    The gate is deliberately narrow. Stream only when every raw observation is itself a streaming reduction and every derived observation is computable from the streamed values alone, so that nothing needs `result` and nothing is lost by never forming it. A single non-streaming observation keeps the whole experiment on the materialise path byte for byte.
</%doc>
<%
    # Every observation's reduction, resolved once: the plan, the axis names, each exploration's stream gate and the included observation and algorithm modules all read this result.
    _reductions = resolve_reductions(experiment)
    _base_plan = streaming_post_eval_plan(experiment, _reductions)
    _base_stream_names = _base_plan['names']
    _raw_obs = [n for n in observation_names
                if n not in network_observation_names and n not in derived_observation_names]
    _base_stream = (bool(_base_stream_names)
                    and set(_raw_obs) == set(_base_stream_names)
                    and set(derived_observation_names) <= set(_base_plan['deliverables']))
    _base_bs = _base_plan['period_in_steps'] or streaming_block_size([])
    # `_stream_axes` exists whenever one observation streams, and stamps whichever of them reach the result as bare arrays, whether or not the whole base run streamed.
    _stream_stamps = any(_r is not None for _r in _reductions.values())
    # Axis names for EVERY observation, declared or followed through what it computes, and the axes each pipeline step reads, independent of which reducers stream, so a materialised observer is labelled too; the included observation module reads the same.
    _obs_axes = observation_axes(experiment, _reductions)
    _obs_dims = dict(_obs_axes.dims)
    # A tuned target an algorithm-wired exploration records per cell is per node or per edge as its parameter declares, which names its axes the way an observation's are named.
    for _xi in explorations:
        for _xa in _xi.get('algorithms', []):
            for _tn, _tck in _xa.get('targets', []):
                if _tck:
                    _tco = next((_c for _k, _c in ((getattr(experiment.network, 'coupling', None) or {}).items()) if _to_ci_key(_k) == _tck), None)
                    _tpo = ((getattr(_tco, 'parameters', None) or {}).get(_tn)) if _tco is not None else None
                else:
                    _tpo = (getattr(model, 'parameters', None) or {}).get(_tn)
                _tdims = _terms_dims(_layout(_tpo))
                if _tdims:
                    _obs_dims.setdefault(f"algorithm_{_xa['name']}_{_tn}", list(_tdims))
%>
# observation name -> its axis names, declared or followed through what it computes (utils.observation_axes).
_OBSERVATION_DIMS = ${repr(_obs_dims)}
# Steps of settle at the head of the scan, the last of them at t=0 — the cut index on the trajectory, and what a caller needs to read the window this module integrated.
_N_TRANSIENT = ${n_transient}


% if timing:
# The run's timing record (execution.timing): each timed part is evaluated ${int(timing.warmup)} time(s) off the clock and ${int(timing.repeats)} on it.
_TIMING = RunTiming(warmup=${int(timing.warmup)}, repeats=${int(timing.repeats)})


% endif
def _run_compiled(fn, state):
    """Execute a prepared solve under ``jax.jit``.

    ``prepare()`` hands back an UN-jitted callable that dispatches op by op for every step of
    the solve instead of running compiled — about 4.5x the wall time of the same call under
    ``jax.jit``. Every host-side evaluation of a prepared callable belongs here.

    *fn* itself is never rebound, because the same callables reach places that must keep the raw
    identity: a tuning core takes one as a STATIC argument to key its own jit cache on, and a
    loss function is traced by the optimizer.
    """
    return jax.jit(fn)(state)


def _history_window(sol, network, dt, opening=None):
    """The tail of a settle long enough to serve every delay, which is all ``update_history`` reads.

    Delay lookups reach back at most ``network.max_delay`` and the initial condition is the last slot, so a long settle need not be handed over whole. Keeping its tail bounds the stored history at the delay horizon instead of the settle length — a 300 s settle at dt=1 would otherwise park the entire trajectory in the network for the rest of the run.

    A solve records the state after each of its steps, never the *opening* it integrated from, and tvboptim pads a stored history that covers less than the longest delay with its first sample (``extract_history_window``). Given the *opening*, a settle handed over whole leads with it, one step before its first recorded sample, so a settle no longer than the longest delay pads the delay lines with the state it started from, as ``_own_settle``'s carry and TVB do; the delay lines of a longer settle never reach back to it, so they read the same rows as without it.
    """
    if sol is None:
        return None
    _md = float(getattr(network, 'max_delay', 0.0) or 0.0)
    _n = (-int(-_md // dt) + 2) if _md > 0 else 2
    if sol.ys.shape[0] > _n:
        _ts, _ys = sol.ts[-_n:], sol.ys[-_n:]
    elif opening is None:
        return sol
    else:
        _cols = jnp.asarray([sol.variable_names.index(_v) for _v in network.dynamics.STATE_NAMES])
        _ts = jnp.concatenate([sol.ts[:1] - dt, sol.ts])
        _ys = jnp.concatenate([sol.ys[:1].at[0, _cols].set(jnp.asarray(opening).astype(sol.ys.dtype)), sol.ys])
    return NativeSolution(
        ts=_ts,
        ys=_ys,
        dt=getattr(sol, 'dt', None),
        variable_names=getattr(sol, 'variable_names', None),
    )


def _join_settle(settle, measured):
    """The settle and the measured window as one buffer on one clock, for reporting only.

    The two are integrated as separate scans so the settle stays off the gradient tape, but they
    abut — the settle closes at t=0 and the measured window opens there — so rejoining them
    reconstructs the axis `.full` and `.transient` read, with the settle on negative timestamps.
    Returns the measured window unchanged when nothing was settled, and the number of settle
    samples, which is the cut index between the two views.
    """
    if settle is None or measured is None:
        return measured, 0
    _n = settle.ys.shape[0]
    return NativeSolution(
        ts=jnp.concatenate([settle.ts, measured.ts]),
        ys=jnp.concatenate([settle.ys, measured.ys]),
        dt=getattr(measured, 'dt', None),
        variable_names=getattr(measured, 'variable_names', None),
    ), _n


def run_simulation(
    network: Network,
    t1: float = ${t1_default},
    dt: float = ${dt},
    t0: float = 0.0,
    t_transient: float = ${transient_time},
    run_main: bool = True,
    solver=None,
    **kwargs,
) -> Bunch:
    solver = solver or get_solver(block_size=${solver_block})
    % if has_noise:
    # A live runtime PRNG leaf, so a runtime random_seed wins over the codegen default ${random_seed}; jnp.asarray coerces an array- or tracer-valued seed instead of raising.
    _rs = kwargs.get('random_seed')
    _noise_key = jax.random.key(jnp.asarray(${random_seed} if _rs is None else _rs, dtype=jnp.uint32))
% if settle_seed is not None:
    # Declared `Noise.settle_seed`: the settle integrates this stream instead of the one its solver hands it. Equal to the measured seed puts both scans on one draw -- and a shorter draw from one key is a PREFIX of a longer one, so the measured window then replays the settle sample for sample.
    _settle_key = jax.random.key(jnp.asarray(${int(settle_seed)}, dtype=jnp.uint32))
% endif
    % endif

    def _open_window(_st):
        """The initial condition a scan opens from: sampled defaults, declared per-node overrides, then any supplied operating point."""
    % if sv_distribution_info:
        _st = _sample_initial_conditions(_st, kwargs.get('random_seed'))
    % endif
        _st = _apply_node_overrides(_st)
    % if from_working_point:
        # Ramps the parameter quasi-statically to its target and seeds the IC from the settled endpoint rather than the cold one above.
        _wp_network = _opened_at(network, _apply_seed_params(_apply_seed_dynamics(_st)))
    % if has_noise:
        if _wp_network.noise is not None:
            _wp_network.noise.key = _noise_key   # the run's key, which the prepared state takes only once its window is open
    % endif
        _wp_scan = _adiabatic_scan(
            _wp_network, solver,
            accessor=lambda _c: _c.${from_working_point['path']},
            low=${from_working_point['lo']}, high=${from_working_point['hi']}, n=${from_working_point['n']},
            t=${from_working_point['settle']}, skip=0, dt=dt, bothways=False,
            observe=lambda _r: _r.ys,
            statistics={'_endpoint': (lambda _a: _a[-1])},
        )
        _st.initial_state.dynamics = jnp.asarray(_wp_scan.stats['_endpoint'])[-1]
        _st = _refill_history(_st)
    % endif
        return _apply_seed_params(_apply_seed_dynamics(_st))

    result_transient = None
    _settled = False
    % if has_transient:
    # tvboptim's warm start: the settle is its own scan over (t0 - t_transient, t0] on negative timestamps, off the gradient tape, and `update_history` hands its settled state to the measured window.
    if t_transient > 0:
        _tr_model_fn, _tr_state = prepare(network, solver, t0=t0 - t_transient, t1=t0, dt=dt)
        _tr_state = _open_window(_tr_state)
        % if has_noise and settle_seed is not None:
        if getattr(_tr_state, 'noise', None) is not None:
            _tr_state.noise.key = _settle_key
        % endif
        % if stochastic_param_info:
        # One draw spans the settle and the measured window and the dynamics index it from the settle's start, so the settle is driven by its own samples.
        _inject_stochastic_trajectories(_tr_state, ${transient_time} + t1, dt, key=jax.random.key(${list(stochastic_param_info.values())[0]['seed']}))
        % endif
        result_transient = _run_compiled(_tr_model_fn, _tr_state)
        # Kept whole even when `run_main` is False: the delay horizon is trimmed here, the kernel support by each monitor's own `carry_warmup`, and neither substitutes for the other.
        network.update_history(_history_window(result_transient, network, dt, opening=_tr_state.initial_state.dynamics))
        _settled = True
    % endif

    model_fn, state = prepare(network, solver, t0=t0, t1=t0 + t1, dt=dt)
    # A settle already opened the window and `update_history` carried its endpoint over, so the IC is reconstructed only when this scan is the opening one; a parameter sourced from another run is the model's own and holds in every scan.
    state = _apply_seed_params(state) if _settled else _open_window(state)
    % if stochastic_param_info:
    _inject_stochastic_trajectories(state, ${f'{transient_time} + ' if has_transient else ''}t1, dt, key=jax.random.key(${list(stochastic_param_info.values())[0]['seed']}))
    % endif
    % if has_noise:
    # Keyed whether or not `run_main` integrates the window, since a fit integrates the state handed back.
    if getattr(state, 'noise', None) is not None:
        state.noise.key = _noise_key
    % endif

    result = None
    observations = None
% if _base_stream:
    _stream_fn = None   # bound below only when run_main; keep the return's stream_fn= safe otherwise
% endif
    if run_main:
% if _base_stream:
        _stream_fn, _ = prepare(   # folds in-carry over ${_base_bs}-step blocks; no trajectory
            network, get_solver(block_size=${_base_bs}),
            t0=t0, t1=t0 + t1, dt=dt,
            reduce=_stream_reduction(${repr(_base_stream_names)}, dt, settle=_settle_rows(result_transient)),
        )
        _stream_vals = dict(zip(${repr(_base_stream_names)}, ${timed('integration', '_run_compiled(_stream_fn, state)')}))
% if analysis_observations_dict:
        _stream_vals.update(compute_analysis_observations(state, network, settle=result_transient))
% endif
        observations = Bunch(**_stream_vals)
        _all_obs = compute_all_observations(
            None, state, only=${repr(sorted(derived_observation_names))}, precomputed=_stream_vals)
% for obs_name in sorted(derived_observation_names):
        observations.${obs_name} = _all_obs.${obs_name}
% endfor
% for obs_name in observation_names:
% if obs_name in network_observation_names:
        observations.${obs_name} = ${obs_name}
% endif
% endfor
% else:
        result = ${timed('integration', '_run_compiled(model_fn, state)')}
        % if _state_only_aux:
        result = _realign_state_auxiliaries(result, network.params.dynamics)
        % endif
${forward_observations(observation_names, network_observation_names, derived_observation_names, traced_observation_names, analysis_observation_names)}
% endif

    return Bunch(
        model_fn=model_fn,
        state=state,
        result=result,
        result_transient=result_transient,
        opening=${'(_tr_state if _settled else state)' if has_transient else 'state'}.initial_state.dynamics,   # the state the run opens on, before any settle
        observations=observations,
% if _base_stream:
        stream_fn=_stream_fn,   # re-fold a caller's own state without materialising
% endif
    )

<% _memory_monitors = set() %>\
<%include file="tvbo-tvboptim-observation.py.mako" args="reductions=_reductions, memory_monitors=_memory_monitors, axes=_obs_axes"/>

% if network_observation_names and _edge_bound_obs:
# A connectome-matrix network observation aliases the constant the observation module just embedded, under its own name — emitted after the include, where that constant comes into existence.
% for _on, _lab in _edge_bound_obs:
${_on} = ${edge_const(_lab)}
% endfor
% endif

<%
from tvbo.codegen import render_expression

# Schema: experiment.functions is multivalued dict
exp_funcs = dict(experiment.functions) if experiment.functions else {}

# Collect all function names for user_functions mapping
all_func_names = {str(fname): str(fname) for fname in exp_funcs.keys()}

# Classify callables: simple (just import) vs complex (need wrapper)
simple_callable_imports = {}  # {(module, cname): fname} - direct import
complex_callable_imports = {}  # {(module, cname): _callable_cname} - prefixed import
funcs_needing_def = []  # Functions that need actual definition

for fname, fdef in exp_funcs.items():
    fname = str(fname)
    c = fdef.callable
    if c:
        module = c.module
        cname = c.name or c.qualname
        if module and cname:
            if is_simple_callable(fdef):
                # Just import directly as the function name
                simple_callable_imports[(module, cname)] = fname
            else:
                # Need wrapper, import with prefix
                complex_callable_imports[(module, cname)] = f"_callable_{cname}"
                funcs_needing_def.append((fname, fdef))
    else:
        funcs_needing_def.append((fname, fdef))

loss_functions = [parse_loss_function(opt) for opt in optim_list]
loss_functions = [lf for lf in loss_functions if lf]
# A loss callable naming its module is imported like a simple `functions:` callable, unless `functions:` declares that name itself.
for lf in loss_functions:
    if lf['module'] and lf['func_name'] not in all_func_names:
        simple_callable_imports[(lf['module'], lf['func_name'])] = lf['func_name']
%>
# Simple callable imports (direct, no wrapper needed)
% for (module, cname), local_name in sorted(simple_callable_imports.items()):
% if local_name != cname:
from ${module} import ${cname} as ${local_name}
% else:
from ${module} import ${cname}
% endif
% endfor

# Complex callable imports (prefixed, wrapper will be generated)
% for (module, cname), local_name in sorted(complex_callable_imports.items()):
from ${module} import ${cname} as ${local_name}
% endfor

# User-defined functions (generated via base function-def.mako)
% for fname, fdef in funcs_needing_def:
${fn.function_def(fdef, format='jax', user_functions=all_func_names)}
% endfor
## A function a pipeline step calls on arguments of other axes, its equation laid on them by name as utils.observation_axes follows it there.
% for fdef, fdef_axes in laid_functions(_obs_axes.laid, exp_funcs):
${fn.function_def(fdef, format='jax', user_functions=all_func_names, laid_axes=fdef_axes)}
% endfor

<%
# Pre-compute loss function info for inline generation
runtime_kwargs_needed = set()
for lf in loss_functions:
    for arg in lf['args']:
        if arg['type'] == 'runtime':
            runtime_kwargs_needed.add(arg['kwarg_name'])

# Pre-compute observation categorization for loss function
if loss_functions:
    _lf = loss_functions[0]
    _lf_func_name = _lf['func_name']
    _lf_args = _lf['args']
    _lf_obs_refs = _lf['obs_refs']
    _lf_agg_over = _lf['agg_over']
    _lf_agg_type = _lf['agg_type']
    _lf_agg_axis = 0 if _lf_agg_over == 'node' else (1 if _lf_agg_over == 'time' else None)
    _lf_agg_func = {'mean': 'mean', 'sum': 'sum', 'max': 'max', 'min': 'min'}.get(_lf_agg_type, 'mean')

    _lf_simulated_obs = [o for o in _lf_obs_refs if o in observation_names and o not in network_observation_names and o not in derived_observation_names]
    _lf_derived_obs = [o for o in _lf_obs_refs if o in derived_observation_names]

    _lf_source_obs_for_derived = set()
    _lf_derived_info = {}
    for dobs_name in _lf_derived_obs:
        dobs_def = derived_observations_dict.get(dobs_name)
        if dobs_def:
            sources = []
            for src in [_s for _s in (dobs_def.source or []) if (getattr(_s, 'name', None) or _s) in _all_observations]:
                src_name = str(src) if not hasattr(src, 'name') else str(src.name)
                sources.append(src_name)
                if src_name in observation_names and src_name not in network_observation_names and src_name not in derived_observation_names:
                    _lf_source_obs_for_derived.add(src_name)
            pipeline_call = None
            pipeline_args = []
            if dobs_def.pipeline:
                first_stage = dobs_def.pipeline[0]
                c = getattr(first_stage, 'callable', None)
                if c:
                    call_module = getattr(c, 'module', None)
                    call_name = getattr(c, 'name', None) or getattr(c, 'qualname', None)
                    if call_module and call_name:
                        pipeline_call = f"{call_module}.{call_name}"
                if hasattr(first_stage, 'arguments') and first_stage.arguments:
                    for arg_name, arg in first_stage.arguments.items():
                        arg_value = getattr(arg, 'value', None)
                        if arg_name and arg_value is not None:
                            pipeline_args.append((arg_name, arg_value))
            _lf_derived_info[dobs_name] = {
                'sources': sources,
                'callable': pipeline_call,
                'args': pipeline_args
            }

    _lf_all_simulated = sorted(set(_lf_simulated_obs) | _lf_source_obs_for_derived)
else:
    _lf_all_simulated = []
    _lf_derived_obs = []
    _lf_derived_info = {}
    _lf_func_name = None
    _lf_args = []
    _lf_agg_over = None
    _lf_agg_axis = None
    _lf_agg_func = 'mean'
%>

<%
# Observation dependency ordering lives in the tvboptim adapter (utils), harmonized
# with the derived-variable/parameter dependency graph — the template only calls it.
# toposort_observations emits any observation that lists another as a `source` AFTER
# that source; independents keep their input order.
from tvbo.templates.tvboptim.utils import toposort_observations, derived_equation_sample_period, per_node_equation_stage, refuse_unbound_equation_names, refuse_argument_expression, SOURCE_ARG_NAMES

sorted_observation_names = list(observation_names)
sorted_derived_obs_names = toposort_observations(sorted(derived_observation_names), derived_observations_dict, _all_observations)
%>

_OWN_HISTORY = object()


def _rebuilt_on(network, graph, history=_OWN_HISTORY):
    """The same network over a rebuilt graph, keeping everything the graph does not carry.

    prepare() sizes the delay history buffer once from the graph it is handed, so an axis that can lengthen a delay is served by replacing the graph before the run rather than per cell.

    The external inputs and the settled history travel with it. Both belong to the network rather than to the graph, so a rebuild that dropped them would leave a delay-axis sweep unstimulated beside a bare run of the same experiment that is driven.

    *history* replaces the settled history instead; ``None`` is the network before any settle, which is where a run of the experiment opens.
    """
    return type(network)(
        network.dynamics,
        network.coupling,
        graph,
        noise=network.noise,
        history=getattr(network, "_history", None) if history is _OWN_HISTORY else history,
        external_input=network.externals,
    )
% if has_warmstart or from_working_point or any(e.get('branch_seed') for e in explorations):


def _opened_at(network, state):
    """The same network holding what *state* holds, for a solve that prepares its network itself: the parameters, the noise key and, before any settle, the start."""
    def _holding(part, values):
        _part = copy.copy(part)
        _part.params = type(part.params)({_name: values[_name] for _name in part.params})
        return _part

    _start = jnp.asarray(state.initial_state.dynamics)
    _opened = type(network)(
        _holding(network.dynamics, state.dynamics),
        {_name: _holding(_part, state.coupling[_name]) for _name, _part in network.coupling.items()},
        network.graph,
        noise=copy.copy(network.noise),
        history=network._history or NativeSolution(
            ts=jnp.asarray([-network.max_delay, 0.0]), ys=jnp.stack([_start, _start]), variable_names=network.dynamics.STATE_NAMES),
        external_input=network.externals,
    )
    if _opened.noise is not None:
        _opened.noise.key = state.noise.key
    return _opened
% endif
% if (has_explorations or has_algorithms or has_population_monte_carlo) and has_transient:
<%
    # A settle folds to its tail wherever blocking cannot change it: on the block grain the base run already draws its settle noise on, or with no noise to draw.
    _settle_folds = solver_block != 'None' or not has_noise
    _settle_block = (solver_block if solver_block != 'None' else repr(block_size)) if _settle_folds else solver_block
%>


def _off_tape(tree):
    """*tree* with no gradient passing through any of its floating-point leaves."""
    return jax.tree.map(lambda _l: jax.lax.stop_gradient(_l) if eqx.is_inexact_array(_l) else _l, tree)


% if _settle_folds:
def _tail_reduction(rows):
    """A reducer that keeps a scan's last *rows* steps and nothing else, so a settle folds to the stretch whatever follows it can read."""
    def _init(template, n_steps):
        return jnp.zeros((rows,) + template.shape, template.dtype)

    def _update(acc, block):
        return jnp.concatenate([acc, block])[-rows:]

    return (_init, _update, lambda acc: acc)


% endif
def _own_settle(network, base):
    """The function that gives a run of the experiment at other values its own settle: it takes that run's state, which opens at the declared initial condition, and returns the state its measured window opens from together with the settle behind it. A swept cell is such a run, and so is the evaluation after an algorithm has tuned.

    Such a run is the experiment at its own values, so it integrates the two scans a bare run does: the declared settle over (${-transient_time}, 0], then the measured window from where that settle ended. The settle is prepared here once, on the network before any settle and on the noise grain the base run's settle is drawn on, and each cell runs it under its own parameters, noise key and initial condition. The hand-over is the one every chained solve in this module makes: the last state becomes the initial condition and `_carry_delay_history` continues each delay line. *base* is the base run's settle, whose clock and channel names every cell's shares.

    Nothing a gradient passes through enters the settle, so it stays off the tape of whatever differentiates a cell.
    """
% if _settle_folds:
    # The settle keeps what the delay lines and the longest kernel read back over, never its whole trajectory.
    _rows = min(base.ys.shape[0], max(_history_window(base, network, ${dt}).ys.shape[0], _KERNEL_REACH_STEPS))
% endif
    _settle_fn, _cold = prepare(
        _rebuilt_on(network, network.graph, history=None), get_solver(block_size=${_settle_block}),
        t0=${-transient_time}, t1=0.0, dt=${dt},${' reduce=_tail_reduction(_rows),' if _settle_folds else ''}
    )

    def _settled(s):
        _tr = s.copy()
        _tr._internal = _cold._internal
        _tr.initial_state = Bunch(dynamics=s.initial_state.dynamics, coupling=_cold.initial_state.coupling, external=_cold.initial_state.external)
        _tr = _refill_history(_tr)
% if has_noise and settle_seed is not None:
        _tr.noise.key = jax.random.key(jnp.asarray(${int(settle_seed)}, dtype=jnp.uint32))   # the declared `Noise.settle_seed`, as in the base run
% endif
        _run = _settle_fn(_off_tape(_tr))
% if _settle_folds:
        _run = NativeSolution(ts=base.ts[-_rows:], ys=_run, dt=base.dt, variable_names=base.variable_names)
% endif
        _s = s.copy()
        _s.initial_state = Bunch(
            dynamics=_run.ys[-1][:${len(state_names)}],
            coupling=_carry_delay_history(_tr, _run).initial_state.coupling,
            external=s.initial_state.external,
        )
        return _s, _run

    return _settled


def _settled_first(own, window_fn):
    """*window_fn* run from the settle *own* gives its state: the measured window of a run that settles under its own values, and that settle."""
    def _run(s):
        s, _settle = own(s)
        return window_fn(s), _settle

    return _run
% if any(_r is not None for _r in _reductions.values()):


def _settled_fold(network, own, names, block_size, progress=False):
    """The streamed observations *names* of a run that settles under its own values, in that order: folded in-carry over the measured window that follows the settle *own* gives its state, so the run holds no trajectory.

    The fold is prepared per call, because a kernel's ring opens on the settle of the run it measures. *block_size* is a multiple of every reducer's period, so each sampling boundary falls on a block boundary.

    It is prepared on the network before any settle, built once here outside the trace. The run's delay lines are the ones its own settle wrote, which its state carries, so a history the network holds would be read only to be discarded, and tvboptim reads a stored history through Python branches on its time stamps, which raise inside a traced call, where those time stamps are tracers.
    """
    _unsettled = _rebuilt_on(network, network.graph, history=None)

    def _run(s):
        s, _settle = own(s)
        _fold_fn, _ = prepare(
            _unsettled, get_solver(block_size=block_size), t0=${scan_t0}, t1=${t1_default}, dt=${dt},
            reduce=_stream_reduction(names, ${dt}, settle=_settle_rows(_settle), progress=progress),
        )
        return _fold_fn(s)

    return _run
% endif
% endif


def _obs_data(_o):
    """Underlying array of an observation value. Monitor results wrap the array in
    ``.data``; a bare array (numpy/jax — has ``.dtype``) is returned as-is, since its
    own ``.data`` would be a raw buffer, not the array."""
    return _o if hasattr(_o, 'dtype') else getattr(_o, 'data', _o)


def _windowed_corr(_reduce, *_args, **_kw):
    """Guard a windowed correlation reducer (e.g. compute_fc) against a degenerate
    window. Pearson correlation is undefined over fewer than two retained
    timepoints, where jnp.corrcoef collapses to a 0-d scalar that then crashes the
    diagonal write. A window like this arises when a derived FC observation is
    materialized on a short simulation (e.g. one BOLD sample) — the value is not
    meaningful there, so return a NaN (n, n) matrix instead of aborting the whole
    observation pipeline. Windows with >= 2 retained samples are passed through to
    ``_reduce`` exactly as they arrived, so full FC stays byte-identical.

    The timeseries is whichever argument is an array, because a recipe binds a
    reducer's arguments by the callable's own parameter names: ``compute_fc`` takes
    its window as ``timeseries=``, and a guard that insisted on a positional one
    would only ever see the reducers that happen to be called that way."""
    _ts = _args[0] if _args else next((_v for _v in _kw.values() if hasattr(_v, 'shape')), None)
    if _ts is not None and _ts.shape[0] - int(_kw.get('skip_t', 0)) < 2:
        _n = _ts.shape[-1]
        return jnp.full((_n, _n), jnp.nan).at[jnp.diag_indices(_n)].set(0)
    return _reduce(*_args, **_kw)


UNRECORDED_OBSERVATIONS = ${repr(sorted(unrecorded_observation_names))}


def keep_recorded(obs):
    """Drop the observations declared ``record: false`` from one grid point's bundle.

    They are computed, because what the recipe does keep is derived from them, but they are
    not stacked over the sweep: an intermediate trajectory is typically an order of magnitude
    larger than every deliverable together, and the sweep returns one per cell. Filtering
    here rather than at save time is what keeps it out of the gather. A filter that would
    empty the bundle is ignored, so a recipe marking everything unrecorded still returns
    something to package.
    """
    if not UNRECORDED_OBSERVATIONS:
        return obs
    kept = {k: v for k, v in obs.items() if k not in UNRECORDED_OBSERVATIONS}
    return Bunch(**kept) if kept else obs


def compute_all_observations(result, state, only=None, network_obs=None, precomputed=None, analysis_names=None, network=None, settle=None):
    # ``only`` restricts computation to the named observations, keeping a non-jittable one out of the trace; ``precomputed`` seeds values folded in-carry elsewhere so derived observations need no trajectory.
    obs = Bunch()

    # A `network_obs` entry wins over the module-level constant, so a caller scoring against its own target is not scored against whatever was last bound.
    _no = network_obs or {}
% for obs_name in sorted(network_observation_names):
    obs.${obs_name} = _no['${obs_name}'] if '${obs_name}' in _no else globals()['${obs_name}']
% endfor

    # Seeded from the in-carry fold, so derived observations need no materialised trajectory.
    for _pk, _pv in (precomputed or {}).items():
        obs[_pk] = _pv

    # Simulated observations (computed from result) - these derive from simulation state
% for obs_name in sorted_observation_names:
<%
    if obs_name in network_observation_names:
        continue  # Skip network observations, already handled above
    if obs_name in derived_observation_names:
        continue  # Derived observations are emitted in the dedicated loop below.

    obs_def = observations_dict.get(obs_name)
    has_pipeline = obs_def and obs_def.pipeline if obs_def else False

    # Regular observations derive from simulation state (via source attribute)
    # They do NOT have source_observation - that's only for DerivedObservation
    obs_class = monitor_class_name(obs_name)

    # Get pipeline info
    pipeline_call = None
    if has_pipeline:
        first_stage = obs_def.pipeline[0] if obs_def.pipeline else None
        if first_stage:
            c = getattr(first_stage, 'callable', None)
            if c:
                call_module = getattr(c, 'module', None)
                call_name = getattr(c, 'name', None) or getattr(c, 'qualname', None)
                if call_module and call_name:
                    pipeline_call = f"{call_module}.{call_name}"
            else:
                fname = getattr(first_stage, 'function', None) or getattr(first_stage, 'name', None)
                pipeline_call = str(fname) if fname else None
%>
% if obs_name not in network_observation_names:
    if (only is None or '${obs_name}' in only) and '${obs_name}' not in (precomputed or {}):
        # ${obs_name}: observation derived from simulation state
        _${obs_name}_monitor = _warmed(${obs_class}(), settle)
        _${obs_name}_result = _${obs_name}_monitor(result)
        # Keep full result to preserve named outputs (e.g., .psd, .frequencies)
        obs.${obs_name} = _${obs_name}_result
% endif
% endfor

% if analysis_observations_dict:
    # Analyses asked for by name and those the derived observations below read, unless the caller handed them in `precomputed`.
    _asked = {_n for _n in ${repr(sorted(analysis_observation_names))} if _n in (analysis_names or ()) or _n in (only or ())}
% if sourced_analyses:
    if only is None or not ${set_literal(analysis_readers)}.isdisjoint(only):
        _asked |= ${set_literal(sourced_analyses)}
% endif
    _asked -= set(obs)
    if _asked:
        if network is None:
            raise ValueError(f"the observations ${analysis_readers} read the analyses {sorted(_asked)}, which are evaluated on the network; this path hands compute_all_observations no `network`")
        _analyses = compute_analysis_observations(state, network, settle=settle)
        for _an_name in _asked:
            obs[_an_name] = _analyses[_an_name]

% endif
    # Derived observations in dependency order: one whose source is itself derived must follow it, or its `hasattr(obs, src)` guard is false and it is silently skipped.
% for dobs_name in sorted_derived_obs_names:
<% dobs = derived_observations_dict[dobs_name] %>\
<%
    # Source names of this derived observation, filtered to entries that
    # name another observation in the experiment.
    src_obs_list = []
    src_node_arrays = {}   # equation symbol -> embedded per-node constant (network.nodes.<attr>)
    for so in (dobs.source or []):
        _so_name = str(so) if not hasattr(so, 'name') else str(so.name)
        if _so_name in _all_observations:
            src_obs_list.append(_so_name)
        elif node_label(_so_name):
            # Bound under its bare attribute name, so the equation reads `(I_E - I_E_range_lo)` rather than a generated constant identifier.
            src_node_arrays[node_label(_so_name)] = node_const(node_label(_so_name))

    # Every stage of the pipeline, in order: stopping at the first returns an intermediate, an argmax's bin index where the recipe asked for the frequency at that bin.
    from tvbo.codegen.streaming_reducers import is_windowed_reducer
    pipeline_equation = None       # equation-based derived obs (rhs over other observations)
    pipeline_equation_params = {}  # local equation constants
    pipeline_equation_locals = {}  # a name the equation reads -> the source observation it is bound to
    pipeline_equation_per_node = False
    pipeline_equation_windowed = False  # a windowed correlation, guarded as the callable it streams like is
    pipeline_lines = []            # [(lhs, expr)] emitted in order
    _stage_locals = {}             # declared stage output name -> the local holding it
    _local = f"_d_{dobs_name}"
    _observed = {*src_obs_list, *observation_names, *derived_observation_names}

    def _known():
        """The names `_bind` resolves to a local: an earlier stage's output or an observation."""
        return set(_stage_locals) | _observed

    def _binds_input(stage):
        """Whether this stage's declared arguments already give its input, rather than only its hyperparameters: one names an observation or an earlier stage's output, or one keyed by a conventional input name (`SOURCE_ARG_NAMES`) binds the callable's first parameter, whatever its value.

        The names are exactly the ones `_bind` resolves to a local, so the two cannot disagree: a narrower set here passes the input positionally as well and the call then carries it twice.
        """
        for arg_name, arg in (getattr(stage, 'arguments', None) or {}).items():
            val = getattr(arg, 'value', None)
            if val is None and getattr(arg, 'used', None) is None:
                continue
            if str(arg_name) in SOURCE_ARG_NAMES or str(_canonical_observation_ref(val, _all_observations)).partition('.')[0] in _known():
                return True
        return False

    def _bind(arg_name, arg_value):
        """One argument of one stage, resolved against prior stage outputs then observations."""
        if spells_literal(arg_value):
            return f"{arg_name}={literal_code(arg_value)}"
        val_str = str(_canonical_observation_ref(arg_value, _all_observations))
        if val_str in _stage_locals:
            # An earlier stage's declared output; this is what the single-stage emit could not see.
            return f"{arg_name}={_stage_locals[val_str]}"
        if val_str in _observed:
            # Bound by name, since `arguments:` is keyed by the callable's parameter; `.data` unwraps the stored monitor result, while a dotted reference keeps its named output.
            return f"{arg_name}=_obs_data(obs.{val_str})"
        if val_str.startswith('network.') and (_edge_lab := edge_label(val_str)):
            # The embedded connectome constant rather than a string literal, keeping a derived observation consistent with the non-derived source path.
            return f"{arg_name}={edge_const(_edge_lab)}"
        if val_str.startswith('network.') and (_node_lab := node_label(val_str)):
            # The node-level analogue of the edge-matrix branch above.
            return f"{arg_name}={node_const(_node_lab)}"
        if '.' in val_str:
            prefix, _, rest = val_str.partition('.')
            if prefix in _stage_locals:
                return f"{arg_name}={_stage_locals[prefix]}.{rest}"
            if prefix in _observed:
                return f"{arg_name}=obs.{val_str}"
        refuse_argument_expression(f"Observation {dobs_name!r}", arg_name, val_str, _known())
        return f"{arg_name}='{val_str}'"

    # Each stage's equation where its operands are laid by name (utils.LaidEquation), None for any other.
    _laid_stages = _obs_axes.laid.get(dobs_name) or [None] * len(dobs.pipeline or [])
    for _si, stage in enumerate(dobs.pipeline or []):
        _first = _si == 0
        call = None
        c = getattr(stage, 'callable', None)
        if c:
            call_module = getattr(c, 'module', None)
            call_name = getattr(c, 'name', None) or getattr(c, 'qualname', None)
            if call_module and call_name:
                call = f"{call_module}.{call_name}"
        if call is None:
            # function-based derived observation: a YAML-defined function rendered
            # as a module-level helper. Preferred over library callables — it is
            # backend-independent (each backend renders the same function).
            _fn = getattr(stage, 'function', None)
            if _fn is not None:
                call = str(_fn) if not hasattr(_fn, 'name') else str(_fn.name)
        _per_node = per_node_equation_stage(dobs_name, stage, src_node_arrays, call)
        if call is None:
            # An `equation` over other observations rather than a callable, rendered inline with each source bound to a local. Only a sole stage is expressed this way.
            _eq = getattr(stage, 'equation', None)
            if _eq is not None and len(dobs.pipeline or []) > 1:
                raise ValueError(
                    f"observation {dobs_name!r}: an `equation` stage is rendered inline as the observation's whole value, so "
                    f"it must be the pipeline's only stage; the other {len(dobs.pipeline) - 1} stage(s) would be dropped "
                    f"without a word. Split it into two observations, the second sourcing the first."
                )
            if _eq is not None and _first:
                _sample_dt = derived_equation_sample_period(dobs, _all_observations, dt)
                pipeline_equation, pipeline_equation_expr, pipeline_equation_params, pipeline_equation_locals = equation_stage_bindings(
                    dobs_name, stage, src_obs_list, lambda value: str(_canonical_observation_ref(value, _all_observations)),
                    {} if _sample_dt is None else {'dt': _sample_dt}, user_functions, src_node_arrays,
                )
                pipeline_equation_per_node = _per_node
                pipeline_equation_windowed = is_windowed_reducer(step_identity(stage))
            break
        call = called_name(_laid_stages[_si], call, dobs_name, _si)

        _args_list = []
        if getattr(stage, 'arguments', None):
            for arg_name, arg in stage.arguments.items():
                arg_value = getattr(arg, 'value', None)
                # Only include arguments that have explicit values (not just names/descriptions)
                if arg_name and arg_value is not None:
                    _args_list.append(_bind(arg_name, arg_value))
                elif arg_name and getattr(arg, 'used', None) is not None:
                    _args_list.append(f"{arg_name}={used_const(arg.used)}")
        if not _binds_input(stage):
            # Nothing declared names the input, so it is passed positionally ahead of whatever hyperparameters were declared: the opening stage takes its sources, a later one takes what the stage before it produced.
            _args_list = ([f"_obs_data(obs.{s})" for s in src_obs_list] if _first
                          else [pipeline_lines[-1][0]]) + _args_list
        _args = ', '.join(_args_list)
        # A windowed correlation is undefined over a window under two samples, so route it through _windowed_corr to return NaN rather than crash; the family comes from the reducer registry, not a hand-kept list.
        _expr = (f"_windowed_corr({call}, {_args})" if is_windowed_reducer(step_identity(stage))
                 else f"{call}({_args})")

        # `output:` names what the stage produces, so a later stage can refer to it; a comma-separated list unpacks.
        _out = getattr(stage, 'output', None)
        _names = [o.strip() for o in str(_out).split(',')] if _out else []
        if len(_names) > 1:
            _lhs = ', '.join(f"{_local}_{n}" for n in _names)
            for n in _names:
                _stage_locals[n] = f"{_local}_{n}"
            _tail = f"{_local}_{_names[0]}"
        else:
            _nm = _names[0] if _names else f"s{_si}"
            _lhs = f"{_local}_{_nm}"
            _stage_locals[_nm] = _lhs
            _tail = _lhs
        pipeline_lines.append((_tail, _lhs, _expr))
%>
% if pipeline_lines and src_obs_list:
    # ${dobs_name}: derived from ${', '.join(src_obs_list)}${(' via ' + ' -> '.join(l[1] for l in pipeline_lines)) if len(pipeline_lines) > 1 else ''}
    if (only is None or '${dobs_name}' in only) and all(hasattr(obs, _src) for _src in [${', '.join(f"'{s}'" for s in src_obs_list)}]):
% for _tail, _lhs, _expr in pipeline_lines:
        ${_lhs} = ${_expr}
% endfor
        obs.${dobs_name} = ${pipeline_lines[-1][0]}
% elif pipeline_equation and src_obs_list:
    # ${dobs_name}: equation over ${', '.join(list(src_obs_list) + sorted(src_node_arrays))}
    if (only is None or '${dobs_name}' in only) and all(hasattr(obs, _src) for _src in [${', '.join(f"'{s}'" for s in src_obs_list)}]):
% for _src in src_obs_list:
        ${_src} = _obs_data(obs.${_src})
% endfor
% for _sym, _const in sorted(src_node_arrays.items()):
        ${_sym} = ${_const}    # per-node array carried by the network
% endfor
% for _name, _src in pipeline_equation_locals.items():
        ${_name} = ${_src}
% endfor
<%
    try:
        _src_dims = {s: _obs_dims.get(s) for s in src_obs_list}
        _eq_dims = {**_src_dims, **{n: _src_dims[s] for n, s in pipeline_equation_locals.items()}}
        refuse_unbound_equation_names(
            pipeline_equation_expr,
            {*src_obs_list, *src_node_arrays, *pipeline_equation_params, *pipeline_equation_locals},
            {**dict.fromkeys(pipeline_equation_params, ()), **_eq_dims},
        )
        # A stage mapped per node computes on each cell's slice, whose axes the mapping already pairs.
        _laid = None if pipeline_equation_per_node else _laid_stages[0]  # the equation stage is the pipeline's first
        _derived_code = jaxcode(pipeline_equation, pipeline_equation_params, dims=_eq_dims, laid_axes=getattr(_laid, 'env', None))
    except ValueError as _error:
        raise ValueError(f"Observation {dobs_name!r}: {_error}") from None
    _eq_names = sorted({*src_obs_list, *pipeline_equation_locals})
%>\
% if pipeline_equation_per_node:
        _per_cell = (${', '.join(_eq_names)},)
        if not any(jnp.ndim(_a) == 3 for _a in _per_cell):
            raise ValueError(f"Observation ${repr(dobs_name)}: an equation stage applied per node needs an input with (leading, variable, node) axes, and its inputs ${_eq_names} have the shapes {[jnp.shape(_a) for _a in _per_cell]}.")
        obs.${dobs_name} = jax.vmap(
            jax.vmap(lambda ${', '.join(_eq_names)}: ${_derived_code}, in_axes=tuple(1 if jnp.ndim(_a) == 3 else None for _a in _per_cell), out_axes=-1),
            in_axes=tuple(2 if jnp.ndim(_a) == 3 else None for _a in _per_cell), out_axes=-1,
        )(*_per_cell)    # one evaluation per (variable, node) of every (leading, variable, node) input; a lower-rank input is shared
% elif pipeline_equation_windowed:
        obs.${dobs_name} = _windowed_corr(lambda ${', '.join(_eq_names)}, skip_t: ${_derived_code}, ${', '.join(_eq_names)}, skip_t=${pipeline_equation_params.get('skip_t', 0)})
% else:
        obs.${dobs_name} = ${_derived_code}
% endif
% endif
% endfor

    return obs


% if analysis_observations_dict:
% if has_lyapunov:
${lyap.benettin_function()}

% endif
def compute_analysis_observations(state, network, settle=None):
    """Compute the declarative ``analysis`` observations — diagnostics that ANALYZE the
    solve/loss (Lyapunov spectrum, autodiff and finite-difference gradients) rather than
    transforming ``result.data``. Factored out so the main run and any exploration that
    records diagnostics per grid point share one implementation, keeping a G-sweep of the
    diagnostics fully metadata-derived. Analysis solves use a plain solver — the truncation
    window is an optimization knob, not part of these diagnostics."""
    obs = Bunch()
<%
    # An activity-target objective defines the operating point by a constraint, which the linear-response observations solve deterministically rather than through the stochastic tuning loop.
    _op_constraint = None
    for _alg in (experiment.algorithms.values() if experiment.algorithms else []):
        _obj = getattr(_alg, 'objective', None)
        _rules = list(getattr(_alg, 'update_rules', None) or [])
        if _obj is not None and getattr(_obj, 'target_variable', None) is not None and getattr(_obj, 'target_value', None) is not None and _rules:
            _tp = _rules[0].target_parameter
            _op_constraint = {
                'constraint_variable': str(_obj.target_variable),
                'target': float(_obj.target_value),
                'free_parameter': str(getattr(_tp, 'name', _tp)),
            }
            break
%>
${render_analysis_observations(analysis_observations_dict, coupling_keys, t1_default, dt, solver_kwargs_str, model=model, time_si_factor=time_si_factor, events=(dict(experiment.events) if experiment.events else {}), op_constraint=_op_constraint, external_keys=external_input_keys, has_noise=has_noise, asks_for=asks_for)}
    return obs
% endif


<%include file="tvbo-tvboptim-algorithm.py.mako" args="stream_plan=_base_plan, stream_stamps=_stream_stamps, own_settle=has_transient, memory_monitors=_memory_monitors, reads_analysis=bool(sourced_analyses)"/>


% if has_optimization:
def unwrap_all_parameters(state):
    """Convert all Parameter objects to plain values (freeze all)."""
    import jax.tree_util as jtu
    def unwrap(x):
        if isinstance(x, Parameter):
            return x.value
        return x
    return jtu.tree_map(unwrap, state, is_leaf=lambda x: isinstance(x, Parameter))


% for stage_idx, stage in enumerate(optimization_stages):
<%
stage_name = stage['name']
stage_free_params = stage['free_parameters']
stage_lr = stage['learning_rate']
stage_max_iter = stage['max_iterations']
stage_algorithm = stage['algorithm']
stage_hyperparams = stage['hyperparameters']
stage_warmup_from = stage['warmup_from']
%>

def mark_parameters_${stage_name}(state, n_nodes: int = ${n_nodes}):
    """Mark free parameters: ${', '.join(p['name'] for p in stage_free_params)}."""
    init_state = unwrap_all_parameters(copy.deepcopy(state))
% for fp in stage_free_params:
<%
fp_name = fp['name']
fp_hetero = fp['heterogeneous']
fp_shape = fp.get('shape', None)
fp_lo = fp.get('lower_bound', None)
fp_hi = fp.get('upper_bound', None)
has_bounds = fp_lo is not None or fp_hi is not None
# FreeParameter.initial_value: the marked Parameter wraps this instead of the base config's value, so the descent starts from the declared point while the base/warm-up config keeps its own.
fp_init = fp.get('initial_value', None)
# State keypath the parameter is marked on, resolved from the reference it was declared under.
fp_path = _parameter_keypath(free_parameter_ref(fp))
fp_scope_name = fp_path.rsplit('.', 1)[0]
# Format bounds for code generation (None -> jnp.inf)
lo_str = f'{fp_lo}' if fp_lo is not None else '-jnp.inf'
hi_str = f'{fp_hi}' if fp_hi is not None else 'jnp.inf'
# Declared shape as the tuple the module writes; a heterogeneous parameter with none declared is per-node.
shape_code = _shape_code(fp_shape) if fp_shape else '(n_nodes,)'
fp_wrap = f"jnp.asarray({fp_init})" if fp_init is not None else f"init_state.{fp_path}"
%>
    # ${fp_name} - ${fp_scope_name} parameter${ ' (bounded: ' + str(fp_lo) + ' to ' + str(fp_hi) + ')' if has_bounds else ''}
% if has_bounds:
    init_state.${fp_path} = BoundedParameter(
        ${fp_wrap},
        low=${lo_str},
        high=${hi_str},
    )
% else:
    init_state.${fp_path} = Parameter(${fp_wrap})
% endif
% if fp_hetero:
    init_state.${fp_path}.shape = ${shape_code}
% endif
% endfor

    return init_state


def run_stage_${stage_name}(
    init_state,
    loss_fn,
    max_steps: int = ${stage_max_iter},
    learning_rate: float = ${stage_lr},
    **kwargs,
):
    """Run optimization stage: ${stage_name} (${stage_algorithm}, lr=${stage_lr})."""
    marked_state = mark_parameters_${stage_name}(init_state)
    opt_kwargs = {**kwargs}
% for hp_name, hp_value in stage_hyperparams.items():
    opt_kwargs.setdefault('${hp_name}', ${hp_value})
% endfor

    opt = create_optimizer(
        loss_fn,
        optimizer="${stage_algorithm}",
        learning_rate=learning_rate,
        max_steps=max_steps,
% if stage['gradient_clip'] is not None:
        gradient_clip=${stage['gradient_clip']},
% endif
% if stage['wall_time_budget'] is not None:
        wall_time_budget=${stage['wall_time_budget']},
% endif
% if stage['save_every'] is not None:
        save_every=${stage['save_every']},
% endif
        **opt_kwargs
    )
    fitted_params, fitting_data = opt.run(marked_state, max_steps=max_steps, mode="${opt_mode}")
    return fitted_params, fitting_data

% endfor

def _smart_interval(n):
    """Compute smart interval: 1 for 0-10, 10 for 10-100, 100 for 100-1000, etc."""
    if n <= 10:
        return 1
    return 10 ** (len(str(n)) - 2)

def create_optimizer(
    loss_fn,
    optimizer: str = "${optimizer_name}",
    learning_rate: float = ${learning_rate},
    max_steps: int = ${max_steps},
    callback = None,
    print_every: int = None,
    save_every: int = None,
    wall_time_budget: float = None,
% if any_gradient_clip:
    gradient_clip: float = None,
% endif
    **opt_kwargs,
):
    """Create configured optax optimizer: the optax optimizer named *optimizer* (`optax_optimizer`), stopped once *wall_time_budget* seconds are used up, after *callback* when the caller hands one."""
    # Build optimizer kwargs (hyperparameters like b1, b2)
    optimizer_kwargs = {**opt_kwargs}
% if optimizer_hyperparams:
    # Default hyperparameters from YAML
% for hp_name, hp_value in optimizer_hyperparams.items():
    optimizer_kwargs.setdefault('${hp_name}', ${hp_value})
% endfor
% endif

    # Smart defaults for callback intervals based on max_steps
    if print_every is None:
        print_every = _smart_interval(max_steps)
    if save_every is None:
        save_every = _smart_interval(max_steps)

    # Default callback: log progress, save loss and state at smart intervals, and their wall time
    if callback is None:
        _savers = (SavingLossCallback(every=save_every), SavingParametersCallback(every=save_every))
        callback = MultiCallback([
            LoggingProgressCallback(every=print_every, total=max_steps),
            *_savers,
            WallTimeCallback(save_every, budget=wall_time_budget, savers=_savers),
        ])
    elif wall_time_budget is not None:
        callback = MultiCallback([callback, WallTimeCallback(save_every, budget=wall_time_budget)])

    return OptaxOptimizer(loss_fn, optax_optimizer(optimizer, learning_rate, ${'gradient_clip=gradient_clip, ' if any_gradient_clip else ''}**optimizer_kwargs), callback=callback, has_aux=False)


def run_optimization(
    init_state,
    loss_fn,
    max_steps: int = ${max_steps},
    learning_rate: float = ${learning_rate},
    optimizer: str = "${optimizer_name}",
    callback = None,
    print_every: int = None,
    save_every: int = None,
    **kwargs,
):
    """Run gradient-based optimization."""
    opt = create_optimizer(
        loss_fn, optimizer=optimizer, learning_rate=learning_rate,
        max_steps=max_steps, callback=callback, print_every=print_every,
        save_every=save_every, **kwargs
    )
    fitted_params, fitting_data = opt.run(init_state, max_steps=max_steps, mode="${opt_mode}")
    return fitted_params, fitting_data
% endif


<%def name="map_trials(mode, batch, arrays)">\
        # Exploration.parallel_mode maps the trials: vmap batches them all, pmap shards them over devices, and lax_map or auto runs them in sequence, parallel_batch_size at a time (default 1).
% if mode == 'vmap':
        trial_results = jax.vmap(_run_trial)(${', '.join(arrays)})
% elif mode == 'pmap':
        trial_results = jax.pmap(_run_trial)(${', '.join(arrays)})
% elif len(arrays) == 1:
        trial_results = jax.lax.map(_run_trial, ${arrays[0]}, batch_size=${batch if batch else 1})
% else:
        trial_results = jax.lax.map(lambda args: _run_trial(*args), (${', '.join(arrays)}), batch_size=${batch if batch else 1})
% endif
</%def>\
<%def name="folded_cells(names, block_size)">\
% if has_transient:
        _folded_model_fn = _settled_fold(_network, _own, ${repr(names)}, ${block_size})

        def _folded(s):
            """The cell's streamed observations by name, folded in-carry over the measured window from the cell's own settle, so no cell holds its trajectory."""
            return dict(zip(${repr(names)}, _folded_model_fn(s)))
% else:
        _folded_model_fn, _ = prepare(
            _network, get_solver(block_size=${block_size}),
            t0=${scan_t0}, t1=${t1_default}, dt=${dt},
            reduce=_stream_reduction(${repr(names)}, ${dt}, settle=_settle_rows(settle)),
        )

        def _folded(s):
            """The cell's streamed observations by name, folded in-carry over the measured window, so no cell holds its trajectory."""
            return dict(zip(${repr(names)}, _folded_model_fn(s)))
% endif

</%def>
% if has_explorations:

% for expl in explorations:
<%
    total_points = 1
    for ax in expl['axes']:
        total_points *= (ax.get('n') or 1)   # builder axes have a runtime-only size (unknown here)
    has_axes = len(expl['axes']) > 0
    obs_type = expl.get('observable_type', 'observation')
    obs_func = expl.get('observable_func', '')
    obs_args = expl.get('observable_args', [])
    obs_name = expl.get('observable', '')
    output_key = expl.get('output_key')
    grid_desc = ' x '.join([f"{ax['name']}[{ax.get('n', '?')}]" for ax in expl['axes']]) if has_axes else f"{expl.get('n_trials', 1)} trials"
    # When the YAML declares observations, the JIT'd observable_fn returns
    # only the reduced observation values (no trajectory). This supersedes
    # the legacy model-output extraction path (which would have returned a
    # sliced trajectory) — the model.output declaration is only used for
    # model-output extraction when no observations are declared.
    bundles_observations = (
        obs_type != 'function_call'
        and not obs_name
        and bool(observation_names or derived_observation_names)
    )
    # Every path returns a Bunch, so both must be unpacked at packaging time rather than passed as a raw array.
    returns_bunch = bundles_observations or bool(expl.get('record'))
    # With no observable, output or observation a cell returns the channels a single run presents, so the grid names them as that run does.
    returns_trajectory = obs_type != 'function_call' and not obs_name and not returns_bunch and not has_model_output
    # When every recorded observable is a dynamics observer they fold into the integrator carry, dropping peak memory from O(batch·n_time·n_node) to O(batch·block·n_node); an element-slot axis, injected noise or a wired algorithm forces the post-scan path.
    _rec_stream = [r for r in expl['record'] if r not in analysis_observation_names]
    _all_recorded_streaming = bool(_rec_stream) and all(
        _reductions.get(r) is not None for r in _rec_stream
    )
    _element_axes_present = any(ax.get('element_idx') is not None for ax in expl['axes'])
    _seed_axis_present = any(ax.get('is_seed') for ax in expl['axes'])
    _cells_can_stream = (
        not stochastic_param_info
        and not _element_axes_present
        and not _seed_axis_present
        and not expl.get('algorithms')
    )
    _use_stream = obs_type != 'function_call' and not obs_name and _all_recorded_streaming and _cells_can_stream   # a recorded list that streams whole needs no materialised observation beside it
    _stream_names = _rec_stream
    # What a cell's observable reads, None where it bundles every declared observation.
    _cell_reads = expl['record'] or [a['obs'] for a in obs_args if a.get('obs')] or ([obs_name] if obs_name else None if bundles_observations else [])
    _cell_reads_analysis = bool(sourced_analyses) if _cell_reads is None else bool(observation_closure(_all_observations, _cell_reads) & analysis_observation_names)
    refuse_unread_by_linear_response(
        f"exploration {expl['name']!r}",
        [ax['name'] for ax in expl['axes'] if ax.get('is_coupling') or ax.get('is_noise') or ax.get('external_key') or (ax.get('is_network') and ax.get('graph_leaf') != 'weights')],
        linear_responses(_all_observations, derived_observation_names & set(derived_observation_names if _cell_reads is None else _cell_reads)),
    )
    # A cell that settles under its own values and reads an analysis observation hands on the state its window opened from, which is where that observation is taken.
    _cell_hands_opening = has_transient and not _use_stream and _cell_reads_analysis
    _cell_result = 'result, settle, _opened' if _cell_hands_opening else 'result, settle'
    _cell_observations = f"compute_all_observations(result, {'_opened' if _cell_hands_opening else 's'}, settle=settle{asks_for(_cell_reads) if _cell_reads else ''}{', network=_network' if _cell_reads_analysis else ''})"
    _stream_bs = streaming_block_size([_reductions.get(r) for r in _rec_stream], declared=expl.get('block_size'))
    # A sweep bundling every declared observation, or scoring a function of them, streams the base run's set whenever the base run does, so each cell's values are the ones the base run reports.
    _bundle_fully_stream = bundles_observations and _base_stream and not stochastic_param_info and not _element_axes_present and not analysis_observation_names
    # A streamed observation folds to its bare value, so a function reading another of its outputs keeps the materialise path, where the monitor result carries it.
    _call_stream = (obs_type == 'function_call' and _base_stream and _cells_can_stream and not _cell_reads_analysis
                    and not any(a.get('obs') in _base_stream_names and a.get('key') not in (None, 'data') for a in obs_args))
    # prepare() sizes the delay buffer once from the base graph, so every axis that can lengthen a delay is read here, outside jit. A swept weight feeds no delay.
    _speed_axes = [ax for ax in expl['axes'] if ax.get('is_network') and ax.get('graph_leaf') == 'speed']
    _length_axes = [ax for ax in expl['axes'] if ax.get('is_network') and ax.get('graph_leaf') == 'lengths']
    _delay_axes = [ax for ax in expl['axes'] if ax.get('is_network') and ax.get('graph_leaf') == 'delays']
    # Every trial of the ensemble integrates its own realisation of the network.
    _trial_cell_network = trial_network and expl.get('n_trials', 1) > 1

    def _swept_bound(axes, base, scale=1.0):
        """Largest value a per-edge leaf reaches over the sweep, as the emitted expression, the axes' values times *scale*, the factor the leaf holds them by.

        A leaf's points are scalars written across the graph's edges, so their extreme is known here; only a builder's may be whole matrices, and only those need a runtime max. The base graph's own leaf is always in the running, since an axis may sweep below it.
        """
        on_leaf = _times(scale)
        terms = [f"float(jnp.max({base}))"]
        terms += [repr(max(ax['values']) if 'values' in ax else float(ax['hi'])) + on_leaf
                  for ax in axes if not ax.get('builder_expr')]
        terms += [f"float(jnp.max(_axisvals_{ax['name']})){on_leaf}" for ax in axes if ax.get('builder_expr')]
        return _max_of(terms)

    _v_min = min([v for ax in _speed_axes for v in (ax['values'] if 'values' in ax else [ax['lo']])], default=None)
    _v_bound = f"min(_v_build, {_v_min})" if _v_min is not None else "_v_build"
    # Reset per exploration; the `record:` branch narrows it to that sweep's recorded closure. Every jit/vmap decision here reads `_rec_host or has_host_pipeline_obs`, so an un-jitted observable can never reach ParallelExecution.
    _rec_host = False
%>
def ${expl['name']}(state, model_fn, settle=None${', opening=None' if has_transient else ''}, **kwargs):
    """${docstring_text(expl['label'])} - ${docstring_text(grid_desc)}.
% if has_transient:

    With a *network* every cell runs the declared settle under its own values, which takes the base run's *settle* and the *opening* state that settle started from.
% endif
    """
    _network = kwargs.get('network')
% if any(ax.get('builder_expr') for ax in expl['axes']):
    # The observations the main run computed before this exploration, defined ahead of the graph rebuild that sizes the delay buffer from a builder-produced length axis.
    _base_obs = kwargs.get('base_observations') or Bunch()
    def _bov(_name):
        assert _name in _base_obs, (
            f"builder for '${expl['name']}' references base observation '{_name}', which the "
            "main run did not compute (run mode='all' so base observations are available)")
        _o = _base_obs[_name]
        return _o.data if hasattr(_o, 'data') else _o
    # The cross-experiment counterpart of _bov, resolved by run() against results_root and keyed axis::arg.
    _builder_data = kwargs.get('builder_data') or {}
    def _bdv(_key):
        assert _key in _builder_data, (
            f"builder for '${expl['name']}' sources argument {_key!r} from another experiment "
            "via a used: DataRef, but it was not resolved — run() resolves builder_data before "
            "the run; ensure the source experiment has run and results_root points at it")
        return _builder_data[_key]
% endif
% for _lax in _length_axes + _delay_axes:
% if _lax.get('builder_expr'):
    # Materialised here, ahead of the graph rebuild that sizes the delay buffer from it, so the builder is called ONCE: the grid binding below reuses this value rather than re-evaluating an expression that may read base observations or cross-experiment data.
    _axisvals_${_lax['name']} = jnp.asarray(${_lax['builder_expr']})
% endif
% endfor
% if _trial_cell_network:
    if _network is None:
        raise ValueError("${expl['name']}: every trial integrates its own realisation of the network, which takes the network to rebuild (run_experiment passes network=...)")
    # Prepared once, outside jit, on the union of the trials' realisations; each trial then writes its own leaves over it.
    _lanes = _trial_network_lanes(${expl['n_trials']}, '${expl['name']}')
    _network = _rebuilt_on(_network, _union_graph(_network.graph, _lanes))
% endif
% if _speed_axes or _length_axes:
    if _network is not None and hasattr(_network.graph, 'lengths'):
        # Rebuilt once outside jit/vmap so the buffer covers the longest delay any cell can reach - the longest swept tract over the slowest swept speed; the axes then sweep the live `speed` / `lengths` leaves, which prepare() no longer re-reads.
        _v_build = ${conduction_speed}
        _lengths = _network.graph.lengths
        _length_graph = DenseLengthGraph(
            _network.graph.weights, _lengths, speed=_v_build,
            region_labels=_network.graph.region_labels,
            # A hair of headroom, so a float32 ULP never lands the buffer under the graph's own max(delay).
            max_delay_bound=${_swept_bound(_length_axes, '_lengths', delay_clock_factor)} / ${_v_bound} * (1.0 + 1e-4),
        )
        _network = _rebuilt_on(_network, _length_graph)
% endif
% if _delay_axes:
    if _network is not None:
        assert hasattr(_network.graph, 'delays') and not hasattr(_network.graph, 'lengths'), (
            "a `network.edges.delay` axis sweeps the graph's `delays` leaf, which only a "
            "delay graph carries; this network measures tract lengths, so its delays are "
            "lengths / conduction_speed - sweep `network.conduction_speed` instead")
        # Same rule for the other per-edge leaf that feeds a delay, on the graph that states it directly.
        _delays = _network.graph.delays
        _delay_graph = DenseDelayGraph(
            _network.graph.weights, _delays, region_labels=_network.graph.region_labels,
            max_delay_bound=${_swept_bound(_delay_axes, '_delays', _leaf_clock_factor['delays'])} * (1.0 + 1e-4),
        )
        _network = _rebuilt_on(_network, _delay_graph)
% endif
    if _network is not None:
        # The same window a bare run measures, prepared once for every cell.
        _solver = get_solver(block_size=${solver_block})
        _expl_model_fn_raw, _expl_state = prepare(_network, _solver, t0=${scan_t0}, t1=${t1_default}, dt=${dt})
        _expl_state = copy.deepcopy(_expl_state)  # isolate from shared network params
        % if has_transient:
        if settle is None or opening is None:
            raise TypeError("${expl['name']}: a cell on a network runs the declared settle under its own values, so the call needs the base run's `settle` and the `opening` state that settle started from")
        # A cell is the experiment at its own values, so it opens at the initial condition the base run's settle opened from and `_own` runs the declared settle from there, at the cell's values, before its measured window.
        _expl_state = _apply_seed_params(_expl_state)
        _expl_state.initial_state.dynamics = jnp.asarray(opening)
        _own = _own_settle(_network, settle)
        % else:
        # The main run's IC construction, so the sweep starts from the declared state rather than cold.
        % if sv_distribution_info:
        _expl_state = _sample_initial_conditions(_expl_state)
        % endif
        _expl_state = _apply_seed_params(_apply_seed_dynamics(_apply_node_overrides(_expl_state)))
        % endif
        % if stochastic_param_info:
        _inject_stochastic_trajectories(_expl_state, ${settle['total_duration']}, ${dt}, key=jax.random.key(${list(stochastic_param_info.values())[0]['seed']}))
        % endif
% if _state_only_aux:
        def _expl_model_fn(s):
            return _realign_state_auxiliaries(_expl_model_fn_raw(s), s.dynamics)
% else:
        _expl_model_fn = _expl_model_fn_raw
% endif
    else:
        _expl_model_fn = model_fn
        _expl_state = state
% if has_transient:
        _own = lambda s: (s, settle)   # a passed-in model carries no network to settle again, so its cells keep the base run's
% endif
% if _trial_cell_network:
    # The stacks ride in the state, like the other per-cell slots, where each trial indexes its own.
    for _leaf, _lane in _lanes.items():
        _expl_state.dynamics[f'_network_{_leaf}'] = _lane
% endif

% if expl['strategy'] == 'nsga2':
${search.nsga2_body(expl, ', network=_network' if sourced_analyses else '')}\
% elif expl.get('branch_seed'):
    _network = _opened_at(_network, state)
${sweep.branch_analysis_body(expl, dt, warmstart_solver_kwargs)}\
% elif expl['sweep_seeding'] == 'from_previous':
    _network = _opened_at(_network, state)
${sweep.warmstart_sweep_body(expl, dt, warmstart_solver_kwargs)}\
% else:
% if has_axes:
    grid_state = copy.deepcopy(_expl_state)
    _axis_label_by_id = {}

    def _ax(label, axis):
        """Bind an axis, remembering the path the recipe declared it as.

        `Space` names its dataframe columns after each swept leaf's pytree keypath, from which the
        declared path cannot be recovered (`network.conduction_speed` comes back as `graph.2`), so
        the label travels with the object instead of being guessed back from the column name.
        """
        _axis_label_by_id[id(axis)] = label
        return axis

    # Points of an axis that may be ARRAY-valued. Its grid coordinate is the point index (an xarray coord holds scalars), while its per-cell column holds whole arrays, so the cells are converted with the points that only exist here.
    _array_axis_points = {}
<%
    _matrix_axes = [ax for ax in expl['axes']
                    if ax.get('is_network') and network_leaf_is_matrix(ax.get('graph_leaf'))]
    _scaled_leaves = sorted(leaf for leaf, axes in (('lengths', _length_axes), ('delays', _delay_axes)) if axes and _leaf_clock_factor[leaf] != 1.0)

    def _edge_wraps(ax):
        """The wraps of a per-edge axis: for a scalar point, written across the edges, and for a whole matrix."""
        leaf = ax.get('graph_leaf')
        if leaf in _scaled_leaves:
            return f'_{leaf}_across_edges', f'_{leaf}_on_clock'
        return '_across_edges', 'None'
%>\
    % if _matrix_axes:
    # The graph's own topology, read once before any axis is bound so a second per-edge axis cannot see the first one's DataAxis in place of the weights.
    _edge_pattern = jnp.asarray(grid_state.graph.weights) != 0
    _across_edges = lambda _v: jnp.where(_edge_pattern, _v, 0.0)
    % endif
    % for _leaf in _scaled_leaves:
    # A swept ${_leaf} value enters the leaf on the integration's clock, as the network's own does; the axis keeps the value as declared.
    _${_leaf}_on_clock = lambda _v: _v * ${repr(_leaf_clock_factor[_leaf])}
    _${_leaf}_across_edges = lambda _v: _across_edges(_${_leaf}_on_clock(_v))
    % endfor
    % for ax in expl['axes']:
<% _lbl = ax.get('label', ax['name']) + (f"[{ax['element_idx']}]" if ax.get('element_idx') is not None else '') %>\
    % if ax.get('builder_expr'):
    ## An array-valued axis gets a singleton group, since product mode meshgrids only 1-D; a length axis was materialised above to size the delay buffer, so reuse it rather than re-call.
    % if not (ax.get('is_network') and ax.get('graph_leaf') == 'lengths'):
    _axisvals_${ax['name']} = jnp.asarray(${ax['builder_expr']})
    % endif
    _grp_${ax['name']} = "${ax['name']}" if _axisvals_${ax['name']}.ndim > 1 else None
    _array_axis_points["${_lbl}"] = _axisvals_${ax['name']}
    % if ax.get('is_external'):
    grid_state.external.${ax['external_key']}.${ax['name']} = _ax('${_lbl}', DataAxis(_axisvals_${ax['name']}, group=_grp_${ax['name']}))
    % elif ax.get('is_coupling'):
    grid_state.coupling.${ax['coupling_key']}.${ax['name']} = _ax('${_lbl}', DataAxis(_axisvals_${ax['name']}, group=_grp_${ax['name']}))
    % elif ax.get('is_network'):
    % if network_leaf_is_matrix(ax.get('graph_leaf')):
    # A builder may hand over one scalar per point or whole per-edge matrices; only the former is written across the edges.
    grid_state.graph.${ax['graph_leaf']} = _ax('${_lbl}', DataAxis(
        _axisvals_${ax['name']}, group=_grp_${ax['name']},
        wrap=${_edge_wraps(ax)[0]} if _axisvals_${ax['name']}.ndim == 1 else ${_edge_wraps(ax)[1]}))
    % else:
    grid_state.graph.${ax['graph_leaf']} = _ax('${_lbl}', DataAxis(_axisvals_${ax['name']}, group=_grp_${ax['name']}))
    % endif
    % elif ax.get('is_noise'):
    grid_state.noise.${ax['name']} = _ax('${_lbl}', DataAxis(_axisvals_${ax['name']}, group=_grp_${ax['name']}))
    % else:
    grid_state.dynamics.${ax['name']} = _ax('${_lbl}', DataAxis(_axisvals_${ax['name']}, group=_grp_${ax['name']}))
    % endif
    % elif ax.get('is_seed'):
    ## A dummy scalar slot the wrapper below turns into config.noise.key, so every cell draws an independent noise realization.
    grid_state.dynamics._noise_seed = _ax('${_lbl}', DataAxis(jnp.asarray(${ax['values']}, dtype=jnp.uint32)))
    % elif ax.get('is_ic'):
    ## A dummy scalar slot the wrapper below writes into the swept variable's row, so every cell integrates from its own IC.
    % if 'values' in ax:
    grid_state.dynamics._ic_${ax['name']} = _ax('${_lbl}', DataAxis(jnp.asarray(${ax['values']})))
    % else:
    grid_state.dynamics._ic_${ax['name']} = _ax('${_lbl}', GridAxis(low=${ax['lo']}, high=${ax['hi']}, n=kwargs.get('n_${ax['name']}', ${ax['n']})))
    % endif
    % elif ax.get('is_noise'):
    ## Noise-amplitude axis: a parameter leaf on the noise params, bound directly — no dummy slot, no wrapper.
    % if 'values' in ax:
    grid_state.noise.${ax['name']} = _ax('${_lbl}', DataAxis(jnp.asarray(${ax['values']})))
    % else:
    grid_state.noise.${ax['name']} = _ax('${_lbl}', GridAxis(low=${ax['lo']}, high=${ax['hi']}, n=kwargs.get('n_${ax['name']}', ${ax['n']})))
    % endif
    % elif ax.get('element_idx') is not None:
    ## Element-indexed parameter: create dummy scalar slot for Space discovery
    ## e.g., K[0] → grid_state.dynamics._K_el0 = GridAxis(...)
    % if 'values' in ax:
    grid_state.dynamics._${ax['name']}_el${ax['element_idx']} = _ax('${_lbl}', DataAxis(${ax['values']}))
    % else:
    grid_state.dynamics._${ax['name']}_el${ax['element_idx']} = _ax('${_lbl}', GridAxis(low=${ax['lo']}, high=${ax['hi']}, n=kwargs.get('n_${ax['name']}_${ax['element_idx']}', ${ax['n']})))
    % endif
    % elif ax.get('is_external'):
    ## A `t0` is declared against the main simulation, so it rides the padded clock as a wrap and the coordinate stays the time the recipe wrote.
    % if 'values' in ax:
    grid_state.external.${ax['external_key']}.${ax['name']} = _ax('${_lbl}', DataAxis(jnp.asarray(${ax['values']}, dtype=float)))
    % else:
    grid_state.external.${ax['external_key']}.${ax['name']} = _ax('${_lbl}', GridAxis(low=${ax['lo']}, high=${ax['hi']}, n=kwargs.get('n_${ax['name']}', ${ax['n']})))
    % endif
    % elif ax.get('is_coupling'):
    % if 'values' in ax:
    grid_state.coupling.${ax['coupling_key']}.${ax['name']} = _ax('${_lbl}', DataAxis(${ax['values']}))
    % else:
    grid_state.coupling.${ax['coupling_key']}.${ax['name']} = _ax('${_lbl}', GridAxis(low=${ax['lo']}, high=${ax['hi']}, n=kwargs.get('n_${ax['name']}', ${ax['n']})))
    % endif
    % elif ax.get('is_network'):
    ## Sweeps the graph's live `${ax['graph_leaf']}` leaf directly, so every dependent quantity is recomputed each pass and the leaf stays differentiable; a swept scalar on a per-edge leaf is written across the edges as a wrap, leaving the axis 1-D.
    % if network_leaf_is_matrix(ax.get('graph_leaf')):
    % if 'values' in ax:
    grid_state.graph.${ax['graph_leaf']} = _ax('${_lbl}', DataAxis(jnp.asarray(${ax['values']}, dtype=float), wrap=${_edge_wraps(ax)[0]}))
    % else:
    grid_state.graph.${ax['graph_leaf']} = _ax('${_lbl}', GridAxis(low=${ax['lo']}, high=${ax['hi']}, n=kwargs.get('n_${ax['name']}', ${ax['n']}), wrap=${_edge_wraps(ax)[0]}))
    % endif
    % elif 'values' in ax:
    grid_state.graph.${ax['graph_leaf']} = _ax('${_lbl}', DataAxis(${ax['values']}))
    % else:
    grid_state.graph.${ax['graph_leaf']} = _ax('${_lbl}', GridAxis(low=${ax['lo']}, high=${ax['hi']}, n=kwargs.get('n_${ax['name']}', ${ax['n']})))
    % endif
    % else:
    % if 'values' in ax:
    grid_state.dynamics.${ax['name']} = _ax('${_lbl}', DataAxis(${ax['values']}))
    % else:
    grid_state.dynamics.${ax['name']} = _ax('${_lbl}', GridAxis(low=${ax['lo']}, high=${ax['hi']}, n=kwargs.get('n_${ax['name']}', ${ax['n']})))
    % endif
    % endif
    % endfor
    % if expl['mode'] == 'zip':
    from tvbo.templates.tvboptim.callbacks import refuse_unequal_zip
    refuse_unequal_zip(${repr(expl['name'])}, grid_state, _axis_label_by_id, ${repr([ax.get('label', ax['name']) for ax in expl['axes'] if ax.get('referenced')])})
    % endif
    grid = Space(grid_state, mode="${expl['mode']}")
    _n_cells = len(grid)
    # A shard or a `--limit` sample is a strided slice of the grid this script built, still vectorised, reassembled by parameter value downstream; a slice that keeps every cell leaves the grid as built.
    _cells = sweep_slice(_n_cells, kwargs.get('shard'), kwargs.get('limit'))
    _taken = len(range(_n_cells)[_cells])
    if not _taken:
        logger.info(f"exploration ${expl['name']}: none of its {_n_cells} cells falls in this task's share, so it runs none")
        return None
    if _taken < _n_cells:
        grid = grid[_cells]
% endif

% if _cell_hands_opening:
    def _expl_cell(s):
        """A cell's measured window, the settle that ran before it and the settled state the window opened from."""
        _opened, _settle = _own(s)
        return _expl_model_fn(_opened), _settle, _opened
% elif has_transient:
    # A cell's measured window and the settle that ran before it.
    _expl_cell = _settled_first(_own, _expl_model_fn)
% else:
    def _expl_cell(s):
        """A cell's measured window and the settle the base run handed over."""
        return _expl_model_fn(s), settle
% endif

    # Each observable warms its kernels on the settle of the cell it measures.
% if _use_stream:
    # Every recorded observable folds into the integrator carry, so peak memory is O(batch·block·n_node) and the whole grid vmaps on one device; a passed-in model_fn falls back to the post-scan path.
    if _network is not None:
${folded_cells(_stream_names, _stream_bs)}
        @jax.jit
        def observable_fn(s):
            return Bunch(**_folded(s))
    else:
        @jax.jit
        def observable_fn(s):
            result, _ = _expl_cell(s)
            return compute_all_observations(result, s, only=${set_literal(_stream_names)})
% elif expl.get('record'):
<%
    # The recorded observations and everything they depend on; anything else is skipped so it never traces inside the observable.
    _only_list = sorted(observation_closure(_all_observations, [r for r in expl['record'] if r not in analysis_observation_names]))
    # Jit the whole observable only when no recorded observation reaches a host callable.
    _rec_host = any(
        pipeline_stage_is_host(_st)
        for _n in _only_list
        for _st in (getattr(_all_observations.get(_n), 'pipeline', None) or [])
    )
%>
    # Record a declared list of observations per grid point (derived via
    # compute_all_observations, `analysis` diagnostics via compute_analysis_observations),
    # stacked over the sweep into one array per name.
% if _rec_host:
    # Host pipeline callables cannot trace under jit: jit only the solves.
    _expl_cell = jax.jit(_expl_cell)
% else:
    @jax.jit
% endif
    def observable_fn(s):
${render_recorded_observable(expl['record'], derived_observation_names, network_observation_names, list(analysis_observations_dict.keys()), only_obs=_only_list, recorded_var_names=_recorded_var_names, hands_opening=_cell_hands_opening)}
% elif obs_type == 'function_call':
<%
    # Collect unique observations used - categorize by type
    obs_used = set(a['obs'] for a in obs_args if a.get('obs'))
    # Simulated observations: in observation_names but NOT network or derived
    simulated_obs = [o for o in obs_used if o in observation_names and o not in network_observation_names and o not in derived_observation_names]
    # Network observations: external data (use module-level constant or kwargs)
    network_obs = [o for o in obs_used if o in network_observation_names]
    # Derived observations: computed from other observations
    derived_obs = [o for o in obs_used if o in derived_observation_names]
    # Runtime inputs: not defined as observations at all (passed via kwargs)
    runtime_obs = [o for o in obs_used if o not in observation_names and o not in derived_observation_names]
    needs_all_obs = len(derived_obs) > 0
    # The derived observations the function reads and the derived ones they source: a streamed cell computes these and no others.
    _call_only = sorted(observation_closure(_all_observations, derived_obs) & set(derived_observation_names))
    # The streamed observations those reads reach, which is all a streamed cell folds; the whole base set only when the function reads none.
    _call_folded = [n for n in _base_stream_names if n in observation_closure(_all_observations, obs_used)] or _base_stream_names
%>
    @jax.jit
    def observable_fn(s):
        ${_cell_result} = _expl_cell(s)
% for obs in sorted(simulated_obs):
        _${obs} = _warmed(${monitor_class_name(obs)}(), settle)(result)
% endfor
% if needs_all_obs:
        # Compute all observations to get derived observations
        _all_obs = ${_cell_observations}
% endif
<%
    def _call_args(streamed):
        """The function's arguments as emitted expressions: a numeric literal as written, an observation's declared output (``.data`` unless the argument names another), a streamed simulated observation read from the folded set as a derived one always is."""
        def _output(value, key):
            return f"_obs_data({value})" if key in (None, 'data') else f"{value}.{key}"
        args_list = []
        for a in obs_args:
            obs_name = a.get('obs')
            if 'literal' in a:
                args_list.append(repr(a['literal']))
            elif not obs_name:
                args_list.append(f"kwargs['{a['name']}']")
            elif obs_name in derived_observation_names:
                args_list.append(_output(f"_all_obs.{obs_name}", a.get('key')))
            elif obs_name in network_observation_names:
                # Network observation: kwargs override, else module-level constant (from BIDS)
                args_list.append(f"kwargs.get('{obs_name}', {obs_name})")
            elif obs_name in observation_names:
                args_list.append(_output(f"_all_obs.{obs_name}" if streamed else f"_{obs_name}", a.get('key')))
            else:
                # Runtime input not defined as observation (must be in kwargs)
                args_list.append(f"kwargs['{obs_name}']")
        return ', '.join(args_list)
%>
        return ${obs_func}(${_call_args(False)})
% if _call_stream:
    if _network is not None:
        # Rebinds observable_fn to read the function's inputs from the values folded in-carry; the definition above serves a passed-in model_fn.
${folded_cells(_call_folded, _base_bs)}
        @jax.jit
        def observable_fn(s):
            _all_obs = compute_all_observations(None, s, only=${repr(_call_only)}, precomputed=_folded(s))
            return ${obs_func}(${_call_args(True)})
% endif
% else:
<%
    # Check if this is a derived observation (no class exists - computed from other obs)
    is_derived_obs = obs_name in derived_observation_names if obs_name else False
    obs_class = monitor_class_name(obs_name) if obs_name else ''
%>
% if not obs_name:
<%doc>
    A sweep naming its outputs takes the `record:` branch above, where render_recorded_observable already evaluates the `analysis` diagnostics per cell; reaching here means `record:` is empty, so no analysis list is threaded.
</%doc>
% if bundles_observations:
    # Each grid point returns only its declared observations' values, never its trajectory, so trial vmaps and grid axes stay tractable.
% if has_host_pipeline_obs or _rec_host:
    # Host pipeline callables cannot trace under jit: jit only the solves.
    _expl_cell_jit = jax.jit(_expl_cell)
    def observable_fn(s):
        ${_cell_result} = _expl_cell_jit(s)
        return keep_recorded(${_cell_observations})
% else:
    @jax.jit
    def observable_fn(s):
        ${_cell_result} = _expl_cell(s)
        return keep_recorded(${_cell_observations})
% endif
% if _bundle_fully_stream:
    if _network is not None:
        # Rebinds observable_fn so the deliverables come from the values folded in-carry; the definition above serves a passed-in model_fn.
${folded_cells(_base_stream_names, _base_bs)}
        @jax.jit
        def observable_fn(s):
            return keep_recorded(compute_all_observations(None, s, precomputed=_folded(s)))
% endif
% elif has_model_output and model_output_indices:
    # ``model_output_channel_index`` is a scalar for one output, dropping the variable dim, or a slice for several.
    @jax.jit
    def observable_fn(s):
        result, _ = _expl_cell(s)
        return result.data[:, ${model_output_channel_index}, ...]
% else:
    # No observable, model output or observation: the cell returns the record=True channels a single run presents, a list index keeping the variable dim.
    @jax.jit
    def observable_fn(s):
        result, _ = _expl_cell(s)
% if _record_subset:
        return result.data[:, ${_output_idx}]
% else:
        return result.data
% endif
% endif
% elif is_derived_obs:
    # ${obs_name} is a derived observation - use compute_all_observations
    @jax.jit
    def observable_fn(s):
        ${_cell_result} = _expl_cell(s)
        all_obs = ${_cell_observations}
% if output_key:
        obs_result = getattr(all_obs, '${obs_name}', None)
        if hasattr(obs_result, '${output_key}'):
            return obs_result.${output_key}
        elif isinstance(obs_result, dict):
            return obs_result['${output_key}']
        else:
            return obs_result
% else:
        obs_result = getattr(all_obs, '${obs_name}', None)
        return obs_result.data if hasattr(obs_result, 'data') else obs_result
% endif
% else:
    @jax.jit
    def observable_fn(s):
        ${_cell_result} = _expl_cell(s)
        obs_result = _warmed(${obs_class}(), settle)(result)
% if output_key:
        return obs_result['${output_key}'] if isinstance(obs_result, dict) else obs_result.data
% else:
        return obs_result.data
% endif
% endif
% endif

<%
    element_axes = [ax for ax in expl['axes'] if ax.get('element_idx') is not None]
%>
% if element_axes:
    ## Wrap observable_fn to reconstruct array parameters from element slots.
    ## Space sweeps dummy scalar slots (_K_el0, _K_el1), which we pack back
    ## into the original array parameter before running the simulation.
    _element_base_fn = observable_fn
    def observable_fn(s):
        % for ax in element_axes:
        s.dynamics.${ax['name']} = s.dynamics.${ax['name']}.at[${ax['element_idx']}].set(s.dynamics._${ax['name']}_el${ax['element_idx']})
        % endfor
        return _element_base_fn(s)
% endif

<%
    ic_axes = [ax for ax in expl['axes'] if ax.get('is_ic')]
%>
% if ic_axes:
    ## Each cell's swept value is written into the variable's row; the swept SV carries no distribution, so nothing resamples it after.
    _ic_base_fn = observable_fn
    def observable_fn(s):
        % for ax in ic_axes:
        s.initial_state.dynamics = s.initial_state.dynamics.at[${ax['ic_row']}].set(s.dynamics._ic_${ax['name']})
        % endfor
        return _ic_base_fn(_refill_history(s))
% endif

<%
    _on_seed_axis = any(ax.get('is_seed') for ax in expl['axes'])
    _seed_opens = seeded_initial_states and _on_seed_axis
%>
% if _seed_opens:
    def _at_cell_seed(s):
        """*s* opened from the initial state its cell's seed draws, under the declared per-node overrides and any supplied operating point, as the experiment declared at that seed opens."""
        return _apply_seed_dynamics(_apply_node_overrides(_sample_initial_conditions(s, s.dynamics._noise_seed)))
% endif
% if _on_seed_axis and (has_noise or _seed_opens):
    ## config.noise.key is a live runtime leaf read per solve, so varying it per cell needs no re-prepare and composes with the vmap. The seed is applied before the initial-condition axes, whose swept value is written over the state it draws.
    _seed_base_fn = observable_fn
<% _seed_vals = next(ax['values'] for ax in expl['axes'] if ax.get('is_seed')) %>\
    def observable_fn(s):
        % if has_noise:
        s.noise.key = jax.random.key(jnp.asarray(s.dynamics._noise_seed, dtype=jnp.uint32))
        % endif
        % if _seed_opens and expl.get('n_trials', 1) <= 1:
        ## Each trial of an ensemble draws its own initial state under the cell's seed instead (`_sample_ics`).
        s = _at_cell_seed(s)
        % endif
        % for _tev in trial_bank_events:
        ## The cell's position along the seed axis is the recorded trial it plays, so seed i of the ensemble meets trial i of the recording.
        s.external.${_tev.name}.trial = jnp.argmax(jnp.asarray(${list(_seed_vals)}) == jnp.asarray(s.dynamics._noise_seed)).astype(float)
        % endfor
        return _seed_base_fn(s)
% endif

<%
    _seed_cell_starts = seeded_parameter_starts and _on_seed_axis
    _trial_cell_starts = trial_parameter_starts and expl.get('n_trials', 1) > 1
    if _trial_cell_starts and expl['algorithms']:
        refuse_trial_starts_under_algorithms(expl['name'], parameter_start_groups)
    _trial_index = ['_ti'] if _trial_cell_starts or _trial_cell_network else []
    _trial_indices = ['jnp.arange(_n_trials)'] if _trial_cell_starts or _trial_cell_network else []
    # Each trial draws its starts under its cell's seed: the swept one on a seed axis, else the run's.
    _trial_starts = f"_apply_parameter_starts(s, {'s.dynamics._noise_seed' if _on_seed_axis else '_run_seed'}, _start_n, _start_edges, trial=_ti)"
%>\
% if _seed_cell_starts or _trial_cell_starts:
    # A cell of the seed axis is the experiment at that seed, and a trial of the ensemble that experiment's trial, so each starts from the parameters create_network() draws for it, over the same edges.
    if _network is None:
        raise ValueError("${expl['name']}: every ${'cell of the seed axis' if _seed_cell_starts else 'trial of the ensemble'} draws its own parameter starts, which takes the network they are drawn over (run_experiment passes network=...)")
    _start_n = _network.graph.weights.shape[0]
    _start_edges = ${'_compact_edge_list(_network.graph)[0]' if edge_parameter_starts else 'None'}
% endif
% if _trial_cell_starts and not _on_seed_axis:
    _run_seed = ${random_seed} if kwargs.get('random_seed') is None else kwargs['random_seed']
% endif
% if expl.get('n_trials', 1) > 1 and stochastic_param_info:
<%
    _sp_names = list(stochastic_param_info.keys())
    _n_sp = len(_sp_names)
    _trial_noises = _trial_indices + [f'_trial_noises_{sp}' for sp in _sp_names]
%>\
    # === Trial parallelization: ${expl['n_trials']} trials via jax.vmap ===
    # One noise realization per trial, vmapped over trials on the same device.
    _n_trials = ${expl['n_trials']}
    # Sized over the whole integrated window, settle included, which is what `test_the_draw_spans_the_settle_and_the_window` pins: the dynamics index the draw from the settle's start, so a trial's settle reads the leading rows and its measured window the rows after them.
    _n_steps_stoch = int(${settle['total_duration']} / ${dt}) + 2
    _trial_keys = jax.random.split(jax.random.key(${stochastic_param_info[_sp_names[0]]['seed']}), _n_trials)
    % for _sp_idx, _sp_name in enumerate(_sp_names):
<%
    _sp_info = stochastic_param_info[_sp_name]
    _sp_shape = _sp_info.get('shape', '')
    if _sp_shape and 'n_nodes' in _sp_shape:
        _trial_noise_shape = f'(_n_steps_stoch, {n_nodes})'
    else:
        _trial_noise_shape = '(_n_steps_stoch,)'
    # Each stochastic parameter draws from its own sub-key of the trial's key when there are several.
    _trial_key = f"jax.random.split(k, {_n_sp + 1})[{_sp_idx + 1}]" if _n_sp > 1 else 'k'
    # The family and moments a single run's `_inject_stochastic_trajectories` draws, so a trial draws what the run draws.
    _mean, _std = stochastic_moments(_sp_info)
    _noise_gen = draw_expression(distribution_family(_sp_info['dist']) or 'uniform', _trial_key, _trial_noise_shape, lo=_sp_info['lo'], hi=_sp_info['hi'], mean=_mean, std=_std)
%>\
    _trial_noises_${_sp_name} = jax.vmap(lambda k: ${_noise_gen})(_trial_keys)
    % endfor

    _base_trial_observable = observable_fn

<%
    _pmode_s = str(expl.get('parallel_mode') or 'auto').lower()
    _pbatch_s = expl.get('parallel_batch_size')
%>\
% if has_host_pipeline_obs or _rec_host:
    # A host pipeline callable cannot trace under jit, so trials run in a host loop with each solve still jitted.
    def observable_fn(s):
        def _run_trial(${', '.join(_trial_index + [f'_tn_{sp}' for sp in _sp_names])}):
    % if _trial_cell_starts:
            ${_trial_starts}
    % endif
    % if _trial_cell_network:
            _on_trial_network(s, _ti)
    % endif
    % for _sp_name in _sp_names:
            s.dynamics._stoch_${_sp_name} = _tn_${_sp_name}
    % endfor
            return _base_trial_observable(s)
        _trial_outs = [_run_trial(${', '.join(_trial_index + [f'_trial_noises_{sp}[_ti]' for sp in _sp_names])}) for _ti in range(_n_trials)]
        trial_results = jax.tree.map(lambda *_xs: jnp.stack([jnp.asarray(_x) for _x in _xs]), *_trial_outs)
% else:
    @jax.jit
    def observable_fn(s):
        def _run_trial(${', '.join(_trial_index + [f'_tn_{sp}' for sp in _sp_names])}):
    % if _trial_cell_starts:
            ${_trial_starts}
    % endif
    % if _trial_cell_network:
            _on_trial_network(s, _ti)
    % endif
    % for _sp_name in _sp_names:
            s.dynamics._stoch_${_sp_name} = _tn_${_sp_name}
    % endfor
            return _base_trial_observable(s)
${map_trials(_pmode_s, _pbatch_s, _trial_noises)}\
% endif
    % if expl.get('average') == 'trials':
        return jax.tree.map(lambda _l: jnp.mean(_l, axis=0), trial_results)  # per-leaf so a Bunch of streamed observables averages over trials (jnp.mean fails on a Bunch)
    % else:
        return trial_results
    % endif
% endif

% if expl.get('n_trials', 1) > 1 and sv_distribution_info:
    # === IC-based trial parallelization: ${expl['n_trials']} trials ===
    # Keyed fold_in(fold_in(key(seed), sv_index), i): the variable index first decorrelates variables sharing a seed, the trial index keeps each IC independent of n_trials.
    _n_trials = ${expl['n_trials']}

    def _sample_ics(i, seed=None):
        ic = _expl_state.initial_state.dynamics  # (n_states, n_nodes)
    % for _si, (_sv_name, _sv_info) in enumerate(sv_distribution_info.items()):
        _k${_si} = jax.random.fold_in(jax.random.fold_in(${initial_state_key(_sv_info)}, ${_si}), i)
        ic = ic.at[${_sv_info['idx']}].set(${initial_condition_draw(_sv_info, '_k%d' % _si, 'ic[%s].shape' % _sv_info['idx'])})
    % endfor
        return ic

% if _seed_opens:
    def _cell_trial_ics(s):
        """The initial state of every trial of the cell *s*, drawn under the cell's seed."""
        return jax.vmap(lambda i: _sample_ics(i, s.dynamics._noise_seed))(jnp.arange(_n_trials))
% else:
    _trial_ics = jax.vmap(_sample_ics)(jnp.arange(_n_trials))  # (n_trials, n_states, n_nodes)
% endif

    _base_ic_observable = observable_fn

<%
    _pmode = str(expl.get('parallel_mode') or 'auto').lower()
    _pbatch = expl.get('parallel_batch_size')
%>\
% if has_host_pipeline_obs or _rec_host:
    # A host pipeline callable cannot trace under jit, so trials run in a host loop with each solve still jitted.
    def observable_fn(s):
    % if _seed_opens:
        _trial_ics = _cell_trial_ics(s)
    % endif
        def _run_trial(${', '.join(_trial_index + ['ic'])}):
    % if _trial_cell_starts:
            ${_trial_starts}
    % endif
    % if _trial_cell_network:
            _on_trial_network(s, _ti)
    % endif
            s.initial_state.dynamics = ic
            return _base_ic_observable(_refill_history(s))
        _trial_outs = [_run_trial(${', '.join(_trial_index + ['_trial_ics[_ti]'])}) for _ti in range(_n_trials)]
        trial_results = jax.tree.map(lambda *_xs: jnp.stack([jnp.asarray(_x) for _x in _xs]), *_trial_outs)
% else:
    @jax.jit
    def observable_fn(s):
    % if _seed_opens:
        _trial_ics = _cell_trial_ics(s)
    % endif
        def _run_trial(${', '.join(_trial_index + ['ic'])}):
    % if _trial_cell_starts:
            ${_trial_starts}
    % endif
    % if _trial_cell_network:
            _on_trial_network(s, _ti)
    % endif
            s.initial_state.dynamics = ic
            return _base_ic_observable(_refill_history(s))
${map_trials(_pmode, _pbatch, _trial_indices + ['_trial_ics'])}\
% endif
    % if expl.get('average') == 'trials':
        return jax.tree.map(lambda _l: jnp.mean(_l, axis=0), trial_results)  # per-leaf so a Bunch of streamed observables averages over trials (jnp.mean fails on a Bunch)
    % else:
        return trial_results
    % endif
% endif

<%
    # Only the host trial loop below writes a subset event's trial index; the stochastic-parameter and IC-distribution branches map over arrays, so every trial would silently reuse mask row 0.
    if subset_mask_events and expl.get('n_trials', 1) > 1 and (stochastic_param_info or sv_distribution_info):
        raise ValueError(
            f"exploration {expl['name']!r} draws its trials from a stochastic parameter / "
            f"initial-condition distribution, which cannot also advance the per-trial mask of "
            f"subset events {[str(e.name) for e in subset_mask_events]!r}. Declare the ensemble "
            f"as a trial-only exploration (n_trials over solver noise) instead."
        )
%>\
% if expl.get('n_trials', 1) > 1 and not stochastic_param_info and not sv_distribution_info and (has_noise or subset_mask_events or trial_bank_events or _trial_cell_starts or _trial_cell_network):
    # ${expl['n_trials']} trials differing through live state leaves, run host-side because a per-trial observable may end in numpy, each solve still jitted.
    _n_trials = ${expl['n_trials']}

    _base_trial_observable = observable_fn

    def observable_fn(s):
        % if has_noise:
        _base_key = s.noise.key
        % endif
        def _run_trial(_ti):
            % if has_noise:
            s.noise.key = jax.random.fold_in(_base_key, _ti)
            % endif
            % for _sev in subset_mask_events + trial_bank_events:
            s.external.${_sev.name}.trial = float(_ti)
            % endfor
            % if _trial_cell_starts:
            ${_trial_starts}
            % endif
            % if _trial_cell_network:
            _on_trial_network(s, _ti)
            % endif
            return _base_trial_observable(s)
        # Runs OUTSIDE jit, so it writes the caller's live state: restore the leaves or the next cell's ensemble folds on top of trial n-1's key.
        try:
            _trial_outs = [_run_trial(_ti) for _ti in range(_n_trials)]
        finally:
            % if has_noise:
            s.noise.key = _base_key
            % endif
            % for _sev in subset_mask_events + trial_bank_events:
            s.external.${_sev.name}.trial = 0.0
            % endfor
            pass
        trial_results = jax.tree.map(lambda *_xs: jnp.stack([jnp.asarray(_x) for _x in _xs]), *_trial_outs)
    % if expl.get('average') == 'trials':
        return jax.tree.map(lambda _l: jnp.mean(_l, axis=0), trial_results)  # per-leaf so a Bunch of streamed observables averages over trials (jnp.mean fails on a Bunch)
    % else:
        return trial_results
    % endif
% endif

% if _seed_cell_starts:
% if not expl['algorithms']:
    _start_base_fn = observable_fn
    def observable_fn(s):
        return _start_base_fn(_apply_parameter_starts(s, s.dynamics._noise_seed, _start_n, _start_edges))
% endif

% endif
% if expl['algorithms']:
    # ── Algorithm-wired exploration (Exploration.algorithms) ─────────────────
    # The wired algorithm chain runs AT EACH sweep point before the observable.
    # Algorithms are iterative/stateful (Python loops, e.g. FIC) — NOT vmappable
    # Tuning integrates each algorithm's own simulation_period, then the full-duration observable runs from the point's declared ICs; `_network` is used so the delay buffer is sized from the same graph the sweep runs.
    if _network is None:
        raise ValueError(
            "algorithm-wired exploration needs a rebuildable network (run_experiment passes "
            "network=...); a passed-in model_fn carries no graph to build the tuning model from."
        )
% for _algo in expl['algorithms']:
    _tune_model_fn_${_algo['name']}, _tune_state_${_algo['name']} = prepare(_network, get_solver(), t1=${float(_algo['simulation_period'])}, dt=${dt})
% endfor
    def _algo_point_fn(_pt_state):
        # Bunch.copy() rebuilds the containers and shares the leaves, which is what a deepcopy cannot do here: the state carries a PRNG key, and deep-copying one while it is traced asserts, so a deepcopy pins the whole sweep to the sequential path.
        _ps = _pt_state.copy()
% if _seed_opens:
        _ps = _at_cell_seed(_ps)   # the cell's own opening, which the tuning below starts from too
% endif
% if _seed_cell_starts:
        _ps = _apply_parameter_starts(_ps, _ps.dynamics._noise_seed, _start_n, _start_edges)   # the cell's own start, which the tuning below then updates
% endif
% for _algo in expl['algorithms']:
        _ts = _tune_state_${_algo['name']}.copy()
        for _k in _ps.dynamics.keys():
            if not _k.startswith('_'):
                _ts.dynamics[_k] = _ps.dynamics[_k]
        for _cn in _ps.coupling.keys():
            for _k in _ps.coupling[_cn].keys():
                if not _k.startswith('_'):
                    _ts.coupling[_cn][_k] = _ps.coupling[_cn][_k]
        _ts.initial_state.dynamics = _ps.initial_state.dynamics
        _ts = _refill_history(_ts)
        # A swept stimulus parameter lives on the external inputs, so it is carried too; without it the tuning would run against the default drive.
        for _en in (list(_ps.external.keys()) if getattr(_ps, 'external', None) is not None else []):
            if getattr(_ts, 'external', None) is not None and _en in _ts.external:
                for _k in _ps.external[_en].keys():
                    if not _k.startswith('_'):
                        _ts.external[_en][_k] = _ps.external[_en][_k]
% for _nax in [ax for ax in expl['axes'] if ax.get('is_noise')]:
        _ts.noise.${_nax['name']} = _ps.noise.${_nax['name']}   # a swept noise amplitude drives the tuning too, not only the measurement
% endfor
        _algo_res_${_algo['name']} = run_${_algo['name']}(
% if has_noise and any(ax.get('is_seed') for ax in expl['axes']):
            _ts, _tune_model_fn_${_algo['name']}, jax.random.key(jnp.asarray(_ps.dynamics._noise_seed, dtype=jnp.uint32)),   # the cell's own seed drives the tuning noise too, so a seed axis is a real tuning ensemble
% else:
            _ts, _tune_model_fn_${_algo['name']}, jax.random.key(${random_seed}),
% endif
            n_iterations=${_algo['n_iterations']},
% for _hp_name, _hp_val in _algo['hyperparams'].items():
            ${_hp_name}=${_hp_val},
% endfor
## Mirrors the flat call site: data-source files from kwargs, network and dataset targets from their module-level globals.
% for _inp_name in _algo.get('input_names', []):
            ${_inp_name}=kwargs.get('${_inp_name}'),
% endfor
% for _net_obs_name in _algo.get('network_obs_inputs', []):
            ${_net_obs_name}=${_net_obs_name},
% endfor
            verbose=False,
            run_post_tuning=False,
            raw=True,
        )
        _rs = _algo_res_${_algo['name']}.state
        for _k in _rs.dynamics.keys():
            if not _k.startswith('_'):
                _ps.dynamics[_k] = _rs.dynamics[_k]
        for _cn in _rs.coupling.keys():
            for _k in _rs.coupling[_cn].keys():
                if not _k.startswith('_'):
                    _ps.coupling[_cn][_k] = _rs.coupling[_cn][_k]
% endfor
        _point_out = observable_fn(_ps)
% if returns_bunch:
        # The value each update rule reached at this cell, recorded beside the observations as `algorithm_<name>_<target>` (single underscores: a swept output's name may not carry the container's `__` separator).
% for _algo in expl['algorithms']:
% for _tn, _tck in _algo.get('targets', []):
% if _tck:
        _point_out['algorithm_${_algo['name']}_${_tn}'] = _ps.coupling['${_tck}']['${_tn}']
% else:
        _point_out['algorithm_${_algo['name']}_${_tn}'] = _ps.dynamics['${_tn}']
% endif
% endfor
% endfor
% endif
        return _point_out

% if has_axes:
% if has_host_pipeline_obs or _rec_host:
    # A host pipeline callable cannot trace, so the grid runs cell by cell with each tuning scan still jitted.
    exec_runner = SequentialExecution(progress_ticker(grid.N, label="grid cell")(_algo_point_fn), grid)
    _grid_cells = ${timed(expl['name'], 'exec_runner.run()', ', read=lambda _cells: _cells.results')}
% else:
    # The tuning core is a jitted lax.scan, so the grid runs through the same mapped path a plain sweep uses rather than a host loop that re-enters JAX per cell. The win is compiling once for the whole grid, not the batch width: on CPU each cell's scan already spreads over several cores, so a wide vmap costs more intra-op parallelism than it gains. Measured on a 100-node network, four cells: host loop 228 s, mapped at width 1 107 s, mapped at width 4 182 s.  `n_parallel` sets the width, and `auto` resolves it against the memory budget.
    _n_vmap = resolve_exploration_n_vmap(${repr(expl['n_parallel'])}, grid.N, _algo_point_fn, _expl_state)
    _n_pmap = resolve_exploration_n_pmap(grid.N, _n_vmap)
    _n_map = max(1, -(-grid.N // _n_pmap))
    _n_batches = max(1, _n_pmap * -(-_n_map // _n_vmap))
    exec_runner = ParallelExecution(
        progress_ticker(_n_batches, label="grid batch")(_algo_point_fn),
        grid, n_pmap=_n_pmap, n_vmap=_n_vmap,
    )
    _grid_cells = ${timed(expl['name'], 'exec_runner.run()', ', read=lambda _cells: _cells.results')}
% endif
% else:
    _grid_cells = ${timed(expl['name'], '[_algo_point_fn(_expl_state)]')}
% endif
% else:
% if has_axes:
% if has_host_pipeline_obs or _rec_host:
    # A host pipeline callable cannot trace under jit, so grid cells run sequentially with each solve still jitted.
    exec_runner = SequentialExecution(progress_ticker(grid.N, label="grid cell")(observable_fn), grid)
    _grid_cells = ${timed(expl['name'], 'exec_runner.run()', ', read=lambda _cells: _cells.results')}
% else:
    _n_vmap = resolve_exploration_n_vmap(${repr(expl['n_parallel'])}, grid.N, observable_fn, _expl_state)
    _n_pmap = resolve_exploration_n_pmap(grid.N, _n_vmap)
    # Batch count for the i/N progress line: n_pmap devices × ceil(cells/n_vmap) chunks.
    _n_map = max(1, -(-grid.N // _n_pmap))
    _n_batches = max(1, _n_pmap * -(-_n_map // _n_vmap))
    exec_runner = ParallelExecution(
        progress_ticker(_n_batches, label="grid batch")(observable_fn),
        grid, n_pmap=_n_pmap, n_vmap=_n_vmap,
    )
    _grid_cells = ${timed(expl['name'], 'exec_runner.run()', ', read=lambda _cells: _cells.results')}
% endif
% else:
    # Trial-only exploration — no parameter grid
    _grid_cells = ${timed(expl['name'], '[observable_fn(_expl_state)]')}
% endif
% endif
    # Tree-aware stack, for array and pytree returns alike; a parallel run is already stacked on device, so this reshapes it rather than gathering cell by cell.
    _stacked = stack_grid_cells(_grid_cells)

% if expl['algorithms']:
    # The tuning's own non-finite guard cannot branch while traced, so a batched sweep asserts it here instead, where every cell is concrete.
    _nf_cells = [
        _p for _p, _l in jax.tree_util.tree_flatten_with_path(_stacked)[0]
        if jnp.issubdtype(jnp.asarray(_l).dtype, jnp.inexact) and not bool(jnp.all(jnp.isfinite(jnp.asarray(_l))))
    ]
    if _nf_cells:
        raise RuntimeError(
            f"algorithm-wired exploration '${expl['name']}' produced non-finite values at {[jax.tree_util.keystr(_p) for _p in _nf_cells]}. "
            "The tuning diverged at one or more grid cells; failing loud so a NaN sweep is not recorded as a successful result."
        )
% endif

    # The point count mirrors the grid's own ``kwargs.get('n_<axis>', <default>)``, so a runtime n override leaves the stacked result and its recorded coordinate agreeing.
    _axes_info = [
% for ax in expl['axes']:
<%
    _nkey = f"n_{ax['name']}_{ax['element_idx']}" if ax.get('element_idx') is not None else f"n_{ax['name']}"
%>
        Bunch(
% if ax.get('element_idx') is not None:
            name=${repr(f"{ax.get('label', ax['name'])}[{ax['element_idx']}]")},
% else:
            name=${repr(str(ax.get('label', ax['name'])))},
% endif
% if ax.get('builder_expr'):
            ## A vector-valued point has no scalar to key on, so the coordinate is its index; a scalar-valued one keys on the value, which an index would replace with 0..n-1 downstream.
            explored_values=(jnp.arange(len(_axisvals_${ax['name']}))
                             if _axisvals_${ax['name']}.ndim > 1 else _axisvals_${ax['name']}),
            n=len(_axisvals_${ax['name']}),
% elif 'values' in ax:
            explored_values=jnp.array(${ax['values']}),
            n=${ax['n']},
% else:
            lo=${ax['lo']},
            hi=${ax['hi']},
            explored_values=jnp.linspace(${ax['lo']}, ${ax['hi']}, kwargs.get('${_nkey}', ${ax['n']})),
            n=kwargs.get('${_nkey}', ${ax['n']}),
% endif
% if ax.get('is_coupling'):
            is_coupling=True,
            coupling_key='${ax['coupling_key']}',
% endif
% if ax.get('element_idx') is not None:
            element_idx=${ax['element_idx']},
% endif
% if ax.get('reduce'):
            reduce='${ax['reduce']}',
% endif
        ),
% endfor
    ]

    # Each cell's actual parameter values, read off the grid's own cell order.
    _cell_coords = None
% if has_axes:
    _cell_coords = cell_coordinates(grid_state, "${expl['mode']}", _cells, _axis_label_by_id)
% endif

% if returns_bunch:
    # observable_fn returned a Bunch of reduced observations.
    # No raw trajectory to attach; wrap each observation as xr.DataArray.
    _stacked_results = None
    _stacked_ts = None
    _observations_xr = {}
    # Node labels ride along so a swept observation's node axis is selectable by label, exactly as an unswept one's is.
    _node_labels = getattr(getattr(_network, 'graph', None), 'region_labels', None)
    for _obs_key, _obs_val in _stacked.items():
        if str(_obs_key).startswith('_'):
            continue
        _arr = getattr(_obs_val, 'ys', getattr(_obs_val, 'data', _obs_val))
        _ts = getattr(_obs_val, 'ts', None)
        _observations_xr[_obs_key] = _stacked_to_dataarray(
            _arr, _axes_info, intrinsic_ts=_ts,
            n_trials=${expl.get('n_trials', 1)}, name=str(_obs_key),
            cell_coords=_cell_coords,
            dims=_OBSERVATION_DIMS.get(str(_obs_key)),
            nodes=_node_labels,
        )
% if trial_reduced_dict:
<%
    if has_axes:
        raise ValueError(
            "reduce: trials is not supported together with a parameter grid yet — "
            "declare the ensemble as a trial-only exploration (n_trials without axes)."
        )
    if expl.get('n_trials', 1) < 2:
        raise ValueError(
            f"observations {sorted(trial_reduced_dict)!r} declare reduce: trials, but "
            f"exploration {expl['name']!r} has no trial ensemble to reduce over (n_trials="
            f"{expl.get('n_trials', 1)})."
        )
%>\
    # The pipeline runs host-side on the trial-stacked source, the wrapping living in tvbo.data.types.
    from tvbo.data.types import _host_reduced_to_observations
% for _trn, _tro in trial_reduced_dict.items():
<%
    _tr_src_obj = as_list(_tro.source)[0]
    _tr_src = str(getattr(_tr_src_obj, 'name', None) or _tr_src_obj)
    _tr_stage = list(_tro.pipeline)[0]
    _tr_c = getattr(_tr_stage, 'callable', None)
    _tr_mod = getattr(_tr_c, 'module', None)
    _tr_name = getattr(_tr_c, 'name', None) or getattr(_tr_c, 'qualname', None)
    if not _tr_mod or not _tr_name:
        raise ValueError(
            f"observation {_trn!r} (reduce: trials) needs its single pipeline stage to name a "
            f"`callable` with both `module` and `name`; the stage runs host-side by dotted name."
        )
    _tr_args = getattr(_tr_stage, 'arguments', None) or {}
    _tr_items = list(_tr_args.items()) if hasattr(_tr_args, 'items') else []
    _tr_src_arg = None
    _tr_extra = []
    for _an, _ag in _tr_items:
        _av = getattr(_ag, 'value', _ag)
        if str(_av) == _tr_src:
            _tr_src_arg = str(_an)
        elif _av is not None:
            _tr_extra.append((str(_an), _av))
    _tr_kw = ''.join(f", {an}={av!r}" for an, av in _tr_extra)
%>\
    # Drops only the axis-less exploration's leading cell, so a one-node source keeps the stage's (n_trials, ...) contract.
    _tr_src_arr = np.asarray(_observations_xr['${_tr_src}'].data)
    if _tr_src_arr.ndim > 1 and _tr_src_arr.shape[0] == 1:
        _tr_src_arr = _tr_src_arr[0]
    _tr_out = ${_tr_mod}.${_tr_name}(${(_tr_src_arg + '=') if _tr_src_arg else ''}_tr_src_arr${_tr_kw})
    _observations_xr.update(_host_reduced_to_observations('${_trn}', _tr_out))
% endfor
% endif
% else:
<%
    # The stage reads its source out of _observations_xr, which only the returns_bunch path fills.
    if trial_reduced_dict:
        raise ValueError(
            f"observations {sorted(trial_reduced_dict)!r} declare reduce: trials, but "
            f"exploration {expl['name']!r} returns a raw trajectory rather than a bundle of "
            f"observations, so there is no per-trial source to stack. Give the exploration an "
            f"observation bundle (declare `record:` or observations without an `observable`)."
        )
%>\
    _stacked_results = _stacked
    _stacked_ts = None
    _observations_xr = {}
% endif

    return ExplorationResult(
        name='${expl['name']}',
% if has_axes:
        grid=grid,
% endif
        results=_stacked_results,
        axes=_axes_info,
% if has_axes:
        cell_coords=_cell_coords,
        # The whole axis table: the container keeps the ARRAY-valued entries as keyed sidecars and drops the scalar ones.
        axis_points=_array_axis_points,
        # Guarded with the slicing, since an axis-less exploration is never sliced and calling it sharded would suppress the provenance sidecar.
        is_shard=kwargs.get('shard') is not None or len(grid) < _n_cells,
        cell_count=(len(grid), _n_cells),
% endif
<% _obs_label = obs_name if obs_name else (', '.join(model_output_names) if has_model_output else obs_func) %>\
        observable='${_obs_label}',
        dt=${dt},
        # A swept cell integrates the measured window alone, so these results are the analogue of `.data`, not `.full`, opening at t=0 like every other measured window.
        transient_time=0.0,
        output_names=${model_output_names if has_model_output and not obs_name else _output_names if returns_trajectory else []},
        observations=_observations_xr,
% if expl.get('n_trials', 1) > 1:
        n_trials=${expl['n_trials']},
% if expl.get('average'):
        average='${expl["average"]}',
% endif
% endif
    )
% endif


% endfor
% endif


${const.all_constants(experiment)}


def run_experiment(
    weights: jnp.ndarray,
    distances: jnp.ndarray = None,
    delays: jnp.ndarray = None,
    region_labels: list = None,
    mode: str = "all",
    stage: str = None,
    state: Bunch = None,
    seed_dynamics=None,
    seed_params=None,
    branch_seed=None,
% if network_observation_names:
    network_observations: Dict[str, Any] = None,
% endif
    **kwargs,
) -> Dict[str, Any]:
    """Run complete experiment workflow. Mode: simulation, optimization, exploration, algorithms, or all.

    seed_dynamics: optional {state_var_name: (n_nodes,)} operating point (InitialState.
    from_experiment) that overrides the sampled IC at every construction site.
    seed_params: optional {param_name: (n_nodes,)} per-node model parameters
    (InitialState.seed_parameters) loaded from the source run, e.g. a control mask.
    branch_seed: optional whole recorded branch (InitialState.from_experiment,
    source_point='branch') a branch-restart exploration replays per cell.
    """
    global _SEED_DYNAMICS, _SEED_PARAMS, _BRANCH_SEED, _STIMULUS_DATA
    _STIMULUS_DATA = kwargs.pop("stimulus_data", None)
% if weight_transform_reads_run_data:
    global _NETWORK_DATA
    _NETWORK_DATA = kwargs.pop("network_data", None)
% endif
% if trial_network:
    global _NETWORK_REALISATIONS
    _NETWORK_REALISATIONS = kwargs.pop("network_realisations", None)
% endif
% if weight_transform_needs_network:
    # The tvbo Network a weight transform callable takes as `network`, the object the runtime hands it; injected by the caller, never rebuilt here.
    transform_network = kwargs.pop("transform_network", None)
% endif
    _SEED_DYNAMICS = seed_dynamics
    _BRANCH_SEED = branch_seed
    _SEED_PARAMS = seed_params

% if use_sparse:
    # A BCOO is the graph's own form; a dense array is converted, and SparseGraph keeps its nonzero entries.
    weights = weights if isinstance(weights, BCOO) else jnp.array(weights)
% else:
    # This graph is dense, so a BCOO or scipy matrix is densified: the run path hands a BCOO for a sparse store when the network's delays vanish once bound, after this script was rendered with them.
    weights = jnp.array(weights.todense() if hasattr(weights, "todense") else weights)
% endif
    # ``quiet=True`` silences this call whatever the configured level; otherwise the tvbo logger level decides.
    _quiet = kwargs.pop("quiet", False)
% if timing:
    _TIMING.parts.clear()
% endif

    _run_t0 = time.perf_counter()

    def _log(msg):
        if not _quiet:
            logger.info("[+%.0fs] %s" % (time.perf_counter() - _run_t0, msg))
% if network_observation_names:
    # Materialize network-observation constants (empirical targets) from the
    # supplied matrices, keyed by observation name (e.g. {'fc_target': FC}).
    _bind_network_observations(network_observations)
% endif

    _log("STEP 1: Running simulation...")

    % if use_length_graph:
    # tract lengths → DenseLengthGraph derives delays = lengths / conduction_speed.
    network = create_network(weights, distances=distances, ${weight_transform_network_arg}${start_seed_arg}${fitted_max_delay_arg}region_labels=region_labels, noise_sigma=${noise_sigma_value})
    % elif use_delay_graph:
    # The delays the network states → a delay graph over the delay matrix directly.
    if delays is None:
        raise ValueError(f"run_experiment: {_PASS_DELAYS}")
    delays = jnp.array(delays)
    network = create_network(weights, ${weight_transform_distances_arg}${weight_transform_network_arg}delays=delays, ${start_seed_arg}${fitted_delay_max_arg}region_labels=region_labels, noise_sigma=${noise_sigma_value})
    % else:
    network = create_network(weights, ${weight_transform_distances_arg}${weight_transform_network_arg}${start_seed_arg}region_labels=region_labels, noise_sigma=${noise_sigma_value})
    % endif

    # Whether the base forward-sim is materialised at all. Algorithm/optimization/exploration modes run their own simulations, so the base trajectory is prepared but never integrated.
<%doc>
    ## An algorithm (e.g. FIC/EIB tuning) runs its own simulations and IS the
    ## experiment's deliverable, so a full-length base forward-sim before it is
    ## spurious — it integrates the UNTUNED operating point whose observations no
    ## one consumes, yet materializes the whole trajectory. At Schirner's fitting
    ## length (10 h biological time, 36M steps) that base sim alone is ~440 GB and
    ## OOMs before tuning even starts. `run_simulation` still returns model_fn/state
    ## for the algorithm when run_main is False; only the materialized `result` is
    ## skipped. 'simulation' mode still forces it (an explicit forward-sim request).
</%doc>
    % if has_algorithms:
    run_main = mode in ('simulation',)
    % else:
    run_main = mode in ('simulation', 'all', None)
    % endif

    # The settle runs first, on (-${transient_time}, 0]; `model_fn` integrates the measured window alone, from the state it left behind.
    sim_result = run_simulation(network, t1=${t1_default}, dt=${dt}, t_transient=${transient_time}, run_main=run_main, random_seed=kwargs.get('random_seed'))
    model_fn = sim_result.model_fn
    default_state = sim_result.state
    result_transient = sim_result.result_transient
    _log(${repr(f"  Simulation period: {t1_default} {time_unit}, dt: {dt} {time_unit}")})
    % if has_transient:
    _log(${repr(f"  Transient period: {transient_time} {time_unit} (settled on (-{transient_time}, 0], warm-started via update_history)")})
    % endif

    # Use custom state if provided (e.g., from previous optimization)
    if state is not None:
        # Merge custom state parameters into the default state structure
        # This preserves internal state (_internal, coupling history, etc.)
        # while using the custom dynamics/coupling parameters
        use_state = copy.deepcopy(default_state)

        # `getattr(...) is not None` rather than `hasattr`, which a Bunch always answers True, so a partial custom state does not reach `None.keys()` below.
        if getattr(state, 'dynamics', None) is not None:
            for key in state.dynamics.keys():
                if not key.startswith('_'):
                    val = state.dynamics[key]
                    # Extract value from Parameter if needed
                    if hasattr(val, 'value'):
                        val = val.value
                    use_state.dynamics[key] = val

        # Copy coupling parameters from custom state (partial-state-safe, see above).
        if getattr(state, 'coupling', None) is not None:
            for coupling_name in state.coupling.keys():
                if not coupling_name.startswith('_') and coupling_name in use_state.coupling:
                    src_coupling = state.coupling[coupling_name]
                    dst_coupling = use_state.coupling[coupling_name]
                    for key in src_coupling.keys():
                        if not key.startswith('_'):
                            val = src_coupling[key]
                            # Extract value from Parameter if needed
                            if hasattr(val, 'value'):
                                val = val.value
                            dst_coupling[key] = val

        # Re-run simulation with custom parameters (only if main simulation was requested)
% if _base_stream:
        # Re-folded through the same reducers, since materialising here would defeat the reduction and pair a custom-state trajectory with the default state's observations.
        _custom_stream = _run_compiled(sim_result.stream_fn, use_state) if run_main else None
        result = None
% else:
        _custom_stream = None
        if run_main:
            result = _run_compiled(model_fn, use_state)
        else:
            result = None
% endif
        state = use_state
    else:
        _custom_stream = None
        state = default_state
        # Use raw result directly (run_simulation now returns raw results)
        result = sim_result.result

    # Compute observations only if main simulation was run
% if _base_stream:
    # Every observation folded in-carry, so the run_simulation Bunch is the answer, or the re-fold computed above for a caller-supplied state.
    if not run_main:
        observations = None
    elif _custom_stream is not None:
        observations = Bunch(**dict(zip(${repr(_base_stream_names)}, _custom_stream)))
    else:
        observations = sim_result.observations
% else:
    if run_main and result is not None:
${forward_observations(observation_names, network_observation_names, derived_observation_names, traced_observation_names, analysis_observation_names)}
    else:
        observations = None
% endif

## Consumed by every algorithm, and by optimization unless it refines or integrates its own.
<% _needs_initial_state = bool(algorithms_list) or (has_optimization and not has_refine and (opt_depends_on or opt_integration is None)) %>\
% if _needs_initial_state:
    # Starting point for the algorithms and optimization below, before either modifies `state`.
    initial_state = copy.deepcopy(state)
% endif

<%
    # The solver records every state and the presented result keeps the record=True channels resolved at the top (`_output_idx`), matching the tvb backend; the full trajectory above stays intact for observations and the warmup.
    from tvbo.templates.tvboptim.utils import get_recorded_variable_names as _grvn
    _, _requested_aux, result_var_names = _grvn(model, experiment)
%>
    % if _record_subset:
    # sv.record filters the presented channels; the scan's full channel set is kept intact above for observations. Rebuild the NativeSolution on the record=True channels (preserving its time axis), or slice a raw array.
    _record_idx = ${_output_idx}
    def _select_channels(_res):
        if _res is None:
            return None
        if hasattr(_res, "ys"):
            return type(_res)(_res.ts, _res.ys[:, _record_idx], dt=getattr(_res, "dt", None), variable_names=${tuple(_output_names)})
        return _res[:, _record_idx]
    # Rejoined for reporting only: `.data` stays the measured window, `.transient` the settle, `.full` both — the same three views, now cut at the seam between two scans rather than inside one.
    _main_sel, _n_settle = _join_settle(_select_channels(result_transient), _select_channels(result))
    main_result = SimulationResult(result=_main_sel, observations=observations, state_names=${_output_names}, nodes=region_labels, observation_dims=_OBSERVATION_DIMS, ${'observation_times=_stream_axes(observations), ' if _stream_stamps else ''}n_transient=_n_settle) if (_main_sel is not None or observations is not None) else None
    % else:
    _main_sel, _n_settle = _join_settle(result_transient, result)
    main_result = SimulationResult(result=_main_sel, observations=observations, state_names=${result_var_names}, nodes=region_labels, observation_dims=_OBSERVATION_DIMS, ${'observation_times=_stream_axes(observations), ' if _stream_stamps else ''}n_transient=_n_settle) if (_main_sel is not None or observations is not None) else None
    % endif

    results = Bunch(
        # Core simulation infrastructure (always present)
        model_fn=model_fn,
        state=state,
        network=network,

        # Integration result (mirrors integration section in YAML)
        # Access: results.integration.get_state(...), .data (measured) / .transient (settle) / .full
        integration=main_result,

    )
    _log("  Simulation complete.")

    % if has_explorations:
    if mode in ('exploration', 'all'):
        _log("STEP 2: Running explorations...")
        exploration_result = Bunch()
        # The explorations none of whose cells fall in this shard task's share, which the result leaves out.
        results.outside_share = []

        % for expl in explorations:
        _log(f"  > ${expl['name']}")
        _expl = ${expl['name']}(
            state, model_fn,
            network=network,
            settle=result_transient,   # the base run's settle: the clock and channel names of every cell's own
% if has_transient:
            opening=sim_result.opening,   # where the base run's settle opened, and so where every cell's does
% endif
            base_observations=observations,  # base-sim observations for builder-axis arguments
            **kwargs,  # Pass runtime kwargs (e.g., target data for correlation-based observables)
        )
        if _expl is None:
            results.outside_share.append('${expl['name']}')
        else:
            exploration_result.${expl['name']} = _expl
        % endfor

        results.explorations = exploration_result
        _log("  Explorations complete.")
    % endif

    % if has_algorithms:
    if mode in ('algorithm', 'algorithms', 'all'):
        _log("STEP 3: Running algorithms...")
        # Determine if running all algorithms or just one
        algorithm_name = kwargs.get('name', kwargs.get('algorithm_name', None))
        run_all_algorithms = (mode in ('algorithms', 'all')) or (algorithm_name is None and mode == 'algorithm')

        if not run_all_algorithms and algorithm_name is None:
            available_algorithms = [${', '.join(f"'{safe_name(getattr(algo, 'name', 'algo'))}'" for algo in algorithms_list)}]
            raise ValueError(f"mode='algorithm' requires 'name' parameter. Available: {available_algorithms}")

        # Default random key from experiment-level execution.random_seed (can be overridden)
        default_algo_seed = kwargs.pop('seed', ${random_seed})
        algo_verbose = kwargs.pop('verbose', True)  # verbose is a display option, ok to default
        # Per-algorithm seeds (from algorithm.execution.random_seed if specified)
<%
    algo_seeds = {}
    for a in algorithms_list:
        aname = safe_name(getattr(a, 'name', 'algo'))
        algo_exec = getattr(a, 'execution', None)
        if algo_exec and hasattr(algo_exec, 'random_seed') and algo_exec.random_seed is not None:
            algo_seeds[aname] = int(algo_exec.random_seed)
        else:
            algo_seeds[aname] = None  # Use default
%>
        algo_seed_overrides = {${', '.join(f"'{k}': {v}" for k, v in algo_seeds.items())}}

        # Storage for algorithm results when running all
        algorithms_results = Bunch()

        # Run the specified algorithm(s)
        algo_result = None
<%
    # Build algorithms dict for looking up included algorithms
    algorithms_dict = {safe_name(getattr(a, 'name', 'algo')): a for a in algorithms_list}

    # Build dependency info for algorithms
    algorithms_deps = {}
    for a in algorithms_list:
        aname = safe_name(getattr(a, 'name', 'algo'))
        deps = getattr(a, 'depends_on', None) or []
        if isinstance(deps, str):
            deps = [deps]
        algorithms_deps[aname] = list(deps)

    # Get algorithms in dependency order (topological sort)
    # ALL algorithms run - order determined by depends_on declarations
    def get_sorted_algorithms():
        """Return ALL algorithm names in dependency order."""
        sorted_names = []
        remaining = set(algorithms_deps.keys())
        while remaining:
            # Find algorithms with all dependencies satisfied
            ready = [n for n in remaining if all(d in sorted_names or d not in remaining for d in algorithms_deps[n])]
            if not ready:
                # Circular dependency or missing dep - just add remaining
                ready = list(remaining)
            # Sort ready algorithms alphabetically for deterministic order among equals
            ready = sorted(ready)
            for n in ready:
                sorted_names.append(n)
                remaining.discard(n)
        return sorted_names

    sorted_algo_names = get_sorted_algorithms()
%>
        # Define which algorithms to run
        if run_all_algorithms:
            # All algorithms run in dependency order (topological sort)
            algorithms_to_run = [${', '.join(f"'{n}'" for n in sorted_algo_names)}]
            _log(f"  Algorithms to run (dependency order): {algorithms_to_run}")
        else:
            algorithms_to_run = [algorithm_name]

        # Run algorithms in order
        for _algo_name_to_run in algorithms_to_run:
            algorithm_name = _algo_name_to_run
            # Reset random key for each algorithm (using per-algo seed if specified, else default)
            _algo_seed = algo_seed_overrides.get(algorithm_name, None)
            if _algo_seed is None:
                _algo_seed = default_algo_seed
            algo_key = jax.random.key(_algo_seed)  # Use newer key() API for consistency
            if algo_verbose:
                _log(f"\\n>>> Running algorithm: {algorithm_name} (seed={_algo_seed})")
            algo_result = None
            _algo_wall0 = time.perf_counter()

% for algo in algorithms_list:
<%
    algo_name = safe_name(getattr(algo, 'name', 'algorithm'))

    # Get ALL hyperparameters including from included algorithms
    hyperparams_dict = get_all_hyperparams(algo, algorithms_dict)
    n_iterations = getattr(algo, 'n_iterations', None)
    if n_iterations is None:
        raise ValueError(f"Algorithm '{algo_name}' missing required 'n_iterations' in YAML")

    # Get simulation_period from algorithm
    algo_sim_period = getattr(algo, 'simulation_period', None)
    if algo_sim_period is None:
        raise ValueError(f"Algorithm '{algo_name}' requires 'simulation_period' in YAML")

    obs_names = get_transitive_observations_from_algo(algo, algorithms_dict)

    # The observations handed in from outside: data_source inputs, and network/dataset observations bound as module-level constants.
    input_names, network_obs_inputs = classify_network_obs_inputs(obs_names, observations_dict)

    # Get dependencies for this algorithm
    algo_deps = algorithms_deps.get(algo_name, [])
    has_deps = len(algo_deps) > 0

    # The plan the algorithm template reads too, so the two sides cannot drift: non-empty `names` means the post-tuning model folds in-carry and materialises no trajectory.
    _pp_names = _base_plan['names']
    _pp_bs = _base_plan['period_in_steps']
    any_stage_resets = any(bool(getattr(_st, 'reset_state', False) or False) for _st in (getattr(algo, 'stages', None) or []))
%>
            if algorithm_name == '${algo_name}':
                # Create algorithm-specific model_fn with simulation_period
                # Use get_solver() to ensure consistent solver config (with BoundedSolver if needed)
                algo_model_fn, algo_state = prepare(network, get_solver(), t1=${float(algo_sim_period)}, dt=${dt})

% if _pp_names and has_transient:
                # The evaluation runs the declared settle under the tuned values, and the fold is prepared per call because a kernel's ring opens on that settle.
                _, post_state = prepare(network, get_solver(block_size=${_pp_bs}), t0=${scan_t0}, t1=${t1_default}, dt=${dt})
                # A single long fold outside any vmap, so progress streams live from inside the scan.
                post_model_fn = _settled_fold(network, _own_settle(network, result_transient), ${repr(_pp_names)}, ${_pp_bs}, progress=True)
% elif _pp_names:
                # Folds ${', '.join(_pp_names)} into the carry so the ${t1_default}ms trajectory is never materialised; block size ${_pp_bs} is a multiple of the reducer period, aligning TR boundaries to block boundaries.
                post_model_fn, post_state = prepare(
                    network, get_solver(block_size=${_pp_bs}), t0=${scan_t0}, t1=${t1_default}, dt=${dt},
                    # A single non-vmapped long fold, so progress streams live from inside the scan.
                    reduce=_stream_reduction(${repr(_pp_names)}, ${dt}, settle=_settle_rows(result_transient), progress=True),
                )
% else:
                # Create post-tuning model_fn/state using experiment-level integration duration
                # (needed for full-length BOLD simulation for FC computation)
                post_model_fn, post_state = prepare(network, get_solver(block_size=${solver_block}), t0=${scan_t0}, t1=${t1_default}, dt=${dt})
% if has_transient:
                # The evaluation runs the declared settle under the tuned values before its measured window.
                post_model_fn = _settled_first(_own_settle(network, result_transient), post_model_fn)
% endif
% endif
                # The evaluation is the experiment at the tuned values, so it opens at the experiment's own opening with its delay lines filled from it; a declared settle then refills them itself.
                post_state.initial_state.dynamics = jnp.asarray(sim_result.opening)
                post_state = _refill_history(post_state)

                # Determine source state: depends_on result or initial_state
% if has_deps:
                # This algorithm depends on: ${algo_deps}
                # Copy from last dependency's result state (or initial if not yet run)
                _dep_name = '${algo_deps[-1]}'  # Use last dependency
                if _dep_name in algorithms_results and hasattr(algorithms_results[_dep_name], 'state'):
                    _source_state = algorithms_results[_dep_name].state
                    if algo_verbose:
                        _log(f"    (using state from dependency: {_dep_name})")
                else:
                    _source_state = initial_state
                    if algo_verbose:
                        _log(f"    (dependency {_dep_name} not yet run, using initial state)")
% else:
                # No dependencies - use initial state
                _source_state = initial_state
% endif

                # Copy PARAMETER VALUES from source state (dynamics, coupling params)
                for key in _source_state.dynamics.keys():
                    if not key.startswith('_'):
                        algo_state.dynamics[key] = _source_state.dynamics[key]
                for coupling_name in _source_state.coupling.keys():
                    if not coupling_name.startswith('_'):
                        for key in _source_state.coupling[coupling_name].keys():
                            if not key.startswith('_'):
                                algo_state.coupling[coupling_name][key] = _source_state.coupling[coupling_name][key]
                algo_state.initial_state.dynamics = _source_state.initial_state.dynamics
                # A dependency's last TR left its delay lines filled, so the next algorithm continues them rather than restarting from the prepare-time buffer.
                algo_state.initial_state.coupling = jax.tree_util.tree_map(lambda _own, _src: _src if jnp.shape(_own) == jnp.shape(_src) else _own, algo_state.initial_state.coupling, _source_state.initial_state.coupling)

                # NOTE: Do NOT copy noise_samples - let prepare() create fresh noise.
                # The algorithm loop will update noise with key=jax.random.key(seed) anyway.

% for inp_name in input_names:
                # Validate required input: ${inp_name}
                if '${inp_name}' not in kwargs:
                    raise ValueError("Algorithm '${algo_name}' requires '${inp_name}' input (passed via kwargs)")
% endfor
<%
    # Detect if this algorithm uses sliding window and needs buffer inputs
    # Use hyperparams_dict which already includes hyperparams from included algorithms
    algo_has_window_size = 'window_size' in hyperparams_dict

    # Source observations needed for derived ones in this algorithm.
    algo_source_obs_needed = set()
    for obs_name in obs_names:
        dobs_def = derived_observations_dict.get(obs_name)
        if dobs_def and dobs_def.source:
            for src_obs in dobs_def.source:
                src_name = src_obs.name if hasattr(src_obs, 'name') else str(src_obs)
                if src_name in _all_observations:
                    algo_source_obs_needed.add(src_name)
    algo_needs_buffers = algo_has_window_size and len(algo_source_obs_needed) > 0

    # Multi-stage schedule (Algorithm.stages): per-stage n_iterations and hyperparameter values, a stage's own arguments over the algorithm's.
    stage_defs = stage_definitions(algo, hyperparams_dict)
    has_stages = len(stage_defs) > 0
    # Algorithm.save_every: the declared history interval, the default of the run-time keyword of the same name.
    algo_save_every = getattr(algo, 'save_every', None)
    # Algorithm.history: all_stages joins the records of every stage run; absent or last_stage the history is the last stage's.
    algo_all_stages = getattr(algo, 'history', None) == 'all_stages'
    # Algorithm.evaluate: False keeps only the tuned state, skipping a full-duration post-fold.
    _ev = getattr(algo, 'evaluate', None)
    algo_evaluate = True if _ev is None else bool(_ev)
    # Algorithm.selection: the best iterate is carried from stage to stage and restored after the last one, or after every stage under scope: stage.
    _sel_a = selection_settings(algo)
    algo_sel_on = _sel_a is not None
    algo_sel_per_stage = algo_sel_on and _sel_a['per_stage']
    # Algorithm.window_fill: in_stage hands the stage clock from stage to stage like the buffer; the algorithm template refuses the declaration on an algorithm without a window.
    algo_clock_on = stage_clock_settings(algo, algo_sim_period, True) is not None

    # Own rules plus combined includes (a nested inner tunes inside the outer call, not across stages); each entry is (param_name, coupling_key or None), where None lives on state.dynamics.
    reset_targets = []
    if any_stage_resets:
        _cp2k = coupling_param_keys(getattr(experiment.network, 'coupling', None), _to_ci_key)
        _rule_algos = [algo]
        for inc in (getattr(algo, 'includes', None) or []):
            if str(getattr(inc, 'mode', 'combined') or 'combined') == 'nested':
                continue
            _inc_name, _ = get_include_info(inc)
            _inc_algo = algorithms_dict.get(_inc_name)
            if _inc_algo is not None:
                _rule_algos.append(_inc_algo)
        _dyn_params_r = set((getattr(getattr(experiment, 'dynamics', None), 'parameters', None) or {}).keys())
        _seen_t = set()
        for _ra in _rule_algos:
            for _rule in (getattr(_ra, 'update_rules', None) or []):
                _tp = getattr(_rule, 'target_parameter', None)
                _tn_r = str(getattr(_tp, 'name', _tp))
                if _tn_r and _tn_r not in _seen_t:
                    _seen_t.add(_tn_r)
                    _gk_r = _cp2k.get(_tn_r)
                    # Without a coupling key the target is grafted off state.dynamics, so a name in neither namespace would emit a tree_at on a path that does not exist.
                    if _gk_r is None and _dyn_params_r and _tn_r not in _dyn_params_r:
                        raise ValueError(
                            f"algorithm {algo_name!r} declares reset_state and an update rule "
                            f"targeting {_tn_r!r}, which is neither a network coupling parameter "
                            f"nor a dynamics parameter, so it has no state leaf to carry across "
                            f"the stage boundary."
                        )
                    reset_targets.append((_tn_r, _gk_r))

    # A varying window_size sizes the buffer at the largest stage so the scan compiles once; a constant one keeps the contiguous per-stage path.
    _stage_ws = [int(sd['window_size']) for sd in stage_defs if sd.get('window_size') is not None]
    _has_varying_window = len(set(_stage_ws)) > 1
    _max_window = max(_stage_ws) if (_has_varying_window and _stage_ws) else None

    # Splits the network-obs inputs into the per-subject targets, which are the vmap axis, and the cohort-shared ones.
    cohort_batched_inputs = [i for i in network_obs_inputs if i in _dataset_target_names]
    cohort_shared_inputs = [i for i in network_obs_inputs if i not in _dataset_target_names]
    use_cohort = _dataset_on_device and len(cohort_batched_inputs) > 0
%>
% if any_stage_resets:
                # A reset stage opens where a run of the experiment opens, never at a dependency's endpoint or the base run's settle: the declared initial condition on the delay history of the network before any settle.
                _, _opening = prepare(_rebuilt_on(network, network.graph, history=None), get_solver(), t1=${float(algo_sim_period)}, dt=${dt})
                _reset_base = algo_state.copy()
                _reset_base.initial_state = Bunch(dynamics=jnp.asarray(${'sim_result.opening' if has_transient else 'initial_state.initial_state.dynamics'}), coupling=_opening.initial_state.coupling, external=_opening.initial_state.external)

                def _carry_tuned_${algo_name}(_tuned):
                    """The state a reset stage opens from: the experiment's opening state with the parameters this algorithm entered with, and every update rule's target taken from ``_tuned`` (the previous stage's endpoint)."""
                    _out = _reset_base
% for _tn, _gk in reset_targets:
% if _gk is not None:
                    _out = eqx.tree_at(lambda _s: _s.coupling.${_gk}.${_tn}, _out, _tuned.coupling.${_gk}.${_tn})
% else:
                    _out = eqx.tree_at(lambda _s: _s.dynamics.${_tn}, _out, _tuned.dynamics.${_tn})
% endif
% endfor
                    return _out

                def _cold_monitors(_monitors):
                    """*_monitors* with every history dropped (`cold`, which a monitor with memory defines), so the loop reopens each on its cold start as it opens a monitor of its own."""
                    return None if _monitors is None else {_k: _mon.cold() if hasattr(_mon, 'cold') else _mon for _k, _mon in _monitors.items()}
% endif
                _${algo_name}_clock.start()   # the tuning loop reads the seconds since here
% if use_cohort:
                # One vectorised ${algo_name} fit over the whole target batch instead of a workflow job per subject, the host unstacking it after run().
                algo_result = Bunch(
                    name=algorithm_name,
                    cohort_state=run_cohort_${algo_name}(
                        algo_state, algo_model_fn, algo_key,
% for _bi in cohort_batched_inputs:
                        ${_bi}=${_bi},
% endfor
% for _si in cohort_shared_inputs:
                        ${_si}=${_si},
% endfor
                        save_every=kwargs.get('${algo_name}_save_every', kwargs.get('save_every', None)),
                        resync_every=kwargs.get('${algo_name}_resync_every', kwargs.get('resync_every', None)),
                        batch_size=kwargs.get('cohort_batch_size', ${repr(_cohort_batch_size)}),
% if any_stage_resets:
                        reopen=_carry_tuned_${algo_name},
% endif
                    ),
                    subject_ids=${repr(_cohort_subject_ids)},
                )
% elif has_stages:
                # ── Multi-stage schedule ──────────────────────────────────────
                # Run the algorithm body once per stage, IN ORDER, carrying
                # trajectory state + FC window buffer + monitors forward so the
                # stages form ONE continuous online tuning run. Per-stage eta /
                # window_size from YAML (Schirner 2023: eta halves, window doubles).
                _stage_defs = [
% for sd in stage_defs:
                    ${repr(sd)},
% endfor
                ]
% if algo_needs_buffers:
% for src_obs in algo_source_obs_needed:
% if has_deps:
                _stage_${src_obs}_buffer = (algorithms_results.get('${algo_deps[-1]}', Bunch()).get('${src_obs}_buffer', None) if '${algo_deps[-1]}' in algorithms_results else kwargs.get('${src_obs}_buffer', None))
% else:
                _stage_${src_obs}_buffer = kwargs.get('${src_obs}_buffer', None)
% endif
% endfor
% endif
% if has_deps:
                _stage_monitors = (algorithms_results.get('${algo_deps[-1]}', Bunch()).get('monitors', None) if '${algo_deps[-1]}' in algorithms_results else kwargs.get('monitors', None))
% else:
                _stage_monitors = kwargs.get('monitors', None)
% endif
                _stage_state = algo_state
                algo_result = None
% if algo_sel_on:
                _stage_selection = None   # best-iterate carry, handed from stage to stage
% endif
% if algo_clock_on:
                _stage_clock = None   # periods the trajectory has run when a stage opens; None starts the clock
                _stage_window_valid = None   # rows of the handed buffers that hold samples, as the stage before returns it
% endif
% if algo_all_stages:
                _stage_records = []   # each stage's history, iteration numbers and iteration count, joined after the loop
% endif
                _stage_post_fc = []   # per-stage post-tuning FC matrices (r-trajectory)
                _stage_conv = []      # per-stage convergence Bunch (working-point trajectory)
                for _si, _sd in enumerate(_stage_defs):
                    if algo_verbose:
                        _log(f"  [{algorithm_name} stage {_si+1}/{len(_stage_defs)}] {_sd}")
% if any_stage_resets:
                    if _sd.get('reset_state'):
                        _stage_state = _carry_tuned_${algo_name}(_stage_state)
                        _stage_monitors = _cold_monitors(kwargs.get('monitors', None))
% if algo_needs_buffers:
% for src_obs in algo_source_obs_needed:
                        _stage_${src_obs}_buffer = None
% endfor
% endif
% if algo_clock_on:
                        _stage_clock, _stage_window_valid = None, None
% endif
                        if algo_verbose:
                            _log(f"    reset_state: reopened at the declared initial conditions, carrying the tuned parameters")
% endif
                    algo_result = run_${algo_name}(
                        state=_stage_state,
                        model_fn=algo_model_fn,
% if any_stage_resets:
                        key=(algo_key if _sd.get('reset_state') else jax.random.fold_in(algo_key, _si)),
% else:
                        key=jax.random.fold_in(algo_key, _si),
% endif
                        n_iterations=_sd['n_iterations'],
% for hp_name in hyperparams_dict.keys():
                        ${hp_name}=_sd['${hp_name}'],
% endfor
% for inp_name in input_names:
                        ${inp_name}=kwargs.get('${inp_name}'),
% endfor
% for net_obs_name in network_obs_inputs:
                        ${net_obs_name}=${net_obs_name},  # Module-level constant from BIDS
% endfor
                        post_model_fn=post_model_fn,
                        post_state=post_state,
% if sourced_analyses:
                        network=network,
% endif
% if algo_needs_buffers:
% for src_obs in algo_source_obs_needed:
                        ${src_obs}_buffer=_stage_${src_obs}_buffer,
% endfor
                        resync_every=kwargs.get('${algo_name}_resync_every', kwargs.get('resync_every', None)),
% if _has_varying_window:
                        max_window_size=${_max_window},  # fixed ring size -> tuning scan compiles once across stage window sizes
% endif
% endif
% if algo_clock_on:
                        stage_clock=_stage_clock,
                        window_valid=_stage_window_valid,
% endif
                        monitors=_stage_monitors,
% if algo_sel_on:
                        selection=_stage_selection,
                        restore_best=${'True' if algo_sel_per_stage else '(_si == len(_stage_defs) - 1)'},
% endif
                        run_post_tuning=${algo_evaluate} and (_si == len(_stage_defs) - 1),   # Algorithm.evaluate, folded once after the last stage rather than per stage
% if getattr(algo, 'wall_time_budget', None) is not None:
                        evaluate_on_stop=${algo_evaluate},   # a budget stop makes this stage the last one run
% endif
% if algo_save_every is not None:
                        save_every=kwargs.get('${algo_name}_save_every', kwargs.get('save_every', ${algo_save_every})),
% endif
% if observation_ref:
                        observation_monitor=observations.${observation_ref},
% endif
                        verbose=algo_verbose,
                    )
                    _stage_state = algo_result.state
% if algo_all_stages:
                    _stage_records.append(Bunch(history=algo_result.history, iterations=algo_result.get('iterations'), n_iterations=algo_result.n_iterations))
% endif
% if algo_needs_buffers:
% for src_obs in algo_source_obs_needed:
                    _stage_${src_obs}_buffer = algo_result.get('${src_obs}_buffer', _stage_${src_obs}_buffer)
% endfor
% endif
                    _stage_monitors = algo_result.get('monitors', _stage_monitors)
% if algo_sel_on:
                    _stage_selection = algo_result.get('selection', _stage_selection)
% endif
% if algo_clock_on:
                    _stage_clock, _stage_window_valid = algo_result.get('stage_clock', None), algo_result.get('window_valid', None)
% endif
                    try:
                        _pt = algo_result.post_tuning.observations
                        _stage_post_fc.append(_pt['fc'] if 'fc' in _pt else _pt.get('fc'))
                    except Exception:
                        _stage_post_fc.append(None)
                    try:
                        _stage_conv.append(dict(algo_result.convergence))
                    except Exception:
                        _stage_conv.append(None)
% if getattr(algo, 'wall_time_budget', None) is not None:
                    if algo_result.get('stopped_at') is not None:
                        break   # the wall-time budget is used up: no later stage runs
% endif
                if algo_result is not None:
                    algo_result._extras['stage_post_fc'] = _stage_post_fc
                    algo_result._extras['stage_conv'] = _stage_conv
% if algo_all_stages:
                    algo_result.join_stages(_stage_records)
% endif
% else:
                algo_result = run_${algo_name}(
                    state=algo_state,
                    model_fn=algo_model_fn,
                    key=algo_key,
                    n_iterations=kwargs.get('${algo_name}_n_iterations', kwargs.get('n_iterations', ${n_iterations})),
                    print_every=kwargs.get('${algo_name}_print_every', kwargs.get('print_every', None)),
                    save_every=kwargs.get('${algo_name}_save_every', kwargs.get('save_every', ${repr(algo_save_every)})),
% for hp_name, hp_val in hyperparams_dict.items():
<%
    if hp_val is None:
        raise ValueError(f"Hyperparameter '{hp_name}' in algorithm '{algo_name}' missing required 'value' in YAML")
%>
                    ${hp_name}=kwargs.get('${algo_name}_${hp_name}', kwargs.get('${hp_name}', ${hp_val})),
% endfor
% for inp_name in input_names:
                    ${inp_name}=kwargs.get('${inp_name}'),
% endfor
% for net_obs_name in network_obs_inputs:
                    ${net_obs_name}=${net_obs_name},  # Module-level constant from BIDS
% endfor
                    post_model_fn=post_model_fn,
                    post_state=post_state,
% if sourced_analyses:
                    network=network,
% endif
% if algo_needs_buffers:
% for src_obs in algo_source_obs_needed:
% if has_deps:
                    # Pass buffer from dependency if available
                    ${src_obs}_buffer=(algorithms_results.get('${algo_deps[-1]}', Bunch()).get('${src_obs}_buffer', None) if '${algo_deps[-1]}' in algorithms_results else kwargs.get('${src_obs}_buffer', None)),
% else:
                    ${src_obs}_buffer=kwargs.get('${src_obs}_buffer', None),  # Optional: pass from previous algorithm
% endif
% endfor
                    resync_every=kwargs.get('${algo_name}_resync_every', kwargs.get('resync_every', None)),
% endif
% if has_deps:
                    # Pass monitors from dependency for hemodynamic continuity
                    monitors=(algorithms_results.get('${algo_deps[-1]}', Bunch()).get('monitors', None) if '${algo_deps[-1]}' in algorithms_results else kwargs.get('monitors', None)),
% else:
                    monitors=kwargs.get('monitors', None),  # Optional: pass from previous algorithm
% endif
% if observation_ref:
                    observation_monitor=observations.${observation_ref},
% endif
                    run_post_tuning=${algo_evaluate},   # Algorithm.evaluate
                    verbose=algo_verbose,
                )
% endif
% endfor

            # After trying all algorithm blocks, check if one matched and store result
            if algo_result is not None:
                # Store result for this algorithm
                algorithms_results[algorithm_name] = algo_result
                if algo_verbose:
                    _log(f"  {algorithm_name} done: {time.perf_counter() - _algo_wall0:.1f}s wall (tuning + post-tuning eval)")
                # Results are stored; dependent algorithms will look them up via algorithms_results

        # End of algorithms_to_run loop

        # Error if no algorithm matched
        if len(algorithms_results) == 0:
            available_algorithms = [${', '.join(f"'{safe_name(getattr(algo, 'name', 'algo'))}'" for algo in algorithms_list)}]
            raise ValueError(f"Unknown algorithm '{algorithm_name}'. Available: {available_algorithms}")

        # Expose results
        if run_all_algorithms:
            # Running all: store all results, also expose last result at top level
            results['algorithms'] = algorithms_results
            # Expose each algorithm result by name for easy access: results.fic, results.fic_eib
            for _alg_name, _alg_result in algorithms_results.items():
                results[_alg_name] = _alg_result
            # Use last algorithm's result as the "main" result
            last_algo_name = algorithms_to_run[-1]
            _log(f"  Algorithms complete. Results: {list(algorithms_results.keys())}")
        else:
            # Running single: expose result at top level
            results['algorithms'] = {algorithm_name: algo_result}
            results[algorithm_name] = algo_result
            results['algorithm'] = Bunch(name=algorithm_name)
% if analysis_observations_dict:

        # Tuning moves the operating point, so the base-run diagnostics are stale; re-evaluating here makes the persisted result reflect the point the experiment settled to.
        if algo_result is not None and getattr(algo_result, 'state', None) is not None:
            if main_result is None:
                # With no base result, a shell carries the tuned diagnostics so they persist like any other observation.
                main_result = SimulationResult(state_names=${result_var_names})
                results.integration = main_result
            _tuned_diagnostics = compute_analysis_observations(algo_result.state, network, settle=result_transient)
            main_result.observations.update(SimulationResult(observations=_tuned_diagnostics, nodes=region_labels, observation_dims=_OBSERVATION_DIMS).observations)
% if sourced_analyses:
            # An observation that reads an analysis may read the simulation too, so it is the one the evaluation after tuning took, with the analyses it read.
            _tuned = getattr(getattr(algo_result, 'post_tuning', None), 'observations', None) or {}
            for _n in ${repr(sourced_analyses + analysis_readers)}:
                if _n in _tuned:
                    main_result.observations[_n] = _tuned[_n]
                elif _n in ${set_literal(analysis_readers)} and main_result.observations.pop(_n, None) is not None:
                    logger.warning(f"{_n} is left out: it reads an analysis, and no evaluation after tuning took it at the tuned parameters")
% endif
% endif
    % endif

    % if has_optimization:
    if mode in ('optimization', 'all'):
        _log("STEP 4: Running optimization...")
        _missing_inputs = []
% for kwarg_name in sorted(runtime_kwargs_needed) if runtime_kwargs_needed else []:
        if '${kwarg_name}' not in kwargs:
            _missing_inputs.append('${kwarg_name}')
% endfor
        if _missing_inputs:
            if mode == 'optimization':
                raise ValueError(f"Optimization requires these inputs via kwargs: {_missing_inputs}")
            else:
                # mode='all' - skip optimization if missing inputs
                _log(f"  Skipping optimization (missing: {_missing_inputs})")
        else:
% if has_refine or len(optimization_stages) > 1:
            # Stage results storage (use Bunch for dot-notation access)
            stage_results = Bunch()
% endif

% if has_refine:
            # Refine reuses the base run's own model_fn — the same window, settle included — so the loss is byte-identical to the one Stage 0 evaluated.
            _opt_model_fn = model_fn
% else:
% if opt_integration is not None:
            # Prepare fresh model_fn and state for optimization
            _log(f"  Preparing optimization model (t1=${opt_t1}ms, dt=${opt_dt}ms, solver=${opt_solver_class})")
% if opt_depends_on:
            # Use existing network (with history updated from algorithms)
            opt_model_fn, opt_state = prepare(network, ${opt_solver}, t0=${scan_t0}, t1=${opt_t1}, dt=${opt_dt})
            # Copy parameter values from initial_state (result of algorithms or simulation)
            # optimization.depends_on: ${opt_depends_on}
            current_state = copy.deepcopy(opt_state)
            for key in initial_state.dynamics.keys():
                if not key.startswith('_'):
                    current_state.dynamics[key] = initial_state.dynamics[key]
            for coupling_name in initial_state.coupling.keys():
                if not coupling_name.startswith('_'):
                    for key in initial_state.coupling[coupling_name].keys():
                        if not key.startswith('_'):
                            current_state.coupling[coupling_name][key] = initial_state.coupling[coupling_name][key]
% else:
            # No depends_on: start from FRESH network (not modified by algorithms)
            % if use_length_graph:
            opt_network = create_network(weights, distances=distances, ${weight_transform_network_arg}${start_seed_arg}${fitted_max_delay_arg}region_labels=region_labels, noise_sigma=${getattr(network, 'noise_sigma', 0.01) or 0.01})
            % elif use_delay_graph:
            opt_network = create_network(weights, ${weight_transform_distances_arg}${weight_transform_network_arg}delays=delays, ${start_seed_arg}${fitted_delay_max_arg}region_labels=region_labels, noise_sigma=${getattr(network, 'noise_sigma', 0.01) or 0.01})
            % else:
            opt_network = create_network(weights, ${weight_transform_distances_arg}${weight_transform_network_arg}${start_seed_arg}region_labels=region_labels, noise_sigma=${getattr(network, 'noise_sigma', 0.01) or 0.01})
            % endif
            # This network is fresh, so it settles its own: `run_simulation` runs the settle, warm-starts through `update_history` and hands back the measured-window model, without materialising a base trajectory nobody reads.
            _opt_sim = run_simulation(opt_network, t1=${opt_t1}, dt=${opt_dt}, t_transient=${transient_time}, run_main=False, solver=${opt_solver}, random_seed=kwargs.get('random_seed'))
            opt_model_fn, opt_state = _opt_sim.model_fn, _opt_sim.state
            current_state = copy.deepcopy(opt_state)
% endif
            _opt_model_fn = opt_model_fn
% else:
            _opt_model_fn = model_fn
            current_state = initial_state
% endif
% endif

% if runtime_kwargs_needed:
% for kwarg_name in sorted(runtime_kwargs_needed):
            if '${kwarg_name}' not in kwargs:
                raise ValueError("Optimization loss requires '${kwarg_name}' input (passed via kwargs)")
            ${kwarg_name} = kwargs['${kwarg_name}']
% endfor
% endif

% if loss_functions:
            # Loss via the declarative observation pipeline. The objective is built from the
            # SAME compute_all_observations path as the diagnostics, so it is byte-identical to
            # the `loss` observation and stays backend-independent (no monitor-class references).
            def loss_fn(state):
                _obs = compute_all_observations(_opt_model_fn(state), state, settle=result_transient${asks_for([a['obs_name'] for a in _lf_args if a['type'] == 'observation'])})
<%
    _recon_idx = context.get('dataset_reconcile_indices') or {}
    # A by_label target carries a keyed gather, so the simulated observables are gathered onto the same shared nodes.
    _recon_target = next((a['obs_name'] for a in _lf_args
                          if a['type'] == 'observation' and a['obs_name'] in _recon_idx), None)
    loss_arg_exprs = []
    for a in _lf_args:
        if a['type'] == 'observation':
            obs_name_arg = a['obs_name']
            # A dotted reference names the output the recipe asked for and is read by that name; `.data` is only an alias, so it and a bare reference both take the guarded unwrap.
            _named = a.get('output_key')
            _acc = (f"getattr(_obs, '{obs_name_arg}').{_named}" if _named and _named != 'data'
                    else (f"(getattr(_obs, '{obs_name_arg}').data if hasattr(getattr(_obs, "
                          f"'{obs_name_arg}', None), 'data') else getattr(_obs, '{obs_name_arg}'))"))
            if obs_name_arg in network_observation_names:
                # Empirical target: allow a runtime override, else the loaded constant.
                loss_arg_exprs.append(f"kwargs.get('{obs_name_arg}', {_acc})")
            elif _recon_target is not None:
                # Simulated observable: gather onto the target's shared nodes (keyed).
                loss_arg_exprs.append(f"_gather2d({_acc}, _DATASET_RECON_IDX['{_recon_target}'])")
            else:
                loss_arg_exprs.append(_acc)
        elif a['type'] == 'constant':
            loss_arg_exprs.append(str(a['value']))
        elif a['type'] == 'runtime':
            loss_arg_exprs.append(a['kwarg_name'])
%>
% if _lf_agg_over and _lf_agg_axis is not None:
                per_element_loss = jax.vmap(${_lf_func_name})(${', '.join(loss_arg_exprs)})
                return per_element_loss.${_lf_agg_func}()
% else:
                return ${_lf_func_name}(${', '.join(loss_arg_exprs)})
% endif
% else:
            def loss_fn(state):
                raise ValueError("No loss functions defined in optimization metadata.")
% endif

% if has_refine:
${search.refine_body(refine_info, hands_network)}\
            results['optimizations'] = stage_results
            for _rk in list(stage_results.keys()):
                if not str(_rk).startswith('_'):
                    results[_rk] = stage_results[_rk]
            _log(f"  Refinement complete: {list(stage_results.keys())}")
% else:
% if len(optimization_stages) > 1:
            # Multi-stage optimization with optional stage filtering
            all_stage_names = [${', '.join(f"'{s['name']}'" for s in optimization_stages)}]

            if stage is not None:
                if stage not in all_stage_names:
                    raise ValueError(f"Unknown stage '{stage}'. Available stages: {all_stage_names}")
                stages_to_run = [stage]
                _log(f"  Running single stage: {stage}")
            else:
                stages_to_run = all_stage_names
                _log(f"  Multi-stage optimization: ${len(optimization_stages)} stages")

% for stage_idx, stage in enumerate(optimization_stages):
<%
stage_name = stage['name']
stage_warmup_from = stage['warmup_from']
stage_max_iter = stage['max_iterations']
stage_lr = stage['learning_rate']
%>
        # Stage ${stage_idx + 1}: ${stage_name}
        if '${stage_name}' in stages_to_run:
            _log(f"\n>>> Stage ${stage_idx + 1}/${len(optimization_stages)}: ${stage_name}")
            _log(f"    Free parameters: ${', '.join(p['name'] for p in stage['free_parameters'])}")
% if stage_warmup_from:
            _log(f"    Warmup from: ${stage_warmup_from}")
            # Use fitted_params from warmup_from stage (or from kwargs if running single stage)
            if '${stage_warmup_from}' in stage_results:
                current_state = stage_results['${stage_warmup_from}'].fitted_params
            elif 'warmup_state' in kwargs:
                # Allow passing in state from previous run
                current_state = kwargs['warmup_state']
                _log(f"    Using warmup_state from kwargs")
            elif stage is not None:
                # Running single stage without warmup - use initial state with warning
                _log(f"    WARNING: warmup_from='${stage_warmup_from}' not available, using initial state")
            else:
                raise ValueError(f"warmup_from stage '${stage_warmup_from}' not found in completed stages: {list(stage_results.keys())}")
% endif

            _fitted_${stage_name}, _history_${stage_name} = run_stage_${stage_name}(
                current_state,
                loss_fn,
                max_steps=kwargs.get('max_steps_${stage_name}', kwargs.get('max_steps', ${stage_max_iter})),
                learning_rate=kwargs.get('learning_rate_${stage_name}', ${stage_lr}),
            )

            # Run simulation with fitted parameters from this stage
            _post_${stage_name} = _run_compiled(_opt_model_fn, _fitted_${stage_name})
            _post_${stage_name}_obs = compute_all_observations(_post_${stage_name}, _fitted_${stage_name}${hands_network})

            # Use OptimizationResult for each stage
            _stage_hyperparams = Bunch(
                learning_rate=kwargs.get('learning_rate_${stage_name}', ${stage_lr}),
                max_steps=kwargs.get('max_steps_${stage_name}', kwargs.get('max_steps', ${stage_max_iter})),
            )
            stage_results['${stage_name}'] = OptimizationResult(
                name='${stage_name}',
                state=_fitted_${stage_name},
                history=_history_${stage_name},
                simulation=SimulationResult(result=_post_${stage_name}, observations=_post_${stage_name}_obs, state_names=${state_names}, nodes=region_labels, observation_dims=_OBSERVATION_DIMS),
                n_steps=kwargs.get('max_steps_${stage_name}', kwargs.get('max_steps', ${stage_max_iter})),
                hyperparameters=_stage_hyperparams,
                parameter_dims=${repr(stage['parameter_dims'])},
            )
            current_state = _fitted_${stage_name}  # Chain to next stage

% endfor
        if stage is None:
            _log("  Multi-stage optimization complete")

        # Final results: last stage's fitted_params + per-stage access via dot notation
        results['fitted_params'] = current_state
        results['fitting_data'] = stage_results  # Bunch of all stage histories
        # Store under results.optimizations for consistent access
        results['optimizations'] = stage_results
        # Add each stage directly to results for easy access: results.global_optimization.fitted_params
        for _stage_name, _stage_result in stage_results.items():
            results[_stage_name] = _stage_result

% elif starts_info:
<%
    _si = starts_info
    _s0 = optimization_stages[0]
    _paths = [fp['path'] for fp in _si['free_parameters']]
%>
            # Multi-start fit (Optimization.starts): every start and repetition fitted in one batched loop; the fit with the lowest final loss is simulated after.
            init_state = mark_parameters_${_s0['name']}(current_state)
% if _si['source'] == 'exploration':
            if '${_si['exploration']}' not in (results.get('explorations') or {}):
                raise ValueError("optimization '${_si['name']}' starts from the best cells of exploration '${_si['exploration']}', which this run did not compute; run the explorations too (mode='all').")
            _seed_exploration = results['explorations']['${_si['exploration']}']
            _cells = _seed_exploration.best_cells(${'_seed_exploration.observable' if _si['ranks_observable'] else repr(_si['criterion'])}, mode=${repr(_si['mode'])}, count=${repr(_si['count'])}, fraction=${repr(_si['fraction'])})
            _start_values = {${', '.join('%r: _cells[%r]' % (fp['path'], fp['axis']) for fp in _si['free_parameters'] if fp['axis'])}}
% elif _si['source'] == 'uniform':
            _start_values = uniform_starts(${random_seed} if kwargs.get('random_seed') is None else kwargs['random_seed'], ${_si['count']}, {
% for fp in _si['free_parameters']:
                ${repr(fp['path'])}: (${repr(fp['lo'])}, ${repr(fp['hi'])}, jnp.shape(init_state.${fp['path']}.value)),
% endfor
            })
% else:
            _start_values = {}
% endif
            _lanes = lane_state(init_state, ${repr(_paths)}, _start_values, ${_si['repetitions']})
% if has_noise:
            _n_lanes = (len(next(iter(_start_values.values()))) if _start_values else 1) * ${_si['repetitions']}
            _lane_keys = jax.vmap(lambda _r: jax.random.fold_in(init_state.noise.key, _r))(jnp.arange(_n_lanes) % ${_si['repetitions']})   # repetition r integrates with fold_in(run key, r)
% else:
            _lane_keys = None
% endif
            _max_steps = kwargs.get('max_steps', ${max_steps})
            _learning_rate = kwargs.get('learning_rate', ${learning_rate})
            _optimizer = kwargs.get('optimizer', '${optimizer_name}')
            _fitted_lanes, _lane_record = fit_lanes(
                loss_fn, _lanes, optax_optimizer(_optimizer, _learning_rate${kwargs_code(_s0['optimizer_kwargs'])}),
                keys=_lane_keys, max_steps=_max_steps, save_every=${'_smart_interval(_max_steps)' if _s0['save_every'] is None else _s0['save_every']},
                n_parallel=${repr(_si['n_parallel'])}, mode="${opt_mode}", wall_time_budget=${repr(_s0['wall_time_budget'])},
            )
            _starts = starts_result(_fitted_lanes, _lane_record, ${repr(_paths)}, _start_values, ${_si['repetitions']})
            fitted_params = select_lane(_fitted_lanes, ${repr(_paths)}, _starts.selected_lane${', key=_lane_keys[_starts.selected_lane]' if has_noise else ''})   # simulated under the noise its fit integrated with
            post_optimization = _run_compiled(_opt_model_fn, fitted_params)
            post_optimization_observations = compute_all_observations(post_optimization, fitted_params${hands_network})
            _opt_name = '${loss_functions[0]["opt_name"] if loss_functions else "optimization"}'
            _opt_result = OptimizationResult(
                name=_opt_name,
                state=fitted_params,
                history=Bunch(wall_time=np.asarray(_lane_record['wall_time']), stopped_at=_lane_record['stopped_at']),
                simulation=SimulationResult(result=post_optimization, observations=post_optimization_observations, state_names=${state_names}, nodes=region_labels, observation_dims=_OBSERVATION_DIMS),
                n_steps=_max_steps,
                hyperparameters=Bunch(learning_rate=_learning_rate, optimizer=_optimizer, max_steps=_max_steps),
                starts=_starts,
                parameter_dims=${repr(_s0['parameter_dims'])},
            )
            results['optimizations'] = Bunch(**{_opt_name: _opt_result})
            results[_opt_name] = _opt_result
            _log(f"  Multi-start optimization complete: lowest final loss {float(_starts.final_loss[_starts.selected]):.6g} at start {int(_starts.selected[0])}, repetition {int(_starts.selected[1])}.")
% else:
            # Single-stage optimization
% if optimization_stages:
            init_state = mark_parameters_${optimization_stages[0]['name']}(current_state)
% else:
            init_state = copy.deepcopy(current_state)
% endif

            fitted_params, fitting_data = run_optimization(
                init_state,
                loss_fn,
                max_steps=kwargs.get('max_steps', ${max_steps}),
                learning_rate=kwargs.get('learning_rate', ${learning_rate}),
                optimizer=kwargs.get('optimizer', '${optimizer_name}'),
% if optimization_stages and optimization_stages[0]['gradient_clip'] is not None:
                gradient_clip=${optimization_stages[0]['gradient_clip']},
% endif
% if optimization_stages and optimization_stages[0]['wall_time_budget'] is not None:
                wall_time_budget=${optimization_stages[0]['wall_time_budget']},
% endif
% if optimization_stages and optimization_stages[0]['save_every'] is not None:
                save_every=${optimization_stages[0]['save_every']},
% endif
            )

            # Run final simulation with fitted parameters
            post_optimization = _run_compiled(_opt_model_fn, fitted_params)

            # Compute ALL observations from post-optimization simulation
            post_optimization_observations = compute_all_observations(post_optimization, fitted_params${hands_network})

            # Store optimization result using OptimizationResult class
            _opt_name = '${loss_functions[0]["opt_name"] if loss_functions else "optimization"}'
            _opt_hyperparams = Bunch(
                learning_rate=kwargs.get('learning_rate', ${learning_rate}),
                optimizer=kwargs.get('optimizer', '${optimizer_name}'),
                max_steps=kwargs.get('max_steps', ${max_steps}),
            )
            _opt_result = OptimizationResult(
                name=_opt_name,
                state=fitted_params,
                history=fitting_data,
                simulation=SimulationResult(result=post_optimization, observations=post_optimization_observations, state_names=${state_names}, nodes=region_labels, observation_dims=_OBSERVATION_DIMS),
                n_steps=kwargs.get('max_steps', ${max_steps}),
                hyperparameters=_opt_hyperparams,
                parameter_dims=${repr(optimization_stages[0]['parameter_dims'] if optimization_stages else {})},
            )

% if trajectory_observations:
            _iterate_model_fn = _opt_model_fn  # traced under jax.lax.map, so compiled with the batch
            def _observe_iterate(_s):
                return compute_all_observations(_iterate_model_fn(_s), _s, only=${set_literal(trajectory_closure)}${hands_network})

            _n_iterates = len(_opt_result.state_trajectory or ())
            _log(f"  Simulating {_n_iterates} saved iterates for ${', '.join(trajectory_observations)}...")
            _opt_result.observe_iterates(
                _observe_iterate, ${repr(trajectory_observations)},
                batch_size=resolve_exploration_n_vmap('auto', max(_n_iterates, 1), _observe_iterate, fitted_params),
            )
% endif
            # Store under results.optimizations.{name} for consistent structure
            results['optimizations'] = Bunch(**{_opt_name: _opt_result})
            results[_opt_name] = _opt_result  # Also at top level for convenience
            _log("  Optimization complete.")
% endif
% endif
    % endif

    % if has_inference:
    if mode in ('inference', 'all'):
        _log("STEP 5: Running Bayesian inference...")
% for _inf in inference_list:
% if sampler_name(_inf) == 'population_monte_carlo':
${inference.population_monte_carlo_body(resolve_population_monte_carlo(_inf, _all_observations, coupling_keys, external_input_keys), has_noise, has_transient)}
% else:
${render_inference(_inf, coupling_keys, external_input_keys, set(derived_observation_names), set(network_observation_names), asks_for)}
% endif
% endfor
        _log(f"  Inference complete. Posteriors: {list(results.get('inferences', Bunch()).keys())}")
    % endif

% if timing:
    # Read last, so the peak memory covers everything the run did.
    results.timing = _TIMING.record()

% endif
    _log("Experiment complete.")

    return results

<%
from pathlib import Path as _Path

# Check if network has BIDS configuration
has_bids = network.bids_dir is not None
if has_bids:
    # Resolve relative path using experiment's source file location
    _bids_path = _Path(network.bids_dir)
    if not _bids_path.is_absolute():
        _source_file = getattr(experiment, '_source_file', None)
        if _source_file:
            _bids_path = (_Path(_source_file).parent / _bids_path).resolve()
        else:
            _bids_path = _bids_path.resolve()
    bids_dir = str(_bids_path)
else:
    bids_dir = None
structural_measures = list(network.structural_measures) if network.structural_measures else None
observational_measures = list(network.observational_measures) if network.observational_measures else None
%>

if __name__ == "__main__":
% if weight_transform_needs_network:
    raise SystemExit(_HANDED_NETWORK)
% endif
% if use_delay_graph:
    raise SystemExit(_HANDED_DELAYS)
% endif
    import pickle
    from pathlib import Path
    from tvbo.data.types import ExperimentResult
    from tvbo.log import configure_logging

    # Progress on stderr under TVBO_LOG_LEVEL, the same switch as ``tvbo run``.
    configure_logging()

    logger.info("${dynamics_class} Experiment - Standalone Execution")

% if has_bids:
    # Load network from BIDS (BEP017)
    from tvbo import Network as TVBONetwork
    logger.info("Loading network from BIDS: %s", ${repr(bids_dir)})
    _network = TVBONetwork.from_bids(
        ${repr(bids_dir)},
% if structural_measures:
        structural_measures=${structural_measures},
% endif
% if observational_measures:
        observational_measures=${observational_measures},
% endif
    )
    # weights RAW — create_network applies the declared transforms; a sparse graph takes them as BCOO.
    from tvbo.adapters.tvboptim import solver_weights as _solver_weights
    weights = _solver_weights(_network)
    distances = _network.lengths_matrix
    # Get region labels safely (may not be available in all BIDS datasets)
    try:
        region_labels = list(_network.labels.keys()) if _network.labels else None
    except (AttributeError, TypeError):
        region_labels = None
    logger.info("  Loaded network with %d nodes", weights.shape[0])
% else:
    # No BIDS dir: the caller injects these (weights RAW — create_network applies transforms).
    weights = globals().get("weights")
    if weights is None:
        logger.error(
            "Network weights not defined. Either configure network.bids_dir in "
            "YAML or call run_experiment() with weights."
        )
        import sys
        sys.exit(1)
    distances = globals().get("distances")
    region_labels = globals().get("region_labels")
% endif

    # Run the experiment
    # Order: 1) Simulation → 2) Explorations → 3) Algorithms → 4) Optimization
% if network_observation_names:
    # Network observations (empirical targets) keyed by observation name,
    # resolved from the loaded network via the obs->measure mapping.
    _net_obs = {}
## `_network` is bound by the bids_dir branch alone, so whether the lookup can run is decided here rather than probed at runtime.
% if bids_dir:
    if _network is not None:
        _net_obs_data = _network.observations
        _net_obs = {name: _net_obs_data[measure]
                    for name, measure in _NETWORK_OBS_MEASURES.items()
                    if measure in _net_obs_data}
% endif
% endif
    raw_results = run_experiment(
        weights,
        distances=distances,
        region_labels=region_labels,
% if network_observation_names:
        network_observations=_net_obs,
% endif
        mode="all",
    )

    # Wrap in ExperimentResult for consistent access and export
    results = ExperimentResult(raw_results, experiment_name="${safe_name(experiment.label or 'experiment')}")

    # Save results
    output_path = Path(__file__).parent / "${safe_name(experiment.label or 'experiment')}_results.pkl"
    with open(output_path, 'wb') as f:
        pickle.dump(results, f)
    logger.info("Results saved to: %s", output_path)

    # Export BIDS-compatible output
    bids_output = Path(__file__).parent / "derivatives"
    results.export(bids_output, description="${safe_name(experiment.label or 'tvbsim')}")
    logger.info("BIDS output: %s", bids_output)

    # Summary — the results object itself is the script's stdout payload.
    logger.info("Results summary:")
    print(results)

