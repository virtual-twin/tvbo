# -*- coding: utf-8 -*-
<%doc>TVB-Optim Experiment Template. Context: experiment (SimulationExperiment).</%doc>
<%namespace name="fn" file="/function-def.mako"/>
<%namespace name="const" file="/constants.mako"/>
<%namespace name="search" file="tvbo-tvboptim-search.py.mako"/>
<%namespace name="inference" file="tvbo-tvboptim-inference.py.mako"/>\
<%namespace name="sweep" file="tvbo-tvboptim-sweep.py.mako"/>
<%namespace name="lyap" file="tvbo-tvboptim-lyapunov.py.mako"/>\
<%namespace name="compact" file="tvbo-tvboptim-compact-coupling.py.mako"/>\
<%namespace name="delay_carry" file="tvbo-tvboptim-delay-carry.py.mako"/>\
<%namespace name="events" file="/model-events.mako"/>\
<%!
from tvbo.generate.backends.tvboptim.analyses import render_analysis_observations
from tvbo.generate.backends.tvboptim.graph import edge_const
from tvbo.generate.backends.tvboptim.literals import kwargs_code, set_literal
from tvbo.generate.backends.tvboptim.monitors import monitor_class_name
from tvbo.generate.backends.tvboptim.program.posteriors import render_inference
from tvbo.generate.backends.tvboptim.starts import initial_condition_draw, initial_state_key
from tvbo.specify.elaboration.optimization import optax_optimizer
from tvbo.specify.records import safe_name
%>\
<%def name="handed_on(algo, name)" filter="trim">
## What an algorithm opens with of the one it depends on, else what the call hands in: the samples of a window, or the monitors with the history they carry.
% if algo.depends_on:
(algorithms_results.get('${algo.depends_on[-1]}', Bunch()).get('${name}', None) if '${algo.depends_on[-1]}' in algorithms_results else kwargs.get('${name}', None))
% else:
kwargs.get('${name}', None)
% endif
</%def>\
<%def name="forward_observations(observation_names, network_observation_names, derived_observation_names, traced_observation_names, analysis_observations_dict)">\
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

% if analysis_observations_dict:
        # Analysis observations operate on the solve or the loss, not on result.data.
        observations.update(compute_analysis_observations(state, network, settle=result_transient))
% endif
        # Seeded with the traced values above, so a derived observation reads what a fit would, not an eager recomputation.
        _all_obs = compute_all_observations(result, state, settle=result_transient, precomputed={_n: observations[_n] for _n in ${repr(sorted(set(traced_observation_names) & set(observation_names) | set(analysis_observations_dict)))}})
% for obs_name in sorted(derived_observation_names):
        observations.${obs_name} = _all_obs.${obs_name}
% endfor
</%def>\
"""${dfun.name} tvboptim Experiment."""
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
from tvbo.generate.backends.tvboptim.correlated_noise import CorrelatedNoiseSolver, covariance_factor, fold_amplitudes
% endif
% if model_resets:
from tvbo.generate.backends.tvboptim.solver_wrappers import ModelEventSolver
% endif
% if has_noise:
from tvboptim.experimental.network_dynamics.noise import AdditiveNoise
% endif

% if has_optimization:
import optax
from tvboptim.types import Parameter, BoundedParameter
from tvboptim.optim.optax import OptaxOptimizer
from tvboptim.optim.callbacks import MultiCallback, SavingLossCallback, SavingParametersCallback
from tvbo.specify.elaboration.optimization import optax_optimizer
from tvbo.generate.backends.tvboptim.callbacks import LoggingProgressCallback, WallTimeCallback
% if starts_info:
from tvbo.generate.backends.tvboptim.fitting import fit_lanes, lane_state, select_lane, starts_result, uniform_starts
% endif
% if has_refine:
from tvbo.generate.backends.tvboptim.fitting import seeded_fits_result
% endif
% endif
% if trajectory_observations:
from tvbo.generate.backends.tvboptim.callbacks import resolve_exploration_n_vmap   # saved iterates → vmap width within the memory budget
% endif
% if has_explorations:
from tvboptim.types import Space, GridAxis, DataAxis, AbstractAxis
from tvboptim.execution import ParallelExecution, SequentialExecution
from tvbo.generate.backends.tvboptim.callbacks import cell_coordinates, progress_ticker, resolve_exploration_n_pmap, resolve_exploration_n_vmap, stack_grid_cells, sweep_slice   # each cell's axis values, an array-valued axis by point index; grid-batch progress; n_parallel → vmap width and replica count; grid cells → one stacked pytree; a run's shard or sample → a slice of the sweep
% endif
% if cohort_on_device:
from tvbo.generate.backends.tvboptim.callbacks import resolve_cohort_batch_size   # dataset.batch_size → subjects per on-device batch
% endif
% if has_nsga2:
# Multi-objective search (Exploration.strategy == 'nsga2') + Pareto-seeded refinement.
import numpy as _np
import xarray as xr
from pymoo.core.problem import Problem as _Problem
from pymoo.algorithms.moo.nsga2 import NSGA2 as _NSGA2
from pymoo.optimize import minimize as _pymoo_minimize
from pymoo.indicators.hv import HV as _HV
from tvbo.generate.backends.tvboptim.callbacks import device_split   # a declared width → pmap replicas on the devices present × vmap lanes
% endif
% if has_warmstart or from_working_point:
# The shared warm-start primitive, also used by from_working_point to ramp to a working point.
from tvboptim.experimental.network_dynamics.analysis import adiabatic_scan as _adiabatic_scan
% endif
% for mod in sorted(called_modules):
import ${mod}
% endfor

# Result classes from tvbo
from tvbo.run.results.simulation import SimulationResult
from tvbo.run.results.tuning import AlgorithmResult
from tvbo.run.results.optimization import OptimizationResult
from tvbo.run.results.exploration import ExplorationResult
% if timing:
from tvbo.run.timing import RunTiming
% endif
% if has_inference:
from tvbo.run.results.optimization import InferenceResult
% if population_monte_carlo:
from tvbo.generate.backends.tvboptim.population_monte_carlo import population_monte_carlo
% endif
import numpyro
import numpyro.distributions as dist
% endif
% if has_explorations:
from tvbo.run.results.grid import cells_to_grid, label_cells
from tvbo.run.results.observations import sampled
% endif
% if staged_arrays:
from tvbo.specify.sources.matrix_io import read_staged

# Arrays bound with `used:`, each read from the file it is staged in.
% for _staged in staged_arrays:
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
    % for sp_name, draw in run_draws.items():
    key, _subkey = jax.random.split(key)
    state.dynamics._stoch_${sp_name} = ${draw}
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
    from tvbo.specify.sources.companion_store import LazyArrayStore
    from tvbo.specify.sources.matrix_io import resolve_staged_path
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

<%include file="/tvbo-tvboptim-dfun.py.mako" />

## Bind the dynamics class to an alias now, before the coupling classes are
## defined: a coupling may share the model's name (e.g. TVB's ``Linear`` model
## and ``Linear`` coupling), and the later ``class Linear(...Coupling)`` would
## otherwise shadow the model class so ``dynamics = Linear(**model_params)``
## would wrongly instantiate the coupling.
_TVBO_DYNAMICS_CLS = ${dfun.name}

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
% if redraws_starts:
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
        % for name, value in dynamics_values.items():
        '${name}': ${value},
        % endfor
    }
    if dynamics_params:
        _dynamics_params.update(dynamics_params)
    dynamics = _TVBO_DYNAMICS_CLS(**_dynamics_params)

    coupling_dict = {}

    ## Build coupling parameter dicts per function
    % for coupling_key, values in coupling_values.items():
    _${coupling_key}_params = {
        % for name, value in values.items():
        '${name}': ${value},
        % endfor
    }
    if coupling_params and '${coupling_key}' in coupling_params:
        _${coupling_key}_params.update(coupling_params['${coupling_key}'])
    % endfor

    ## One instance per coupling under its state key; each input the coupling feeds reads its row of it.
    % for func_name in dict.fromkeys(_feed.coupling for _feed in coupling_feeds.values()):
    coupling_dict['${coupling_state_key(func_name)}'] = ${coupling_classes[func_name].name}(**dict(_${func_name}_params))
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
def _sample_initial_conditions(state, seed=None, draw=None):
    """Sample initial conditions from state variable distributions.

    Each state variable with a ``distribution`` is redrawn per-node from it, keyed by that distribution's resolved seed (``distribution.seed`` overriding ``execution.random_seed``) with the variable's index folded in, so variables that share a seed still draw independently, which is the same key construction the trial ensemble uses. *seed* stands in for the run's seed, as a cell of a seed axis passes its own: a distribution without a seed of its own draws under it, one with its own keeps its draw. *draw* numbers one of many draws under the same seed, as a cell of a sweep that redraws passes its own number: draw ``i`` is the initial state trial ``i`` of an ensemble opens from.
    """
    ic = state.initial_state.dynamics  # (n_states,) broadcast or (n_states, n_nodes)
    # Ensure per-node shape so sampling produces independent values per node
    if ic.ndim == 1:
        ic = jnp.broadcast_to(ic[:, None], (ic.shape[0], n_nodes)).copy()
% for index, (_sv_name, _sv_info) in enumerate(sv_distribution_info.items()):
    _k${index} = jax.random.fold_in(${initial_state_key(_sv_info)}, ${index})
    if draw is not None:
        _k${index} = jax.random.fold_in(_k${index}, draw)
    ic = ic.at[${_sv_info['idx']}].set(${initial_condition_draw(_sv_info, '_k%d' % index, '(n_nodes,)')})
% endfor
    state.initial_state.dynamics = ic
    return _refill_history(state)
% endif

% if network_observation_names:
# ── Network observations (empirical targets carried by the Network) ──────────
# Declared in YAML via `source: [network.observations.<measure>]`. The name->
# measure mapping is resolved in Python (SimulationExperiment.
# network_observation_measures) and passed in as `network_obs_measures`;
# values are materialized at run_experiment() time from the network (or a
# `network_observations` override).
_NETWORK_OBS_MEASURES = ${dict(network_obs_measures)}
% for _on in measured:
${_on} = None  # network observation <- ${network_obs_measures[_on]}
% endfor

def _bind_network_observations(network_observations=None):
    """Materialize module-level network-observation constants from the given
    dict (keyed by observation name). Mirrors how `weights`/`distances` flow
    into the experiment; raises a clear error if a declared one is missing."""
    network_observations = network_observations or {}
% for _on in measured:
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
% if dataset_reconcile_indices:
# Positions of the labels shared with each by_label target, so the loss gathers the simulated observable label for label.
_DATASET_RECON_IDX = {
% for _tname, _idx in dataset_reconcile_indices.items():
    '${_tname}': jnp.array(${_idx}),
% endfor
}

def _gather2d(matrix, idx):
    """Select the shared nodes on both axes of a (node, node) matrix by index."""
    return matrix[jnp.ix_(idx, idx)]
% endif
% if data_sources:
# What each `data_source.<key>` pipeline argument points at; `_bind_data_sources` turns it into numbers.
_DATA_SOURCE_SPECS = {
% for _k, _spec in data_sources.items():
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

    from tvbo.specify.datamodel import Network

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
    '${sv_name}': (jnp.array(${list(sv_vals)}), jnp.array(${list(sv_vals.values())})),
% endfor
}

def _apply_node_overrides(state):
    """Each value a node states for itself in that node's column, so every other node keeps the value it opened from, a drawn one included."""
    for _name, (_nodes, _vals) in _NODE_STATE_OVERRIDES.items():
        state.initial_state.dynamics = state.initial_state.dynamics.at[_STATE_INDEX[_name], _nodes].set(_vals)
    return _refill_history(state)
% else:
_NODE_STATE_OVERRIDES = {}

def _apply_node_overrides(state):
    return _set_rows(state, _NODE_STATE_OVERRIDES)
% endif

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
% if coupling_of_parameter:

# Coupling home for each seedable coupling parameter (dynamics params route to dynamics).
_SEED_PARAM_COUPLING = {
% for _pn, _ck in coupling_of_parameter.items():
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

% if state_only_aux:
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
    % for _name in state_only_derived:
    ${_name} = ${realign_render(model.derived_variables[_name])}
    % endfor
    % for _name, _offset in state_only_aux:
    _ys = _ys.at[:, ${len(state_names) + _offset}, :].set(
        jnp.broadcast_to(jnp.atleast_1d(${_name}), _ys[:, ${len(state_names) + _offset}, :].shape))
    % endfor
    return NativeSolution(sol.ts, _ys, dt=sol.dt, variable_names=sol.variable_names)


% endif
<%doc>
    Whether a plain forward simulation folds its observations in-carry instead of materialising the whole trajectory. An observation that reports one sample in k otherwise pays for all of them: a 1,200-frame BOLD slice out of a 1.93M-step trajectory costs about 3 GB.

    The gate is deliberately narrow. Stream only when every raw observation is itself a streaming reduction and every derived observation is computable from the streamed values alone, so that nothing needs `result` and nothing is lost by never forming it. A single non-streaming observation keeps the whole experiment on the materialise path byte for byte.
</%doc>
# observation name -> its axis names, declared or followed through what it computes (utils.observation_axes).
_OBSERVATION_DIMS = ${repr(observation_dims)}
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
% if base_streams:
    _stream_fn = None   # bound below only when run_main; keep the return's stream_fn= safe otherwise
% endif
    if run_main:
% if base_streams:
        _stream_fn, _ = prepare(   # folds in-carry over ${base_block}-step blocks; no trajectory
            network, get_solver(block_size=${base_block}),
            t0=t0, t1=t0 + t1, dt=dt,
            reduce=_stream_reduction(${repr(stream_plan['names'])}, dt, settle=_settle_rows(result_transient)),
        )
        _stream_vals = dict(zip(${repr(stream_plan['names'])}, ${timed('integration', '_run_compiled(_stream_fn, state)')}))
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
        % if state_only_aux:
        result = _realign_state_auxiliaries(result, network.params.dynamics)
        % endif
${forward_observations(observation_names, network_observation_names, derived_observation_names, traced_observation_names, analysis_observations_dict)}
% endif

    return Bunch(
        model_fn=model_fn,
        state=state,
        result=result,
        result_transient=result_transient,
        opening=${'(_tr_state if _settled else state)' if has_transient else 'state'}.initial_state.dynamics,   # the state the run opens on, before any settle
        observations=observations,
% if base_streams:
        stream_fn=_stream_fn,   # re-fold a caller's own state without materialising
% endif
    )

<%include file="tvbo-tvboptim-observation.py.mako"/>

% if from_edges:
# A connectome-matrix network observation aliases the constant the observation module just embedded, under its own name — emitted after the include, where that constant comes into existence.
% for _on, _lab in from_edges.items():
${_on} = ${edge_const(_lab)}
% endfor
% endif

# Functions the experiment takes from a library, under the name it gives them or, where it defines more around one, a name of their own.
% for module, called, name in imported_functions:
from ${module} import ${called}${'' if name == called else f' as {name}'}
% endfor

## A function a pipeline step calls on arguments of other axes is defined again for that step, its equation laid on them by name.
% for function, laid_axes in defined_functions:
${fn.function_def(function, format='jax', user_functions=user_functions, laid_axes=laid_axes)}
% endfor


_OWN_HISTORY = object()


% if loss_variable_names is not None:
def _recording(network, names):
    """The same network, its solves recording the variables *names* alone."""
    _network = copy.copy(network)
    _network.dynamics = copy.copy(network.dynamics)
    _network.dynamics.set_variables_of_interest(tuple(names))
    return _network


% endif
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
% if has_warmstart or from_working_point or from_experiment_branch:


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
% if (has_explorations or has_algorithms or population_monte_carlo) and has_transient:


def _off_tape(tree):
    """*tree* with no gradient passing through any of its floating-point leaves."""
    return jax.tree.map(lambda _l: jax.lax.stop_gradient(_l) if eqx.is_inexact_array(_l) else _l, tree)


% if settle_folds:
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
% if settle_folds:
    # The settle keeps what the delay lines and the longest kernel read back over, never its whole trajectory.
    _rows = min(base.ys.shape[0], max(_history_window(base, network, ${dt}).ys.shape[0], _KERNEL_REACH_STEPS))
% endif
    _settle_fn, _cold = prepare(
        _rebuilt_on(network, network.graph, history=None), get_solver(block_size=${settle_block}),
        t0=${-transient_time}, t1=0.0, dt=${dt},${' reduce=_tail_reduction(_rows),' if settle_folds else ''}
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
% if settle_folds:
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
% if any(_r is not None for _r in reductions.values()):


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


% if has_explorations:
UNRECORDED_OBSERVATIONS = ${repr(sorted(unrecorded_observation_names))}


def keep_recorded(obs):
    """Drop the observations declared ``record: false`` from one grid point's bundle.

    They are computed, because what the recipe does keep is derived from them, but they are not stacked over the sweep: an intermediate trajectory is typically an order of magnitude larger than every deliverable together, and the sweep returns one per cell. Filtering here rather than at save time is what keeps it out of the gather. A filter that would empty the bundle is ignored, so a recipe marking everything unrecorded still returns something to package.
    """
    kept = {k: v for k, v in obs.items() if k not in UNRECORDED_OBSERVATIONS} or obs
    return Bunch(**{k: sampled(v) for k, v in kept.items()})


% endif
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
% for obs_name in [n for n in observation_names if n not in network_observation_names and n not in derived_observation_names]:
    if (only is None or '${obs_name}' in only) and '${obs_name}' not in (precomputed or {}):
        # ${obs_name}: observation derived from simulation state
        obs.${obs_name} = _warmed(${monitor_class_name(obs_name)}(), settle)(result)
% endfor

% if analysis_observations_dict:
    # Analyses asked for by name and those the derived observations below read, unless the caller handed them in `precomputed`.
    _asked = {_n for _n in ${repr(sorted(analysis_observations_dict))} if _n in (analysis_names or ()) or _n in (only or ())}
% if sourced_analyses:
    if only is None or not ${set_literal(analysis_readers)}.isdisjoint(only):
        _asked |= ${set_literal(sourced_analyses)}
% endif
    _asked -= set(obs)
    if _asked:
        if network is None:
            raise ValueError(f"the analyses {sorted(_asked)}${f', which the observations {analysis_readers} read,' if analysis_readers else ''} are evaluated on the network, and this call hands compute_all_observations no `network`")
        _analyses = compute_analysis_observations(state, network, settle=settle)
        for _an_name in _asked:
            obs[_an_name] = _analyses[_an_name]

% endif
    # Derived observations in dependency order: one whose source is itself derived must follow it, or the guard on its sources is false and it is silently skipped.
% for derived in derived_observations:
    # ${derived['name']}: ${f"derived from {', '.join(derived['sources'])}" if 'calls' in derived else f"equation over {', '.join(name for name, _ in derived['locals'])}"}
    if (only is None or '${derived['name']}' in only) and all(hasattr(obs, _src) for _src in ${derived['sources']}):
% if 'calls' in derived:
% for assigned, call in derived['calls']:
        ${assigned} = ${call}
% endfor
        obs.${derived['name']} = ${derived['value']}
% else:
% for name, value in derived['locals']:
        ${name} = ${value}
% endfor
% if derived['per_node']:
        _per_cell = (${', '.join(derived['read'])},)
        if not any(jnp.ndim(_a) == 3 for _a in _per_cell):
            raise ValueError(f"Observation ${repr(derived['name'])}: an equation stage applied per node needs an input with (leading, variable, node) axes, and its inputs ${derived['read']} have the shapes {[jnp.shape(_a) for _a in _per_cell]}.")
        obs.${derived['name']} = jax.vmap(
            jax.vmap(lambda ${', '.join(derived['read'])}: ${derived['code']}, in_axes=tuple(1 if jnp.ndim(_a) == 3 else None for _a in _per_cell), out_axes=-1),
            in_axes=tuple(2 if jnp.ndim(_a) == 3 else None for _a in _per_cell), out_axes=-1,
        )(*_per_cell)    # one evaluation per (variable, node) of every (leading, variable, node) input; a lower-rank input is shared
% elif derived['skip_t'] is not None:
        obs.${derived['name']} = _windowed_corr(lambda ${', '.join(derived['read'])}, skip_t: ${derived['code']}, ${', '.join(derived['read'])}, skip_t=${derived['skip_t']})
% else:
        obs.${derived['name']} = ${derived['code']}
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
${render_analysis_observations(analysis_observations_dict, coupling_keys, t1_default, dt, solver_kwargs_str, model=model, time_si_factor=time_si_factor, events=(dict(experiment.events) if experiment.events else {}), op_constraint=operating_point, external_keys=set(external_input_parameters), has_noise=has_noise, asks_for=asks_for)}
    return obs
% endif


<%include file="tvbo-tvboptim-algorithm.py.mako"/>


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

def mark_parameters_${stage['name']}(state, n_nodes: int = ${n_nodes}):
    """Mark free parameters: ${', '.join(p['name'] for p in stage['free_parameters'])}."""
    init_state = unwrap_all_parameters(copy.deepcopy(state))
% for mark in stage['marks']:
% if mark['bounds']:
    init_state.${mark['path']} = BoundedParameter(${mark['start']}, low=${mark['bounds'][0]}, high=${mark['bounds'][1]})
% else:
    init_state.${mark['path']} = Parameter(${mark['start']})
% endif
% if mark['shape']:
    init_state.${mark['path']}.shape = ${mark['shape']}
% endif
% endfor

    return init_state


def run_stage_${stage['name']}(
    init_state,
    loss_fn,
    max_steps: int = ${stage['max_iterations']},
    learning_rate: float = ${stage['learning_rate']},
    **kwargs,
):
    """Run optimization stage: ${stage['name']} (${stage['algorithm']}, lr=${stage['learning_rate']})."""
    marked_state = mark_parameters_${stage['name']}(init_state)
    opt_kwargs = {**kwargs}
% for hp_name, hp_value in stage['hyperparameters'].items():
    opt_kwargs.setdefault('${hp_name}', ${hp_value})
% endfor

    opt = create_optimizer(
        loss_fn,
        optimizer="${stage['algorithm']}",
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


% for expl in explorations:
<%include file="tvbo-tvboptim-exploration.py.mako" args="expl=expl"/>
% endfor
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
    builder_data=None,
    stimulus_data=None,
% if weight_transform_reads_run_data:
    network_data=None,
% endif
% if trial_network:
    network_realisations=None,
% endif
% if weight_transform_needs_network:
    transform_network=None,
% endif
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
    builder_data, stimulus_data${", network_data" if weight_transform_reads_run_data else ""}: arrays the experiment reads from other runs, by the name each is looked up under.
% if trial_network:
    network_realisations: the network's arrays drawn anew per trial, by the name each is looked up under.
% endif
% if weight_transform_needs_network:
    transform_network: the tvbo Network a weight transform callable takes as `network`.
% endif
    """
    global _SEED_DYNAMICS, _SEED_PARAMS, _BRANCH_SEED, _STIMULUS_DATA
    _STIMULUS_DATA = stimulus_data
% if weight_transform_reads_run_data:
    global _NETWORK_DATA
    _NETWORK_DATA = network_data
% endif
% if trial_network:
    global _NETWORK_REALISATIONS
    _NETWORK_REALISATIONS = network_realisations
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
% if base_streams:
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
% if base_streams:
    # Every observation folded in-carry, so the run_simulation Bunch is the answer, or the re-fold computed above for a caller-supplied state.
    if not run_main:
        observations = None
    elif _custom_stream is not None:
        observations = Bunch(**dict(zip(${repr(stream_plan['names'])}, _custom_stream)))
    else:
        observations = sim_result.observations
% else:
    if run_main and result is not None:
${forward_observations(observation_names, network_observation_names, derived_observation_names, traced_observation_names, analysis_observations_dict)}
    else:
        observations = None
% endif

## Consumed by every algorithm, and by optimization unless it refines or integrates its own.
% if keeps_opening:
    # Starting point for the algorithms and optimization below, before either modifies `state`.
    initial_state = copy.deepcopy(state)
% endif

    % if record_subset:
    # sv.record filters the presented channels; the scan's full channel set is kept intact above for observations. Rebuild the NativeSolution on the record=True channels (preserving its time axis), or slice a raw array.
    _record_idx = ${output_idx}
    def _select_channels(_res):
        if _res is None:
            return None
        if hasattr(_res, "ys"):
            return type(_res)(_res.ts, _res.ys[:, _record_idx], dt=getattr(_res, "dt", None), variable_names=${tuple(output_channel_names)})
        return _res[:, _record_idx]
    # Rejoined for reporting only: `.data` stays the measured window, `.transient` the settle, `.full` both — the same three views, now cut at the seam between two scans rather than inside one.
    _main_sel, _n_settle = _join_settle(_select_channels(result_transient), _select_channels(result))
    main_result = SimulationResult(result=_main_sel, observations=observations, state_names=${output_channel_names}, nodes=region_labels, observation_dims=_OBSERVATION_DIMS, n_transient=_n_settle) if (_main_sel is not None or observations is not None) else None
    % else:
    _main_sel, _n_settle = _join_settle(result_transient, result)
    main_result = SimulationResult(result=_main_sel, observations=observations, state_names=${recorded_variable_names}, nodes=region_labels, observation_dims=_OBSERVATION_DIMS, n_transient=_n_settle) if (_main_sel is not None or observations is not None) else None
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
            builder_data=builder_data,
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
            available_algorithms = ${[algo.name for algo in tunings]}
            raise ValueError(f"mode='algorithm' requires 'name' parameter. Available: {available_algorithms}")

        # Default random key from experiment-level execution.random_seed (can be overridden)
        default_algo_seed = kwargs.pop('seed', ${random_seed})
        algo_verbose = kwargs.pop('verbose', True)  # verbose is a display option, ok to default
        # Per-algorithm seeds (from algorithm.execution.random_seed if specified)
        algo_seed_overrides = ${{algo.name: algo.seed for algo in tunings}}

        # Storage for algorithm results when running all
        algorithms_results = Bunch()

        # Run the specified algorithm(s)
        algo_result = None
        # Define which algorithms to run
        if run_all_algorithms:
            algorithms_to_run = ${tuning_order}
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

% for algo in tunings:
            if algorithm_name == '${algo.name}':
                # Create algorithm-specific model_fn with simulation_period
                # Use get_solver() to ensure consistent solver config (with BoundedSolver if needed)
                algo_model_fn, algo_state = prepare(network, get_solver(), t1=${algo.simulation_period}, dt=${dt})

% if stream_plan['names'] and has_transient:
                # The evaluation runs the declared settle under the tuned values, and the fold is prepared per call because a kernel's ring opens on that settle.
                _, post_state = prepare(network, get_solver(block_size=${stream_plan['period_in_steps']}), t0=${scan_t0}, t1=${t1_default}, dt=${dt})
                # A single long fold outside any vmap, so progress streams live from inside the scan.
                post_model_fn = _settled_fold(network, _own_settle(network, result_transient), ${repr(stream_plan['names'])}, ${stream_plan['period_in_steps']}, progress=True)
% elif stream_plan['names']:
                # Folds ${', '.join(stream_plan['names'])} into the carry so the ${t1_default}ms trajectory is never materialised; block size ${stream_plan['period_in_steps']} is a multiple of the reducer period, aligning TR boundaries to block boundaries.
                post_model_fn, post_state = prepare(
                    network, get_solver(block_size=${stream_plan['period_in_steps']}), t0=${scan_t0}, t1=${t1_default}, dt=${dt},
                    # A single non-vmapped long fold, so progress streams live from inside the scan.
                    reduce=_stream_reduction(${repr(stream_plan['names'])}, ${dt}, settle=_settle_rows(result_transient), progress=True),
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
% if algo.depends_on:
                # This algorithm depends on: ${algo.depends_on}
                # Copy from last dependency's result state (or initial if not yet run)
                _dep_name = '${algo.depends_on[-1]}'  # Use last dependency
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

% for inp_name in algo.required:
                # Validate required input: ${inp_name}
                if '${inp_name}' not in kwargs:
                    raise ValueError("Algorithm '${algo.name}' requires '${inp_name}' input (passed via kwargs)")
% endfor
% if algo.resets:
                # A reset stage opens where a run of the experiment opens, never at a dependency's endpoint or the base run's settle: the declared initial condition on the delay history of the network before any settle.
                _, _opening = prepare(_rebuilt_on(network, network.graph, history=None), get_solver(), t1=${algo.simulation_period}, dt=${dt})
                _reset_base = algo_state.copy()
                _reset_base.initial_state = Bunch(dynamics=jnp.asarray(${'sim_result.opening' if has_transient else 'initial_state.initial_state.dynamics'}), coupling=_opening.initial_state.coupling, external=_opening.initial_state.external)

                def _carry_tuned_${algo.name}(_tuned):
                    """The state a reset stage opens from: the experiment's opening state with the parameters this algorithm entered with, and every update rule's target taken from ``_tuned`` (the previous stage's endpoint)."""
                    _out = _reset_base
% for _tn, _gk in algo.targets:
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
                _${algo.name}_clock.start()   # the tuning loop reads the seconds since here
% if algo.cohort:
                # One vectorised ${algo.name} fit over the whole target batch instead of a workflow job per subject, the host unstacking it after run().
                algo_result = Bunch(
                    name=algorithm_name,
                    cohort_state=run_cohort_${algo.name}(
                        algo_state, algo_model_fn, algo_key,
% for name in [*algo.cohort, *algo.shared]:
                        ${name}=${algo.inputs[name]},
% endfor
                        save_every=kwargs.get('${algo.name}_save_every', kwargs.get('save_every', None)),
                        resync_every=kwargs.get('${algo.name}_resync_every', kwargs.get('resync_every', None)),
                        batch_size=kwargs.get('cohort_batch_size', ${repr(cohort_batch_size)}),
% if algo.resets:
                        reopen=_carry_tuned_${algo.name},
% endif
                    ),
                    subject_ids=${repr(cohort_subject_ids)},
                )
% elif algo.stages:
                # ── Multi-stage schedule ──────────────────────────────────────
                # Run the algorithm body once per stage, IN ORDER, carrying
                # trajectory state + FC window buffer + monitors forward so the
                # stages form ONE continuous online tuning run. Per-stage eta /
                # window_size from YAML (Schirner 2023: eta halves, window doubles).
                _stage_defs = [
% for sd in algo.stages:
                    ${repr(sd)},
% endfor
                ]
% if algo.window:
% for src_obs in algo.window.sources:
                _stage_${src_obs}_buffer = ${handed_on(algo, f'{src_obs}_buffer')}
% endfor
% endif
                _stage_monitors = ${handed_on(algo, 'monitors')}
                _stage_state = algo_state
                algo_result = None
% if algo.selection:
                _stage_selection = None   # best-iterate carry, handed from stage to stage
% endif
% if algo.clock:
                _stage_clock = None   # periods the trajectory has run when a stage opens; None starts the clock
                _stage_window_valid = None   # rows of the handed buffers that hold samples, as the stage before returns it
% endif
% if algo.joins_history:
                _stage_records = []   # each stage's history, iteration numbers and iteration count, joined after the loop
% endif
                _stage_post_fc = []   # per-stage post-tuning FC matrices (r-trajectory)
                _stage_conv = []      # per-stage convergence Bunch (working-point trajectory)
                for _si, _sd in enumerate(_stage_defs):
                    if algo_verbose:
                        _log(f"  [{algorithm_name} stage {_si+1}/{len(_stage_defs)}] {_sd}")
% if algo.resets:
                    if _sd.get('reset_state'):
                        _stage_state = _carry_tuned_${algo.name}(_stage_state)
                        _stage_monitors = _cold_monitors(kwargs.get('monitors', None))
% if algo.window:
% for src_obs in algo.window.sources:
                        _stage_${src_obs}_buffer = None
% endfor
% endif
% if algo.clock:
                        _stage_clock, _stage_window_valid = None, None
% endif
                        if algo_verbose:
                            _log(f"    reset_state: reopened at the declared initial conditions, carrying the tuned parameters")
% endif
                    algo_result = run_${algo.name}(
                        state=_stage_state,
                        model_fn=algo_model_fn,
% if algo.resets:
                        key=(algo_key if _sd.get('reset_state') else jax.random.fold_in(algo_key, _si)),
% else:
                        key=jax.random.fold_in(algo_key, _si),
% endif
                        n_iterations=_sd['n_iterations'],
% for hp_name in algo.hyperparameters.keys():
                        ${hp_name}=_sd['${hp_name}'],
% endfor
% for name, value in algo.inputs.items():
                        ${name}=${value},
% endfor
                        post_model_fn=post_model_fn,
                        post_state=post_state,
% if sourced_analyses:
                        network=network,
% endif
% if algo.window:
% for src_obs in algo.window.sources:
                        ${src_obs}_buffer=_stage_${src_obs}_buffer,
% endfor
                        resync_every=kwargs.get('${algo.name}_resync_every', kwargs.get('resync_every', None)),
% if algo.window.largest:
                        max_window_size=${algo.window.largest},  # fixed ring size -> tuning scan compiles once across stage window sizes
% endif
% endif
% if algo.clock:
                        stage_clock=_stage_clock,
                        window_valid=_stage_window_valid,
% endif
                        monitors=_stage_monitors,
% if algo.selection:
                        selection=_stage_selection,
                        restore_best=${'True' if algo.selection.per_stage else '(_si == len(_stage_defs) - 1)'},
% endif
                        run_post_tuning=${algo.evaluate} and (_si == len(_stage_defs) - 1),   # Algorithm.evaluate, folded once after the last stage rather than per stage
% if algo.wall_time_budget is not None:
                        evaluate_on_stop=${algo.evaluate},   # a budget stop makes this stage the last one run
% endif
% if algo.save_every is not None:
                        save_every=kwargs.get('${algo.name}_save_every', kwargs.get('save_every', ${algo.save_every})),
% endif
                        verbose=algo_verbose,
                    )
                    _stage_state = algo_result.state
% if algo.joins_history:
                    _stage_records.append(Bunch(history=algo_result.history, iterations=algo_result.get('iterations'), n_iterations=algo_result.n_iterations))
% endif
% if algo.window:
% for src_obs in algo.window.sources:
                    _stage_${src_obs}_buffer = algo_result.get('${src_obs}_buffer', _stage_${src_obs}_buffer)
% endfor
% endif
                    _stage_monitors = algo_result.get('monitors', _stage_monitors)
% if algo.selection:
                    _stage_selection = algo_result.get('selection', _stage_selection)
% endif
% if algo.clock:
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
% if algo.wall_time_budget is not None:
                    if algo_result.get('stopped_at') is not None:
                        break   # the wall-time budget is used up: no later stage runs
% endif
                if algo_result is not None:
                    algo_result._extras['stage_post_fc'] = _stage_post_fc
                    algo_result._extras['stage_conv'] = _stage_conv
% if algo.joins_history:
                    algo_result.join_stages(_stage_records)
% endif
% else:
                algo_result = run_${algo.name}(
                    state=algo_state,
                    model_fn=algo_model_fn,
                    key=algo_key,
                    n_iterations=kwargs.get('${algo.name}_n_iterations', kwargs.get('n_iterations', ${algo.n_iterations})),
                    print_every=kwargs.get('${algo.name}_print_every', kwargs.get('print_every', None)),
                    save_every=kwargs.get('${algo.name}_save_every', kwargs.get('save_every', ${repr(algo.save_every)})),
% for hp_name, hp_val in algo.hyperparameters.items():
                    ${hp_name}=kwargs.get('${algo.name}_${hp_name}', kwargs.get('${hp_name}', ${hp_val})),
% endfor
% for name, value in algo.inputs.items():
                    ${name}=${value},
% endfor
                    post_model_fn=post_model_fn,
                    post_state=post_state,
% if sourced_analyses:
                    network=network,
% endif
% if algo.window:
% for src_obs in algo.window.sources:
                    ${src_obs}_buffer=${handed_on(algo, f'{src_obs}_buffer')},
% endfor
                    resync_every=kwargs.get('${algo.name}_resync_every', kwargs.get('resync_every', None)),
% endif
                    monitors=${handed_on(algo, 'monitors')},
                    run_post_tuning=${algo.evaluate},   # Algorithm.evaluate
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
            available_algorithms = ${[algo.name for algo in tunings]}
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
                main_result = SimulationResult(state_names=${recorded_variable_names})
                results.integration = main_result
% if sourced_analyses:
            _tuned = getattr(getattr(algo_result, 'post_tuning', None), 'observations', None) or {}
            _tuned_diagnostics = Bunch() if _tuned.keys() >= ${set_literal(analysis_observations_dict)} else compute_analysis_observations(algo_result.state, network, settle=result_transient)
% else:
            _tuned_diagnostics = compute_analysis_observations(algo_result.state, network, settle=result_transient)
% endif
            main_result.observations.update(SimulationResult(observations=_tuned_diagnostics, nodes=region_labels, observation_dims=_OBSERVATION_DIMS).observations)
% if sourced_analyses:
            # An observation that reads an analysis may read the simulation too, so it is the one the evaluation after tuning took, with the analyses it read.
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
% for kwarg_name in runtime_kwargs_needed:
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
% for kwarg_name in runtime_kwargs_needed:
            if '${kwarg_name}' not in kwargs:
                raise ValueError("Optimization loss requires '${kwarg_name}' input (passed via kwargs)")
            ${kwarg_name} = kwargs['${kwarg_name}']
% endfor
% endif

% if loss_call:
% if loss_variable_names is None:
            _loss_model_fn = _opt_model_fn
% else:
            # The fit's window once more, recording only what the loss's observations read: a gradient carries every recorded trajectory, forward mode once per free parameter.
            _loss_model_fn, _ = prepare(
% if opt_integration is None:
                _recording(network, ${loss_variable_names}), get_solver(block_size=${solver_block}), t0=${scan_t0}, t1=${t1_default}, dt=${dt})
% else:
                _recording(${'network' if opt_depends_on else 'opt_network'}, ${loss_variable_names}), ${opt_solver}, t0=${scan_t0}, t1=${opt_t1}, dt=${opt_dt})
% endif
% endif
            # Loss via the declarative observation pipeline. The objective is built from the
            # SAME compute_all_observations path as the diagnostics, so it is byte-identical to
            # the `loss` observation and stays backend-independent (no monitor-class references).
            def loss_fn(state):
                _obs = compute_all_observations(_loss_model_fn(state), state, only=${set_literal(loss_observations)}, settle=result_transient)
% if loss_over:
                return ${loss_call}.${loss_over}()
% else:
                return ${loss_call}
% endif
% else:
            def loss_fn(state):
                raise ValueError("No loss functions defined in optimization metadata.")
% endif

% if has_refine:
${search.refine_body(refine_info)}\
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
        # Stage ${stage_idx + 1}: ${stage['name']}
        if '${stage['name']}' in stages_to_run:
            _log(f"\n>>> Stage ${stage_idx + 1}/${len(optimization_stages)}: ${stage['name']}")
            _log(f"    Free parameters: ${', '.join(p['name'] for p in stage['free_parameters'])}")
% if stage['warmup_from']:
            _log(f"    Warmup from: ${stage['warmup_from']}")
            # Use fitted_params from warmup_from stage (or from kwargs if running single stage)
            if '${stage['warmup_from']}' in stage_results:
                current_state = stage_results['${stage['warmup_from']}'].fitted_params
            elif 'warmup_state' in kwargs:
                # Allow passing in state from previous run
                current_state = kwargs['warmup_state']
                _log(f"    Using warmup_state from kwargs")
            elif stage is not None:
                # Running single stage without warmup - use initial state with warning
                _log(f"    WARNING: warmup_from='${stage['warmup_from']}' not available, using initial state")
            else:
                raise ValueError(f"warmup_from stage '${stage['warmup_from']}' not found in completed stages: {list(stage_results.keys())}")
% endif

            _fitted_${stage['name']}, _history_${stage['name']} = run_stage_${stage['name']}(
                current_state,
                loss_fn,
                max_steps=kwargs.get('max_steps_${stage['name']}', kwargs.get('max_steps', ${stage['max_iterations']})),
                learning_rate=kwargs.get('learning_rate_${stage['name']}', ${stage['learning_rate']}),
            )

            # Run simulation with fitted parameters from this stage
            _post_${stage['name']} = _run_compiled(_opt_model_fn, _fitted_${stage['name']})
            _post_${stage['name']}_obs = compute_all_observations(_post_${stage['name']}, _fitted_${stage['name']}${hands_network})

            # Use OptimizationResult for each stage
            _stage_hyperparams = Bunch(
                learning_rate=kwargs.get('learning_rate_${stage['name']}', ${stage['learning_rate']}),
                max_steps=kwargs.get('max_steps_${stage['name']}', kwargs.get('max_steps', ${stage['max_iterations']})),
            )
            stage_results['${stage['name']}'] = OptimizationResult(
                name='${stage['name']}',
                state=_fitted_${stage['name']},
                history=_history_${stage['name']},
                simulation=SimulationResult(result=_post_${stage['name']}, observations=_post_${stage['name']}_obs, state_names=${recorded_variable_names}, nodes=region_labels, observation_dims=_OBSERVATION_DIMS),
                n_steps=kwargs.get('max_steps_${stage['name']}', kwargs.get('max_steps', ${stage['max_iterations']})),
                hyperparameters=_stage_hyperparams,
                parameter_dims=${repr(stage['parameter_dims'])},
            )
            current_state = _fitted_${stage['name']}  # Chain to next stage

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
            # Multi-start fit (Optimization.starts): every start and repetition fitted in one batched loop; the fit with the lowest final loss is simulated after.
            init_state = mark_parameters_${optimization_stages[0]['name']}(current_state)
% if starts_info['source'] == 'exploration':
            if '${starts_info['exploration']}' not in (results.get('explorations') or {}):
                raise ValueError("optimization '${starts_info['name']}' starts from the best cells of exploration '${starts_info['exploration']}', which this run did not compute; run the explorations too (mode='all').")
            _seed_exploration = results['explorations']['${starts_info['exploration']}']
            _cells = _seed_exploration.best_cells(${'_seed_exploration.observable' if starts_info['ranks_observable'] else repr(starts_info['criterion'])}, mode=${repr(starts_info['mode'])}, count=${repr(starts_info['count'])}, fraction=${repr(starts_info['fraction'])})
            _start_values = {${', '.join('%r: _cells[%r]' % (fp['path'], fp['axis']) for fp in starts_info['free_parameters'] if fp['axis'])}}
% elif starts_info['source'] == 'uniform':
            _start_values = uniform_starts(${random_seed} if kwargs.get('random_seed') is None else kwargs['random_seed'], ${starts_info['count']}, {
% for fp in starts_info['free_parameters']:
                ${repr(fp['path'])}: (${repr(fp['lo'])}, ${repr(fp['hi'])}, jnp.shape(init_state.${fp['path']}.value)),
% endfor
            })
% else:
            _start_values = {}
% endif
            _lanes = lane_state(init_state, ${repr([fp['path'] for fp in starts_info['free_parameters']])}, _start_values, ${starts_info['repetitions']})
% if has_noise:
            _n_lanes = (len(next(iter(_start_values.values()))) if _start_values else 1) * ${starts_info['repetitions']}
            _lane_keys = jax.vmap(lambda _r: jax.random.fold_in(init_state.noise.key, _r))(jnp.arange(_n_lanes) % ${starts_info['repetitions']})   # repetition r integrates with fold_in(run key, r)
% else:
            _lane_keys = None
% endif
            _max_steps = kwargs.get('max_steps', ${max_steps})
            _learning_rate = kwargs.get('learning_rate', ${learning_rate})
            _optimizer = kwargs.get('optimizer', '${optimizer_name}')
            _fitted_lanes, _lane_record = fit_lanes(
                loss_fn, _lanes, optax_optimizer(_optimizer, _learning_rate${kwargs_code(optimization_stages[0]['optimizer_kwargs'])}),
                keys=_lane_keys, max_steps=_max_steps, save_every=${'_smart_interval(_max_steps)' if optimization_stages[0]['save_every'] is None else optimization_stages[0]['save_every']},
                n_parallel=${repr(starts_info['n_parallel'])}, mode="${opt_mode}", wall_time_budget=${repr(optimization_stages[0]['wall_time_budget'])},
            )
            _starts = starts_result(_fitted_lanes, _lane_record, ${repr([fp['path'] for fp in starts_info['free_parameters']])}, _start_values, ${starts_info['repetitions']})
            fitted_params = select_lane(_fitted_lanes, ${repr([fp['path'] for fp in starts_info['free_parameters']])}, _starts.selected_lane${', key=_lane_keys[_starts.selected_lane]' if has_noise else ''})   # simulated under the noise its fit integrated with
            post_optimization = _run_compiled(_opt_model_fn, fitted_params)
            post_optimization_observations = compute_all_observations(post_optimization, fitted_params${hands_network})
            _opt_name = '${loss_name}'
            _opt_result = OptimizationResult(
                name=_opt_name,
                state=fitted_params,
                history=Bunch(wall_time=np.asarray(_lane_record['wall_time']), stopped_at=_lane_record['stopped_at']),
                simulation=SimulationResult(result=post_optimization, observations=post_optimization_observations, state_names=${recorded_variable_names}, nodes=region_labels, observation_dims=_OBSERVATION_DIMS),
                n_steps=_max_steps,
                hyperparameters=Bunch(learning_rate=_learning_rate, optimizer=_optimizer, max_steps=_max_steps),
                starts=_starts,
                parameter_dims=${repr(optimization_stages[0]['parameter_dims'])},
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
            _opt_name = '${loss_name}'
            _opt_hyperparams = Bunch(
                learning_rate=kwargs.get('learning_rate', ${learning_rate}),
                optimizer=kwargs.get('optimizer', '${optimizer_name}'),
                max_steps=kwargs.get('max_steps', ${max_steps}),
            )
            _opt_result = OptimizationResult(
                name=_opt_name,
                state=fitted_params,
                history=fitting_data,
                simulation=SimulationResult(result=post_optimization, observations=post_optimization_observations, state_names=${recorded_variable_names}, nodes=region_labels, observation_dims=_OBSERVATION_DIMS),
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
% if str(_inf.name) in population_monte_carlo:
${inference.population_monte_carlo_body(population_monte_carlo[str(_inf.name)], has_noise, has_transient)}
% else:
${render_inference(_inf, inference_priors[str(_inf.name)], set(derived_observation_names), set(network_observation_names), asks_for)}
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

if __name__ == "__main__":
% if weight_transform_needs_network:
    raise SystemExit(_HANDED_NETWORK)
% endif
% if use_delay_graph:
    raise SystemExit(_HANDED_DELAYS)
% endif
    import pickle
    from pathlib import Path
    from tvbo.run.results.build import experiment_result
    from tvbo.common.log import configure_logging

    # Progress on stderr under TVBO_LOG_LEVEL, the same switch as ``tvbo run``.
    configure_logging()

    logger.info("${dfun.name} Experiment - Standalone Execution")

% if bids_dir:
    # Load network from BIDS (BEP017)
    from tvbo import Network as TVBONetwork
    logger.info("Loading network from BIDS: %s", ${repr(bids_dir)})
    _network = TVBONetwork.from_bids(
        ${repr(bids_dir)},
% for slot, measures in bids_measures.items():
        ${slot}=${measures},
% endfor
    )
    # weights RAW — create_network applies the declared transforms; a sparse graph takes them as BCOO.
    from tvbo.generate.backends.tvboptim.adapter import solver_weights as _solver_weights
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

    results = experiment_result({**raw_results, **${repr(stated_labels)}})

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

