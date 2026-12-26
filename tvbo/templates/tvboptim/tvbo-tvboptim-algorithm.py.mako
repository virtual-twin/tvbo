# -*- coding: utf-8 -*-
<%doc>TVB-Optim Algorithm Template. Context: experiment (SimulationExperiment); `stream_plan` is the experiment's streaming_post_eval_plan when the including template already holds it, and `own_settle` says the experiment declares a settle, which the evaluation after tuning then runs under the tuned values. `reads_analysis` says an observation is computed from an analysis, which that evaluation then takes on the network its caller hands over.</%doc>
<%page args="stream_plan=None, own_settle=False, memory_monitors=(), reads_analysis=False"/>\
<%
from tvbo.codegen import render_expression
from tvbo.templates.tvboptim.utils import (
    safe_name, as_list, get_attr, is_network_observation, is_external_observation,
    get_include_info, get_all_observations_from_algo, get_all_hyperparams,
    streaming_post_eval_plan, selection_settings, monitor_class_name, coupling_param_keys, set_literal,
    streaming_recipe, coupling_input_wiring, step_identity, equation_stage_bindings, refuse_unbound_equation_names, pipeline_step_name,
    stage_clock_settings, periods_ending_before, stage_definitions, first_full_window, monitor_computed, obs_source as first_source,
)
from tvbo.codegen.templater import canonical_observation_ref as _canonical_observation_ref

# Shared with the experiment template, so the two sides cannot drift: non-empty `names` means post_model_fn returns streamed values rather than a trajectory.
_pp = stream_plan if stream_plan is not None else streaming_post_eval_plan(experiment)
_pp_names = _pp['names']
_pp_deliverables = _pp['deliverables']
# An analysis settles from the state it is given, so it takes the opening the evaluated window ran from, not the one the tuning stopped at.
_evaluated = '_post_state if post_state is not None else state' if reads_analysis else 'state'

# Define jaxcode locally
_exp_functions = experiment.functions or {}
if hasattr(_exp_functions, 'items'):
    _user_functions = {str(fname): str(fname) for fname in _exp_functions.keys()}
else:
    _user_functions = {str(f.name): str(f.name) for f in _exp_functions}

# jaxcode with broadcasting inference for proper array dimension handling
# When expressions use indexed notation (e.g., a[i,k], rmse[i]), the code generator
# automatically adds broadcasting dimensions (e.g., rmse[:, None]) as needed.
jaxcode = lambda expr, params=None: render_expression(
    expr, format='jax', user_functions=_user_functions,
    parameters=params, infer_broadcasting=True
)

_algos_raw = experiment.algorithms or {}
algorithms_list = list(_algos_raw.values()) if hasattr(_algos_raw, 'values') else list(_algos_raw)
has_algorithms = len(algorithms_list) > 0

# Build algorithms_dict for looking up included algorithms
algorithms_dict = {}
for _algo in algorithms_list:
    algorithms_dict[str(_algo.name)] = _algo

def get_func_name(func_call):
    """Get function name from FunctionCall."""
    return str(func_call.function) if func_call.function else None

def get_func_args(func_call):
    """Get arguments from FunctionCall as dict {name: value}."""
    if not func_call.arguments:
        return {}
    return {str(name): arg.value for name, arg in func_call.arguments.items()}

def get_target_name(rule):
    """Get target parameter name from UpdateRule."""
    tp = rule.target_parameter
    return str(tp.name) if hasattr(tp, 'name') else str(tp)

# Note: get_include_info is imported from utils

def get_obs_names(algo):
    """Get observation names as strings."""
    return [str(o) for o in as_list(getattr(algo, 'observations', None))]

def get_all_observations(algo, algorithms_dict):
    """Get all observation names including from included algorithms."""
    return get_all_observations_from_algo(algo, algorithms_dict)

def get_all_update_rules(algo, algorithms_dict):
    """Get all update rules including from included algorithms.

    Returns list of (rule, source_algo_name, arg_overrides) tuples.
    arg_overrides is a dict of {param_name: value} for hyperparameter overrides.
    Included algorithm rules come first, then this algorithm's rules.
    """
    all_rules = []
    # First, add rules from COMBINED-mode included algorithms with their argument
    # overrides. nested-mode includes are NOT flattened here — they run as a
    # converging inner loop (see get_nested_includes) on each outer iteration.
    for inc in as_list(getattr(algo, 'includes', None)):
        if _include_mode(inc) == 'nested':
            continue
        inc_name, arg_overrides = get_include_info(inc)
        inc_algo = algorithms_dict.get(inc_name)
        if inc_algo:
            for rule in as_list(getattr(inc_algo, 'update_rules', None)):
                all_rules.append((rule, inc_name, arg_overrides))
    # Then add this algorithm's own rules (no overrides needed)
    for rule in as_list(getattr(algo, 'update_rules', None)):
        all_rules.append((rule, str(algo.name), {}))
    return all_rules

def _include_mode(inc):
    """Composition mode of an AlgorithmInclude ('combined' default, or 'nested')."""
    return str(getattr(inc, 'mode', 'combined') or 'combined')

def get_nested_includes(algo, algorithms_dict, obs_dict):
    """Return nested-mode includes as call-ready descriptors.

    Each entry: {name, inner_iterations, hyperparam_values, external_inputs}.
    A nested include runs the included algorithm's own generated run_<inner>() as
    a converging inner loop on each outer iteration, so the inner algorithm's
    invariant (e.g. FIC's working point) is re-settled before the outer update.
    """
    result = []
    for inc in as_list(getattr(algo, 'includes', None)):
        if _include_mode(inc) != 'nested':
            continue
        inc_name, arg_overrides = get_include_info(inc)
        inc_algo = algorithms_dict.get(inc_name)
        if not inc_algo:
            continue
        inc_hp = get_hyperparam_dict(inc_algo)
        ordered_vals = [arg_overrides.get(k, inc_hp[k]) for k in inc_hp.keys()]
        inner_iters = getattr(inc, 'inner_iterations', None)
        if inner_iters is None:
            inner_iters = int(inc_algo.n_iterations)
        result.append({
            'name': safe_name(inc_name),
            'inner_iterations': int(inner_iters),
            'hyperparam_values': ordered_vals,
            'external_inputs': get_external_inputs(inc_algo, obs_dict, algorithms_dict),
        })
    return result

def get_tuned_targets(algo, algorithms_dict):
    """Names of every parameter one iteration of *algo* writes, in first-seen order: its own and combined-include rules, then those of the nested inner loops it re-converges each iteration."""
    names = [get_target_name(rule) for rule, _src, _ov in get_all_update_rules(algo, algorithms_dict)]
    for inc in as_list(getattr(algo, 'includes', None)):
        inner = algorithms_dict.get(get_include_info(inc)[0]) if _include_mode(inc) == 'nested' else None
        if inner is not None:
            names += get_tuned_targets(inner, algorithms_dict)
    return list(dict.fromkeys(names))

def get_external_inputs(algo, obs_dict, algorithms_dict=None):
    """Get observations that have external data_source or network.observations source."""
    obs_names = get_all_observations(algo, algorithms_dict or {}) if algorithms_dict else get_obs_names(algo)
    return [o for o in obs_names if is_external_observation(obs_dict.get(o))]

def get_simulated_observations(algo, obs_dict, algorithms_dict=None):
    """Get observations that are simulated (not external)."""
    obs_names = get_all_observations(algo, algorithms_dict or {}) if algorithms_dict else get_obs_names(algo)
    return [o for o in obs_names if not is_external_observation(obs_dict.get(o))]

def get_hyperparam_dict(algo):
    """Build {name: value} dict from hyperparameters (THIS algorithm only)."""
    return {str(hp.name): hp.value for hp in as_list(getattr(algo, 'hyperparameters', None))}

def get_all_functions(algo, algorithms_dict):
    """Get all functions including from included algorithms.

    Returns list of FunctionCall objects. Included algorithm functions come first.
    """
    all_funcs = []
    # First, add functions from included algorithms
    for inc in as_list(getattr(algo, 'includes', None)):
        inc_name, _ = get_include_info(inc)
        inc_algo = algorithms_dict.get(inc_name)
        if inc_algo:
            all_funcs.extend(as_list(getattr(inc_algo, 'functions', None)))
    # Then add this algorithm's own functions
    all_funcs.extend(as_list(getattr(algo, 'functions', None)))
    return all_funcs

# Extract observations dict for reference
_obs_raw = experiment.observations or {}
_all_observations = dict(_obs_raw.items()) if hasattr(_obs_raw, 'items') else {}

# Split observations into raw vs derived views.
from tvbo.codegen.templater import is_derived as _is_derived
observations_dict = {n: o for n, o in _all_observations.items() if not _is_derived(o, experiment)}
derived_observations_dict = {n: o for n, o in _all_observations.items() if _is_derived(o, experiment)}

# State variable names from model
model = experiment.dynamics
state_var_names = list(model.state_variables.keys()) if model and model.state_variables else []
state_names = state_var_names

# Recorded variable layout (states + auxiliaries-in-VOI). Matches the dfun's
# VARIABLES_OF_INTEREST and solution.variable_names from tvboptim >= 0.2.7.
from tvbo.templates.tvboptim.utils import get_recorded_variable_names
_, _recorded_aux, var_names = get_recorded_variable_names(model, experiment) if model else ([], [], [])

# Coupling parameter → the coupling-input key tvboptim's state holds it under, resolved as the experiment template resolves it.
from tvbo.utils import network_couplings
coupling_param_to_key = coupling_param_keys(network_couplings(experiment.network), coupling_input_wiring(model, context['all_couplings'])[1])

import re as _re_sym
from tvbo.templates.base.utils import referenced
model_param_names = list(model.parameters.keys()) if model and getattr(model, 'parameters', None) else []

def rule_state_params(rule_rhs, target_name, observations, rule_params_dict):
    """Model parameters other than the rule's own target that its right-hand side reads.

    Without these an update rule sees only observations and hyperparameters, so it cannot carry search state of its own. The published feedback-inhibition routine does exactly that: it steps a region's weight by a per-region increment and shrinks that increment when the region overshoots, which is two rules over two parameters, each reading the other. They are passed by value from the state as it stands when the rule fires, so a rule reads what an earlier rule wrote this iteration and rules apply in declaration order.
    """
    taken = {str(target_name)} | {str(o) for o in observations} | {str(k) for k in rule_params_dict}
    return [str(p) for p in model_param_names
            if str(p) not in taken and _re_sym.search(r'\b%s\b' % _re_sym.escape(str(p)), rule_rhs)]

def state_param_accessor(pname):
    """Where a model parameter lives on the tuning state, coupling parameters included."""
    _ck = coupling_param_to_key.get(pname)
    return ('state.coupling.%s.%s' % (_ck, pname)) if _ck is not None else ('state.dynamics.%s' % pname)

from tvbo.templates.tvboptim.utils import resolve_tail_samples as _resolve_tail
_algo_step = float(experiment.integration.step_size)

def obs_tail_start(obs_def):
    """Start index of the trailing window an algorithm observation declares, over the tuning loop's own simulation.

    The tuning loop reads the trajectory at the integration step, so a `tail_duration` converts against that step rather than a recording period. An objective measured on a settled mean states its own settling here: the published feedback-inhibition routine simulates ten seconds an iteration and averages the last nine.
    """
    _n = _resolve_tail(obs_def, _algo_step, per_step=True) if obs_def is not None else None
    return ('-%d' % int(_n)) if _n else ''

def obs_tail_periods(obs_def, period):
    """How many whole tuning periods an algorithm observation's trailing window spans, or None when it fits within one.

    A `tail_duration` longer than the algorithm's `simulation_period` is the trailing span of simulated time across iterations, the mean of that many most recent per-period means, so it has to be a whole multiple of the period. A `tail_samples` longer than one period has no such reading and is refused rather than cut to the period.
    """
    if obs_def is None:
        return None
    _name = getattr(obs_def, 'name', '?')
    _dur = getattr(obs_def, 'tail_duration', None)
    if _dur is None:
        _cnt = getattr(obs_def, 'tail_samples', None)
        _per_period = int(round(float(period) / _algo_step))
        if _cnt is not None and int(_cnt) > _per_period:
            raise ValueError(f"Algorithm observation '{_name}' sets tail_samples {_cnt}, more than the {_per_period} samples of one {period} simulation period; state a window across iterations as a tail_duration.")
        return None
    _k = float(_dur) / float(period)
    if _k <= 1.0 + 1e-9:
        return None
    if abs(_k - round(_k)) > 1e-9:
        raise ValueError(f"Algorithm observation '{_name}' has tail_duration {_dur}, {_k:g} of the algorithm's {period} simulation periods; a window across iterations is built from whole periods, so declare a whole multiple of {period}.")
    return int(round(_k))

def obs_mean_lines(obs, obs_def, state_idx, periods):
    """The tuning-step lines binding a mean-aggregated algorithm observation over its declared trailing window: the tail of this period, or the mean of the last *periods* periods, the count `tail_rings` holds for it."""
    if periods is None:
        return '%s = jnp.mean(result.data[%s:, %d], axis=0)  # Mean over the declared window, per node' % (obs, obs_tail_start(obs_def), state_idx)
    return '\n        '.join([
        '_%s_ring = jnp.roll(_%s_ring, -1, axis=0).at[-1].set(jnp.mean(result.data[:, %d], axis=0))' % (obs, obs, state_idx),
        '_%s_nfill = jnp.minimum(_%s_nfill + 1, %d)' % (obs, obs, periods),
        '%s = jnp.sum(_%s_ring, axis=0) / _%s_nfill  # Mean over the last %d periods, or all of them while fewer have run' % (obs, obs, obs, periods),
    ])

def handed_rows_copy(src_obs, take):
    """The lines that write the newest rows of `_passed_buffer`, as many as the variable `take` names and whatever the buffer's rank, into the end of the window buffer of `src_obs`."""
    _buf = '_%s_buffer' % src_obs
    return '\n        '.join([
        'if _passed_buffer.ndim == 3:',
        '    %s = %s.at[-%s:, :, :].set(_passed_buffer[-%s:])' % (_buf, _buf, take, take),
        'elif _passed_buffer.ndim == 2:',
        '    %s = %s.at[-%s:, 0, :].set(_passed_buffer[-%s:, :])' % (_buf, _buf, take, take),
        'else:',
        '    %s = %s.at[-%s:, 0, :].set(_passed_buffer[-%s:])' % (_buf, _buf, take, take),
    ])

def update_gate(src_algo, period, clock=False):
    """The traced condition under which a rule's update applies this iteration, or None when it applies at every one.

    Iteration `_i` of a stage ends at `(_i + 1) * period`, so `update_start` lets the first iteration ending at or after it apply; `apply_every` then keeps every Nth iteration, counted like the `update_every` hyperparameter. With `clock` the start is read on the stage clock `_clock`, which counts the periods of the trajectory, the ones that fill the window and those of earlier continuous stages among them.
    """
    _terms = []
    _start = getattr(src_algo, 'update_start', None)
    if _start is not None:
        _first = periods_ending_before(_start, period)
        if _first > 0:
            _terms.append('(%s >= %d)' % ('_clock' if clock else '_i', _first))
    _every = int(getattr(src_algo, 'apply_every', None) or 1)
    if _every > 1:
        _terms.append('(((_i + 1) %% %d) == 0)' % _every)
    return ' & '.join(_terms) or None
%>
% if has_algorithms:
from jax.experimental import io_callback
from tvbo.templates.tvboptim.callbacks import WallClock
% if any(str(getattr(_a, 'window_fill', None)) == 'in_stage' for _a in algorithms_list):
from tvbo.templates.tvboptim.utils import first_full_window

% endif

% for algo in algorithms_list:
<%
    algo_name = safe_name(algo.name)
    n_iterations = int(algo.n_iterations)
    simulation_period = float(algo.simulation_period)

    # Get all update rules (combined-mode includes + own rules; nested excluded)
    all_update_rules_with_source = get_all_update_rules(algo, algorithms_dict)
    update_rules = [r for r, src, args in all_update_rules_with_source]  # Just the rules

    # Nested-mode includes: inner algorithms run to convergence per outer iteration
    nested_includes = get_nested_includes(algo, algorithms_dict, observations_dict)

    # Get all observations (including from included algorithms)
    observations = get_all_observations(algo, algorithms_dict)
    external_inputs = get_external_inputs(algo, observations_dict, algorithms_dict)
    simulated_observations = get_simulated_observations(algo, observations_dict, algorithms_dict)

    # Get all functions (including from included algorithms)
    algo_functions = get_all_functions(algo, algorithms_dict)

    # Get ALL hyperparameters (including from included algorithms)
    # This is needed for detecting sliding window pattern (window_size) and function args
    hyperparam_dict = get_all_hyperparams(algo, algorithms_dict)
    description = algo.description

    # Check for learning rate warmup - examine ALL update rules (including included)
    # to see if any have warmup: true AND an eta parameter
    def _check_warmup_needed(all_rules, algos_dict):
        """Check if any update rule requires learning rate warmup."""
        for rule, rule_source, arg_overrides in all_rules:
            if not getattr(rule, 'warmup', False):
                continue
            # Rule has warmup: true, check if it has an eta parameter
            rule_rhs = rule.equation.rhs if hasattr(rule, 'equation') and rule.equation else ''
            source_algo = algos_dict.get(rule_source)
            source_hp = get_hyperparam_dict(source_algo) if source_algo else {}
            effective_hp = {**source_hp, **arg_overrides}
            for pname in effective_hp.keys():
                if pname.lower() in ['eta', 'learning_rate', 'lr'] and pname in rule_rhs:
                    return True
        return False

    has_warmup = _check_warmup_needed(all_update_rules_with_source, algorithms_dict)

    # Check for included algorithms
    included_algos = as_list(algo.includes)
    has_includes = len(included_algos) > 0

    # Best-iterate selection (Algorithm.selection): ranks iterations by the per-iteration mean of an algorithm function or observation, and snapshots every target the iteration tunes, nested inner loops included.
    _sel = selection_settings(algo)
    sel_on = _sel is not None
    wall_time_budget = float(algo.wall_time_budget) if getattr(algo, 'wall_time_budget', None) is not None else None
    # An algorithm that declares its history interval (Algorithm.save_every) hands on the iteration each record was taken at.
    keeps_iterations = getattr(algo, 'save_every', None) is not None
    _rule_targets = list(dict.fromkeys(state_param_accessor(get_target_name(_r)) for _r, _, _ in all_update_rules_with_source))
    if sel_on:
        sel_criterion, sel_cmp, sel_from, sel_per_stage = _sel['criterion'], _sel['cmp'], _sel['from_iteration'], _sel['per_stage']
        sel_elig = '_i' if sel_per_stage else '_sel_gi'
        sel_init = 'jnp.inf' if sel_cmp == '<' else '-jnp.inf'
        if sel_criterion in [get_func_name(fc) for fc in algo_functions]:
            sel_expr = 'jnp.mean(jnp.asarray(_%s_val))' % sel_criterion
        elif sel_criterion in simulated_observations:
            sel_expr = 'jnp.mean(%s)' % sel_criterion
        else:
            raise ValueError(f"Algorithm '{algo.name}' selection.criterion '{sel_criterion}' is neither one of its functions {[get_func_name(fc) for fc in algo_functions]} nor one of its simulated observations {simulated_observations}.")
        sel_targets = [(_tn, state_param_accessor(_tn)[len('state.'):]) for _tn in get_tuned_targets(algo, algorithms_dict)]
%>

<%
    # Detect sliding window pattern:
    # 1. Check for window_size hyperparameter
    # 2. Find observations that are DerivedObservations (from derived_observations_dict)
    has_window_size = 'window_size' in hyperparam_dict
    window_size_val = int(hyperparam_dict.get('window_size', 150)) if has_window_size else 0

    # Find derived observations and their sources
    dependent_observations = {}
    source_observations_needed = set()

    for obs in simulated_observations:
        derived_obs_def = derived_observations_dict.get(obs)
        if derived_obs_def:
            # Filter source entries to names resolving to other observations.
            src_obs_list = derived_obs_def.source or []
            src_names = []
            for s in src_obs_list:
                _sn = s.name if hasattr(s, 'name') else str(s)
                if _sn in _all_observations:
                    src_names.append(_sn)
            dependent_observations[obs] = src_names
            for src_name in src_names:
                if src_name in observations_dict:
                    source_observations_needed.add(src_name)

    use_sliding_window = has_window_size and len(source_observations_needed) > 0

    def window_call(obs):
        """How a windowed observation is computed from its source's buffer, as ``(call, argument suffix)``: its first pipeline step called on the buffer. A ``callable`` is called with the step's numeric arguments, which the suffix appends to the buffer as ``, name=value``. An ``equation``, the step's own or that of the curated function its ``iri`` names, is rendered inline as the experiment template renders an equation stage (:func:`equation_stage_bindings`), a function of the buffer with no suffix. ``(None, "")`` for an observation with no source observation or no pipeline."""
        obs_def = derived_observations_dict.get(obs) or observations_dict.get(obs)
        src_obs = (dependent_observations.get(obs) or [None])[0]
        if not (src_obs and obs_def and obs_def.pipeline):
            return None, ""
        first_step = obs_def.pipeline[0]
        step_callable = first_step.callable
        step_name = pipeline_step_name(first_step, 0)
        if not step_callable and first_step.equation is not None:
            rhs, expr, params, names = equation_stage_bindings(obs, first_step, [src_obs], lambda value: str(_canonical_observation_ref(value, _all_observations)), user_functions=_user_functions)
            refuse_unbound_equation_names(expr, {src_obs, *names, *params})
            code = jaxcode(rhs, params)
            if names:
                code = f"(lambda {', '.join(names)}: {code})({', '.join(names.values())})"
            return f"(lambda {src_obs}: {code})", ""
        if not step_callable:
            raise ValueError(f"Derived observation '{obs}' is computed over a sliding window, and its first pipeline step {step_name!r} is neither a callable nor an equation, its own or a curated function's named by `iri`, so nothing can be called on the window buffer.")
        if not step_callable.name:
            raise ValueError(f"Derived observation '{obs}' pipeline has callable without name attribute")
        if not step_callable.module:
            raise ValueError(f"Derived observation '{obs}' pipeline callable '{step_callable.name}' missing module - must specify full path")
        keywords = []
        for arg_name, arg in (getattr(first_step, 'arguments', None) or {}).items():
            arg_value = getattr(arg, 'value', None)
            if not arg_name or arg_value is None or str(arg_value) == src_obs:
                continue  # the source observation is the buffer, passed positionally
            if str(arg_value).replace('.', '').replace('-', '').isdigit():
                keywords.append(f", {arg_name}={arg_value}")
        return f"{step_callable.module}.{step_callable.name}", "".join(keywords)

    # Every observation the loop computes over a sliding window, with the buffer it reads and its call.
    window_observations = {}
    if use_sliding_window:
        for _obs in simulated_observations:
            _call, _kwargs = window_call(_obs)
            if _call:
                window_observations[_obs] = (dependent_observations[_obs][0], _call, _kwargs)

    # A registered streaming form replaces the O(window*N^2)/step recompute with an O(N^2)/step incremental reducer; without one the recompute path stands.
    def _pipeline_reducer_ref(dobs_def):
        """(first pipeline step, skip_t, s_var) of a derived obs, else None."""
        pipeline = getattr(dobs_def, 'pipeline', None)
        if not pipeline:
            return None
        step = pipeline[0]
        skip_t, s_var = 0, 0
        for aname, arg in (getattr(step, 'arguments', None) or {}).items():
            val = getattr(arg, 'value', None)
            if val is None:
                continue
            if str(aname) == 'skip_t':
                skip_t = int(val)
            elif str(aname) == 's_var':
                s_var = int(val)
        return (step, skip_t, s_var)

    streaming_map = {}  # derived_obs_name -> {src_obs, spec, skip_t, s_var}
    if use_sliding_window:
        for _dobs_name, _src_list in dependent_observations.items():
            _dobs_def = derived_observations_dict.get(_dobs_name)
            if not _dobs_def or not _src_list:
                continue
            _ref = _pipeline_reducer_ref(_dobs_def)
            if not _ref:
                continue
            _step, _skip_t, _s_var = _ref
            _spec = streaming_recipe(_step, 'window')
            if _spec is not None and _src_list[0] in source_observations_needed:
                streaming_map[_dobs_name] = dict(
                    src_obs=_src_list[0], spec=_spec,
                    skip_t=_skip_t, s_var=_s_var,
                )

    # Sizing the ring at the largest stage window and tracing window_size compiles the scan once across stages, where a varying window would recompile per stage.
    _stage_defs = stage_definitions(algo, hyperparam_dict)
    _stage_windows = [window_size_val if _sd['window_size'] is None else int(_sd['window_size']) for _sd in _stage_defs if 'window_size' in _sd]
    _varying_window = len(set(_stage_windows)) > 1
    _all_specs_maskable = bool(streaming_map) and all(
        getattr(_si['spec'], 'resync_masked', ()) for _si in streaming_map.values())
    use_maxwin = use_sliding_window and _varying_window and _all_specs_maskable
    _accept_maxwin = use_sliding_window and _varying_window  # accept the kwarg whenever the varying-window caller passes it; the M-ring is only emitted when also maskable (use_maxwin), else it is ignored and the contiguous path runs

    # Every line `window_fill: in_stage` renders is behind `clock_on`; an algorithm that declares none renders none of them.
    _clk = stage_clock_settings(algo, simulation_period, use_sliding_window, [algorithms_dict.get(_src) for _, _src, _ in all_update_rules_with_source])
    clock_on = _clk is not None
    windowed_obs = set()
    if clock_on:
        clk_excluded, clk_drops = _clk['excluded'], _clk['drops_handed_in']
        _grew = True
        while _grew:
            _grew = False
            for _o, _srcs in dependent_observations.items():
                if _o not in windowed_obs and any(_s in source_observations_needed or _s in windowed_obs for _s in _srcs):
                    windowed_obs.add(_o)
                    _grew = True
        # A stage that cannot complete its first window is refused here wherever the samples it starts with are known: at a reset, and at the first stage when handed-in samples are dropped. `_v` is the `window_valid` the stage before returns, so this check and the one the stage makes when it runs count the same samples.
        _sched = [(_sd['n_iterations'], _w, _sd['reset_state']) for _sd, _w in zip(_stage_defs, _stage_windows)] or [(n_iterations, window_size_val, False)]
        _c, _v = 0, (0 if clk_drops else None)
        for _k, (_n, _w, _reset) in enumerate(_sched):
            if _reset:
                _c, _v = 0, 0
            if _v is not None:
                _ff = first_full_window(_c, min(_v, _w), _w, clk_excluded)
                if _ff > _n - 1:
                    raise ValueError(f"Algorithm '{algo.name}' declares `window_fill: in_stage` and stage {_k + 1} of {len(_sched)} runs {_n} periods, but its first window of {_w} samples is complete only in period {_ff + 1}; a stage on the clock has to be long enough to complete its first window.")
            _c, _v = _c + _n, _w

    def rule_reads_window(rule):
        """Whether an update rule waits for the first full window on the stage clock: its equation names a windowed observation, or its `requires` lists one."""
        _req = [str(getattr(_r, 'name', _r)) for _r in as_list(getattr(rule, 'requires', None))]
        return bool(referenced(windowed_obs, str(rule.equation.rhs))) or any(_r in windowed_obs for _r in _req)

    def func_reads_window(func_call):
        """Whether an algorithm function is computed from the window, by an argument that names a windowed observation."""
        return bool(referenced(windowed_obs, *map(str, get_func_args(func_call).values())))

    def recorded_mean(obs):
        """The per-iteration record of an observation: its mean, and not a number before the first full window where the observation is computed from the window."""
        return 'jnp.where(_win_full, jnp.mean(%s), jnp.nan)' % obs if obs in windowed_obs else 'jnp.mean(%s)' % obs

    tail_rings = {}  # obs -> the number of simulation periods its mean spans
    for _obs in simulated_observations:
        _od = observations_dict.get(_obs)
        if _od is None or _obs in derived_observations_dict or str(getattr(_od, 'aggregation', None)) != 'mean':
            continue
        _k = obs_tail_periods(_od, simulation_period)
        if _k is not None and monitor_computed(_od):
            raise ValueError(f"Algorithm observation '{_obs}' averages over {_k} simulation periods, but its monitor computes it from one period's window; declare a tail within one simulation period.")
        _src = first_source(_od)
        if _k is None or _src is None:
            continue
        if _src not in var_names:
            raise ValueError(f"Algorithm observation '{_obs}' averages '{_src}' over {_k} simulation periods, but '{_src}' is not a recorded variable: {var_names}. Add it to model.output so the solver records it.")
        tail_rings[_obs] = _k
    if tail_rings and getattr(algo, 'stages', None):
        raise ValueError(f"Algorithm '{algo.name}' runs in stages and its observations {sorted(tail_rings)} average over more than one simulation period; that window does not carry from one stage to the next.")
%>
def run_${algo_name}(
    state: Any,
    model_fn: Callable,
    key: jax.random.PRNGKey,
    n_iterations: int,
% for pname in hyperparam_dict.keys():
    ${pname}: float,
% endfor
% for inp_name in external_inputs:
    ${inp_name}: jnp.ndarray,
% endfor
    post_model_fn: Callable = None,
    post_state: Any = None,
% if reads_analysis:
    network: Any = None,  # what the analyses behind the post-tuning observations are evaluated on
% endif
    run_post_tuning: bool = True,  # set False when called as a nested inner loop
% if wall_time_budget is not None:
    evaluate_on_stop: bool = False,  # evaluate the tuned model when the budget stops this call, as a staged caller asks of every stage
% endif
    raw: bool = False,  # vmap-safe: skip pre_tuning sim, the wall clock and AlgorithmResult wrapping, return a Bunch of raw JAX arrays (for jax.vmap over a subject cohort)
% if sel_on:
    selection: dict = None,  # best-iterate carry from the previous stage; None starts fresh
    restore_best: bool = True,  # restore the best iterate into the returned state; a scope-run caller passes False on every stage but the last
% endif
% if use_sliding_window:
% for src_obs in source_observations_needed:
    ${src_obs}_buffer: jnp.ndarray = None,  # Optional: passed from previous algorithm
% endfor
% endif
% if _accept_maxwin:
    max_window_size: int = None,  # M: fixed ring size (>= every stage's window_size). Set -> masked ring drives the sliding window with a TRACED window_size so the tuning scan compiles ONCE across stages; None (or a non-maskable reducer) -> contiguous per-stage path.
% endif
% if clock_on:
    stage_clock: int = None,  # periods this trajectory has run before this call; None starts the clock here
    window_valid: int = None,  # how many of a handed buffer's newest rows hold samples; None counts every row
% endif
    monitors: dict = None,
    verbose: bool = True,
    print_every: int = None,
    save_every: int = None,
% if use_sliding_window:
    resync_every: int = None,  # streaming-reducer float-drift re-sync period (default = window_size; 0 disables)
% endif
) -> Bunch:
    import copy
    import equinox as eqx

    _raw_model_fn = model_fn  # un-jitted; the tuning core takes it as a STATIC arg (stable identity across stages -> jit caches the scan once)
    model_fn = jax.jit(model_fn)  # tvboptim's solve fn is un-jitted by design (its tests jit it); jit once so warmup/tuning calls fuse+cache instead of eager per-step dispatch
    post_model_fn = None if post_model_fn is None else jax.jit(post_model_fn)  # same: the post-tuning evaluation is the longest solve in a fit, and it arrives un-jitted from prepare()

    def _smart_interval(n):
        """Compute smart interval: 1 for 0-10, 10 for 10-100, 100 for 100-1000, etc."""
        if n <= 10:
            return 1
        return 10 ** (len(str(n)) - 2)

    if print_every is None:
        print_every = _smart_interval(n_iterations)
    if save_every is None:
        save_every = _smart_interval(n_iterations)
    state = jax.tree_util.tree_map(lambda _leaf: _leaf, state)  # fresh container; trace-safe (deepcopy of a jax typed key asserts under trace)
    _algo_t0 = time.perf_counter()

<%
    algo_func_names = [get_func_name(fc) for fc in algo_functions]
%>
    result_history = Bunch(
% for obs in simulated_observations:
        ${obs}=[],
% endfor
% for func_name in algo_func_names:
        ${func_name}=[],
% endfor
% for rule, rule_source, arg_overrides in all_update_rules_with_source:
<%
    target_name = str(rule.target_parameter.name) if hasattr(rule.target_parameter, 'name') else str(rule.target_parameter)
%>
        ${target_name}=[],
% endfor
    )

<%
    # The observations only a monitor computes; the samples of those that are no source observation are collected for the next algorithm, since a source observation's sliding-window buffer already holds its own.
    monitored = [obs for obs in simulated_observations if monitor_computed(observations_dict.get(obs))]
    collectible_observations = [obs for obs in monitored if obs not in source_observations_needed]
%>
% for obs in collectible_observations:
    _${obs}_samples = []
% endfor

    if raw:
        pre_tuning = None  # raw skips the diagnostic pre-sim; the host-side numpy wrap of a traced trajectory is not vmap-safe
    else:
        # The tracing of the per-period simulation is the algorithm's work, which the window fill reuses, so it runs before the pause.
        model_fn.trace(state)
        with _${algo_name}_clock.paused():  # the diagnostic simulation of the stage's starting point, compiled and run, is no part of the algorithm's time
            pre_tuning = jax.block_until_ready(model_fn(state))

    # Monitors of the observations only a monitor computes (created once, reused in loop)
<%
    monitored_observations = [(obs, monitor_class_name(obs)) for obs in monitored]

    # For source observations that need sliding-window buffers, we need their
    # monitors too. EVERY source observation requires a monitor for the warmup
    # loop, whether it is pipeline-based (e.g. a derived FC) or a raw monitor
    # observation (e.g. `bold` from a BOLD monitor, which has no pipeline). The
    # monitor class is the CamelCase of the observation name and is emitted for
    # all observations, so this is gated only by membership in
    # source_observations_needed (already filtered to real observations), not by
    # the presence of a pipeline. (Previously the pipeline gate left raw-source
    # monitors like `_bold_monitor` undefined -> UnboundLocalError.)
    source_monitors = []
    for src_obs in source_observations_needed:
        src_class = monitor_class_name(src_obs)
        source_monitors.append((src_obs, src_class))

    # Note: Derived observations don't have monitor classes - they're computed from other observations
    # So we don't need dependent_monitors anymore
    _all_monitors = [o for o, _c in monitored_observations] + [
        s for s, _c in source_monitors if s not in [o[0] for o in monitored_observations]]
    # Monitors that read history from before the window they are handed (`memory_monitors`, filled where the observation template emits each class), so a monitor passed in for one is held to carrying it too.
    _memory_monitors = [o for o in _all_monitors if o in memory_monitors]
%>
    if monitors is None:
        monitors = {}
% if use_sliding_window or _all_monitors:
    n_nodes = state.dynamics.${list(model.state_variables.keys())[0] if model.state_variables else 'S_e'}.shape[0] if hasattr(state.dynamics, '${list(model.state_variables.keys())[0] if model.state_variables else 'S_e'}') else N_NODES
% endif
% for obs, obs_class in monitored_observations:
    _${obs}_monitor = monitors.get('${obs}') if monitors.get('${obs}') is not None else ${obs_class}()
% endfor
% for src_obs, src_class in source_monitors:
% if src_obs not in [o[0] for o in monitored_observations]:
    _${src_obs}_monitor = monitors.get('${src_obs}') if monitors.get('${src_obs}') is not None else ${src_class}()
% endif
% endfor
% if _all_monitors:
    # Every window here is one iteration long and brings no settle, so a monitor with memory opens on its cold start once and carries its history from then on, and one that cannot carry it is refused rather than left to open every window empty. Seeded before the scan, because the carry it lives in cannot change shape inside one.
% for _mon_obs in _memory_monitors:
    if not all(hasattr(_${_mon_obs}_monitor, _method) for _method in ('open_warmup', 'carry_warmup', 'cold')):
        raise TypeError(
            "observation '${_mon_obs}' reads history from before the window it is handed, and its monitor "
            f"{type(_${_mon_obs}_monitor).__name__} cannot carry it (it needs open_warmup, carry_warmup and cold), so every window "
            "of this loop would open on an empty history, or a reset stage on a warm one. Pass a monitor that carries its warm-up, or declare `warmup` on the observation's class_reference so that the generated one does."
        )
    if _${_mon_obs}_monitor._warmup is None:
        _${_mon_obs}_monitor = _${_mon_obs}_monitor.open_warmup(n_nodes)
% endfor
% endif

% if use_sliding_window:
% if use_maxwin:
    _M = int(max_window_size) if max_window_size is not None else int(window_size)  # physical ring size (== window_size on the contiguous path)
% endif

% if clock_on:
    # The fill is part of the stage: no period runs ahead of the scan, the ring opens on what was handed in, and the scan counts which of its samples a window may hold.
    _clock0 = 0 if stage_clock is None else int(stage_clock)
    _valid0 = int(window_size)
% for src_obs in source_observations_needed:
    _${src_obs}_buffer = jnp.zeros((${'_M' if use_maxwin else 'int(window_size)'}, 1, n_nodes))
    _${src_obs}_held = 0
% if clk_drops:
    if ${src_obs}_buffer is not None and stage_clock is not None:  # samples from before the clock started are kept out with `window_start`
% else:
    if ${src_obs}_buffer is not None:
% endif
        _passed_buffer = ${src_obs}_buffer
        _${src_obs}_held = min(int(_passed_buffer.shape[0]), int(window_size))
        if window_valid is not None:
            _${src_obs}_held = min(_${src_obs}_held, int(window_valid))
    if _${src_obs}_held:
        ${handed_rows_copy(src_obs, '_%s_held' % src_obs)}
    _valid0 = min(_valid0, _${src_obs}_held)
% endfor
    _first_full = first_full_window(_clock0, _valid0, int(window_size), ${clk_excluded})
    if _first_full > int(n_iterations) - 1:
        raise ValueError(f"${algo_name} runs {int(n_iterations)} periods on the stage clock (at period {_clock0} of its trajectory, {_valid0} samples in hand), but its first window of {int(window_size)} samples is complete only in period {_first_full + 1} of the stage; a stage under `window_fill: in_stage` has to be long enough to complete its first window.")
    if verbose:
        logger.info(f"  Stage clock at period {_clock0}: {_valid0} of {int(window_size)} window samples in hand, first full window in period {_first_full + 1} of {int(n_iterations)}")
% else:
% for src_obs in source_observations_needed:
    # Warmup fill as an inner lax.scan (functional; vmap-safe; == the host for-loop).
    def _warmup_step_${src_obs}(_wc, _):
        state, key, _buf, _mon = _wc
        key, subkey = jax.random.split(key)
        _wr = model_fn(state)
        state = eqx.tree_at(lambda s: s.initial_state.dynamics, state, _wr.data[-1][:${len(state_names)}])
        state = _carry_delay_history(state, _wr)  # the next TR's delay lines continue from this one's
        if getattr(state, 'noise', None) is not None and getattr(state.noise, 'key', None) is not None:
            state = eqx.tree_at(lambda s: s.noise.key, state, subkey)
        elif hasattr(state, '_internal') and getattr(state._internal, 'noise_samples', None) is not None:
            state = eqx.tree_at(lambda s: s._internal.noise_samples, state,
                                jax.random.normal(key=subkey, shape=state._internal.noise_samples.shape))
        _wd = _mon(_wr)
        _wd = _wd.data if hasattr(_wd, 'data') else _wd
        _buf = jnp.roll(_buf, -1, axis=0)
        if _wd.ndim == 2:
            _buf = _buf.at[-1, 0, :].set(_wd[0, :])
        elif _wd.ndim == 3:
            _buf = _buf.at[-1, :, :].set(_wd[0, :, :])
        else:
            _buf = _buf.at[-1, 0, :].set(_wd)
% if src_obs in _memory_monitors:
        _mon = _mon.carry_warmup(_wr)
% endif
        return (state, key, _buf, _mon), None

    def _run_warmup_${src_obs}(state, key, _buf, _mon, _nsteps):
        if _nsteps <= 0:
            return state, key, _buf, _mon
        (state, key, _buf, _mon), _ = jax.lax.scan(
            _warmup_step_${src_obs}, (state, key, _buf, _mon), None, length=_nsteps)
        return state, key, _buf, _mon

% if use_maxwin:
    # The last window_size slots hold what the contiguous path holds, so the trajectory is identical; leading slots sit outside the window and stay zero.
    _${src_obs}_buffer = jnp.zeros((_M, 1, n_nodes))
    if ${src_obs}_buffer is not None:
        _passed_buffer = ${src_obs}_buffer
        _passed_len = _passed_buffer.shape[0]
        _take = min(int(_passed_len), int(window_size))
        ${handed_rows_copy(src_obs, '_take')}
        _remaining = int(window_size) - _take
        if verbose:
            logger.info(f"  Carried last {_take} ${src_obs} samples into ring (M={_M}); warmup remaining {_remaining}...")
        state, key, _${src_obs}_buffer, _${src_obs}_monitor = _run_warmup_${src_obs}(
            state, key, _${src_obs}_buffer, _${src_obs}_monitor, _remaining)
    else:
        if verbose:
            logger.info(f"  Warmup: filling last {int(window_size)} of ${src_obs} ring (M={_M})...")
        state, key, _${src_obs}_buffer, _${src_obs}_monitor = _run_warmup_${src_obs}(
            state, key, _${src_obs}_buffer, _${src_obs}_monitor, int(window_size))
% else:
    if ${src_obs}_buffer is not None:
        _passed_buffer = ${src_obs}_buffer
        _passed_len = _passed_buffer.shape[0]

        if _passed_len >= int(window_size):
            if _passed_buffer.ndim == 2:
                _${src_obs}_buffer = _passed_buffer[-int(window_size):].reshape((int(window_size), 1, n_nodes))
            elif _passed_buffer.ndim == 3:
                _${src_obs}_buffer = _passed_buffer[-int(window_size):]
            else:
                _${src_obs}_buffer = _passed_buffer[-int(window_size):].reshape((int(window_size), 1, n_nodes))
            _buffer_idx = int(window_size)
            if verbose:
                logger.info(f"  Using passed ${src_obs} buffer ({_passed_len} samples, using last {int(window_size)})")
        else:
            _${src_obs}_buffer = jnp.zeros((int(window_size), 1, n_nodes))
            if _passed_buffer.ndim == 2:
                for _pi in range(_passed_len):
                    _${src_obs}_buffer = _${src_obs}_buffer.at[int(window_size) - _passed_len + _pi, 0, :].set(_passed_buffer[_pi, :])
            elif _passed_buffer.ndim == 3:
                _${src_obs}_buffer = _${src_obs}_buffer.at[-_passed_len:, :, :].set(_passed_buffer)
            else:
                for _pi in range(_passed_len):
                    _${src_obs}_buffer = _${src_obs}_buffer.at[int(window_size) - _passed_len + _pi, 0, :].set(_passed_buffer[_pi])
            _buffer_idx = _passed_len
            if verbose:
                logger.info(f"  Passed ${src_obs} buffer too small ({_passed_len} < {int(window_size)}), running warmup for remaining {int(window_size) - _passed_len} samples...")
            state, key, _${src_obs}_buffer, _${src_obs}_monitor = _run_warmup_${src_obs}(
                state, key, _${src_obs}_buffer, _${src_obs}_monitor, int(window_size) - _passed_len)
            _buffer_idx = int(window_size)
            if verbose:
                logger.info(f"  Warmup complete. Buffer filled with {_buffer_idx} samples.")
    else:
        # No buffer passed - run warmup phase
        _${src_obs}_buffer = jnp.zeros((int(window_size), 1, n_nodes))
        _buffer_idx = 0

        if verbose:
            logger.info(f"  Warmup: filling ${src_obs} buffer with {int(window_size)} samples...")

        state, key, _${src_obs}_buffer, _${src_obs}_monitor = _run_warmup_${src_obs}(
            state, key, _${src_obs}_buffer, _${src_obs}_monitor, int(window_size))
        _buffer_idx = int(window_size)
        if verbose:
            logger.info(f"  Warmup complete. Buffer filled with {_buffer_idx} samples.")
% endif
% endfor
% endif
% endif

    # Routed through the module-level jitted core, so a multi-stage schedule reuses one compiled scan.
    _rec_positions = [_ri for _ri in range(n_iterations) if (_ri + 1) % save_every == 0 or _ri == 0]
    _rec_idx = jnp.asarray(_rec_positions)  # record positions for the post-scan result_history rebuild
% if streaming_map:
    _resync_period = jnp.asarray(int(window_size) if resync_every is None else int(resync_every), jnp.int32)
% endif
% if use_maxwin:
    _ws0 = jnp.asarray(int(window_size), jnp.int32)
    _use_ring = max_window_size is not None
% endif
% if sel_on:
% if sel_per_stage:
    # Every stage ranks its own iterations: the comparison restarts here, the earlier stages' records ride along, and the offset keeps the recorded index global.
    _sel_stages = [] if selection is None else list(selection['stages'])
    _sel_offset0 = jnp.asarray(0) if selection is None else selection['offset']
    selection = None
% endif
    if selection is None:
        # Seeded from the entry state so the carry has its shapes; iteration -1 means nothing eligible has been seen yet.
        selection = {
            'value': jnp.asarray(${sel_init}, dtype=jnp.result_type(float)),
            'iteration': jnp.asarray(-1),
            'offset': ${'_sel_offset0' if sel_per_stage else 'jnp.asarray(0)'},
            'ic': state.initial_state,
% for _tn, _path in sel_targets:
            'p__${_tn}': state.${_path},
% endfor
        }
% endif
    def _canon(_x):
        # Stripping weak_type lets a fresh first stage and the scan's own outputs share one jit specialization.
        _a = _x if hasattr(_x, "dtype") else jnp.asarray(_x)
        if jax.dtypes.issubdtype(_a.dtype, jax.dtypes.prng_key):
            return _a
        return jax.lax.convert_element_type(_a, _a.dtype)
    _canon_tree = lambda _t: jax.tree_util.tree_map(_canon, _t)
    _ls_final, _ys_all = _${algo_name}_tuning_core(
        _canon_tree(state),
        _canon_tree(key),
% for src_obs in source_observations_needed:
        _canon_tree(_${src_obs}_buffer),
% endfor
% for obs, obs_class in monitored_observations:
        _canon_tree(_${obs}_monitor),
% endfor
% for src_obs, src_class in source_monitors:
% if src_obs not in [o[0] for o in monitored_observations]:
        _canon_tree(_${src_obs}_monitor),
% endif
% endfor
% for pname in hyperparam_dict.keys():
% if pname != 'window_size':
        _canon_tree(${pname}),
% endif
% endfor
% for inp_name in external_inputs:
        _canon_tree(${inp_name}),
% endfor
% if streaming_map:
        _canon_tree(_resync_period),
% endif
% if use_maxwin:
        _canon_tree(_ws0),
% endif
% if clock_on:
        _canon_tree(jnp.asarray(_clock0, jnp.int32)),
        _canon_tree(jnp.asarray(_valid0, jnp.int32)),
% endif
% if sel_on:
        _canon_tree(selection),
% endif
        model_fn=_raw_model_fn,
        n_iterations=n_iterations,
        print_every=print_every,
        save_every=save_every,
        timed=not raw,
        verbose=verbose,
% if use_maxwin:
        use_ring=_use_ring,
% endif
    )
    state = _ls_final['state']
% if wall_time_budget is not None:
    _halted_at = int(_ls_final['_halted_at'])
    _stopped_at = _halted_at if _halted_at >= 0 else None  # the recorded iteration the budget halted the loop at
% endif
% if sel_on:
    _selection = dict(_ls_final['sel'])
    _selection['offset'] = _selection['offset'] + n_iterations  # the next stage's iterations count on from here
% if sel_per_stage:
    _sel_stages.append((_selection['iteration'], _selection['value']))
    _selection['stages'] = tuple(_sel_stages)
    _selected_iteration = jnp.stack([_it for _it, _v in _sel_stages])
    _selected_value = jnp.stack([_v for _it, _v in _sel_stages])
% else:
    _selected_iteration = _selection['iteration']
    _selected_value = _selection['value']
% endif
    if restore_best${' or _stopped_at is not None' if wall_time_budget is not None else ''}:
        # The best iterate replaces the final one${', after the last stage or the stage the budget stopped' if wall_time_budget is not None else ''}; -1 (no eligible iteration) keeps the final iterate.
        _sel_hit = _selection['iteration'] >= 0
% for _tn, _path in sel_targets:
        state = eqx.tree_at(lambda s: s.${_path}, state, jnp.where(_sel_hit, _selection['p__${_tn}'], state.${_path}))
% endfor
        state = eqx.tree_at(lambda s: s.initial_state, state,
                            jax.tree_util.tree_map(lambda _b, _f: jnp.where(_sel_hit, _b, _f), _selection['ic'], state.initial_state))
        if verbose:
            logger.info(f"  ${algo_name}: restored iteration {int(_selection['iteration'])} (${sel_criterion}={float(_selection['value']):.6g}) as the tuned state" if int(_selection['iteration']) >= 0 else "  ${algo_name}: no iteration was eligible for selection, kept the final iterate")
% endif
    # Tuning ends here; the scan dispatches asynchronously, so its output must land before the split from the full-duration eval below is honest.
    if verbose:
        jax.block_until_ready(state)
    _tune_t1 = time.perf_counter()
% for src_obs in source_observations_needed:
% if use_maxwin:
    # Return the M-ring's last window_size rows, so a next-stage call carries what the contiguous path does.
    _${src_obs}_buffer = _ls_final['${src_obs}__buf'][-int(window_size):] if max_window_size is not None else _ls_final['${src_obs}__buf']
% else:
    _${src_obs}_buffer = _ls_final['${src_obs}__buf']
% endif
% endfor
% for obs, obs_class in monitored_observations:
    _${obs}_monitor = _ls_final['${obs}__mon']
% endfor
% for src_obs, src_class in source_monitors:
% if src_obs not in [o[0] for o in monitored_observations]:
    _${src_obs}_monitor = _ls_final['${src_obs}__mon']
% endif
% endfor
    # Rebuild result_history: scalars subsampled at record positions; param snapshots from the carried buffers.
    result_history = Bunch(
% for _k, obs in enumerate(simulated_observations):
        ${obs}=_ys_all[${_k}][_rec_idx],
% endfor
<% _nso = len(simulated_observations) %>
% for _j, func_call in enumerate(algo_functions):
        ${get_func_name(func_call)}=_ys_all[${_nso + _j}][_rec_idx],
% endfor
% for rule, rule_source, arg_overrides in all_update_rules_with_source:
<% _tn = str(rule.target_parameter.name) if hasattr(rule.target_parameter, 'name') else str(rule.target_parameter) %>
        ${_tn}=_ls_final['${_tn}__rec'],
% endfor
    )
% if keeps_iterations:
    _iterations = np.asarray(_rec_positions)  # the iteration each record was taken at, counted within this call
% endif
    if not raw:
        result_history['wall_time'] = _ys_all[-1][_rec_idx]
% if wall_time_budget is not None:
    # The budget halts the loop at a recorded iteration; the history and the collected samples end with it.
    if _stopped_at is not None:
        _n_kept = sum(_p <= _stopped_at for _p in _rec_positions)
        result_history = Bunch({_k: _v[:_n_kept] for _k, _v in result_history.items()})
% if keeps_iterations:
        _iterations = _iterations[:_n_kept]
% endif
        if verbose:
            logger.info(f"  ${algo_name}: wall-time budget of ${wall_time_budget} s used up at iteration {_stopped_at}")
% endif

    # The evaluation is the experiment at the tuned values: post_state opens at the experiment's own opening and post_model_fn runs any declared settle under them, where the loop's last mid-trajectory state lands a different attractor in a multistable model.
    if run_post_tuning${' or (evaluate_on_stop and _stopped_at is not None)' if wall_time_budget is not None else ''}:
% if _pp_names:
        # ${', '.join(_pp_names)} fold into the integrator carry, so ${', '.join(_pp_deliverables)} come from the streamed value alone and no fit-scale trajectory is materialised.
        if post_model_fn is not None and post_state is not None:
            import copy
            _post_state = copy.deepcopy(post_state)
            _post_state.dynamics = state.dynamics
            _post_state.coupling = state.coupling
            _streamed = post_model_fn(_post_state)
            _stream_vals = {_n: _v for _n, _v in zip(
                ${repr(_pp_names)}, _streamed if isinstance(_streamed, (tuple, list)) else (_streamed,))}
            post_tuning = None
            post_tuning_observations = compute_all_observations(
                None, ${'_post_state, network=network' if reads_analysis else 'state'},
                only=${set_literal(list(_pp_names) + list(_pp_deliverables))}, precomputed=_stream_vals,
% if external_inputs:
                network_obs={${', '.join("'%s': %s" % (n, n) for n in external_inputs)}},
% endif
            )
        else:
            post_tuning = None
            post_tuning_observations = None
% else:
        if post_model_fn is not None and post_state is not None:
            import copy
            _post_state = copy.deepcopy(post_state)
            _post_state.dynamics = state.dynamics
            _post_state.coupling = state.coupling
% if own_settle:
            post_tuning, _post_settle = post_model_fn(_post_state)   # the window and the settle behind it, which a kernel observation warms on as in a bare run
        else:
            post_tuning, _post_settle = model_fn(state), None
% else:
            post_tuning = post_model_fn(_post_state)
        else:
            post_tuning = model_fn(state)
% endif

% if external_inputs:
        # Scores against this call's `${', '.join(external_inputs)}`, since the module-level default would score a per-subject run against the wrong target.
        post_tuning_observations = compute_all_observations(
            post_tuning, ${_evaluated},
            network_obs={${', '.join("'%s': %s" % (n, n) for n in external_inputs)}}${', settle=_post_settle' if own_settle else ''}${', network=network' if reads_analysis else ''})
% else:
        post_tuning_observations = compute_all_observations(post_tuning, ${_evaluated}${', settle=_post_settle' if own_settle else ''}${', network=network' if reads_analysis else ''})
% endif
% endif
    else:
        post_tuning = None
        post_tuning_observations = None

    # result_history is already stacked arrays (scan ys + carried buffers); no list->array rebuild here keeps run_${algo_name} vmap-traceable for subject-batching.

    # Convert collected observation samples to arrays (for passing to next algorithm)
<%
    _nso_c = len(simulated_observations)
    _nf_c = len(algo_functions)
%>
% for _ci, obs in enumerate(collectible_observations):
    # Collectible samples were emitted as scan ys (index after obs-means + functions).
    _${obs}_buffer_out = _ys_all[${_nso_c + _nf_c + _ci}]${'' if wall_time_budget is None else '[:_stopped_at + 1] if _stopped_at is not None else _ys_all[%d]' % (_nso_c + _nf_c + _ci)}
% endfor

    # Collect monitors for passing to next algorithm (hemodynamic continuity)
    _monitors_out = {}
% for obs, obs_class in monitored_observations:
    _monitors_out['${obs}'] = _${obs}_monitor
% endfor
% for src_obs, src_class in source_monitors:
% if src_obs not in [o[0] for o in monitored_observations]:
    _monitors_out['${src_obs}'] = _${src_obs}_monitor
% endif
% endfor

    if verbose:
        logger.info(f"${algo_name} complete! (tuning {_tune_t1 - _algo_t0:.1f}s, {n_iterations} iters; post-tuning eval {time.perf_counter() - _tune_t1:.1f}s)")

    if raw:
        # vmap-safe cohort return: pure jnp arrays only; no AlgorithmResult/DataArray wrapping (host-side numpy conversion breaks under jax.vmap). Wrap per-subject host-side after the vmap.
        return Bunch(
            state=state,
            history=result_history,
            post_tuning_observations=post_tuning_observations,
            monitors=_monitors_out,
% if wall_time_budget is not None:
            stopped_at=_stopped_at,
% endif
% if sel_on:
            selection=_selection,
            selected_iteration=_selected_iteration,
            selected_value=_selected_value,
% endif
% for obs in collectible_observations:
            ${obs}_buffer=_${obs}_buffer_out,
% endfor
% if use_sliding_window:
% for src_obs in source_observations_needed:
            ${src_obs}_buffer=_${src_obs}_buffer,
% endfor
% endif
% if clock_on:
            stage_clock=_clock0 + int(n_iterations),
            window_valid=int(window_size),
% endif
        )

    # An update rule with no restoring force can drive estimates non-finite, and returning them would write a NaN result as a "successful" run.
% if all_update_rules_with_source:
    _nonfinite_estimates = [
        _nm for _nm, _arr in (
% for rule, rule_source, arg_overrides in all_update_rules_with_source:
<%
    _tn = str(rule.target_parameter.name) if hasattr(rule.target_parameter, 'name') else str(rule.target_parameter)
    _gk = coupling_param_to_key.get(_tn, None)
    _gsrc = ('state.coupling.%s.%s' % (_gk, _tn)) if _gk is not None else ('state.dynamics.%s' % _tn)
%>
            ('${_tn}', ${_gsrc}),
% endfor
        )
        if not bool(jnp.all(jnp.isfinite(jnp.asarray(_arr))))
    ]
    if _nonfinite_estimates:
        raise RuntimeError(
            "${algo_name} tuning diverged: non-finite estimate(s) "
            f"{_nonfinite_estimates}. The update rule has no restoring force, so "
            "online every-TR updates over a long/hot schedule let parameters run "
            "away — reduce eta or n_iterations (or batch weight updates). Failing "
            "loud so a NaN fit is not recorded as a successful result."
        )
% endif

    # Build hyperparameters Bunch for AlgorithmResult
    _hyperparams = Bunch(
% for pname, pval in hyperparam_dict.items():
        ${pname}=${pval},
% endfor
    )

% if window_observations:
    # Each windowed observation over the window the last iteration read: whole, where the history keeps one mean per record.
    _last_window = Bunch(
% for _wobs, (_wsrc, _wcall, _wkwargs) in window_observations.items():
        ${_wobs}=${_wcall}(_${_wsrc}_buffer${_wkwargs}),
% endfor
    )
% endif
    return AlgorithmResult(
        name='${algo_name}',
        state=state,
        history=result_history,
        pre_tuning=pre_tuning,
        post_tuning=post_tuning,
        post_tuning_observations=post_tuning_observations,
        n_iterations=n_iterations,
        hyperparameters=_hyperparams,
        state_names=${state_names},
        # Additional fields for algorithm chaining
        monitors=_monitors_out,
% if keeps_iterations:
        iterations=_iterations,
% endif
% if wall_time_budget is not None:
        stopped_at=_stopped_at,
% endif
% if window_observations:
        last_window=_last_window,
% endif
% if sel_on:
        selection=_selection,
        selected_iteration=_selected_iteration,
        selected_value=_selected_value,
% endif
% for obs in collectible_observations:
        ${obs}_buffer=_${obs}_buffer_out,
% endfor
% if use_sliding_window:
% for src_obs in source_observations_needed:
        ${src_obs}_buffer=_${src_obs}_buffer,
% endfor
% endif
% if clock_on:
        # Where a stage that continues this trajectory picks the clock up, and how many rows of the buffer it is handed hold samples: a full window, which every clocked stage ends on.
        stage_clock=_clock0 + int(n_iterations),
        window_valid=int(window_size),
% endif
    )


_${algo_name}_clock = WallClock()  # started by the run before the algorithm's first stage


<%
    _core_statics = ["model_fn", "n_iterations", "print_every", "save_every", "timed", "verbose"]
    if use_maxwin:
        _core_statics.append("use_ring")
    _core_static_tuple = ", ".join("'%s'" % _s for _s in _core_statics)
%>
def _${algo_name}_tuning_core_impl(
    state,
    key,
% for src_obs in source_observations_needed:
    _${src_obs}_buffer,
% endfor
% for obs, obs_class in monitored_observations:
    _${obs}_monitor,
% endfor
% for src_obs, src_class in source_monitors:
% if src_obs not in [o[0] for o in monitored_observations]:
    _${src_obs}_monitor,
% endif
% endfor
% for pname in hyperparam_dict.keys():
% if pname != 'window_size':
    ${pname},
% endif
% endfor
% for inp_name in external_inputs:
    ${inp_name},
% endfor
% if streaming_map:
    _resync_period,
% endif
% if use_maxwin:
    ws0,
% endif
% if clock_on:
    clock0,
    valid0,
% endif
% if sel_on:
    _sel_in,
% endif
    model_fn,
    n_iterations,
    print_every,
    save_every,
    timed,
    verbose,
% if use_maxwin:
    use_ring,
% endif
):
    """Compile-once tuning core: the tuning `lax.scan` under a STABLE module-level
    `jax.jit` so a multi-stage schedule (varying eta / window / resync) reuses ONE
    compiled scan across stages instead of recompiling per stage. Per-stage-varying
    scalars enter TRACED (eta, resync period, ring window ws0); model_fn is a STATIC
    arg with stable identity so the jit cache keys the same across stages."""
    import equinox as eqx
    # Update rule functions
% for rule_idx, (rule, rule_source, arg_overrides) in enumerate(all_update_rules_with_source):
<%
    rule_name = safe_name(rule.name)
    target_name = str(rule.target_parameter.name if hasattr(rule.target_parameter, 'name') else rule.target_parameter)
    rule_rhs = rule.equation.rhs
    is_from_included = rule_source != str(algo.name)
    source_algo = algorithms_dict.get(rule_source)
    source_hyperparam_dict = get_hyperparam_dict(source_algo) if source_algo else {}
    effective_hyperparams = {**source_hyperparam_dict, **arg_overrides}
    rule_params_dict = {}
    for pname, pval in effective_hyperparams.items():
        if pname in rule_rhs:
            rule_params_dict[pname] = pval
    eta_param_names = [p for p in rule_params_dict.keys() if p.lower() in ['eta', 'learning_rate', 'lr']]
    has_eta_param = len(eta_param_names) > 0
    eta_param_name = eta_param_names[0] if has_eta_param else None
    bounds = rule.bounds
    has_bounds = bounds is not None
    lo_bound = bounds.lo if has_bounds else None
    hi_bound = bounds.hi if has_bounds else None
    rule_state = rule_state_params(rule_rhs, target_name, observations, rule_params_dict)
    all_known_symbols = [target_name] + list(observations) + list(rule_params_dict.keys()) + rule_state
    rule_has_warmup = getattr(rule, 'warmup', False)
    needs_warmup = rule_has_warmup and has_eta_param
    if needs_warmup:
        all_known_symbols.append('eta_scale')
%>
    def ${rule_name}(${target_name}, ${', '.join(observations)}${', ' + ', '.join(rule_params_dict.keys()) if rule_params_dict else ''}${', ' + ', '.join(rule_state) if rule_state else ''}${',' if needs_warmup else ''} ${'eta_scale=1.0' if needs_warmup else ''}):
% if needs_warmup:
        _eta = ${eta_param_name} * eta_scale
% for pn in rule_params_dict.keys():
% if pn == eta_param_name:
        ${pn} = _eta
% endif
% endfor
% endif
        updated = ${jaxcode(rule_rhs, all_known_symbols)}
% if has_bounds and (lo_bound is not None or hi_bound is not None):
        return jnp.clip(updated, ${lo_bound if lo_bound is not None else 'None'}, ${hi_bound if hi_bound is not None else 'None'})
% else:
        return updated
% endif
% endfor
% if streaming_map:
<%
    from tvbo.codegen.reducers import resolve_streaming_reducer
    # One recipe for every wired reducer: the scaffolding below emits the resolved state for any spec, with no use case baked in.
    _r = resolve_streaming_reducer(next(iter(streaming_map.values()))['spec'], 'jax')
    _acc = ', '.join(_r['state'])
%>
    # The scaffolding is backend-shaped and the accumulator math is the resolved spec: resync rebuilds from the window, add and evict fold one sample, emit reads out.
    from types import SimpleNamespace as _StreamReducer
    def _make_windowed_reducer(s_var=0, skip_t=0):
        def _samp(x):
            return x if x.ndim == 1 else x[s_var, :]
        def add(acc, x_new):
            ${_acc} = acc
            v = _samp(x_new)
% for _lhs, _rhs in _r['add']:
            ${_lhs} = ${_rhs}
% endfor
            return (${_acc})
        def evict(acc, x_old):
            ${_acc} = acc
            v = _samp(x_old)
% for _lhs, _rhs in _r['evict']:
            ${_lhs} = ${_rhs}
% endfor
            return (${_acc})
        def emit(acc):
            ${_acc} = acc
            return ${_r['emit']}
        def resync(buffer):
            b = buffer[skip_t:]
            x = b[:, s_var, :] if b.ndim == 3 else b
% for _lhs, _rhs in _r['resync']:
            ${_lhs} = ${_rhs}
% endfor
            return (${_acc})
% if use_maxwin:
        def resync_masked(buffer, ws):
            # Equals resync(buffer[-ws:]) with `ws` traced, so the scan compiles once across stage window sizes.
            _MM = buffer.shape[0]
            x = buffer[:, s_var, :] if buffer.ndim == 3 else buffer
            L = jnp.asarray(ws, jnp.int32) - skip_t
            m = (jnp.arange(_MM) >= (_MM - L)).astype(x.dtype).reshape((_MM, 1))
% for _lhs, _rhs in _r['resync_masked']:
            ${_lhs} = ${_rhs}
% endfor
            return (${_acc})
        return _StreamReducer(add=add, evict=evict, emit=emit, resync=resync, resync_masked=resync_masked)
% else:
        return _StreamReducer(add=add, evict=evict, emit=emit, resync=resync)
% endif
% endif
% for dobs_name, sinfo in streaming_map.items():
    # Built exactly from the ring buffer and re-synced every _${dobs_name}_resync_every steps to reset float drift.
    _${dobs_name}_reducer = _make_windowed_reducer(s_var=${sinfo['s_var']}, skip_t=${sinfo['skip_t']})
    _${dobs_name}_resync_every = _resync_period  # traced period -> tuning scan compiles once across stage window sizes
% if use_maxwin:
    _${dobs_name}_acc = (
        _${dobs_name}_reducer.resync_masked(_${sinfo['src_obs']}_buffer, ws0)
        if use_ring
        else _${dobs_name}_reducer.resync(_${sinfo['src_obs']}_buffer))
% else:
    _${dobs_name}_acc = _${dobs_name}_reducer.resync(_${sinfo['src_obs']}_buffer)
% endif
% endfor

    if verbose:
        logger.info(f"Running ${algo_name} algorithm for {n_iterations} iterations...")

% if nested_includes:
    raise NotImplementedError(
        "scan-based tuning does not yet support nested-mode algorithm includes "
        "(scan-in-scan needs an inner pure core); use mode: combined (the shipped path)."
    )
% endif
    # Functional lax.scan tuning loop, byte-identical to the host for-loop (mutations -> eqx.tree_at; record positions == host `(i+1)%save_every==0 or i==0`).
    _rec_positions = [_ri for _ri in range(n_iterations) if (_ri + 1) % save_every == 0 or _ri == 0]
    _rec_idx = jnp.asarray(_rec_positions)
    _n_records = len(_rec_positions)
    _wall_dtype = jnp.result_type(float)
    _no_wall = jnp.asarray(jnp.nan, _wall_dtype)
% for rule, rule_source, arg_overrides in all_update_rules_with_source:
<%
    _tn = str(rule.target_parameter.name) if hasattr(rule.target_parameter, 'name') else str(rule.target_parameter)
    _ck = coupling_param_to_key.get(_tn, None)
    _src = ('state.coupling.%s.%s' % (_ck, _tn)) if _ck is not None else ('state.dynamics.%s' % _tn)
%>
    _rec_${_tn}_buf0 = jnp.zeros((_n_records,) + tuple(jnp.shape(${_src})), dtype=jnp.asarray(${_src}).dtype)
% endfor

    def _tuning_step(_ls, _i):
        state = _ls['state']
        key = _ls['key']
% for src_obs in source_observations_needed:
        _${src_obs}_buffer = _ls['${src_obs}__buf']
% endfor
% for dobs_name in streaming_map.keys():
        _${dobs_name}_acc = _ls['${dobs_name}__acc']
% endfor
% for obs, obs_class in monitored_observations:
        _${obs}_monitor = _ls['${obs}__mon']
% endfor
% for src_obs, src_class in source_monitors:
% if src_obs not in [o[0] for o in monitored_observations]:
        _${src_obs}_monitor = _ls['${src_obs}__mon']
% endif
% endfor
% for rule, rule_source, arg_overrides in all_update_rules_with_source:
<% _tn = str(rule.target_parameter.name) if hasattr(rule.target_parameter, 'name') else str(rule.target_parameter) %>
        _rec_${_tn}_buf = _ls['${_tn}__rec']
% endfor
        _wptr = _ls['wptr']
% if clock_on:
        _clock = _ls['clock']  # periods this trajectory ran before this one
        _nvalid = _ls['nvalid']  # how many of the ring's newest samples a window may hold
% endif
% for _tobs in tail_rings:
        _${_tobs}_ring = _ls['${_tobs}__ring']
        _${_tobs}_nfill = _ls['${_tobs}__nfill']
% endfor
% if use_maxwin:
        _ws = _ls['ws']  # traced window length (masked ring); unused on the contiguous (use_ring=False) path
% endif
% if sel_on:
        _sel = _ls['sel']
% endif
        key, subkey = jax.random.split(key)
% for ni in nested_includes:
        # [NESTED INNER LOOP] Re-converge '${ni['name']}' before the outer update.
        # The outer update rule's validity depends on '${ni['name']}'s invariant
        # (e.g. FIC holding the E-I working point), which the previous outer step
        # perturbed. Running its own run_${ni['name']}() to (near-)convergence each
        # outer iteration re-settles that invariant. run_post_tuning=False skips the
        # inner post-tuning simulation (we only need the converged state).
        key, subkey = jax.random.split(key)
        state = run_${ni['name']}(
            state, model_fn, subkey, ${ni['inner_iterations']},
% for hv in ni['hyperparam_values']:
            ${hv},
% endfor
% for ext in ni['external_inputs']:
            ${ext},
% endfor
            run_post_tuning=False, verbose=False,
        ).state
% endfor
        result = model_fn(state)
        state = eqx.tree_at(lambda s: s.initial_state.dynamics, state, result.data[-1][:${len(state_names)}])
        state = _carry_delay_history(state, result)  # the next TR's delay lines continue from this one's
        if getattr(state, 'noise', None) is not None and getattr(state.noise, 'key', None) is not None:
            state = eqx.tree_at(lambda s: s.noise.key, state, subkey)
        elif hasattr(state, '_internal') and getattr(state._internal, 'noise_samples', None) is not None:
            state = eqx.tree_at(lambda s: s._internal.noise_samples, state,
                                jax.random.normal(key=subkey, shape=state._internal.noise_samples.shape))

% if use_sliding_window:
% for src_obs in source_observations_needed:
<%
    src_obs_class = monitor_class_name(src_obs)
%>
        _${src_obs}_sample = _${src_obs}_monitor(result)
        _${src_obs}_sample_data = _${src_obs}_sample.data if hasattr(_${src_obs}_sample, 'data') else _${src_obs}_sample
<%
    _stream_for_src = [(d, si) for d, si in streaming_map.items() if si['src_obs'] == src_obs]
%>
% for dobs_name, sinfo in _stream_for_src:
        # Read pre-roll, as the sample falls out when the window slides.
% if use_maxwin:
        if use_ring:
            _${dobs_name}_evict = _${src_obs}_buffer[_${src_obs}_buffer.shape[0] - (_ws - ${sinfo['skip_t']}), ${sinfo['s_var']}, :]
        else:
            _${dobs_name}_evict = _${src_obs}_buffer[${sinfo['skip_t']}, ${sinfo['s_var']}, :]
% else:
        _${dobs_name}_evict = _${src_obs}_buffer[${sinfo['skip_t']}, ${sinfo['s_var']}, :]
% endif
% endfor
        _${src_obs}_buffer = jnp.roll(_${src_obs}_buffer, -1, axis=0)
        if _${src_obs}_sample_data.ndim == 2:
            _${src_obs}_buffer = _${src_obs}_buffer.at[-1, 0, :].set(_${src_obs}_sample_data[0, :])
        elif _${src_obs}_sample_data.ndim == 3:
            _${src_obs}_buffer = _${src_obs}_buffer.at[-1, :, :].set(_${src_obs}_sample_data[0, :, :])
        else:
            _${src_obs}_buffer = _${src_obs}_buffer.at[-1, 0, :].set(_${src_obs}_sample_data)
% for dobs_name, sinfo in _stream_for_src:
        # Drop the leaving sample and fold in the arriving one, leaving the accumulator holding exactly the window.
        _${dobs_name}_acc = _${dobs_name}_reducer.evict(_${dobs_name}_acc, _${dobs_name}_evict)
        _${dobs_name}_acc = _${dobs_name}_reducer.add(_${dobs_name}_acc, _${src_obs}_buffer[-1, ${sinfo['s_var']}, :])
% endfor
% if src_obs in _memory_monitors:
        _${src_obs}_monitor = _${src_obs}_monitor.carry_warmup(result)
% endif
% endfor
% if clock_on:
        _win_len = ${('(_ws if use_ring else _%s_buffer.shape[0])' if use_maxwin else '_%s_buffer.shape[0]') % sorted(source_observations_needed)[0]}
        _was_full = _nvalid >= _win_len
% if clk_excluded:
        # A sample whose period ends before `window_start` enters no window and breaks the run of samples that may; the window is full once its newest `window_size` samples all count.
        _nvalid = jnp.where(_clock >= ${clk_excluded}, jnp.minimum(_nvalid + 1, _win_len), 0)
% else:
        # Without `window_start` every sample counts, so the window is full once the samples handed in and the ones taken since make up `window_size`.
        _nvalid = jnp.minimum(_nvalid + 1, _win_len)
% endif
        _win_full = _nvalid >= _win_len
% endif
% for dobs_name, sinfo in streaming_map.items():
        # Periodic exact re-sync (float-drift reset; add/evict not exactly reversible); resync_every<=0 disables it.${' The period that completes the first window on the stage clock re-syncs too.' if clock_on else ''}
        _${dobs_name}_acc = jax.lax.cond(
            (_${dobs_name}_resync_every > 0) & ((_i + 1) % jnp.maximum(_${dobs_name}_resync_every, 1) == 0)${' | (_win_full & ~_was_full)' if clock_on else ''},
% if use_maxwin:
            (lambda _a: _${dobs_name}_reducer.resync_masked(_${sinfo['src_obs']}_buffer, _ws))
            if use_ring
            else (lambda _a: _${dobs_name}_reducer.resync(_${sinfo['src_obs']}_buffer)),
% else:
            lambda _a: _${dobs_name}_reducer.resync(_${sinfo['src_obs']}_buffer),
% endif
            lambda _a: _a, _${dobs_name}_acc)
% endfor

% for obs in simulated_observations:
<%
    # Check both regular and derived observations
    obs_def = observations_dict.get(obs)
    derived_obs_def = derived_observations_dict.get(obs)

    # dependent_observations maps obs_name -> [source_obs_names] (list)
    src_obs_list_for_this = dependent_observations.get(obs)  # Returns list or None
    # For derived observations, use the first source observation for buffer computation
    src_obs_for_this = src_obs_list_for_this[0] if src_obs_list_for_this else None

    # Use derived_obs_def for derived observations
    effective_obs_def = derived_obs_def if derived_obs_def else obs_def
    by_monitor = monitor_computed(effective_obs_def)
    # The one source the mean shortcut below reads, of an observation its monitor need not compute; only regular observations have one.
    obs_source = first_source(obs_def)
    obs_aggregation = obs_def.aggregation if obs_def else None
    agg_str = str(obs_aggregation) if obs_aggregation else None

    if obs_def and obs_source and agg_str == 'mean' and not by_monitor:
        # Source must be a recorded variable (state or auxiliary in VOI).
        if str(obs_source) in var_names:
            state_idx = var_names.index(str(obs_source))
        else:
            raise ValueError(f"Observation '{obs}' source '{obs_source}' not in recorded variables: {var_names}. Add it to model.output or to an observation source so the solver records it.")
    else:
        state_idx = None

    direct_call, direct_call_kwargs = window_call(obs)
%>
% if obs in streaming_map:
        # emit() equals ${step_identity(effective_obs_def.pipeline[0])}(buffer) up to float rounding, at O(N^2)/step rather than O(window*N^2)/step.
        ${obs} = _${obs}_reducer.emit(_${obs}_acc)
% elif src_obs_for_this:
        # ${obs} is ${direct_call}(buffer${direct_call_kwargs}) over the accumulated buffer of ${src_obs_for_this}
        ${obs} = ${direct_call}(_${src_obs_for_this}_buffer${direct_call_kwargs})
% elif obs_def and obs_source and state_idx is not None:
        ${obs_mean_lines(obs, obs_def, state_idx, tail_rings.get(obs))}
% elif by_monitor and obs not in source_observations_needed:
        # Computed by its monitor (squeeze to remove state dimension)
        _${obs}_result = _${obs}_monitor(result)
        ${obs} = _${obs}_result.data if hasattr(_${obs}_result, 'data') else _${obs}_result
        ${obs} = jnp.squeeze(${obs})  # Remove extra dimensions for scalar/vector operations
% elif obs in source_observations_needed:
        # ${obs} is a source observation - use the sample computed above
        ${obs} = jnp.squeeze(_${obs}_sample_data)
% else:
        # ERROR: ${obs} has no valid computation path defined in YAML
        raise RuntimeError("Observation '${obs}' requires explicit pipeline or aggregation in YAML")
% endif
% endfor
% else:
% for obs in simulated_observations:
<%
    # Check if observable is defined in observations section
    obs_def = observations_dict.get(obs)
    by_monitor = monitor_computed(obs_def)
    if obs_def:
        # The one source the mean shortcut below reads, of an observation its monitor need not compute.
        obs_source = first_source(obs_def)
        obs_aggregation = obs_def.aggregation
        # Convert enum to string for comparison
        agg_str = str(obs_aggregation) if obs_aggregation else None
        if obs_source and agg_str == 'mean' and not by_monitor:
            # Simple aggregation case: source must be a recorded variable.
            if str(obs_source) in var_names:
                state_idx = var_names.index(str(obs_source))
            else:
                state_idx = 0
        else:
            state_idx = None
    else:
        state_idx = None
        obs_source = None
        agg_str = None

    # The class name of the monitor that computes the observation
    obs_class_name = monitor_class_name(obs)
%>
% if obs_def and obs_source and state_idx is not None:
        ${obs_mean_lines(obs, obs_def, state_idx, tail_rings.get(obs))}
% elif by_monitor:
        # Computed by its monitor (squeeze to remove state dimension)
        _${obs}_result = _${obs}_monitor(result)
        ${obs} = _${obs}_result.data if hasattr(_${obs}_result, 'data') else _${obs}_result
        ${obs} = jnp.squeeze(${obs})  # Remove extra dimensions for scalar/vector operations

% if obs in collectible_observations:
        # Collect raw sample every step for chaining -> scan ys (a host-list append would leak a tracer out of the scan).
        if hasattr(_${obs}_result, 'ys') and _${obs}_result.ys.ndim >= 3:
            _${obs}_collect = _${obs}_result.ys[0, 0, :]
        else:
            _${obs}_collect = ${obs}
% endif
% if obs in _memory_monitors:
        _${obs}_monitor = _${obs}_monitor.carry_warmup(result)
% endif

% else:
<%
    _why = ("is not declared in the experiment's observations" if obs_def is None
            else "is declared but is neither a mean-aggregation of a recorded variable nor a pipeline")
    raise ValueError(
        f"Algorithm observation '{obs}' {_why}. Algorithm observations must resolve to either "
        f"`source: [<recorded variable>], aggregation: mean` or a `pipeline:` in the experiment's "
        f"`observations:` block; otherwise the tuning loop references an undefined value. "
        f"Recorded variables available: {var_names}."
    )
%>\
% endif
% endfor
% endif

% if has_warmup:
        eta_scale = (_i + 1) / n_iterations
% endif

        # Sparse recording: param snapshots -> carried buffers (lax.cond @ _do_rec); obs/function scalars -> scan ys, subsampled after. Byte-identical to the host `.append`.
% for func_call in algo_functions:
<%
    func_name = get_func_name(func_call)
    arg_values = get_func_args(func_call)
    call_args = ', '.join([f"{k}={v}" for k, v in arg_values.items()])
    func_call_str = f"{func_name}({call_args})"
%>
        _${func_name}_val = ${func_call_str}
% if func_reads_window(func_call):
        _${func_name}_val = jnp.where(_win_full, _${func_name}_val, jnp.nan)  # computed from the window, so not a number before the first full one
% endif
% endfor
        _do_rec = ((_i + 1) % save_every == 0) | (_i == 0)
        def _rec_write(_carry_rec):
            _bufs, _p = _carry_rec
            _bufs = (
% for _ri2, (rule, rule_source, arg_overrides) in enumerate(all_update_rules_with_source):
<%
    target_name = str(rule.target_parameter.name) if hasattr(rule.target_parameter, 'name') else str(rule.target_parameter)
    rec_coupling_key = coupling_param_to_key.get(target_name, None)
    _rsrc = ('state.coupling.%s.%s' % (rec_coupling_key, target_name)) if rec_coupling_key is not None else ('state.dynamics.%s' % target_name)
%>
                jax.lax.dynamic_update_index_in_dim(_bufs[${_ri2}], ${_rsrc}, _p, 0),
% endfor
            )
            return _bufs, _p + 1
        (
% for rule, rule_source, arg_overrides in all_update_rules_with_source:
<% target_name = str(rule.target_parameter.name) if hasattr(rule.target_parameter, 'name') else str(rule.target_parameter) %>
            _rec_${target_name}_buf,
% endfor
        ), _wptr = jax.lax.cond(
            _do_rec, _rec_write, lambda _c: _c,
            ((
% for rule, rule_source, arg_overrides in all_update_rules_with_source:
<% target_name = str(rule.target_parameter.name) if hasattr(rule.target_parameter, 'name') else str(rule.target_parameter) %>
                _rec_${target_name}_buf,
% endfor
            ), _wptr))
% if sel_on:

        # Best-iterate selection: ${sel_criterion} was measured on the parameters in effect this iteration, so they and the settled state are its snapshot; the offset makes the index global across stages.
        _sel_gi = _sel['offset'] + _i
        _sel_crit = ${sel_expr}
        _sel_better = (${sel_elig} >= ${sel_from}) & (_sel_crit ${sel_cmp} _sel['value'])${' & _win_full' if sel_criterion in windowed_obs or any(get_func_name(_fc) == sel_criterion and func_reads_window(_fc) for _fc in algo_functions) else ''}
        _sel = {
            'value': jnp.where(_sel_better, _sel_crit, _sel['value']).astype(_sel['value'].dtype),
            'iteration': jnp.where(_sel_better, _sel_gi, _sel['iteration']).astype(_sel['iteration'].dtype),
            'offset': _sel['offset'],
            'ic': jax.tree_util.tree_map(lambda _n, _o: jnp.where(_sel_better, _n, _o), state.initial_state, _sel['ic']),
% for _tn, _path in sel_targets:
            'p__${_tn}': jnp.where(_sel_better, state.${_path}, _sel['p__${_tn}']),
% endfor
        }
% endif

        # NOW compute and apply update rules (after recording)
% if 'update_every' in hyperparam_dict:
        # Batched-update cadence (cf. EIBalance.update_every); ue==1 -> always-True predicate -> byte-identical online path.
        _apply_update = ((_i + 1) % jnp.maximum(jnp.asarray(update_every, jnp.int32), 1)) == 0
% endif
% for rule_idx, (rule, rule_source, arg_overrides) in enumerate(all_update_rules_with_source):
<%
    rule_name = safe_name(rule.name)
    target_name = str(rule.target_parameter.name) if hasattr(rule.target_parameter, 'name') else str(rule.target_parameter)
    rule_rhs = rule.equation.rhs

    is_from_included = rule_source != str(algo.name)
    source_algo = algorithms_dict.get(rule_source)
    source_hyperparam_dict = get_hyperparam_dict(source_algo) if source_algo else {}
    effective_hyperparams = {**source_hyperparam_dict, **arg_overrides}

    rule_params_dict = {}
    for pname, pval in effective_hyperparams.items():
        if pname in rule_rhs:
            rule_params_dict[pname] = pval

    eta_param_names = [p for p in rule_params_dict.keys() if p.lower() in ['eta', 'learning_rate', 'lr']]
    has_eta_param = len(eta_param_names) > 0
    rule_has_warmup = getattr(rule, 'warmup', False)
    needs_warmup = rule_has_warmup and has_eta_param

    coupling_key = coupling_param_to_key.get(target_name, None)
    is_coupling_param = coupling_key is not None

    def rule_arg(pname, pval, _inc=is_from_included):
        """How one hyperparameter reaches this rule: by name, or by the value the include declared.

        The enclosing scope binds ONE variable per hyperparameter name, and `get_all_hyperparams` lets the outer algorithm's own value win a collision. So an included rule whose hyperparameter shares a name with the outer's — `includes: [{algorithm: fic, arguments: [{name: eta, ...}]}]` under an algorithm that also has an `eta` — read the outer's number and the declared override was computed and then dropped at the call. Passing the declared value directly is what makes the override mean what it says; a name that collides with nothing still comes through the scope, so a staged schedule keeps varying it.
        """
        return repr(pval) if (_inc and hyperparam_dict.get(pname, pval) != pval) else pname

    rule_state = rule_state_params(rule_rhs, target_name, observations, rule_params_dict)
    rule_gate = update_gate(source_algo if source_algo is not None else algo, simulation_period, clock=clock_on)
    # One gate per rule: the traced `update_every` cadence, the static `update_start` / `apply_every` terms and, on the stage clock, the first full window for a rule that reads it, conjoined; the parameter holds its value on every other iteration.
    cadence_gate = ' & '.join((['_apply_update'] if 'update_every' in hyperparam_dict else []) + ([rule_gate] if rule_gate else []) + (['_win_full'] if rule_reads_window(rule) else []))
%>
        new_${target_name} = ${rule_name}(
% if is_coupling_param:
            state.coupling.${coupling_key}.${target_name},
% else:
            state.dynamics.${target_name},
% endif
% for obs in observations:
            ${obs},
% endfor
% for pname, pval in rule_params_dict.items():
            ${rule_arg(pname, pval)},
% endfor
% for pname in rule_state:
            ${state_param_accessor(pname)},
% endfor
% if needs_warmup:
            eta_scale,
% endif
        )
% if cadence_gate:
        new_${target_name} = jnp.where(${cadence_gate}, new_${target_name}, ${state_param_accessor(target_name)})
% endif
% if is_coupling_param:
        state = eqx.tree_at(lambda s: s.coupling.${coupling_key}.${target_name}, state, new_${target_name})
% else:
        state = eqx.tree_at(lambda s: s.dynamics.${target_name}, state, new_${target_name})
% endif
% endfor

<%
    # Build progress output - show functions (if any) + all simulated observations
    progress_items = []

    # First add any algorithm functions (e.g., fc_corr, fc_rmse)
    if algo_functions:
        for fc in algo_functions:
            fname = get_func_name(fc)
            if fname:
                progress_items.append(fname)

    # Then add all simulated observations
    for obs in simulated_observations:
        if obs not in progress_items:
            progress_items.append(obs)

    # Build format string
    progress_parts = [f"{item}={{float(result_history.{item}[-1]):.4f}}" for item in progress_items]
    progress_str = ", ".join(progress_parts)
%>
        # ── Progress logging: scan-safe host callback, fires only at print_every ──
% if progress_items:
<%
    _prog_names = list(progress_items)
    _sim_obs_names = [str(o) for o in simulated_observations]
    _prog_vals = [recorded_mean(_pn) if _pn in _sim_obs_names else '_%s_val' % _pn for _pn in _prog_names]
%>
        if verbose:  # trace-time gate: batched/vmap runs (verbose=False) emit no host callback
            def _log_cb(_ii, *_vals):
                if logger.isEnabledFor(logging.INFO):
                    _pn = ${repr(_prog_names)}
                    logger.info("  %d/%d: %s" % (int(_ii) + 1, n_iterations,
                        ", ".join("%s=%.4f" % (_pn[_z], float(_vals[_z])) for _z in range(len(_pn)))))
            def _do_log():
                jax.debug.callback(_log_cb, _i, ${', '.join(_prog_vals)})
                return 0
            jax.lax.cond((_i + 1) % print_every == 0, _do_log, lambda: 0)
% endif
        # Per-step recorded values: obs-mean/function scalars (subsampled after) + collectible raw samples (kept in full for chaining); the per-step ys add the wall time.
        _recorded = (
% for obs in simulated_observations:
            ${recorded_mean(obs)},
% endfor
% for func_call in algo_functions:
            _${get_func_name(func_call)}_val,
% endfor
% for cobs in collectible_observations:
            _${cobs}_collect,
% endfor
        )
        # The seconds since the algorithm began, read on the host at a recorded iteration once the iteration's simulation, every update target and every recorded value have been computed: the callback takes the sum of all of them, which depends on every element and is defined on an empty array. A loop its caller batches (`timed` false, a trace-time gate) reads none, as vmap refuses an ordered host callback inside a cond.
        _computed = [result.data, ${''.join('%s, ' % _t for _t in _rule_targets)}*_recorded]
        _wall = jax.lax.cond(
            _do_rec,
            lambda: io_callback(lambda _after: np.asarray(_${algo_name}_clock.elapsed(), _wall_dtype), jax.ShapeDtypeStruct((), _wall_dtype), sum(jnp.sum(_x) for _x in jax.tree_util.tree_leaves(_computed)), ordered=True),
            lambda: _no_wall) if timed else _no_wall
        _ys = (*_recorded, _wall)
        _ls_out = {
            'state': state, 'key': key,
% for src_obs in source_observations_needed:
            '${src_obs}__buf': _${src_obs}_buffer,
% endfor
% for dobs_name in streaming_map.keys():
            '${dobs_name}__acc': _${dobs_name}_acc,
% endfor
% for obs, obs_class in monitored_observations:
            '${obs}__mon': _${obs}_monitor,
% endfor
% for src_obs, src_class in source_monitors:
% if src_obs not in [o[0] for o in monitored_observations]:
            '${src_obs}__mon': _${src_obs}_monitor,
% endif
% endfor
% for rule, rule_source, arg_overrides in all_update_rules_with_source:
<% _tn = str(rule.target_parameter.name) if hasattr(rule.target_parameter, 'name') else str(rule.target_parameter) %>
            '${_tn}__rec': _rec_${_tn}_buf,
% endfor
            'wptr': _wptr,
% if clock_on:
            'clock': _clock + 1, 'nvalid': _nvalid,
% endif
% for _tobs in tail_rings:
            '${_tobs}__ring': _${_tobs}_ring,
            '${_tobs}__nfill': _${_tobs}_nfill,
% endfor
% if use_maxwin:
            'ws': _ws,
% endif
% if sel_on:
            'sel': _sel,
% endif
% if wall_time_budget is not None:
            '_halted_at': jnp.where(_do_rec & (_wall >= ${wall_time_budget}), _i, -1),
% endif
        }
        return _ls_out, _ys

% if tail_rings:
    _tail_ring_row = jax.eval_shape(lambda _s: jnp.mean(model_fn(_s).data[:, 0], axis=0), state)  # one period's per-node mean, the same shape for every recorded variable
% endif
    _ls_init = {
        'state': state, 'key': key,
% for src_obs in source_observations_needed:
        '${src_obs}__buf': _${src_obs}_buffer,
% endfor
% for dobs_name in streaming_map.keys():
        '${dobs_name}__acc': _${dobs_name}_acc,
% endfor
% for obs, obs_class in monitored_observations:
        '${obs}__mon': _${obs}_monitor,
% endfor
% for src_obs, src_class in source_monitors:
% if src_obs not in [o[0] for o in monitored_observations]:
        '${src_obs}__mon': _${src_obs}_monitor,
% endif
% endfor
% for rule, rule_source, arg_overrides in all_update_rules_with_source:
<% _tn = str(rule.target_parameter.name) if hasattr(rule.target_parameter, 'name') else str(rule.target_parameter) %>
        '${_tn}__rec': _rec_${_tn}_buf0,
% endfor
        'wptr': jnp.asarray(0),
% if clock_on:
        'clock': clock0, 'nvalid': valid0,
% endif
% for _tobs, _tk in tail_rings.items():
        '${_tobs}__ring': jnp.zeros((${_tk},) + _tail_ring_row.shape, _tail_ring_row.dtype),
        '${_tobs}__nfill': jnp.asarray(0, jnp.int32),
% endfor
% if use_maxwin:
        'ws': ws0,
% endif
% if sel_on:
        'sel': _sel_in,
% endif
% if wall_time_budget is not None:
        '_halted_at': jnp.asarray(-1),
% endif
    }
% if wall_time_budget is not None:
    _halted_ys = jax.tree_util.tree_map(lambda _s: jnp.full(_s.shape, jnp.nan, _s.dtype), jax.eval_shape(_tuning_step, _ls_init, jnp.asarray(0))[1])

    def _budgeted_step(_ls, _i):
        """The tuning step until the wall-time budget is used up, then the carry unchanged: no later iteration simulates or updates."""
        return jax.lax.cond(_ls['_halted_at'] >= 0, lambda: (_ls, _halted_ys), lambda: _tuning_step(_ls, _i))

    _ls_final, _ys_all = jax.lax.scan(_budgeted_step, _ls_init, jnp.arange(n_iterations))
% else:
    _ls_final, _ys_all = jax.lax.scan(_tuning_step, _ls_init, jnp.arange(n_iterations))
% endif
    return _ls_final, _ys_all


_${algo_name}_tuning_core = jax.jit(
    _${algo_name}_tuning_core_impl, static_argnames=(${_core_static_tuple}))


<%
    # The shared network stays in the model closure and the per-subject targets are the vmap axis.
    _ds_targets = set(getattr(experiment, 'dataset_observation_targets', None) or {})
    batched_inputs = [i for i in external_inputs if i in _ds_targets]
    shared_inputs = [i for i in external_inputs if i not in _ds_targets]
    emit_cohort = bool(getattr(experiment, 'dataset_on_device', lambda: False)()) and len(batched_inputs) > 0
    # One schedule either way: Algorithm.stages, or a single synthetic stage from the algo defaults.
    c_stage_defs = [{_k: _v for _k, _v in _sd.items() if _k != 'reset_state' or _v} for _sd in _stage_defs] or [{'n_iterations': n_iterations, **dict(hyperparam_dict)}]
    _c_resets = any(sd.get('reset_state') for sd in c_stage_defs)
%>
% if emit_cohort:
def run_cohort_${algo_name}(
    algo_state,
    model_fn,
    key,
% for _bi in batched_inputs:
    ${_bi},
% endfor
% for _si in shared_inputs:
    ${_si}=None,
% endfor
    save_every: int = None,
    resync_every: int = None,
    batch_size: int = None,
% if _c_resets:
    reopen=None,
% endif
):
    """On-device cohort: vectorise the full ${algo_name} fit over subjects.

    ${', '.join(batched_inputs)} carries a leading subject axis (n_subjects, ...); the
    shared network lives in model_fn's closure, so only the per-subject target(s) + RNG
    vary per lane. Every fit runs pure-jnp via run_${algo_name}(raw=True) — no host
    wrapping inside the vmap. Returns the batched tuned state (leading subject axis);
    wrap/save per subject on the host after this returns.

    ``batch_size`` bounds how many subjects vectorise together: the whole cohort in
    one ``vmap`` by default, or a Python loop of ``batch_size``-wide ``vmap`` slices
    concatenated on the subject axis when a smaller width is requested (or the memory
    budget resolves one). Each slice is a plain ``vmap`` run on its own, so only one
    slice's working memory is live at a time. A narrower slice changes XLA's fusion
    order, so per-subject results match the whole-cohort ``vmap`` to floating-point
    rounding (~1 ULP), not bit-for-bit.${'''

    ``reopen`` maps a stage's tuned state to the state a ``reset_state`` stage opens from, as the single-subject schedule reopens it; such a stage also opens its monitors and window buffers cold and draws its noise from the lane's own key.''' if _c_resets else ''}"""
% if _c_resets:
    if reopen is None:
        raise TypeError("run_cohort_${algo_name}: a stage declares reset_state, so the call needs `reopen`, the map from a tuned state to the state that stage opens from")
% endif
    _n_subjects = ${batched_inputs[0]}.shape[0]
    _keys = jax.random.split(key, _n_subjects)
    _stage_defs = [
% for sd in c_stage_defs:
        ${repr(sd)},
% endfor
    ]
    def _fit_one_subject(${', '.join('_lane_%d' % i for i in range(len(batched_inputs)))}, _skey):
        _st = algo_state
        _mon = None
% if sel_on:
        _sel = None
% endif
% if use_sliding_window:
% for src_obs in source_observations_needed:
        _buf_${src_obs} = None
% endfor
% endif
% if clock_on:
        _clock, _valid = None, None
% endif
        for _si, _sd in enumerate(_stage_defs):
% if _c_resets:
            if _sd.get('reset_state'):
                _st, _mon = reopen(_st), None
% if use_sliding_window:
% for src_obs in source_observations_needed:
                _buf_${src_obs} = None
% endfor
% endif
% if clock_on:
                _clock, _valid = None, None
% endif
% endif
            _r = run_${algo_name}(
                _st, model_fn, ${"(_skey if _sd.get('reset_state') else jax.random.fold_in(_skey, _si))" if _c_resets else 'jax.random.fold_in(_skey, _si)'}, _sd['n_iterations'],
% for hp in hyperparam_dict.keys():
                ${hp}=_sd['${hp}'],
% endfor
% for _i, _bi in enumerate(batched_inputs):
                ${_bi}=_lane_${_i},
% endfor
% for _si2 in shared_inputs:
                ${_si2}=${_si2},
% endfor
% if use_sliding_window:
% for src_obs in source_observations_needed:
                ${src_obs}_buffer=_buf_${src_obs},
% endfor
                resync_every=resync_every,
% endif
% if clock_on:
                stage_clock=_clock, window_valid=_valid,
% endif
                monitors=_mon, raw=True, run_post_tuning=False, verbose=False,
                save_every=save_every,
% if sel_on:
                selection=_sel, restore_best=${'True' if sel_per_stage else '(_si == len(_stage_defs) - 1)'},
% endif
            )
            _st = _r.state
% if sel_on:
            _sel = _r.get('selection', _sel)
% endif
% if use_sliding_window:
% for src_obs in source_observations_needed:
            _buf_${src_obs} = _r.get('${src_obs}_buffer', _buf_${src_obs})
% endfor
% endif
% if clock_on:
            _clock, _valid = _r.get('stage_clock', None), _r.get('window_valid', None)
% endif
            _mon = _r.get('monitors', _mon)
        return _st
    _example = (${', '.join('%s[0]' % bi for bi in batched_inputs)}, _keys[0])
    _bs = resolve_cohort_batch_size(batch_size, _n_subjects, _fit_one_subject, _example)
    if _bs >= _n_subjects:
        return jax.vmap(_fit_one_subject)(${', '.join(batched_inputs)}, _keys)
    _chunks = [
        jax.vmap(_fit_one_subject)(${', '.join('%s[_i:_i + _bs]' % bi for bi in batched_inputs)}, _keys[_i:_i + _bs])
        for _i in range(0, _n_subjects, _bs)
    ]
    return jax.tree_util.tree_map(lambda *_c: jnp.concatenate(_c, axis=0), *_chunks)

% endif
% endfor
% endif
