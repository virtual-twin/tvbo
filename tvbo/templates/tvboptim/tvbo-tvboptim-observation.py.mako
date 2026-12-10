# -*- coding: utf-8 -*-
<%doc>TVB-Optim Observation Template. Context: experiment (SimulationExperiment); `reductions` is the experiment's resolve_reductions when the including template already holds it.</%doc>
<%page args="reductions=None, memory_monitors=None"/>\
<%
from tvbo.codegen import render_expression
from tvbo.utils import as_list
from tvbo.adapters.observation_sampling import last_sampling_kind, tvb_iround as _tvb_iround
from tvbo.templates.tvboptim.utils import (
    get_attr, to_numeric, get_recorded_variable_names,
    adapt_class_reference_for_tvboptim, resolve_reduction, iter_parameter_values, resolve_tail_samples,
    equation_constants, equation_step_code, literal_arguments, observation_scalars as _observation_scalars,
    equation_dims as _equation_dims, observation_dims as _observation_dims,
    reduction_dims as _reduction_dims, step_kind as _step_kind,
    edge_label as _edge_label, edge_const as _edge_const, collect_network_edge_arrays,
    node_label as _node_label, node_const as _node_const, collect_network_node_arrays,
    used_const as _used_const, collect_used_argument_arrays,
    functions_by_name as _functions_by_name, reduction_has_memory, pipeline_step_name, kernel_support_steps as _kernel_support_steps, kernel_sample_count as _kernel_sample_count,
    _assert_transient_on_sample_grid, assert_measured_window_is_stable, streaming_time_periods,
    monitor_class_name, kernel_arguments, render_jax_default,
)

model = experiment.dynamics
state_names = list(model.state_variables.keys()) if model else ['x']
# Recorded variable layout (states + auxiliaries-in-VOI). Matches solution.variable_names
# produced by tvboptim >= 0.2.7 and the dfun's VARIABLES_OF_INTEREST tuple.
_, _recorded_aux, var_names = get_recorded_variable_names(model, experiment) if model else ([], [], ['x'])
# The window, resolved once by BaseAdapter.get_integration_info. Read from the render context, which an <%include> carries -- unlike the including template's local bindings, which is why this used to be a second derivation rather than a lookup.
dt = settle['dt']
_transient_time = settle['transient_time']
n_transient = settle['n_transient']
# Steps of MEASURED window. A monitor tells the settle from the measurement by subtracting this from the length of whatever window it is handed, so an algorithm's own shorter tuning window is read as carrying no settle rather than as a short measurement.
_duration = settle['duration']
n_measured = settle['n_measured']


def resolve_source_columns(sources, label: str) -> tuple:
    """The columns of result.data / solution.ys that an observation's *sources* name, in the order it lists them.

    Every source is a recorded variable (a state or an auxiliary in VOI), so an observation over several reads every one of them. A single ``network.*`` or ``dataset.*`` source, and no source at all, resolve to ``(0,)``, the column the external-monitor and BIDS paths read.
    """
    if not sources or (len(sources) == 1 and sources[0].startswith(('network.', 'dataset.'))):
        return (0,)
    missing = [s for s in sources if s not in var_names]
    if missing:
        raise ValueError(
            f"Observation '{label}' source {missing} not in recorded "
            f"variables {var_names}. Add it to model.output or reference it "
            f"from an observation so the solver records it."
        )
    return tuple(var_names.index(s) for s in sources)

def is_numeric_string(s):
    """Check if string represents a number."""
    return s.replace('.', '').replace('-', '').replace('_', '').isdigit()

# =============================================================================

# =============================================================================
def parse_reference(val, step_names=None, current_obs_name=None):
    """Parse argument value into (ref_type, ref_value).

    Reference types:
    - 'step'        : pipeline step output (_outputs[step_name])
    - 'input'       : pipeline local (_outputs[key])
    - 'integration' : simulation result (transient/result)
    - 'observation' : another observation's output
    - 'network'     : network property (e.g., network.observations.BoldCorrelation)
    - 'source_data' : data from source_observation (used when value matches source_observation name)
    - 'data_source' : an array the observation declares through `data_source` (e.g. an EEG
                      gain matrix), bound once at run time so a traced pipeline never opens
                      a file
    - 'literal'     : direct value
    """
    if not isinstance(val, str):
        return ('literal', val)

    # Check for prefix.key syntax
    if '.' in val and not is_numeric_string(val):
        prefix, key = val.split('.', 1)

        if prefix == 'input':
            return ('input', key)
        if prefix == 'integration':
            return ('integration', key)
        if prefix == 'network':
            # network.observations.BoldCorrelation → ('network', 'observations.BoldCorrelation')
            return ('network', key)
        if prefix == 'data_source':
            return ('data_source', key)
        # Self-referential: bold.hrf_kernel within bold observation
        if current_obs_name and prefix == current_obs_name:
            return ('step', key)
        if prefix in observations:
            return ('observation', (prefix, key))

    # Check for direct step name reference (e.g., hrf_kernel)
    if step_names and val in step_names:
        return ('step', val)

    # Check for source observation reference (e.g., 'bold' when source_observation: bold)
    # This happens when an observation references its source observation's data
    if val in observations:
        return ('source_data', val)

    # A bare recorded-variable name resolves to its column, which stops it leaking into the callable as a string.
    if val in var_names:
        return ('statevar', var_names.index(val))

    # Try numeric conversion
    try:
        return ('literal', float(val) if '.' in val else int(val))
    except ValueError:
        return ('literal', val)

# =============================================================================

# =============================================================================

functions_by_name = _functions_by_name(experiment)

# User-defined function names for expression rendering
user_functions = {name: name for name in functions_by_name.keys()}
from tvbo.codegen.templater import canonical_observation_ref as _canonical_observation_ref, is_derived as _is_derived
from tvbo.templates.base.utils import docstring_text, renders_equation
_obs_raw = get_attr(experiment, 'observations', {})
if hasattr(_obs_raw, 'items'):
    _all_observations = dict(_obs_raw.items())
elif hasattr(_obs_raw, '__iter__') and not isinstance(_obs_raw, dict):
    _all_observations = {get_attr(o, 'name', f'obs_{i}'): o for i, o in enumerate(_obs_raw)}
else:
    _all_observations = {}
# Raw observations only — derived ones are handled by the experiment-level DAG
# walker, and analysis observations (gradient/lyapunov/...) by their own path.
observations = {n: o for n, o in _all_observations.items() if not _is_derived(o, experiment) and getattr(o, 'analysis', None) is None}

# =============================================================================

# =============================================================================
def parse_step(func, step_name):
    """Parse a pipeline step into a clean dict structure."""
    _inp = _canonical_observation_ref(get_attr(func, 'input'), _all_observations)
    step = {
        'name': step_name,
        'output': get_attr(func, 'output'),
        'input': str(_inp) if _inp else None,
        'callable': None,
        'equation': None,
        'equation_params': {},  # Local equation constants, not function args
        'source_code': get_attr(func, 'source_code'),
        'arguments': {},
        'used': {},  # argument name -> the module constant holding the array its `used:` reads
        'arg_names': [],
        'apply_on_dimension': None,
        'kind': _step_kind(func),  # the reduction kind a named step declares, which sets its axes
    }

    # Parse apply_on_dimension (for vmap generation)
    apply_dim = get_attr(func, 'apply_on_dimension')
    if apply_dim:
        step['apply_on_dimension'] = str(apply_dim).split('.')[-1]  # Handle 'DimensionType.node' -> 'node'

    # Parse callable (inline on FunctionCall or on Function)
    c = get_attr(func, 'callable')
    if c:
        cname = get_attr(c, 'name')
        cmodule = get_attr(c, 'module')
        step['callable'] = {
            'name': cname,
            'module': cmodule,
            # Full qualified call: module.name
            'full_call': f"{cmodule}.{cname}" if cmodule else cname,
        }

    # Parse equation
    eq = get_attr(func, 'equation')
    if eq:
        step['equation'] = get_attr(eq, 'rhs')
        # The equation's parameters are constants it binds when rendered, never arguments of the call.
        step['equation_params'], step['equation_derived'] = equation_constants(eq)

    # Parse arguments (these ARE function arguments), keyed by name (key == arg name).
    for name, arg in (get_attr(func, 'arguments') or {}).items():
        if name:
            step['arg_names'].append(name)
            val = get_attr(arg, 'value')
            if val is not None:
                step['arguments'][name] = _canonical_observation_ref(val, _all_observations)

    # Lookup from functions section if no inline definition
    if not (step['source_code'] or step['callable'] or step['equation']):
        fn_def = functions_by_name.get(step_name)
        if fn_def:
            step['source_code'] = get_attr(fn_def, 'source_code')

            fn_callable = get_attr(fn_def, 'callable')
            if fn_callable:
                cname = get_attr(fn_callable, 'name')
                cmodule = get_attr(fn_callable, 'module')
                step['callable'] = {
                    'name': cname,
                    'module': cmodule,
                    'full_call': f"{cmodule}.{cname}" if cmodule else cname,
                }

            fn_eq = get_attr(fn_def, 'equation')
            if fn_eq:
                step['equation'] = get_attr(fn_eq, 'rhs')

            # Merge function arguments (step args take precedence), keyed by name.
            for name, arg in (get_attr(fn_def, 'arguments') or {}).items():
                if name and name not in step['arg_names']:
                    step['arg_names'].append(name)
                val = get_attr(arg, 'value')
                if name and val is not None and name not in step['arguments']:
                    step['arguments'][name] = to_numeric(_canonical_observation_ref(val, _all_observations))

    return step

# =============================================================================

# =============================================================================
def analyze_pipeline(pipeline):
    """Analyze pipeline to determine data requirements."""
    refs_settle = False
    needs_result = False

    for step in pipeline:
        # Check step input field
        step_input = step.get('input')
        if step_input:
            ref_type, ref_val = parse_reference(step_input)
            if ref_type == 'integration':
                if 'transient' in str(ref_val):
                    refs_settle = True
                if 'result' in str(ref_val):
                    needs_result = True

        # Check arguments
        for val in step.get('arguments', {}).values():
            ref_type, ref_val = parse_reference(val)
            if ref_type == 'integration':
                if 'transient' in str(ref_val):
                    refs_settle = True
                if 'result' in str(ref_val):
                    needs_result = True

    return refs_settle, needs_result

def is_kernel_generator(step_name):
    """Check if function is a kernel generator (has time_range)."""
    fn_def = functions_by_name.get(step_name)
    return fn_def and get_attr(fn_def, 'time_range')

def observation_scalars(obs):
    """The scalars an observation's equations and kernels bind by name, on this experiment's integration step."""
    return _observation_scalars(dt, obs.get('period'), obs.get('downsample_period'))

def kernel_call(step, scalars):
    """The call that evaluates a kernel-generator step, with the argument values :func:`kernel_arguments` binds for this observation's *scalars*.

    Emitted where the monitor is called, never in its constructor, so the kernel is traced with the caller: evaluated eagerly it differs from the traced value in the last bit.
    """
    values = kernel_arguments(functions_by_name.get(step['name']), step.get('arguments'), scalars)
    return f"{step['name']}({', '.join(f'{name}={value!r}' for name, value in values.items())})"

def time_stamps_code(obs, obs_name):
    """The expression an observation's declared ``time_stamps`` emits for its output's ``ts``, over ``_time`` (the measured window's stamps) and ``_n_out`` (the output length), in the authored operation order; None when it declares none."""
    equation = obs.get('time_stamps')
    if equation is None or not get_attr(equation, 'rhs'):
        return None
    literals, derived = equation_constants(equation)
    return equation_step_code(
        get_attr(equation, 'rhs'), '_final', {**obs['agg_params'], **literals}, derived, observation_scalars(obs),
        f"Observation {obs_name!r} time_stamps", user_functions, bound={'t': '_time', 'n': '_n_out'},
    )

def step_output_var(step):
    """The local an emitted step assigns its (last) output to."""
    return '_' + [o.strip() for o in (step.get('output') or step['name']).split(',')][-1]

# =============================================================================

# =============================================================================
def parse_class_reference(class_ref, obs):
    """Parse a ClassReference into a clean dict structure."""
    if not class_ref:
        return None

    _warmup = get_attr(class_ref, 'warmup')
    result = {
        'name': get_attr(class_ref, 'name'),
        'module': get_attr(class_ref, 'module'),
        'constructor_args': {},
        'constructor_arg_codes': {},
        'call_args': {},
        'accepts_voi': False,
        'extra_imports': [],
        # Declared, never inferred from the output's length: a class that pads or trims would make that inference wrong and the result would still look like a plausible series.
        'warmup_steps': _tvb_iround(float(to_numeric(_warmup)) / dt) if _warmup is not None and dt else 0,
    }

    # Parse constructor_args
    for arg in (get_attr(class_ref, 'constructor_args') or []):
        name = get_attr(arg, 'name')
        val = get_attr(arg, 'value')
        if name:
            parsed_value = to_numeric(val) if val is not None else None
            result['constructor_args'][str(name)] = parsed_value
            if parsed_value is not None:
                result['constructor_arg_codes'][str(name)] = repr(parsed_value)

    # Parse call_args
    for arg in (get_attr(class_ref, 'call_args') or []):
        name = get_attr(arg, 'name')
        val = get_attr(arg, 'value')
        if name:
            result['call_args'][str(name)] = val

    return adapt_class_reference_for_tvboptim(result, obs, dt)

# =============================================================================

# =============================================================================
obs_list = []
callable_imports = {}  # {module: set(qualnames)}
class_ref_imports = {}  # {module: set(class_names)}

for obs_name, obs in observations.items():
    info = {
        'name': obs_name,
        'label': get_attr(obs, 'label', ''),
        'description': get_attr(obs, 'description', ''),
        'source': None,
        # Regular observations derive from simulation state, not other observations
        # DerivedObservation uses source_observations (plural) - handled separately
        'pipeline': [],
        'class_reference': None,  # New: direct class reference
        'period': get_attr(obs, 'period'),  # Sampling period (ms) for time computation
        'downsample_period': get_attr(obs, 'downsample_period'),  # Intermediate period a kernel is sampled on, when declared
        'tail_samples': resolve_tail_samples(obs, dt),  # Last N samples before aggregation; a `tail_duration` is converted here
        'aggregation': get_attr(obs, 'aggregation'),  # Aggregation type (mean, last, first, etc.)
        'history_join': str(get_attr(obs, 'history_join') or 'per_segment'),  # How a kernel observation joins the history in front of its window
        'time_stamps': get_attr(obs, 'time_stamps'),  # The output's declared time axis, an Equation, or None
        'output_variable_name': get_attr(obs, 'output_variable_name') or '{name}',  # Pattern each kept variable's name is written through
        # Resolved once from the observation's generic `parameters` slot, so any parametric aggregation reads its values by name.
        'agg_params': dict(iter_parameter_values(get_attr(obs, 'parameters'))),
        # A dynamics observer resolves to a streaming reducer; None means the pipeline path applies.
        'reduction': reductions[obs_name] if reductions is not None else resolve_reduction(obs, experiment),
    }
    # A streamed reducer folds every integration step, so its trailing window is counted in steps whatever period the observation records at.
    info['tail_steps'] = resolve_tail_samples(obs, dt, per_step=True) if info['reduction'] is not None else None

    # Check for class_reference first (takes precedence over pipeline)
    class_ref = get_attr(obs, 'class_reference')
    if class_ref:
        info['class_reference'] = parse_class_reference(class_ref, obs)
        # Collect import
        if info['class_reference'] and info['class_reference']['module']:
            class_ref_imports.setdefault(info['class_reference']['module'], set()).add(info['class_reference']['name'])
            for extra_module, extra_name in info['class_reference'].get('extra_imports', []):
                class_ref_imports.setdefault(extra_module, set()).add(extra_name)

    # Every source in the order listed: the recorded variables the observation reads, or one `network.*` / `dataset.*` reference. `source` is the first, which decides that kind.
    info['sources'] = [str(get_attr(s, 'name', None) or s) for s in as_list(get_attr(obs, 'source'))]
    info['source'] = info['sources'][0] if info['sources'] else None
    # The observed signal as an equation over the sources, evaluated at every step; None records the sources themselves.
    info['equation'] = get_attr(obs, 'equation') if get_attr(get_attr(obs, 'equation'), 'rhs') else None

    # Parse pipeline - handle FunctionCall objects
    for step_index, func_call in enumerate(get_attr(obs, 'pipeline') or []):
        # FunctionCall can have:
        # 1. function: reference to a defined Function
        # 2. callable: inline callable specification (no function reference needed)

        func_ref = get_attr(func_call, 'function')
        inline_callable = get_attr(func_call, 'callable')
        step_name = pipeline_step_name(func_call, step_index)

        if func_ref:
            # Look up the actual Function definition
            func_def = functions_by_name.get(step_name)
            # Parse using Function definition with FunctionCall overrides
            step = parse_step(func_def or func_call, step_name)
            # Override output from FunctionCall if specified (func_call's output takes precedence)
            fc_output = get_attr(func_call, 'output')
            if fc_output:
                step['output'] = fc_output
        else:
            # An inline callable or a bare step, parsed from the FunctionCall itself
            step = parse_step(func_call, step_name)

        # Override arguments from FunctionCall if provided (keyed by name)
        for name, arg in (get_attr(func_call, 'arguments') or {}).items():
            val = get_attr(arg, 'value')
            if name and val is not None:
                step['arguments'][str(name)] = val
                if str(name) not in step['arg_names']:
                    step['arg_names'].append(str(name))
            elif name and get_attr(arg, 'used') is not None:
                step['used'][str(name)] = _used_const(arg.used)

        info['pipeline'].append(step)

        # Collect callable imports (use module for import)
        c = step['callable']
        if c and c.get('module'):
            # Import the top-level module
            callable_imports.setdefault(c['module'], set())

    obs_list.append(info)
for fname, fdef in functions_by_name.items():
    c = get_attr(fdef, 'callable')
    if c:
        module = get_attr(c, 'module')
        if module:
            callable_imports.setdefault(module, set())

# =============================================================================
# Check for Network Observations (loaded from BIDS or edge data)
# =============================================================================
# Identify observations that reference network.observations.* and extract the keys
network_obs_keys = set()
for obs in obs_list:
    src = obs.get('source')
    if src and str(src).startswith('network.observations.'):
        key = str(src).split('network.observations.')[1]
        network_obs_keys.add(key)

# One module constant per referenced connectome matrix, serving both the source path here and the experiment template's derived resolver.
network_edge_arrays = collect_network_edge_arrays(experiment)

# The node-level analogue of the connectome matrices above.
network_node_arrays = collect_network_node_arrays(experiment)

# The arrays pipeline arguments read through `used:`, resolved here and embedded like the connectome matrices.
used_argument_arrays = collect_used_argument_arrays(experiment)

# Get BIDS directory from experiment network (resolve to absolute path)
bids_dir = None
structural_measures = None
if network_obs_keys:
    network = get_attr(experiment, 'network', None)
    if network:
        structural_measures = list(get_attr(network, 'structural_measures', None) or []) or None
        _bids_dir_raw = get_attr(network, 'bids_dir', None)
        if _bids_dir_raw:
            from pathlib import Path
            _bids_path = Path(_bids_dir_raw)
            if not _bids_path.is_absolute():
                # Resolve relative to YAML spec file's parent directory
                # e.g., YAML at database/experiments/foo.yaml with bids_dir: ../networks/bids/dk
                _source_file = get_attr(experiment, '_source_file', None)
                if _source_file:
                    _bids_path = (Path(_source_file).parent / _bids_dir_raw).resolve()
                else:
                    # Fallback: resolve relative to cwd
                    _bids_path = (Path.cwd() / _bids_dir_raw).resolve()
            bids_dir = str(_bids_path)
%>\
<%def name="render_reduction(red, name, s_idx, dt, tail=None)">\
<%doc>
    Emit a tvboptim reducer (init, update, finalize) from a resolved Observation.dynamics observer (utils.resolve_reduction). The observer's per-step recurrence runs as an inner scan over each block — accumulators commit only after a global-step warmup (`_gstep > skip`), so the block trajectory is never held. `skip` skips leading samples from the reduction: `skip=0` reproduces the plain "no accumulate on the first step" behaviour (the first phase increment needs a previous sample); `skip=n_transient` streams a run whose transient has NOT been trimmed, folding only the post-transient window. Memory states (e.g. the previous phase) advance every step so the boundary increment is exact. Every expression is a sympy Expr rendered via render_expression — backend-independent. `tail` is the observation's trailing window in samples (`tail_samples`, or `tail_duration` converted); only the per-step accumulator honours it, so any other reducer declaring one is refused here rather than folding the whole run under a name that promises the tail.
</%doc>\
<%
    if tail and (red.get('kind') not in ('recurrence', None) or red.get('period_steps') or red.get('statistic') == 'median'):
        raise ValueError(
            f"Observation {name!r} declares a trailing window ({tail} samples) on a streamed {red.get('kind')!r} reducer, which folds the whole run; drop `reduce: streaming` or the tail."
        )
%>\
% if red.get('kind') == 'convolution':
${render_convolution_reduction(red, name, s_idx, dt)}\
% elif red.get('kind') == 'stride':
${render_stride_reduction(red, name, s_idx, dt)}\
% elif red.get('kind') == 'comoment':
${render_comoment_reduction(red, name, s_idx, dt)}\
% elif red.get('kind') == 'run':
${render_run_reduction(red, name, s_idx, dt)}\
% elif red.get('kind') == 'wave':
${render_wave_reduction(red, name, s_idx, dt)}\
% else:
${render_recurrence_reduction(red, name, s_idx, dt, tail)}\
% endif
</%def>\
<%def name="render_comoment_reduction(red, name, s_idx, dt)">\
<%doc>
    Cumulative co-moment FC reducer (a compute_fc pipeline marked reduce: streaming). Folds the whole post-transient window as a Welford co-moment (add-only, NO eviction — cumulative, not a sliding window), then reads the zero-diagonal Pearson correlation at finalize. Matrix-valued state: `comoment` is (n, n), `mean` is (n,), `count` a scalar. The Pearson `emit` is the declarative windowed_fc recipe already lowered to this backend (utils._resolve_fc_stream via resolve_streaming_reducer). A block folds in whole, not sample by sample: its accepted rows' mean and centred co-moment (one matmul) merge into the running state by the pairwise Welford update (Chan, Golub & LeVeque 1979), the batched form of the recipe's per-sample `add`. Per sample that is an O(n^2) outer product plus two O(n^2) selects, which on a 379-node network cost more than the integration step itself; per block it is one BLAS product. Equal to compute_fc(source, skip_t) to f64 rounding; the compute_fc skip_t adds to the transient `skip` so the same leading samples are dropped.
</%doc>\
<%
    _states = list(red['states'])          # ['count', 'mean', 'comoment']
    _emit = red['emit']                    # zero-diagonal Pearson correlation over comoment
    _skip_t = int(red.get('skip_t', 0))
    _acc = ", ".join(_states)
    # Keyed by state role, never position, so a reducer-spec reorder cannot silently mis-shape the accumulator.
    _INIT_SHAPE = {'count': 'jnp.array(0)', 'mean': 'jnp.zeros((n,))', 'comoment': 'jnp.zeros((n, n))'}
    _missing = [_s for _s in _states if _s not in _INIT_SHAPE] + [_s for _s in _INIT_SHAPE if _s not in _states]
    if _missing:
        raise ValueError("co-moment reducer: no carry-init shape for state(s) %s" % _missing)
    _init_tuple = ", ".join(_INIT_SHAPE[_s] for _s in _states)
%>\
def _reduction_${name}(s_var=${s_idx}, dt=${repr(dt)}, skip=0, progress=False, settle=None, memory=None):
    # progress, settle and memory are accepted and ignored, so every reducer factory shares one call site: only a reducer with memory (a kernel's ring, a monitor observer's states) has history to warm or carry.
    _skip = skip + ${_skip_t}
    def _init(template, n_steps):
        n = template.shape[-1]
        return (${_init_tuple}, jnp.array(0))
    def _update(acc, block):
        ${_acc}, _gstep = acc
        x = block[:, s_var, :]
        # Only rows past `skip` are folded, since a running correlation must not see the dropped leading samples.
        _accept = (_gstep + jnp.arange(x.shape[0])) >= _skip
        _w = _accept.astype(x.dtype)[:, None]
        _m = jnp.sum(_accept)
        _mf = _m.astype(x.dtype)
        _block_mean = jnp.sum(_w * x, axis=0) / jnp.maximum(_mf, 1.0)
        _xc = (x - _block_mean) * _w
        _n1 = (count + _m).astype(x.dtype)
        _delta = _block_mean - mean
        mean = mean + _delta * _mf / jnp.maximum(_n1, 1.0)
        comoment = comoment + _xc.T @ _xc + jnp.outer(_delta, _delta) * (count.astype(x.dtype) * _mf / jnp.maximum(_n1, 1.0))
        count = count + _m
        return (${_acc}, _gstep + x.shape[0])
    def _finalize(acc):
        ${_acc}, _gstep = acc
        return ${_emit}
    return (_init, _update, _finalize)
</%def>\
<%def name="render_run_reduction(red, name, s_idx, dt)">\
<%doc>
    A reducer recipe read out once over the run (`emit_kind: run`, utils._resolve_run_stream), such as the phase locking value. Its `add` folds one sample of the source at a time, every sample from the transient `skip` on, and its `emit` is read out at finalize, so the carry is the recipe's state and never a trajectory. Every state starts at zero in the shape `add` gives it from a zero scalar, which `jax.eval_shape` finds without computing anything, so a node-by-node accumulator needs no declared shape.
</%doc>\
<%
    _acc = ", ".join(red['states'])
%>\
def _reduction_${name}(s_var=${s_idx}, dt=${repr(dt)}, skip=0, progress=False, settle=None):
    # progress and settle are accepted and ignored, so every reducer factory shares one call site: only a kernel-bearing reducer has history to warm.
    def _add(${_acc}, v):
% for _lhs, _rhs in red['add']:
        ${_lhs} = ${_rhs}
% endfor
        return (${_acc},)
    def _init(template, n_steps):
        _zero = jnp.zeros((), template.dtype)
        _shapes = jax.eval_shape(_add, *[_zero] * ${len(red['states'])}, template[s_var])
        return (*[jnp.zeros(_s.shape, _s.dtype) for _s in _shapes], jnp.array(0))
    def _update(carry, block):
        def _step(state, row):
            *_folded, _gstep = state
            _added = _add(*_folded, row[s_var])
            _folded = [jnp.where(_gstep >= skip, _new, _old) for _new, _old in zip(_added, _folded)]
            return (*_folded, _gstep + 1), None
        return jax.lax.scan(_step, carry, block)[0]
    def _finalize(carry):
        ${_acc}, _gstep = carry
        return ${red['emit']}
    return (_init, _update, _finalize)
</%def>\
<%def name="render_convolution_reduction(red, name, s_idx, dt)">\
<%doc>
    Streaming HRF-Volterra BOLD reducer (Observation.reduce == 'streaming'). Recasts the post-scan bold pipeline (HRF kernel -> stride decimation -> prepend downsampled transient -> 'valid' HRF convolution -> Volterra scaling -> subsample at the TR) as a block reducer: a downsampled-history ring buffer folds each integration block, and strided_convolve (a backend-abstracted printer primitive) evaluates the 'valid' convolution ONLY at the TR boundaries, so the full trajectory is never held. The portable array ops (subsample / concatenate / strided_convolve / Volterra scaling) are rendered via render_expression; the ring/buffer scaffolding is the backend template's concern, exactly as the recurrence reducer mixes jax.lax.scan with printed exprs. Byte-identical to the materialised pipeline to f64 rounding (strided_convolve is ~1e-12 vs the FFT fftconvolve). The declared settle is the head of the same window, so the ring warms on real signal and the settle's own BOLD samples are dropped at finalize.

    The TR grid is anchored to MEASUREMENT: sample m covers `(skip + m*_ds*_tr, skip + (m+1)*_ds*_tr]` whatever the settle is, so a recipe never has to move its `transient_time` to suit the reducer. Two static offsets carry that -- the decimation phase, and `_phase` extra ring rows that shift the strided convolution's own grid by the part of a TR the settle leaves over. Both are zero where the settle spans whole BOLD periods, which is the only case codegen used to accept, so nothing already streaming moves.
</%doc>\
<%
    from tvbo.codegen import render_expression
    _cv = ['_block_voi', '_ds', '_off', '_ring', '_block_ds', '_signal', '_kernel', '_tr', '_conv']
    _rc = lambda e: render_expression(e, format='jax', parameters=_cv)
%>\
_warmup_${name} = ${red['warmup_steps']}
"""Raw integration steps of history this reducer's 'valid' convolution consumes before its first sample.

Module level, and a literal rather than a shape read off the kernel, because a caller has to know it before anything is built: it is what a settle scan's trajectory is trimmed to, so warming the ring costs the kernel's support rather than the whole settle. Read from the generator's own `time_range` in time, so it is the same span whatever grid the kernel is sampled on.
"""


def _reduction_${name}(s_var=${s_idx}, dt=${repr(dt)}, skip=0, progress=False, settle=None, memory=None):
    _kernel = ${red['kernel_call']}   # HRF kernel array [K] (the pipeline's kernel function)
    _K = _kernel.shape[0]
    _ds = ${red['ds_steps']}          # decimation stride (raw integration steps / downsampled sample)
    _tr = ${red['tr_stride']}         # TR stride (downsampled samples / BOLD sample)
    _off, _ds_skip = _measured_grid(skip, _ds)
    # The settle the TR grid has to clear, and the leading BOLD samples that lie inside it. `_phase` rows of ring beyond the kernel shift the strided convolution onto the measured grid, so the first reported sample ends one whole TR after t=0.
    _phase = (-_ds_skip) % _tr
    _skip_bold = -(-_ds_skip // _tr)
    if memory is not None and (settle is not None or skip):
        raise ValueError("a reducer was given a carried ring together with a settle or a skip; the ring already holds the history before this window, so either would be folded in twice. Pass one.")
    def _init(template, n_steps):
        n = template.shape[-1]
        _n_ds = len(range(_off, n_steps, _ds))        # downsampled samples over the run
        _n_bold = (_n_ds + _phase) // _tr             # BOLD samples at TR boundaries
        _ring0 = _warm_ring(settle, skip, s_var, _ds, _K + _phase, n) if memory is None else memory
        return (_ring0, jnp.zeros((_n_bold, n)), jnp.array(0))
    def _update(acc, block):
        _ring, _bold, _ds_count = acc
        _block_voi = block[:, s_var, :]                     # source column -> [block_len, n]
        _block_ds = ${_rc("subsample(_block_voi, _off, _ds)")}      # SubSampling decimation
        _m_b = _block_ds.shape[0]
        _signal = ${_rc("concatenate(_ring, _block_ds)")}          # [_K + _phase + m_b, n]
        _conv = ${_rc("strided_convolve(_signal, _kernel, _tr)")}  # 'valid' conv at TR boundaries
        # The pipeline's own Volterra step over the convolution, emitted as the materialised monitor emits it, where the pipeline declares one.
        _samples = ${red['scaling'] or '_conv'}
        _start = _ds_count // _tr
        _bold = jax.lax.dynamic_update_slice(_bold, _samples, (_start, 0))
        _ring = _signal[-(_K + _phase):]
        _ds_next = _ds_count + _m_b
        if progress:
            # Fires from inside the compiled scan so a long fold streams live; the plain-bool guard keeps a vmapped grid from flooding.
            _done = _ds_next // _tr
            _ntot = _bold.shape[0]
            _every = jnp.maximum(1, _ntot // 50)
            jax.lax.cond(
                (_done // _every) > ((_ds_count // _tr) // _every),
                lambda: jax.debug.print("  post-eval: streamed {}/{} BOLD samples", _done, _ntot),
                lambda: None,
            )
        return (_ring, _bold, _ds_next)
    def _finalize(acc):
        _ring, _bold, _ds_count = acc
        return _bold[_skip_bold:]
    return (_init, _update, _finalize)
</%def>\
<%def name="render_stride_reduction(red, name, s_idx, dt)">\
<%doc>
    Streaming stride reducer (Observation.reduce == 'streaming' over a pure decimation pipeline). Keeps every _ds-th sample of the source column and writes it straight into a preallocated buffer, so a run that reports 1/_ds of its samples never materialises the other (_ds - 1)/_ds. Bit-identical to the materialised SubSampling: the kept samples are the same samples. Block boundaries are multiples of _ds (streaming_post_eval_plan), so a block's local decimation grid is the global one and the write slot is exact.

    The grid is anchored to MEASUREMENT, not to the scan: sample m covers the steps `(skip + m*_ds, skip + (m+1)*_ds]` and is taken at the last of them, so the decimation phase is `(skip - 1) % _ds` rather than `_ds - 1`. Where the settle spans whole periods the two coincide and nothing moves; where it does not, this is what keeps a reported timestamp from carrying a fractional-period offset that changes whenever `transient_time` does.
</%doc>\
<%
    from tvbo.codegen import render_expression
    _rc = lambda e: render_expression(e, format='jax', parameters=['_block_voi', '_ds', '_off'])
%>\
def _reduction_${name}(s_var=${s_idx}, dt=${repr(dt)}, skip=0, progress=False, settle=None, memory=None):
    # progress, settle and memory are accepted and ignored, so every reducer factory shares one call site: only a reducer with memory (a kernel's ring, a monitor observer's states) has history to warm or carry.
    _ds = ${red['ds_steps']}           # decimation stride (integration steps per kept sample)
    _off, _skip_n = _measured_grid(skip, _ds)
    def _init(template, n_steps):
        n = template.shape[-1]
        return (jnp.zeros((len(range(_off, n_steps, _ds)), n)), jnp.array(0))
    def _update(acc, block):
        _out, _count = acc
        _block_voi = block[:, s_var, :]
        _samples = ${_rc("subsample(_block_voi, _off, _ds)")}
        _out = jax.lax.dynamic_update_slice(_out, _samples, (_count // _ds, 0))
        return (_out, _count + block.shape[0])
    def _finalize(acc):
        _out, _count = acc
        return _out[_skip_n:]
    return (_init, _update, _finalize)
</%def>\
<%def name="render_observer_dvs(dvs, jc, ind)">\
<%doc>
    The two per-step observer fragments every reduction branch shares, emitted at the caller's indentation `ind` with its expression printer `jc(expr, text)`, which prints an equation's authored `text` where it can. Kept separate because the histogram fold evaluates its per-step sample BETWEEN them.
</%doc>\
% for _d in dvs:
% if 'surrogate' in _d:
${render_surrogate(_d['name'], _d['surrogate'], jc, ind)}\
% else:
${ind}${_d['name']} = ${jc(_d['expr'], _d.get('text'))}
% endif
% endfor
</%def>\
<%def name="render_surrogate(sname, surr, jc, ind)">\
<%doc>
    A permutation-significance surrogate (DerivedVariable.surrogate): re-evaluate a named statistic under the fixed `(n_perm, n)` permutation table and report the per-element exceedance p-value. `expr` is the statistic as a self-contained function of the permuted symbol; the observed value reuses the already-computed statistic DV. `family_reduce` (e.g. `nanmax`) collapses the permuted statistic over its element axes to one family-wise extremum per permutation — the Westfall–Young max-T FWE null each observed element is tested against; absent → the symmetric per-element test.
</%doc>\
<%
    _perm = surr['permute']
    _perms = surr['perms']
    _cmp = surr['compare']
    _fam = surr.get('family_reduce')
    _obs = surr.get('statistic')
%>\
${ind}def _surrstat_${sname}(${_perm}):
${ind}    return ${jc(surr['expr'])}
${ind}_obs_${sname} = ${_obs if _obs else '_surrstat_%s(%s)' % (sname, _perm)}
${ind}_null_${sname} = jax.vmap(_surrstat_${sname})(${_perm}[${_perms}])
% if _fam:
${ind}_null_${sname} = jnp.${_fam}(_null_${sname}, axis=tuple(range(1, _null_${sname}.ndim)))
${ind}${sname} = jnp.mean((_null_${sname}.reshape((-1,) + (1,) * _obs_${sname}.ndim) ${_cmp} _obs_${sname}[None]) * 1.0, axis=0)
% else:
${ind}${sname} = jnp.mean((_null_${sname} ${_cmp} _obs_${sname}) * 1.0, axis=0)
% endif
</%def>\
<%def name="render_observer_states(states, jc, ind)">\
<%doc>
    `states` is the subset this branch advances: all of them, or memory-only for the histogram fold (an accumulator there is the histogram itself).
</%doc>\
% for s in states:
${ind}_new_${s['name']} = ${jc(s['update'], s.get('text'))}
% endfor
</%def>\
<%def name="render_observer_constants(rpars, kind)">\
<%doc>
    Bind each observer constant by name in the reducer closure the init/update/finalize triple shares: a literal inlines, and a sourced or produced operator is read once through `_load_constant`, so a large array never enters the generated source. `kind` names the observer in the error a constant that reached render unmaterialised raises.
</%doc>\
<%
    from tvbo.templates.tvboptim.utils import render_jax_default
%>\
% for _pname, _pdef in rpars.items():
% if _pdef.get('lazy'):
    ${_pname} = _load_constant(${repr(_pdef['lazy'][0])}, ${repr(_pdef['lazy'][1])})
% elif 'value' in _pdef:
    ${_pname} = ${render_jax_default(_pdef['value'])}
% else:
<% raise ValueError("%s constant %r reached render unmaterialised; call resolve_reduction(obs, experiment) so a sourced/produced constant is written before emission" % (kind, _pname)) %>
% endif
% endfor
</%def>\
<%def name="render_recurrence_reduction(red, name, s_idx, dt, tail=None)">\
<%
    from tvbo.codegen import render_expression
    from tvbo.codegen.code import render_verbatim
    _is_median = red.get('statistic', 'mean') == 'median'
    _period_steps = red.get('period_steps')
    # A pure accumulator folds the sample at skip; a memory-dependent observer has no predecessor there, so it starts after.
    _gate = '>=' if red.get('skip_inclusive') else '>'
    _snames = [s['name'] for s in red['states']]
    _mem = [s for s in red['states'] if not s['is_accumulator']]   # memory-only states
    _mnames = [s['name'] for s in _mem]
    _src = red['source']
    _rpars = red.get('parameters') or {}   # observer constants, bound by name below
    _derived = red.get('derived', [])      # per-step derived-variable chain (sympy Exprs)
    # The output DV stays inlined at finalize, so only the DVs that feed states are computed per step.
    _step_dvs = [d for d in _derived if d['name'] != red.get('output_name')]
    _dconsts = red.get('derived_constants') or []
    _rparams = (_snames + [d['name'] for d in _derived] + [d['name'] for d in _dconsts]
                + list(_rpars) + [_src, 'dt', 'count'])
    _rufuncs = {f: f for f in red['functions']}
    _jc = lambda e, ps=_rparams: render_expression(e, format='jax', user_functions=_rufuncs, parameters=ps)
    # An equation's authored text in its operation order where it is plain arithmetic, else its SymPy form.
    _vc = lambda e, text=None: (text and render_verbatim(text, format='jax', user_functions=_rufuncs)) or _jc(e)
    _h = red.get('histogram')   # guaranteed present for median (resolve_reduction requires it)
    _mem_pre = "".join("%s, " % _n for _n in _mnames)        # "s_prev, "
    _mem_new = "".join("_new_%s, " % _n for _n in _mnames)   # "_new_s_prev, "
    _mem_ini = "".join("jnp.full((n,), %r), " % s['init'] for s in _mem)
    _ind = ' ' * 12   # the scan-step body's indentation, shared by the emitted fragments
    _from = ", _from" if tail else ""   # carried first step of the trailing window, known once init sees n_steps
%>\
def _reduction_${name}(s_var=${s_idx}, dt=${repr(dt)}, skip=0, progress=False, settle=None, memory=None):
    # progress and settle are accepted and ignored; `memory` is the observer state a monitor carries from the window before this one (monitor form only), see the monitor class's `carry_warmup`.
% if red.get('observer_step') is not None:
    dt = ${repr(red['observer_step'])}  # the observer's own step, which its equations read as `dt`
% endif
% if _rpars:
    # Bound by name in the closure the init/update/finalize triple shares: a literal inlines, a sourced operator is read once so a large array never enters this source.
${render_observer_constants(_rpars, 'observer')}\
% endif
% for _fname, _fdef in red['functions'].items():
    def ${_fname}(${", ".join(_fdef['args'])}):
        return ${_jc(_fdef['expr'], _fdef['args'])}
% endfor
% if _dconsts:
    # Bound once rather than per step, as they cannot depend on a state or the observed signal.
% for _d in _dconsts:
    ${_d['name']} = ${_vc(_d['expr'], _d.get('text'))}
% endfor
% endif
% if _is_median:
    # A per-node histogram folded into the carry gives the 0.5 quantile at finalize in O(bins) memory, which a running sum cannot.
    _hlo, _hhi, _hbins = ${_h['lo']}, ${_h['hi']}, ${_h['bins']}
    _hbw = (_hhi - _hlo) / _hbins
    def _init(template, n_steps):
        n = template.shape[-1]
        return (${_mem_ini}jnp.zeros((_hbins, n)), jnp.array(0))
    def _update(acc, block):
        def _step(carry, s_row):
            ${_mem_pre}_counts, _gstep = carry
            ${_src} = s_row[s_var]
            _accumulate = _gstep ${_gate} skip
${render_observer_dvs(_step_dvs, _vc, _ind)}\
            _q_step = ${_vc(red['output'], red.get('output_text'))}
            _b = jnp.clip(((_q_step - _hlo) / _hbw).astype(jnp.int32), 0, _hbins - 1)
            _counts = _counts.at[_b, jnp.arange(_counts.shape[1])].add(jnp.where(_accumulate, 1.0, 0.0))
${render_observer_states(_mem, _vc, _ind)}\
            return (${_mem_new}_counts, _gstep + 1), None
        return jax.lax.scan(_step, acc, block)[0]
    def _finalize(acc):
        ${_mem_pre}_counts, _gstep = acc
        _total = _counts.sum(0)
        _cum = jnp.cumsum(_counts, 0)
        _target = _total * 0.5   # median = 0.5 quantile
        _bi = jnp.clip(jnp.sum(_cum < _target[None, :], axis=0), 0, _hbins - 1)
        _cb = jnp.where(_bi > 0, jnp.take_along_axis(_cum, jnp.maximum(_bi - 1, 0)[None, :], 0)[0], 0.0)
        _frac = (_target - _cb) / jnp.maximum(jnp.take_along_axis(_counts, _bi[None, :], 0)[0], 1.0)
        return _hlo + (_bi + _frac) * _hbw
    return (_init, _update, _finalize)
% elif _period_steps:
    # Monitor form (Observation.period): emit the observer's output every _period steps into a preallocated series; states advance every step and `skip` drops the leading transient samples at finalize.
<%
    _out_per_step = red.get('output_per_step', True)
    _spre = "".join("%s, " % _n for _n in _snames)   # "acc, " per state, empty for an observer of its output alone
%>\
    _period = ${red.get('observer_period') or _period_steps}   # observer steps per emitted sample
    _every = ${_period_steps}   # integration steps per emitted sample
    if memory is not None and skip:
        raise ValueError("a monitor reducer was given carried states together with a skip; the states already hold the history before this window, so the settle would be folded in twice. Pass one.")
    def _step(carry, s_row):
        ${_spre}${"_emit, " if _out_per_step else ""}= carry
        ${_src} = s_row[s_var]
${render_observer_dvs(_step_dvs, _vc, ' ' * 8)}\
${render_observer_states(red['states'], _vc, ' ' * 8)}\
% if _out_per_step:
        # readout evaluated from the advanced state each step, carried in one slot (per-step values never stacked)
% if _snames:
        ${", ".join(_snames)} = ${", ".join("_new_%s" % _n for _n in _snames)}
% endif
        return (${_spre}${_vc(red['output'], red.get('output_text'))},), None
% else:
        return (${", ".join("_new_%s" % _n for _n in _snames)},), None
% endif
    def _chunk(carry, rows):
% if _out_per_step and not _snames:
        carry = _step(carry, rows[-1])[0]   # without states a sample depends on its own step alone
% else:
        carry = jax.lax.scan(_step, carry, rows)[0]
% endif
% if _out_per_step:
        return carry, carry[-1]
% else:
        # readout is a function of the states alone: evaluated once per emitted sample, not per step
        ${", ".join(_snames)}, = carry
        return carry, ${_vc(red['output'], red.get('output_text'))}
% endif
    def _init(template, n_steps):
        if memory is None:
            n = template.shape[-1]
            _st = (${"".join("jnp.full((n,), %r), " % s['init'] for s in red['states'])})
% if _out_per_step:
            # one step traced from a scalar placeholder gives the slot the shape and dtype of the output itself
            _slot = jax.eval_shape(_step, (*_st, jnp.zeros(())), template)[0][-1]
            _st = (*_st, jnp.zeros(_slot.shape, _slot.dtype))
% endif
        else:
            _st = tuple(memory)
% if _out_per_step:
        _sample = _st[-1]   # a sample is the carried output slot
% else:
        _sample = jax.eval_shape(_chunk, _st, template[None])[1]   # one emitted sample, whatever shape the output has
% endif
        return (*_st, jnp.zeros((n_steps // _every, *_sample.shape), _sample.dtype), jnp.array(0))
    def _update(acc, block):
        *_st, _out, _count = acc
% if red.get('substeps', 1) > 1:
        block = jnp.repeat(block, ${red['substeps']}, axis=0)   # each integration step's input, once per observer step inside it
% elif red.get('stride', 1) > 1:
        block = block[${red['stride']} - 1::${red['stride']}]   # one input per observer step, the last of the integration steps it spans, as tvboptim's BalloonWindkesselBold takes it
% endif
        _n_full, _rem = divmod(block.shape[0], _period)
        if _rem and _n_full:
            # a block longer than one period must be a whole number of periods, else its samples shift off the global grid; a sub-period block is the final tail (handled below)
            raise ValueError(
                f"monitor reducer: a {block.shape[0]}-step block is not a whole number of "
                f"{_period}-step emission periods; size blocks from period_in_steps.")
        _chunks = block[:_n_full * _period].reshape(_n_full, _period, *block.shape[1:])
        _st, _samples = jax.lax.scan(_chunk, tuple(_st), _chunks)
        _out = jax.lax.dynamic_update_slice(_out, _samples, (_count, *(0,) * (_out.ndim - 1)))
        if _rem:
            # A short tail block emits nothing; its steps still advance the observer.
            _st = jax.lax.scan(_step, _st, block[_n_full * _period:])[0]
        return (*_st, _out, _count + _n_full)
    def _finalize(acc):
% if red.get('variable_axis'):
        return acc[-2][skip // _every:][:, None, :]   # the samples past the transient
% else:
        return acc[-2][skip // _every:]   # the sample buffer, past the transient
% endif
    return (_init, _update, _finalize)
% else:
<% _counters = "jnp.array(0), jnp.array(0)" + (", jnp.maximum(jnp.array(n_steps) - %d, 0)" % tail if tail else "") %>\
    def _step(carry, s_row):
        ${", ".join(_snames)}, _count, _gstep${_from} = carry
        ${_src} = s_row[s_var]
        _accumulate = ${"(_gstep %s skip) & (_gstep >= _from)" % _gate if tail else "_gstep %s skip" % _gate}
${render_observer_dvs(_step_dvs, _vc, ' ' * 8)}\
${render_observer_states(red['states'], _vc, ' ' * 8)}\
% for s in red['states']:
% if s['is_accumulator']:
        _new_${s['name']} = jnp.where(_accumulate, _new_${s['name']}, ${s['name']})
% endif
% endfor
        _count = _count + jnp.where(_accumulate, 1, 0)
        return (${", ".join("_new_%s" % _n for _n in _snames)}, _count, _gstep + 1${_from}), None
    def _init(template, n_steps):
% if red.get('output_only'):
        # the running sum takes the shape of the output it sums, read from one step traced from a scalar
        _traced = jax.eval_shape(_step, (jnp.zeros(()), ${_counters}), template)[0][0]
        return (jnp.zeros(_traced.shape), ${_counters})
% else:
        n = template.shape[-1]
        return (${", ".join("jnp.full((n,), %r)" % s['init'] for s in red['states'])}, ${_counters})
% endif
    def _update(acc, block):
        return jax.lax.scan(_step, acc, block)[0]
    def _finalize(acc):
        ${", ".join(_snames)}, count, _gstep${_from} = acc
        return ${_vc(red['output'], red.get('output_text'))}
    return (_init, _update, _finalize)
% endif
</%def>\
<%def name="render_wave_reduction(red, name, s_idx, dt)">\
<%doc>
    Grouped wave-metrics reducer (Observation whose value collapses BOTH time and the node axis into per-group scalars — the cortical wave detector: proportion_waves, proportion_directed, rho per hemisphere). Unlike the per-node recurrence, the output is keyed by (group, metric), not node, so it cannot come from `template.shape[-1]`. The heavy per-emitted-step math (gradient → angular-similarity → surrogate → HHD → correlation) is the SAME declarative DV chain the other observers use — incl. the permutation surrogate (render_surrogate) — and produces one (n_groups,) vector per named output (`corr`, `wave_present`, `sig_corr`). Only the outer carry is bespoke: a monitor-style (n_ds, n_groups) buffer per output (n_ds is the downsampled sample count — small, so buffering is cheap and duration is never materialised at node resolution), reduced at finalize to the three metrics via exact masked statistics (`nanmedian` over wave-present samples is Koller's rho, no binning). One block per grid cell; blocks are period-aligned (streaming_post_eval_plan), matching the stride reducer. PROPAGATION GATE (emitted iff the partition declares `propagation`, resolved into `red['propagation']`): a standing field passes a per-frame wave test yet does not travel, so the carry also holds a running O(elements) post-transient sum of the declared per-element unit `direction` components, and finalize zeroes a group's proportion_waves when its `mask`-weighted direction dispersion mean(1-|time-mean dir|) falls below `min_dispersion`. A partition without the gate emits the plain reducer.
</%doc>\
<%
    from tvbo.codegen import render_expression
    from tvbo.codegen.code import render_verbatim
    _G = red['n_groups']
    _period = red['period_steps']
    _src = red['source']
    _rpars = red.get('parameters') or {}
    _derived = red.get('derived', [])   # per-emitted-step DV chain producing the named outputs
    _corr, _wave, _sig = red['corr'], red['wave_present'], red['sig_corr']
    _gv = red.get('group_vmap')   # {gather: <param>, over: [<group-indexed params>]} or None
    _rparams = ([d['name'] for d in _derived] + list(_rpars) + [_src, 'dt'])
    _rufuncs = {f: f for f in red.get('functions', {})}
    _jc = lambda e, text=None: (text and render_verbatim(text, format='jax', user_functions=_rufuncs)) or render_expression(e, format='jax', user_functions=_rufuncs, parameters=_rparams)
    # Propagation gate (see the docstring): the resolved gate or None, its direction components, the names a block unpacks them into, and the `_sample` return suffix.
    _gate = red.get('propagation')
    _gdir = _gate['direction'] if _gate else []
    _gp = ['_p%d' % _k for _k in range(len(_gdir))]
    _gret = ''.join(', ' + _d for _d in _gdir)
%>\
def _reduction_${name}(s_var=${s_idx}, dt=${repr(dt)}, skip=0, progress=False, settle=None, memory=None):
    # progress, settle and memory are accepted and ignored, so every reducer factory shares one call site: only a reducer with memory (a kernel's ring, a monitor observer's states) has history to warm or carry.
% if _rpars:
    # A literal inlines and a sourced operator is read once, so a large array never enters this source.
${render_observer_constants(_rpars, 'wave observer')}\
% endif
% for _fname, _fdef in red.get('functions', {}).items():
    def ${_fname}(${", ".join(_fdef['args'])}):
        return ${_jc(_fdef['expr'])}
% endfor
    _period = ${_period}
% if _gv:
    # The per-timestep body is written once for a single group and vmapped over the partition axis, so the surrogate stays a per-vertex max-T inside the vmap.
    def _detect(${", ".join([_src] + _gv['over'])}):
${render_observer_dvs(_derived, _jc, ' ' * 8)}\
        return ${_corr}, ${_wave} * 1.0, ${_sig} * 1.0${_gret}
    def _sample(_theta_all):
        ${_src}_g = _theta_all[${_gv['gather']}]   # (n_groups, nv) per-group vertex gather
        return jax.vmap(_detect, in_axes=(0,) * ${1 + len(_gv['over'])})(${_src}_g, ${", ".join(_gv['over'])})
% else:
    def _sample(${_src}):
        # One downsampled sample gives (n_groups,) per named output, an already group-batched body producing it directly.
${render_observer_dvs(_derived, _jc, ' ' * 8)}\
        return ${_corr}, ${_wave} * 1.0, ${_sig} * 1.0${_gret}
% endif
    def _init(template, n_steps):
        _n_ds = len(range(_period - 1, n_steps, _period))
        _z = jnp.zeros((_n_ds, ${_G}))
% if _gate:
        return (_z, _z, _z, jnp.array(0), jnp.zeros((${_G}, ${len(_gdir)}, ${_gate['mask']}.shape[-1])), jnp.array(0.0))
% else:
        return (_z, _z, _z, jnp.array(0))
% endif
    def _update(acc, block):
% if _gate:
        _corr_buf, _wave_buf, _sig_buf, _count, _dir, _dcnt = acc
% else:
        _corr_buf, _wave_buf, _sig_buf, _count = acc
% endif
        if block.shape[0] % _period:
            # A partial period shifts the block's samples off the global grid and drifts the write row.
            raise ValueError(
                f"wave reducer: a {block.shape[0]}-step block is not a whole number of "
                f"{_period}-step downsample periods; size streaming blocks from period_in_steps.")
        _theta = block[_period - 1 :: _period, s_var, :]        # downsample to (_m, n)
% if _gate:
        _c, _w, _s, ${', '.join(_gp)} = jax.vmap(_sample)(_theta)   # scalars (_m, G); unit direction components (_m, G, n_elements)
% else:
        _c, _w, _s = jax.vmap(_sample)(_theta)                  # batched update over the block's frames; block_size bounds the batch (tvboptim's native per-block fold)
% endif
        _row = _count // _period
        _corr_buf = jax.lax.dynamic_update_slice(_corr_buf, _c, (_row, 0))
        _wave_buf = jax.lax.dynamic_update_slice(_wave_buf, _w, (_row, 0))
        _sig_buf = jax.lax.dynamic_update_slice(_sig_buf, _s, (_row, 0))
% if _gate:
        # running post-transient sum of the per-element unit direction (O(elements), no per-frame buffer)
        _keepm = (_row + jnp.arange(_theta.shape[0]) >= (skip // _period)).astype(${_gp[0]}.dtype)
        _dir = _dir + jnp.sum(_keepm[:, None, None, None] * jnp.stack([${', '.join(_gp)}], axis=2), axis=0)
        _dcnt = _dcnt + jnp.sum(_keepm)
        return (_corr_buf, _wave_buf, _sig_buf, _count + block.shape[0], _dir, _dcnt)
% else:
        return (_corr_buf, _wave_buf, _sig_buf, _count + block.shape[0])
% endif
    def _finalize(acc):
% if _gate:
        _corr_buf, _wave_buf, _sig_buf, _count, _dir, _dcnt = acc
% else:
        _corr_buf, _wave_buf, _sig_buf, _count = acc
% endif
        _keep = skip // _period                                 # drop the transient samples
        _corr_buf, _wave_buf, _sig_buf = _corr_buf[_keep:], _wave_buf[_keep:], _sig_buf[_keep:]
        _nw = _wave_buf.sum(0)                                   # (n_groups,) wave-present count
% if _gate:
        # propagation gate: mask-weighted direction dispersion below the declared minimum -> zero wave count
        _Rf = jnp.linalg.norm(_dir / jnp.maximum(_dcnt, 1.0), axis=1)                       # (G, n_elements)
        _dd = jnp.sum(${_gate['mask']} * (1.0 - _Rf), axis=1) / jnp.sum(${_gate['mask']}, axis=1)
        _nw = jnp.where(_dd >= ${repr(_gate['min_dispersion'])}, _nw, 0.0)              # standing -> no traveling waves
% endif
        _pw = _nw / _wave_buf.shape[0]                           # proportion of waves
        _pd = jnp.where(_nw > 0, (_sig_buf * _wave_buf).sum(0) / _nw, jnp.nan)  # proportion directed
% if _gate:
        _rho = jnp.where(_nw > 0, jnp.nanmedian(jnp.where(_wave_buf > 0, _corr_buf, jnp.nan), axis=0), jnp.nan)
% else:
        _rho = jnp.nanmedian(jnp.where(_wave_buf > 0, _corr_buf, jnp.nan), axis=0)  # exact masked median
% endif
        return jnp.stack([_pw, _pd, _rho], axis=-1)             # (n_groups, metric=3)
    return (_init, _update, _finalize)
</%def>\
"""Observation classes derived from AbstractMonitor for tvboptim."""

import math
import equinox as eqx
import jax
import jax.numpy as jnp
import jax.scipy as jsp
import numpy as np
from types import SimpleNamespace
from tvboptim.experimental.network_dynamics.result import NativeSolution
from tvboptim.observations.tvb_monitors.downsampling import AbstractMonitor
from tvbo.data.types import ObservationResult


def _load_constant(path, key):
    """Load a lazily-stored observer constant (a sourced/produced operator too large to inline) as a jax array, or as text when it holds text such as group labels, which no expression computes on.

    Read once when the reducer is built, so it is captured as a concrete constant in the traced update and never re-read per step. Reuses tvbo's array store, so an h5 or zarr companion is read the same way the network is. A packed kit stages these constants into its own ``constants/`` dir, so when the author's absolute path is absent (a frozen kit run on another machine) the file is resolved by basename under ``$TVBO_CONSTANTS_DIR`` or the run dir's ``constants/``."""
    import numpy as np

    from tvbo.data.matrix_io import LazyArrayStore, resolve_staged_path
    values = np.asarray(LazyArrayStore(resolve_staged_path(path), {}).read_dataset(key))
    return values if values.dtype.kind in "OSU" else jnp.asarray(values)


${render_clock_helpers()}\
<%def name="render_clock_helpers()">\
def _measured_grid(skip, period):
    """Where an output grid anchored to MEASUREMENT falls on a buffer written from the scan.

    A streaming reducer folds one window whose leading ``skip`` steps are the declared settle, and reports a series over what follows. Sample m of that series covers the steps ``(skip + m*period, skip + (m+1)*period]`` and is stamped at the last of them, so the grid it sits on is the measured one: its phase is ``(skip - 1) % period``, and it coincides with the scan-anchored phase ``period - 1`` exactly when the settle spans whole periods.

    Anchoring here rather than requiring alignment is what lets a recipe declare its own settle: a settle that is not a whole number of output samples used to offset every reported timestamp by a fraction of a period, silently, and had to be refused. Returns the grid's phase in integration steps and the number of its samples that fall inside the settle -- the latter rounded up, because a sample straddling t=0 covers settle as well as measurement and belongs to neither window.
    """
    return (skip - 1) % period, -(-skip // period)


def _warmed(monitor, settle):
    """A monitor warmed on the settle that ran before its window, for a caller that integrated the two as separate scans.

    A kernel observation convolves against its own past, so what it reports over the first support-length of its window is decided by what preceded that window. Where the settle is the head of the same scan the monitor eats it in-band and needs nothing from anyone. Where the settle is a scan of its own, that past exists but is not in the window the monitor is handed, and the convolution opens on zeros instead — the same shape, finite throughout, correctly stamped, and wrong by the whole warm-up. Measured on RWW's HRF: the first 20 TRs, which is exactly the kernel's 20000 ms support, out by up to 29%.

    Continuity here is a fact and not a coincidence: the measured window continues the settle step for step, so the settle's tail IS the signal the kernel would have convolved against had the two been one scan. That is what separates this caller from a tuning loop, which is handed successive short windows it does not continue and must carry its warm-up from the window before it instead — the distinction ``carry_warmup`` exists to keep, and the reason a settle is a legitimate source here where a handed-over ``history=`` was not.

    A monitor whose pipeline has no kernel carries no ``carry_warmup`` and is returned untouched, as is any monitor when there is no settle to warm on.
    """
    if settle is None or not hasattr(monitor, "carry_warmup"):
        return monitor
    return monitor.carry_warmup(settle)


def _kept_variable_names(result, voi, pattern="{name}"):
    """The names of the variables *voi* selects from *result*, each written through *pattern*, which a monitor whose output keeps tvboptim's ``[time, variable, node]`` layout reports as its ``variable_names``; None when *result* names none.

    *voi* is a slice, an index, a sequence or array of indices, or a boolean mask with one entry per variable; one that selects nothing *result* holds, or a mask of another length, raises.
    """
    names = getattr(result, "variable_names", None)
    if names is None:
        return None
    names = tuple(names)
    picked = range(len(names))[voi] if isinstance(voi, slice) else voi.tolist() if hasattr(voi, "tolist") else voi
    picked = [kept.tolist() if hasattr(kept, "tolist") else kept for kept in (picked if isinstance(picked, (list, tuple, range)) else [picked])]
    if picked and all(isinstance(kept, bool) for kept in picked):
        if len(picked) != len(names):
            raise ValueError(f"a mask of {len(picked)} entries cannot select from the {len(names)} variables {names}.")
        picked = [index for index, kept in enumerate(picked) if kept]
    return tuple(pattern.format(name=names[index]) for index in picked)


def _without(monitor, *fields):
    """A copy of *monitor* whose *fields* hold None: the one place a monitor's memory is dropped, which every generated `cold` calls with the fields its class carries."""
    return eqx.tree_at(lambda _m: tuple(getattr(_m, _f) for _f in fields), monitor, (None,) * len(fields), is_leaf=lambda _x: _x is None)


@jax.jit
def _traced_call(monitor, result):
    """``monitor(result)`` traced under ``jax.jit`` with the monitor as an input, as a fit carries it, so a forward value is bit for bit the value the same monitor gives inside a fit and a second run reuses the compiled program."""
    return monitor(result)


def _warm_ring(settle, skip, s_var, ds, rows, n):
    """The decimated tail of a settle that ran before the measured window, as a ring a 'valid' convolution starts full.

    A kernel-bearing reducer reports its first sample only once it holds `rows` decimated samples of history. Started cold that history is zeros, and every sample inside the kernel's support is wrong by the whole of it -- 28.77% on the first 20 s of an RWW BOLD run, which is exactly the kernel's own length. Decimation takes the last raw step of each bin, so row j sits `(rows - 1 - j) * ds` steps before the measured window opens and the last row is the step immediately before it. A settle too short to supply them all leaves the earliest rows zero, which is the cold answer for precisely the span no settle covered.
    """
    if settle is None:
        return jnp.zeros((rows, n))
    if skip:
        # The two ways of supplying the settle are exclusive: `skip` says it is the head of the window being folded, `settle` that it is a scan of its own. Both means the same signal warms the ring and is folded again, so every reported sample carries the settle twice — the same shape, finite, correctly stamped, and wrong.
        raise ValueError(
            f"a reducer was given both skip={skip} and a settle to warm on. skip means the settle is "
            "the head of the window being folded; settle means it ran as a separate scan. Pass one."
        )
    _tail = settle[:, s_var, :]
    _need = (rows - 1) * ds + 1
    _short = _need - _tail.shape[0]
    if _short > 0:
        _tail = jnp.concatenate([jnp.zeros((_short, n), _tail.dtype), _tail])
    return _tail[-_need:][::ds]
</%def>\


% if network_obs_keys and bids_dir:
from tvbo.classes.network import Network as _TvboNetwork

_bids_network = _TvboNetwork.from_bids(
    '${bids_dir}',
% if structural_measures:
    structural_measures=${structural_measures},
% endif
    observational_measures=${list(network_obs_keys)},
)
% endif

% if network_edge_arrays:
# Embedded once and shared by observation sources and callable arguments.
% for _label in sorted(network_edge_arrays):
${_edge_const(_label)} = jnp.array(${repr(network_edge_arrays[_label])})
% endfor
% endif

% if network_node_arrays:
# Embedded once; a non-numeric vector such as region labels embeds as a numpy array, jnp having no string dtype.
% for _label in sorted(network_node_arrays):
<%
    _flat = network_node_arrays[_label]
    while isinstance(_flat, list) and _flat and isinstance(_flat[0], list):
        _flat = _flat[0]
    _numeric = all(isinstance(_v, (int, float)) for _v in (_flat if isinstance(_flat, list) else [_flat]))
%>
${_node_const(_label)} = ${'jnp' if _numeric else 'np'}.array(${repr(network_node_arrays[_label])})
% endfor
% endif

% if used_argument_arrays:
# Read through `used:` by pipeline arguments, embedded when the code was generated.
% for _const in sorted(used_argument_arrays):
${_const} = jnp.array(${repr(used_argument_arrays[_const])})
% endfor
% endif

% for module in sorted(callable_imports.keys()):
% if module not in ('jax', 'numpy', 'np', 'jnp', 'equinox', 'eqx'):
import ${module}
% endif
% endfor

% for module, class_names in sorted(class_ref_imports.items()):
% for class_name in sorted(class_names):
from ${module} import ${class_name} as _Ext${class_name}
% endfor
% endfor

<% _all_obs_dims = _observation_dims(experiment, reductions) %>\
<% _kernel_reach = [] %>\
<% memory_monitors = set() if memory_monitors is None else memory_monitors %>\
% for obs in obs_list:
<%
    obs_name = obs['name']
    obs_source = obs['source']
    # Regular observations don't have source_observation - that's only for DerivedObservation
    pipeline = obs['pipeline']
    class_ref = obs.get('class_reference')
    class_name = monitor_class_name(obs_name)

    # Check if source is from network.observations (static data from BIDS)
    is_network_observation = obs_source and str(obs_source).startswith('network.observations.')
    network_obs_key = str(obs_source).split('network.observations.')[1] if is_network_observation else None

    # A connectome source short-circuits to the embedded constant only without a pipeline; with one it falls through so the matrix reaches the callable as an argument.
    _src_type, _src_val = parse_reference(obs_source) if obs_source else (None, None)
    network_edge_label = _edge_label(_src_val) if _src_type == 'network' else None
    is_network_edge = network_edge_label is not None and not pipeline

    # Bound at run_experiment time by _bind_network_observations, so this template emits no monitor for it.
    is_dataset_target = obs_source and str(obs_source).startswith('dataset.subject.')

    # The axes the first pipeline step reads, so an equation step may name one (`sum_axis(x, node)`): a sourced observation's own, the (time, variable, node) trajectory otherwise, unknown for an embedded constant.
    _pipeline_input_dims = None if (network_edge_label or is_network_observation or is_dataset_target) else (_all_obs_dims.get(str(obs_source)) or ('time', 'variable', 'node'))

    # A monitor's `voi`: the one source column, or every source column in the listed order.
    source_cols = resolve_source_columns(obs['sources'], obs_name)
    state_idx = source_cols[0]
    voi = state_idx if len(source_cols) == 1 else source_cols
    # The variables a pipeline monitor's input holds: the equation's one, each source's, or the whole recorded layout.
    n_observed = 1 if obs['equation'] else len(source_cols) if obs_source else len(var_names)
    if (obs['reduction'] is not None and len(source_cols) > 1) or ((obs['reduction'] is not None or class_ref) and obs['equation']):
        _reader = 'a streamed reducer, which reads one recorded variable' if obs['reduction'] is not None else 'its class_reference, which reads the recorded variables'
        raise ValueError(
            f"Observation {obs_name!r} lists the sources {obs['sources']}{' under an equation' if obs['equation'] else ''}, "
            f"but it is computed by {_reader} as recorded. Declare it as a pipeline observation instead."
        )
%>
% if obs['reduction'] is not None:
## The (init, update, finalize) triple serves both paths: the host run scans the whole trajectory as one block, the grid folds it in-carry with none held.
${render_reduction(obs['reduction'], obs_name, state_idx, dt, obs['tail_steps'])}
% endif
% if is_dataset_target:
## Bound at run_experiment time by _bind_network_observations, so no monitor is emitted here.
# ${obs['label'] or obs_name} <- dataset.subject.${str(obs_source).split('.')[-1]} (runtime-bound)

% elif is_network_edge and network_edge_label in network_edge_arrays:
## =============================================================================
## Static Network Edge Data (embedded connectome matrix — shared constant)
## =============================================================================
# ${obs['label'] or obs_name} - edge data from network
${obs_name} = ${_edge_const(network_edge_label)}

% elif is_network_observation and bids_dir:
## =============================================================================
## Static Network Observation (data from BIDS - module-level constant)
## =============================================================================
# ${obs['label'] or obs_name} - static data loaded from BIDS
${obs_name} = jnp.asarray(_bids_network.observations['${network_obs_key}'])

% elif class_ref:
## =============================================================================
## Class Reference Observation (direct external class usage)
## =============================================================================
<%
    ext_class_name = class_ref['name']
    ext_module = class_ref['module']
    constructor_args = class_ref['constructor_args']
    constructor_arg_codes = dict(class_ref.get('constructor_arg_codes') or {})
    call_args = class_ref['call_args']
    if class_ref.get('accepts_voi') and 'voi' not in constructor_arg_codes:
        constructor_arg_codes['voi'] = 'voi'
    # An external monitor records every variable unless the observation narrows it to its sources, as `voi=None` means to these classes and to TVB's own monitors.
    _ref_voi = voi if obs_source else None
    # The settle's share of THIS monitor's output grid, counted from the declared reporting period rather than from a time axis that is a tracer under jit. A period below one step, or one that is not a number, reports on the integration grid.
    _ext_period = to_numeric(constructor_args.get('period') or obs.get('period'))
    _ext_grid = max(1, int(round(float(_ext_period) / dt))) if isinstance(_ext_period, (int, float)) else 1
    # An external class is a black box, so which of the two settle conventions applies is DECLARED. `warmup` present means kernel-bearing: the cut is taken at the input, the support stays in front of t=0 for the class to eat, and nothing is taken off the output. Absent means memoryless -- one output per period with no history behind it -- and the settle's own output samples are dropped, which needs the settle to span whole periods.
    _ext_warmup = int(class_ref.get('warmup_steps') or 0)
    # With a warm-up declared the wrapper carries it; a class known to read history (`reads_history`) under a reference that declares none is left for a loop to refuse.
    if _ext_warmup or class_ref.get('reads_history'):
        memory_monitors.add(obs_name)
    if n_transient and not _ext_warmup:
        _assert_transient_on_sample_grid(experiment, obs_name, _ext_grid, 'monitor')

    # Build constructor kwargs string
    init_kwargs = []
    for arg_name, arg_val in constructor_args.items():
        if arg_val is not None:
            if isinstance(arg_val, str) and not arg_val.replace('.', '').replace('-', '').isdigit():
                init_kwargs.append(f"{arg_name}='{arg_val}'")
            else:
                init_kwargs.append(f"{arg_name}={arg_val}")
    init_kwargs_str = ', '.join(init_kwargs)

%>

class ${class_name}(eqx.Module):
    """${docstring_text(obs['label'] or obs_name)} observation (external class wrapper).

    ${docstring_text(obs['description'] or f'Wraps external class {ext_class_name} from {ext_module}.')}

    Uses: ${ext_module}.${ext_class_name}
    """
    # External monitor instance
    _monitor: eqx.Module
% if _ext_warmup:
    _warmup: jax.Array = None
% endif

    def __init__(self, voi=${repr(_ref_voi)}, dt: float = ${dt}${', warmup=None' if _ext_warmup else ''}, **kwargs):
        """Initialize observation using external class.

        Args:
            voi: Variable of interest index, or None for every recorded variable (default: ${repr(_ref_voi)})
            dt: Time step (default: ${dt})
            **kwargs: Additional arguments passed to ${ext_class_name}
        """
        # Merge default constructor args with kwargs (filter out internal keys)
        _init_kwargs = {${', '.join([f"'{k}': {v}" for k, v in constructor_arg_codes.items()])}}
        # Filter out internal keys not meant for external class
        _internal_keys = {'result', 'model_fn', 'state'}
        _init_kwargs.update({k: v for k, v in kwargs.items() if k not in _internal_keys})
    % if class_ref.get('accepts_voi') or 'voi' in constructor_arg_codes:
        _init_kwargs.setdefault('voi', voi)
% endif

        self._monitor = _Ext${ext_class_name}(**_init_kwargs)
% if _ext_warmup:
        self._warmup = warmup
% endif

    def __call__(self, result):
        """Process the run, reporting only its measured part.

        The settle is the head of the same window, so the monitor's own warm-up is real signal. How much settle this window carries is read from its own length, not assumed of it, so a caller handing over a short window -- a fitting loop's tuning window, already settled -- has nothing cut from it.
        """
% if not _ext_warmup and not n_transient:
        return self._monitor(result)
% elif _ext_warmup:
        # Kernel-bearing (warmup declared): the class keeps its ${_ext_warmup}-step support in front of t = 0 and eats it, so its first output is already the first measured sample and there is no arithmetic on the output at all. A settle too short to fill the support opens the class on zeros, exactly as it would at t = 0.
<% assert_measured_window_is_stable(experiment, obs_name) %>\
        _data = result.data if hasattr(result, 'data') else result
        _n_settle = max(0, _data.shape[0] - ${n_measured})
        if self._warmup is not None and _n_settle:
            raise ValueError("${obs_name}: a carried warm-up and an in-band settle both claim the history before this window, so it would be fed twice. Pass one.")
        _cut = max(0, _n_settle - ${_ext_warmup})
        _pad = ${_ext_warmup} - min(_n_settle, ${_ext_warmup})
        _win, _wt = _data[_cut:], (result.time[_cut:] if getattr(result, "time", None) is not None else None)
        if _pad:
            # A carried warm-up is the history the window continues; without one the class opens on zeros, as at t = 0.
            _head = jnp.zeros((_pad,) + _win.shape[1:], _win.dtype) if self._warmup is None else self._warmup[-_pad:].astype(_win.dtype)
            _win = jnp.concatenate([_head, _win], axis=0)
            if _wt is not None:
                _wt = jnp.concatenate([_wt[:1] - jnp.arange(_pad, 0, -1) * ${dt}, _wt], axis=0)
        _out = self._monitor(type(result)(_wt, _win, dt=getattr(result, "dt", ${dt}), variable_names=getattr(result, "variable_names", None)))
        if getattr(_out, "ts", None) is None:
            return _out
        # The class emitted over the measured window alone, so it is stamped on the measured clock: sample m at the end of the period it covers.
        return type(_out)((jnp.arange(_out.ys.shape[0]) + 1) * ${_ext_grid * dt}, _out.ys,
                          dt=getattr(_out, "dt", None), variable_names=getattr(_out, "variable_names", None))

    def cold(self):
        """A copy holding no history, which a loop reopens on its cold start."""
        return _without(self, "_warmup")

    def open_warmup(self, n_nodes):
        """This monitor holding the zero warm-up a window with no history before it opens on, so a loop that carries it holds one shape from the first window on."""
        return eqx.tree_at(lambda _m: _m._warmup, self, jnp.zeros((${_ext_warmup}, ${len(var_names)}, n_nodes)), is_leaf=lambda _x: _x is None)

    def carry_warmup(self, result):
        """This monitor holding the last ${_ext_warmup} steps of *result* behind whatever it held, the history the class reads in front of the next window."""
        _data = result.data if hasattr(result, 'data') else result
        _w = _data if self._warmup is None else jnp.concatenate([self._warmup, _data.astype(self._warmup.dtype)], axis=0)
        _short = ${_ext_warmup} - _w.shape[0]
        if _short > 0:
            _w = jnp.concatenate([jnp.zeros((_short,) + _w.shape[1:], _w.dtype), _w], axis=0)
        return eqx.tree_at(lambda _m: _m._warmup, self, _w[-${_ext_warmup}:], is_leaf=lambda _x: _x is None)
% else:
        # Memoryless (no warmup declared): one output per period with nothing behind it, so the settle's own output samples are the ones to drop. Codegen has required the settle to span whole periods, so this cut lands on a sample boundary.
        _out = self._monitor(result)
        _data = result.data if hasattr(result, 'data') else result
        _cut = max(0, _data.shape[0] - ${n_measured}) // ${_ext_grid}
        if getattr(_out, "ts", None) is None or not _cut:
            return _out
        return type(_out)(_out.ts[_cut:], _out.ys[_cut:], dt=getattr(_out, "dt", None), variable_names=getattr(_out, "variable_names", None))
% endif

% elif obs['reduction'] is not None:
## A host monitor backed by `_reduction_${obs_name}`: the observer is the definition, so the whole-trajectory fold equals the value the grid streams.
<%
    _red = obs['reduction']
    # a monitor reports at its declared period; a folded statistic or a convolution collapses to one value (dt)
    _obs_period = repr(float(to_numeric(obs['period']))) if _red.get('kind') == 'monitor' else 'dt'
    _carries = reduction_has_memory(_red)
    if _carries:
        memory_monitors.add(obs_name)
    _carry_period = int(_red['ds_steps']) * int(_red['tr_stride']) if _red.get('kind') == 'convolution' else int(_red.get('period_steps') or 1)
    _input_stride = int(_red.get('stride') or 1) if _red.get('kind') == 'monitor' else 1
    _memory_of = '_acc[0]' if _red.get('kind') == 'convolution' else 'tuple(_acc[:-2])'
%>\
class ${class_name}(AbstractMonitor):
    """${docstring_text(obs['label'] or obs_name)} observation (dynamics observer)."""
    dt: float = eqx.field(static=True, default=${dt})
% if _carries:
    _warmup: object = None
% endif

    def __init__(self, voi: int = ${state_idx}, period: float = None, dt: float = ${dt}${', warmup=None' if _carries else ''}, **kwargs):
        self.voi = voi
        self.period = period if period is not None else ${_obs_period}
        self.dt = dt
% if _carries:
        self._warmup = warmup
% endif

    def __call__(self, result):
        # One big block over the whole window == the post-scan reduction, less the settle. The settle is DERIVED from the window handed in rather than declared, because this call holds that window: a caller integrating a shorter one -- a fitting loop's tuning window -- would otherwise be cut by a settle it never ran.
        _data = result.data if hasattr(result, 'data') else result
        _skip = max(0, _data.shape[0] - ${n_measured})
% if _carries:
        _init, _update, _finalize = _reduction_${obs_name}(s_var=${state_idx}, dt=self.dt, skip=_skip, memory=self._warmup)
% else:
        _init, _update, _finalize = _reduction_${obs_name}(s_var=${state_idx}, dt=self.dt, skip=_skip)
% endif
        _acc = _init(_data[0], _data.shape[0])
        _acc = _update(_acc, _data)
<% _ts_code = time_stamps_code(obs, obs_name) %>\
% if _ts_code:
        # A declared time axis makes the readout a solution laid out [time, variable, node], the readout its one variable.
        _final = _finalize(_acc)${'' if _red.get('variable_axis') else '[:, None, :]'}
        _time = result.time[_skip:] if getattr(result, "time", None) is not None else None
        _n_out = _final.shape[0]
        _ts = ${_ts_code}
        _names = _kept_variable_names(result, slice(${state_idx}, ${state_idx} + 1), ${repr(obs['output_variable_name'])})
        return NativeSolution(ts=_ts, ys=_final, dt=${observation_scalars(obs)['period']}, variable_names=_names)
% else:
        return _finalize(_acc)
% endif
% if _carries:

    def cold(self):
        """A copy holding no history, which a loop reopens on its cold start."""
        return _without(self, "_warmup")

    def open_warmup(self, n_nodes):
        """This monitor holding the memory a window with no history before it opens on, the reducer's own cold start: a zero ring for a kernel, the declared initial states for an observer. A loop seeds its carry with it, so the carry has one shape from the first window on."""
        _init, _update, _finalize = _reduction_${obs_name}(s_var=${state_idx}, dt=self.dt)
        _acc = _init(jnp.zeros((1, n_nodes)), 0)
        return eqx.tree_at(lambda _m: _m._warmup, self, ${_memory_of}, is_leaf=lambda _x: _x is None)

    def carry_warmup(self, result):
        """This monitor with its memory advanced over *result*, so the window after it continues where *result* ended, as one fold over both would.

        Holding a memory, *result* is the window just reported, and must be a whole number of ${_carry_period}-step output periods: the memory continues only on the grid it was built on, and the next window's samples are laid on that grid. Holding none, *result* is a settle that ran as a scan of its own before the measured window, of any length, and fills the memory from its last step back, as an in-band settle folded ahead of the window would.
        """
        _data = result.data if hasattr(result, 'data') else result
        if self._warmup is not None and _data.shape[0] % ${_carry_period}:
            raise ValueError(
                f"${obs_name}: a carried memory continues only across whole ${_carry_period}-step output periods, "
                f"and the window handed to carry_warmup is {_data.shape[0]} steps. Size the loop's window from the period."
            )
% if _input_stride > 1:
        if _data.shape[0] % ${_input_stride}:
            raise ValueError(
                f"${obs_name}: the observer takes every ${_input_stride}th input, so a window of {_data.shape[0]} steps would shift which inputs the next window takes."
            )
% endif
% if _red.get('kind') == 'convolution':
        if self._warmup is None:
            _init, _update, _finalize = _reduction_${obs_name}(s_var=${state_idx}, dt=self.dt, settle=_data)
            _acc = _init(_data[0], 0)
        else:
            _init, _update, _finalize = _reduction_${obs_name}(s_var=${state_idx}, dt=self.dt, memory=self._warmup)
            _acc = _update(_init(_data[0], _data.shape[0]), _data)
% else:
        _init, _update, _finalize = _reduction_${obs_name}(s_var=${state_idx}, dt=self.dt, memory=self._warmup)
        _acc = _init(_data[0], _data.shape[0])
        # Whole periods fold as the monitor emits them; what a settle has left over only advances the states.
        _whole = _data.shape[0] - _data.shape[0] % ${_carry_period}
        if _whole:
            _acc = _update(_acc, _data[:_whole])
        if _whole < _data.shape[0]:
            _acc = _update(_acc, _data[_whole:])
% endif
        _memory = ${_memory_of}
        if self._warmup is not None:
            _memory = jax.tree_util.tree_map(lambda _new, _old: _new.astype(_old.dtype), _memory, self._warmup)
        return eqx.tree_at(lambda _m: _m._warmup, self, _memory, is_leaf=lambda _x: _x is None)
% endif

% else:
## =============================================================================
## Pipeline-based Observation (existing implementation)
## =============================================================================
<%
    # Analyze pipeline for data requirements
    refs_settle, needs_result_from_pipeline = analyze_pipeline(pipeline)
    if refs_settle:
        raise ValueError(
            f"Observation {obs_name!r} references `integration.transient` in its pipeline. The settle runs as "
            "its own scan and hands its endpoint on through `update_history`, so its trajectory is not in the "
            "window this pipeline is handed. A kernel's warm-up is supplied from it automatically, at the input, "
            "so drop the history reference (and any `prepend_history` step) and read `integration.result`."
        )

    # Declarative observation attributes (language-independent)
    tail_samples = obs.get('tail_samples')  # Last N samples before aggregation
    aggregation = obs.get('aggregation')  # Aggregation type (mean, last, first, etc.)

    # Identify precomputable steps (kernels) and history steps
    static_steps = []  # Kernel generators, evaluated where the monitor is called
    dynamic_steps = []  # Everything else

    for step in pipeline:
        step_name = step['name']
        if is_kernel_generator(step_name):
            static_steps.append(step)
        else:
            dynamic_steps.append(step)

    # A kernel convolves against its own history, so it must see the settle and lose it afterwards on its declared output grid; without one the settle never enters, which is what keeps a time-collapsing statistic from averaging over it.
    _kernel_step = next((st for st in pipeline if is_kernel_generator(st['name'])), None)
    _warmup_steps = _kernel_support_steps(_kernel_step['name'], _kernel_step.get('arguments'), functions_by_name, dt) if _kernel_step is not None else 0
    # The settle's own share, taken at the input: a kernel keeps its support in front of t=0 and eats it, so its output already lands on the measured window; a pipeline without one needs no warm-up and never sees the settle at all. An observation with NO pipeline — a bare `aggregation` or `tail_samples` over the source — reads the trajectory directly, so it takes the settle too rather than averaging across it.
    _feeds_from_result = bool(not network_edge_label and (needs_result_from_pipeline or not pipeline))
    _takes_settle = bool(_feeds_from_result and (n_transient or _warmup_steps))
    # A caller that hands over successive short windows — a tuning loop — has no settle inside any one of them, so the kernel carries its warm-up between calls instead.
    _carries_warmup = bool(_feeds_from_result and _warmup_steps)
    if _carries_warmup:
        _kernel_reach.append(_warmup_steps)
        memory_monitors.add(obs_name)

    # Determine final output key - must match the actual variable name generated
    if pipeline:
        last_step = pipeline[-1]
        # Use the step's output if set, otherwise the step name (matches the variable generation)
        final_key = last_step.get('output') or last_step['name']
    else:
        final_key = 'data'

    # Collect step names and named outputs for reference resolution
    step_names = set()
    named_outputs = []  # All named outputs to expose on result
    for s in pipeline:
        step_names.add(s['name'])
        if s.get('output'):
            for out in s['output'].split(','):
                out_name = out.strip()
                step_names.add(out_name)
                named_outputs.append(out_name)

    # Collect all observation references in pipeline (for cross-observation access)
    # e.g., when a pipeline step needs another observation's output
    referenced_observations = set()
    for s in pipeline:
        for arg_val in s.get('arguments', {}).values():
            if isinstance(arg_val, str) and '.' in arg_val:
                prefix = arg_val.split('.')[0]
                if prefix in observations:
                    referenced_observations.add(prefix)

    # Joined per segment, the steps before the kernel's consumer run on the history and on the window separately and meet at its input, as tvboptim's HRFBold joins its `history`.
    _kernel_outputs = {step_output_var(st)[1:] for st in static_steps} | {st['name'] for st in static_steps}
    _join_idx = next((i for i, st in enumerate(pipeline) if st not in static_steps and any(str(get_attr(v, 'value', v)) in _kernel_outputs for v in (st.get('arguments') or {}).values())), None)
    _segmented = bool(_carries_warmup and obs.get('history_join') == 'per_segment' and _join_idx is not None)
    _pre_steps = [st for st in pipeline[:_join_idx] if st not in static_steps] if _segmented else []
    _segment_out = step_output_var(_pre_steps[-1]) if _pre_steps else '_data'
    # A step before the join runs inside `_segment`, so its output reaches the result only as the joined segment output.
    _segment_only = {o.strip() for st in _pre_steps for o in (st.get('output') or st['name']).split(',')} - {_segment_out[1:]}
    named_outputs = [o for o in named_outputs if o not in _segment_only]
    _kernel_rows = _kernel_sample_count(_kernel_step['name'], _kernel_step.get('arguments'), functions_by_name, observation_scalars(obs)) if _segmented else 0
    for _st in _pre_steps:
        for _v in (_st.get('arguments') or {}).values():
            _v = get_attr(_v, 'value', _v)
            if isinstance(_v, str) and (_v in var_names or _v.split('.')[0] in referenced_observations):
                raise ValueError(
                    f"Observation {obs_name!r} step {_st['name']!r} reads {_v!r}, but joined per segment (history_join: per_segment) "
                    "the steps before the kernel run on the history as well as the window, so they may read only the source and "
                    "earlier steps. Read it after the kernel, or declare history_join: continuous."
                )
    # What the monitor reads of a solution: its source columns, through the observation's equation when it declares one, or every recorded variable.
    _observed = ('self._observe(result.data[:, self.voi, :])' if obs['equation'] else 'result.data[:, self.voi, :]') if obs_source else 'result.data'
    _variable_names_code = repr((obs['output_variable_name'].format(name=obs_name),)) if obs['equation'] else f"_kept_variable_names(result, {'self.voi' if obs_source else 'slice(None)'}, {obs['output_variable_name']!r})"
    if obs['equation']:
        _eq_literals, _eq_derived = equation_constants(obs['equation'])
        _observe_code = equation_step_code(
            get_attr(obs['equation'], 'rhs'), 'data', {**obs['agg_params'], **_eq_literals}, _eq_derived, observation_scalars(obs),
            f"Observation {obs_name!r} equation", user_functions, bound={_s: f'_{_s}' for _s in obs['sources']},
        )
%>

class ${class_name}(AbstractMonitor):
    """${docstring_text(obs['label'] or obs_name)} observation.

    ${docstring_text(obs['description'] or 'Auto-generated observation class.')}
% if pipeline:
    Pipeline: ${' -> '.join([s['name'] for s in pipeline])}
% endif
    """
    # AbstractMonitor fields (voi and period are inherited)
    dt: float = eqx.field(static=True, default=${dt})

% for ref_obs in referenced_observations:
    # Referenced observation monitor: ${ref_obs}
    _${ref_obs}_monitor: eqx.Module = None
% endfor
% if _segmented:
    # The ${_kernel_rows} kernel-rate rows the steps before the kernel made of the history in front of this window; None opens the kernel on zeros.
    _warmup: jax.Array = None
    # The trajectory of a solution handed over as history, which the steps before the kernel process where the monitor runs, under the caller's jit as tvboptim's HRFBold processes it.
    _history: jax.Array = None
% elif _carries_warmup:
    # The ${_warmup_steps} steps in front of this window, for a caller that hands over successive windows; None when the window brings its own settle.
    _warmup: jax.Array = None
% endif

    def __init__(self, voi=${repr(voi)}, period: float = None, dt: float = ${dt}${''.join([f", {step['name']}_params=None" for step in static_steps])}${', history=None' if _segmented else (', warmup=None' if _carries_warmup else '')}):
        self.voi = self._normalize_voi(voi)
        self.period = period if period is not None else dt
        self.dt = dt
% if _segmented:
        # A solution is processed like the window and cut to the kernel's rows; an array is taken as already processed, as tvboptim's HRFBold takes it.
        self._history = self._window(history) if hasattr(history, 'ys') else None
        self._warmup = None if history is None or hasattr(history, 'ys') else jnp.asarray(history)
% elif _carries_warmup:
        self._warmup = None if warmup is None else self._fit_warmup(jnp.asarray(warmup))
% endif



% for ref_obs in referenced_observations:
        self._${ref_obs}_monitor = ${monitor_class_name(ref_obs)}(voi=voi, dt=dt)
% endfor
% if obs['equation']:

    def _observe(self, data):
        """The observed signal ``${docstring_text(get_attr(obs['equation'], 'rhs'))}`` at every step of *data*, whose variable axis holds ${', '.join(obs['sources'])} in that order."""
% for _j, _src in enumerate(obs['sources']):
        _${_src} = data[:, ${_j}:${_j + 1}, :]
% endfor
        return ${_observe_code}
% endif

% if _segmented:
    @staticmethod
    def _fit_history(h):
        """`h`, cut or zero-opened to the ${_kernel_rows} rows the kernel's support spans."""
        h = h[-${_kernel_rows}:]
        _short = ${_kernel_rows} - h.shape[0]
        return h if not _short else jnp.vstack([jnp.zeros((_short,) + h.shape[1:], dtype=h.dtype), h])

    def _held(self):
        """The kernel-rate rows in front of this window, or None where the kernel opens on zeros."""
        return self._warmup if self._history is None else self._fit_history(self._segment(self._history))

    def _window(self, result):
        """The trajectory this pipeline reads, whole."""
        return ${_observed}

    def cold(self):
        """A copy holding no history, neither carried nor handed, which a loop reopens on its cold start."""
        return _without(self, "_warmup", "_history")

    def open_warmup(self, n_nodes):
        """A copy whose kernel opens on zeros and carries its history forward, for a caller whose windows bring no settle of their own."""
        return eqx.tree_at(lambda _m: _m._warmup, self, jnp.zeros((${_kernel_rows}, ${n_observed}, n_nodes)), is_leaf=lambda _x: _x is None)

    def carry_warmup(self, result):
        """A copy carrying this window, processed on its own, as the next window's history."""
        _w, _held = self._segment(self._window(result)), self._held()
        # Cast back, so a scan carrying this monitor sees one dtype however the window it is handed was integrated.
        _w = self._fit_history(_w) if _held is None else self._fit_history(jnp.concatenate([_held, _w], axis=0)).astype(_held.dtype)
        return eqx.tree_at(lambda _m: (_m._warmup, _m._history), self, (_w, None), is_leaf=lambda _x: _x is None)

    def _segment(self, _data):
        """The steps before the kernel, run on one segment, the history or the window, on its own."""
% elif _carries_warmup:
    @staticmethod
    def _fit_warmup(w):
        """`w`, cut or zero-opened to the ${_warmup_steps} steps the kernel's support spans."""
        w = w[-${_warmup_steps}:]
        _short = ${_warmup_steps} - w.shape[0]
        return w if not _short else jnp.concatenate([jnp.zeros((_short,) + w.shape[1:], w.dtype), w], axis=0)

    def _window(self, result):
        """The trajectory this pipeline reads, whole: a settle it carries is its head, not something taken off it."""
        return ${_observed}

    def cold(self):
        """A copy holding no history, which a loop reopens on its cold start."""
        return _without(self, "_warmup")

    def open_warmup(self, n_nodes):
        """A copy whose kernel opens on zeros and carries its warm-up forward, for a caller whose windows bring no settle of their own."""
        return eqx.tree_at(lambda _m: _m._warmup, self, jnp.zeros((${_warmup_steps}, ${n_observed}, n_nodes)), is_leaf=lambda _x: _x is None)

    def carry_warmup(self, result):
        """A copy carrying this window's tail, so the next window's convolution opens where this one ended."""
        _w = self._window(result)
        if self._warmup is None:
            return eqx.tree_at(lambda _m: _m._warmup, self, self._fit_warmup(_w), is_leaf=lambda _x: _x is None)
        # Cast back, so a scan carrying this monitor sees one dtype however the window it is handed was integrated.
        _w = self._fit_warmup(jnp.concatenate([self._warmup, _w], axis=0)).astype(self._warmup.dtype)
        return eqx.tree_at(lambda _m: _m._warmup, self, _w)

% endif
% if not _segmented:
    def __call__(self, result):
% for ref_obs in referenced_observations:
        _${ref_obs}_result = self._${ref_obs}_monitor(result)
% endfor
% if network_edge_label:
        # The embedded constant is the pipeline input rather than a trajectory, and an argument naming the source binds to `_data` below.
        _data = ${_edge_const(network_edge_label)}
% elif _carries_warmup:
        _data = self._window(result)
% else:
        _data = ${_observed}
% endif
        _time = result.time
% if not network_edge_label:
        _variable_names = ${_variable_names_code}
% endif
% if _takes_settle:
<% assert_measured_window_is_stable(experiment, obs_name) %>\
        # The settle THIS window carries: its own length, less the measured window the recipe declares. Read from the shape, which is known while tracing, so an algorithm's tuning window — shorter than the measurement, and settled already — is seen to carry none.
        _n_settle = max(0, _data.shape[0] - ${n_measured})
% if _warmup_steps:
        # The kernel keeps its ${_warmup_steps}-step support in front of t=0 and eats it, so its output already lands on the measured window.
        _cut = max(0, _n_settle - ${_warmup_steps})
% else:
        # No kernel here needs warm-up, so the settle never enters the pipeline at all.
        _cut = _n_settle
% endif
        if _cut:
            _data = _data[_cut:]
        if _n_settle and _time is not None:
            # The whole settle comes off the axis even when the kernel keeps part of it as signal: what is reported is the measured window, so that is the clock it is reported on.
            _time = _time[_n_settle:]
% if _warmup_steps:
        # What this window's own settle does not cover of the support comes from the warm-up carried in, and is zeros where there is none.
        _pad = ${_warmup_steps} - min(_n_settle, ${_warmup_steps})
        if _pad:
            _head = jnp.zeros((_pad,) + _data.shape[1:], _data.dtype) if self._warmup is None else self._warmup[-_pad:].astype(_data.dtype)
            _data = jnp.concatenate([_head, _data], axis=0)
% endif
% endif
% endif


% for step_idx, step in enumerate(pipeline):
% if _segmented and step_idx == _join_idx:
        return ${_segment_out}

    def __call__(self, result):
% for ref_obs in referenced_observations:
        _${ref_obs}_result = self._${ref_obs}_monitor(result)
% endfor
        _data = self._window(result)
        _time = result.time
        _variable_names = ${_variable_names_code}
% if not _takes_settle:
        _head = self._held()
% else:
<% assert_measured_window_is_stable(experiment, obs_name) %>\
        # The settle THIS window carries: its own length, less the measured window the recipe declares. Read from the shape, which is known while tracing, so an algorithm's tuning window, shorter than the measurement and settled already, is seen to carry none.
        _n_settle = max(0, _data.shape[0] - ${n_measured})
        if _n_settle:
            # A settle carried in the window is its history: processed on its own and joined at the kernel's input like one handed over.
            _head = self._fit_history(self._segment(_data[:_n_settle]))
            _data = _data[_n_settle:]
            if _time is not None:
                _time = _time[_n_settle:]
        else:
            _head = self._held()
% endif
% for _kst in static_steps:
% if pipeline.index(_kst) < _join_idx:
        ${step_output_var(_kst)} = ${kernel_call(_kst, observation_scalars(obs))}
% endif
% endfor
        _window_segment = self._segment(_data)
        # Without a history the kernel opens on zeros, in the default float dtype as tvboptim's HRFBold pads.
        ${_segment_out} = jnp.vstack([jnp.zeros((${_kernel_rows},) + _window_segment.shape[1:]) if _head is None else _head, _window_segment])
% endif
<%
    step_name = step['name']
    step_output = step.get('output') or step_name
    step_callable = step['callable']
    apply_dim = step.get('apply_on_dimension')
    is_static = step in static_steps

    # Handle multi-output steps: "frequencies, psd" -> "_frequencies, _psd"
    def prefix_outputs(out_str):
        """Prefix all output names with underscore."""
        parts = [o.strip() for o in out_str.split(',')]
        return ', '.join(f'_{p}' for p in parts)

    prefixed_output = prefix_outputs(step_output)

    # A declared `input` names the source (`integration.result`) or an earlier step; otherwise the first step reads the window it is given, the settle its head, and every later one the step before it.
    _declared_input = step.get('input')
    _input_step = next((st for st in pipeline[:step_idx] if st['name'] == str(_declared_input)), None) if _declared_input else None
    if _input_step is not None:
        input_var = step_output_var(_input_step)
    elif _declared_input and parse_reference(_declared_input)[0] == 'integration':
        input_var = '_data'
    elif _declared_input:
        input_var = f"_{str(_declared_input).strip()}"
    elif step_idx == 0:
        input_var = '_data'
        _step_dims = _pipeline_input_dims
    else:
        prev_step = pipeline[step_idx - 1]
        prev_output = prev_step.get('output') or prev_step['name']
        # For multi-output, use last output as input to next step
        prev_parts = [o.strip() for o in prev_output.split(',')]
        input_var = f"_{prev_parts[-1]}"
    if not step.get('equation'):
        # A named step's axes are those of its reduction kind, if it declares one; an equation step sets its own below, once rendered.
        _kind = step['kind']
        _step_dims = (_reduction_dims({'kind': _kind}) or None) if _kind else None
%>
% if is_static:
% if not (_segmented and step_idx < _join_idx):
        ${prefixed_output} = ${kernel_call(step, observation_scalars(obs))}
% endif
% elif step_callable and step_callable.get('full_call'):
<%
    full_call = step_callable['full_call']
    args = step.get('arguments', {})
    # An argument naming one of these refers to the source time series bound above as `_data`, not to a string.
    _src_vars = obs['sources']

    # Build call arguments
    call_parts = []
    for arg_name, arg_val in args.items():
        if isinstance(arg_val, str):
            if arg_val in var_names:
                # An argument naming any recorded variable binds to that variable's own column.
                call_parts.append(f"{arg_name}=result.data[:, {var_names.index(arg_val)}, :]")
            elif arg_val in _src_vars:
                # Source variable not in the recorded layout resolves to the bound slice.
                call_parts.append(f"{arg_name}=_data")
            elif arg_val in step_names or arg_val == 'data':
                # Reference to previous step output
                if arg_val == 'data':
                    call_parts.append(f"{arg_name}={input_var}")
                else:
                    call_parts.append(f"{arg_name}=_{arg_val}")
            elif arg_val.startswith('integration.'):
                # Reference to simulation data
                call_parts.append(f"{arg_name}=_data")
            elif arg_val in observations:
                # Reference to another observation's data
                call_parts.append(f"{arg_name}=_data")
            elif _node_label(arg_val):
                # Resolves to the embedded per-node vector, without which the ref falls through below and the callable receives the raw reference string.
                call_parts.append(f"{arg_name}={_node_const(_node_label(arg_val))}")
            elif _edge_label(arg_val):
                # network.weight(s)/length(s)/edges.<label> → the embedded connectome matrix.
                call_parts.append(f"{arg_name}={_edge_const(_edge_label(arg_val))}")
            elif arg_val.startswith('data_source.'):
                # data_source.<key> → the array bound at run time from the declared `data_source`.
                call_parts.append(f"{arg_name}=_DATA_SOURCES['{arg_val.split('.', 1)[1]}']")
            elif '.' in arg_val and not arg_val.replace('.', '').replace('-', '').isdigit():
                # Dotted reference: check for observation.attribute pattern (e.g., simulated_psd.psd)
                prefix, attr = arg_val.split('.', 1)
                if prefix in referenced_observations:
                    # Reference to observation's named output (e.g., simulated_psd.frequencies)
                    # Observation result is stored in _<prefix>_result
                    call_parts.append(f"{arg_name}=_{prefix}_result.{attr}")
                elif prefix in observations:
                    # Reference to observation not in our dependency set - warn
                    call_parts.append(f"{arg_name}='{arg_val}'  # WARNING: observation not accessible")
                else:
                    # Unknown dotted reference - pass as string literal
                    call_parts.append(f"{arg_name}='{arg_val}'")
            elif arg_val.replace('.', '').replace('-', '').isdigit():
                call_parts.append(f"{arg_name}={arg_val}")
            else:
                call_parts.append(f"{arg_name}='{arg_val}'")
        else:
            call_parts.append(f"{arg_name}={repr(arg_val)}")
    call_parts += [f"{_a}={_c}" for _a, _c in step['used'].items()]

    # Handle vmap for node dimension
    # For 3D data (time, state, node), use double vmap: outer over states, inner over nodes
    if apply_dim == 'node':
        # For convolution, build the lambda
        kernel_arg = None
        mode_arg = "'valid'"
        for arg_name, arg_val in args.items():
            if arg_name in ('in2', 'kernel'):
                if arg_val in step_names:
                    kernel_arg = f"_{arg_val}"
                else:
                    kernel_arg = f"self._{arg_val}"
            elif arg_name == 'mode':
                mode_arg = f"'{arg_val}'" if isinstance(arg_val, str) else repr(arg_val)
        # Double vmap for 3D data (time, state, node):
        # - Outer vmap: iterate over states (axis=1)
        # - Inner vmap: iterate over nodes (axis=1 of each state slice)
        inner_vmap = f"jax.vmap(lambda x: {full_call}(x, {kernel_arg or '_kernel'}, {mode_arg}), in_axes=1, out_axes=1)"
        callable_code = f"jax.vmap(lambda y: {inner_vmap}(y), in_axes=1, out_axes=1)({input_var})"
        callable_comment = f"# {step_name}: double vmap over states and nodes"
    else:
        callable_code = f"{full_call}({', '.join(call_parts) if call_parts else input_var})"
        callable_comment = f"# {step_name}"
%>
        ${callable_comment}
        ${prefixed_output} = ${callable_code}
% elif step_name in functions_by_name:
<%
    # User-defined function call; an equation computes on its arguments as arrays, so a list value is handed to it as one.
    args = step.get('arguments', {})
    _literal = render_jax_default if renders_equation(functions_by_name[step_name]) else repr
    call_parts = []
    for arg_name, arg_val in args.items():
        if isinstance(arg_val, str):
            if arg_val in var_names:
                # An argument naming a recorded variable binds to its own trajectory column.
                call_parts.append(f"{arg_name}=result.data[:, {var_names.index(arg_val)}, :]")
            elif arg_val in step_names:
                # Reference to a previous pipeline step output
                call_parts.append(f"{arg_name}=_{arg_val}")
            elif arg_val.startswith('integration.'):
                # The scan's own window, settle included — a kernel's warm-up is its head.
                call_parts.append(f"{arg_name}=_data")
            elif arg_val == 'data':
                # Generic data reference - use input_var (previous step output)
                call_parts.append(f"{arg_name}={input_var}")
            elif arg_val in observations:
                # Reference to another observation's data
                call_parts.append(f"{arg_name}=_data")
            elif '.' in arg_val and not arg_val.replace('.', '').replace('-', '').replace('_', '').isdigit():
                # Dotted reference: check for observation.attribute pattern (e.g., simulated_psd.psd)
                prefix, attr = arg_val.split('.', 1)
                _elabel, _nlabel = _edge_label(arg_val), _node_label(arg_val)
                if prefix == 'network' and (_elabel or _nlabel):
                    # A connectome matrix or per-node vector, embedded once as a module constant, so a declared function can take the network too.
                    call_parts.append(f"{arg_name}={_edge_const(_elabel) if _elabel else _node_const(_nlabel)}")
                elif prefix in referenced_observations:
                    # Reference to observation's named output (e.g., simulated_psd.frequencies)
                    call_parts.append(f"{arg_name}=_{prefix}_result.{attr}")
                elif prefix in observations:
                    # Reference to observation not in our dependency set - warn
                    call_parts.append(f"{arg_name}='{arg_val}'  # WARNING: observation not accessible")
                else:
                    # Unknown dotted reference - pass as string literal
                    call_parts.append(f"{arg_name}='{arg_val}'")
            elif arg_val.replace('.', '').replace('-', '').replace('_', '').isdigit():
                # Numeric value
                call_parts.append(f"{arg_name}={arg_val}")
            else:
                # String literal
                call_parts.append(f"{arg_name}='{arg_val}'")
        else:
            call_parts.append(f"{arg_name}={_literal(arg_val)}")
    call_parts += [f"{_a}={_c}" for _a, _c in step['used'].items()]
    if not call_parts:
        call_parts.append(input_var)
%>
        ${prefixed_output} = ${step_name}(${', '.join(call_parts)})
% elif step.get('source_code'):
        ${prefixed_output} = ${step['source_code'].replace('_input', input_var)}
% elif step.get('equation'):
<%
    _emitted = equation_step_code(
        step['equation'], input_var, {**obs['agg_params'], **literal_arguments(step['arguments']), **(step.get('equation_params') or {})}, step.get('equation_derived'),
        observation_scalars(obs), f"Observation {obs_name!r} step {step_name!r}", user_functions, _step_dims,
        bound={**{_a: f"_{_v}" for _a, _v in (step.get('arguments') or {}).items() if isinstance(_v, str) and _v in step_names}, **step['used']},
    )
    _step_dims = _equation_dims(step['equation'], _step_dims)
%>\
        ${prefixed_output} = ${_emitted}
% else:
<%
    raise ValueError(
        f"Observation {obs_name!r} step {step_name!r} declares no equation, callable or source_code, "
        "so there is nothing to emit for it. A step that cannot be resolved must not be emitted as a "
        "pass-through: the monitor would return its input unchanged, with the right shape and the wrong values."
    )
%>\
% endif
% endfor
% if tail_samples or aggregation:
<%
    # Determine input variable for declarative processing
    if pipeline:
        last_step = pipeline[-1]
        last_output = last_step.get('output') or last_step['name']
        final_parts = [o.strip() for o in last_output.split(',')]
        decl_input = f"_{final_parts[-1]}"
    else:
        decl_input = '_data'
%>
% if tail_samples:
        ${decl_input} = ${decl_input}[-${tail_samples}:]
% endif
% if aggregation:
        # Track whether a collapsing aggregation removed the time axis. A future
        # aggregation only needs to set this flag to be handled correctly below.
        _aggregated = False
% endif
% if str(aggregation) == 'mean':
        # Declarative: mean over time axis (aggregation: mean)
        ${decl_input} = jnp.mean(${decl_input}, axis=0)
        _aggregated = True
% elif str(aggregation) == 'variance':
        # Declarative: variance over time axis (aggregation: variance)
        ${decl_input} = jnp.var(${decl_input}, axis=0)
        _aggregated = True
% elif str(aggregation) == 'std':
        # Declarative: standard deviation over time axis (aggregation: std)
        ${decl_input} = jnp.std(${decl_input}, axis=0)
        _aggregated = True
% elif str(aggregation) == 'first_passage':
<%
    _fp_thr = (obs.get('agg_params') or {}).get('threshold')
    if _fp_thr is None:
        raise ValueError(f"Observation '{obs.get('name')}' uses aggregation: first_passage "
                         f"but has no parameters.threshold to cross.")
%>
        # The first sample crossing the threshold, or the sample count when it never does, as a backend-independent argmax.
        _fp_cross = ${decl_input} >= ${_fp_thr}
        ${decl_input} = jnp.where(jnp.any(_fp_cross, axis=0),
                                  jnp.argmax(_fp_cross, axis=0), _fp_cross.shape[0])
        _aggregated = True
% elif str(aggregation) == 'last':
        ${decl_input} = ${decl_input}[-1]
        _aggregated = True
% elif str(aggregation) == 'first':
        ${decl_input} = ${decl_input}[0]
        _aggregated = True
% endif
% endif

<%
    # Determine primary data - last output name or 'data'
    final_outputs = [o.strip() for o in final_key.split(',')]
    primary_output = final_outputs[-1] if final_outputs else 'data'
    _out_dims = _all_obs_dims.get(obs_name, ())
    _t_axis = _out_dims.index('time') if 'time' in _out_dims else 0
    _n_t = 'len(_final)' if _t_axis == 0 else f'_final.shape[{_t_axis}]'  # the declared time axis, not the leading one
%>
        _final = _${primary_output}
        if isinstance(_final, NativeSolution):
            return _final
% if aggregation:
        if _aggregated:
            # A collapsing aggregation removed the time axis: the result is a
            # plain per-node value (or scalar), so return it directly instead of
            # re-wrapping it in a NativeSolution — downstream loss / algorithm
            # arithmetic needs an array, not a solution object (else e.g.
            # `mean_activity + target` raises "unsupported operand type(s) for
            # +: 'float' and 'NativeSolution'").
            return _final
% endif

<% _ts_code = time_stamps_code(obs, obs_name) %>\
% if _ts_code:
        _n_out = _final.shape[${_t_axis}]
        _ts = ${_ts_code}
        _out_dt = ${observation_scalars(obs)['period']}
% else:
        _is_scalar = _final.ndim == 0 if hasattr(_final, 'ndim') else True
        if _is_scalar:
            _ts = None  # Scalar result has no time dimension
            _out_dt = self.dt
        elif _time is not None and len(_time) == ${_n_t}:
            _ts = _time
            _out_dt = self.dt
<%
    # Declared output sampling period (e.g. BOLD TR). Used to label a subsampled
    # time axis at the true period instead of stretching it across the recorded span.
    _decl_period = obs.get('period')
    try:
        _decl_period = float(_decl_period)
    except (TypeError, ValueError):
        _decl_period = None
    _window_stamped = last_sampling_kind(step['equation'] for step in pipeline) == 'window'
%>
% if tail_samples and not (_decl_period and _decl_period > float(dt)):
        elif _time is not None and len(_time) > ${_n_t} > 1:
            # A trailing window keeps the samples it cut, so it keeps their own time stamps.
            _ts = _time[-${_n_t}:]
            _out_dt = self.dt
% endif
% if _decl_period and _decl_period > float(dt):
        elif _time is not None and len(_time) > ${_n_t} > 1:
            # A sample that reports a period covers it, so it is stamped at the END of the period it covers: the first lands one whole period into the measured window, not on its first step. Verified against where a delta actually moves the output, not read off the emitting code.
            _ts = _time[0] - self.dt + (jnp.arange(${_n_t}) + 1) * ${_decl_period}
% if _window_stamped:
## A window's mean is stamped instead at the mean time of the samples it averages, as tvboptim's TemporalAverage labels it.
            _ts = _ts - (${_decl_period} - self.dt) / 2
% endif
            _out_dt = ${_decl_period}
% else:
        elif _time is not None and len(_time) > ${_n_t} > 1:
            # The pipeline subsampled the time series but declares no output period, so its outputs are spread uniformly across the recorded span.
            _ts = jnp.linspace(_time[0], _time[-1], ${_n_t})
            _out_dt = self.dt * (len(_time) - 1) / (${_n_t} - 1)  # from shapes, so it stays a static float under jit
% endif
        else:
            _ts = jnp.arange(${_n_t}) * self.dt
            _out_dt = self.dt
% endif
% if named_outputs:
        return ObservationResult(
            ts=_ts,
            ys=_final,
            dt=_out_dt,
            variable_names=${'_variable_names if jnp.ndim(_final) == 3 else None' if not network_edge_label else 'None'},
% for out_name in named_outputs:
            ${out_name}=_${out_name},
% endfor
        )
% else:
        return NativeSolution(ts=_ts if _ts is not None else jnp.array([0.0]), ys=_final, dt=_out_dt, variable_names=${'_variable_names if jnp.ndim(_final) == 3 else None' if not network_edge_label else 'None'})
% endif

% endif
% endfor
<%
    # Lets the exploration grid stream recorded observables with no trajectory held.
    _streaming = [(o['name'], resolve_source_columns(o['sources'], o['name'])[0])
                  for o in obs_list if o.get('reduction') is not None]
    _warmed_streams = [o['name'] for o in obs_list
                       if (o.get('reduction') or {}).get('kind') == 'convolution']
    _stream_periods = streaming_time_periods(obs_list)
%>
% if _streaming:


_STREAMING_PERIODS = {
% for _sname, _speriod in _stream_periods.items():
    ${repr(_sname)}: ${repr(_speriod)},
% endfor
}
"""Integration steps between consecutive samples of each streamed observable, or ``None`` where it folds time away.

What a caller stamps its values with. A streamed reducer returns bare arrays -- it has no `ts` the way a materialised `ObservationResult` does -- so the grid has to come from the reduction that produced them, and deriving it a second time at the packing site is how a reported timestamp comes to disagree with the sample it labels.
"""


def _stream_times(name, n_samples, dt):
    """The measurement-clock timestamp of each of a streamed observable's samples, or ``None`` where it has no time axis.

    A sample covers the period that ENDS at its timestamp: sample m spans ``(m*period, (m+1)*period]``, so the first lands one whole period after t = 0 whatever settle preceded the window. Same rule the pipeline monitor's own axis follows, which is what lets a streamed observable and a materialised one be compared sample for sample.
    """
    _period = _STREAMING_PERIODS.get(name)
    if _period is None:
        return None
    return (jnp.arange(int(n_samples)) + 1) * _period * dt


def _stream_axes(values, dt=${repr(float(dt))}):
    """The measurement-clock grid for each streamed observable that reports on one, keyed by name.

    *values* is whatever holds the observables -- the reducer's own dict, or the ``Bunch`` the result carries -- and anything already stamped (a materialised ``ObservationResult``) is left alone rather than given a second answer.

    What the result container labels a streamed observable's ``time`` axis with. A materialised observation arrives as an ``ObservationResult`` carrying its own ``ts``; a streamed one is the reducer's bare value, so the container gives it a ``time`` DIMENSION from the reduction's declared axes and then has nothing to put on it -- an axis that announces itself and cannot say what any of its values are. Built from `_STREAMING_PERIODS`, the period the reducer actually folded on, so the stamp cannot drift from the sample it names. A reduction that folds time away contributes nothing.
    """
    _axes = {}
    for _name, _period in _STREAMING_PERIODS.items():
        _v = values.get(_name) if hasattr(values, "get") else getattr(values, _name, None)
        if _period is None or _v is None or getattr(_v, "ndim", 0) == 0 or hasattr(_v, "ts"):
            continue
        _ts = _stream_times(_name, len(_v), dt)
        if _ts is not None:
            _axes[_name] = _ts
    return _axes


_STREAMING_WARMUP_STEPS = max([${", ".join("_warmup_%s" % _n for _n in _warmed_streams) or "0"}])
"""Raw integration steps of settle any streaming reducer here consumes as warm-up.

`_settle_rows` trims every settle to this before it reaches the reducers: warming the ring costs the longest kernel's support, never the whole settle, and one tail serves every reducer without starving any. Zero when nothing streamed carries a kernel.
"""


def _settle_rows(sol):
    """The tail of a settle's raw, undecimated rows ``[S, n_states, n]`` a streaming reducer can reach, or None when no streamed reducer carries a kernel.

    A reducer carries its own stride and its own source column, so it decimates its own tail rather than being handed a pre-decimated one; ``_warmed`` by contrast takes the solution itself. The tail is `_STREAMING_WARMUP_STEPS` long, the longest support any streamed kernel warms, because every row handed over is captured as a constant of the compiled fold: a 60 s settle at 0.1 ms on 379 nodes is 3.6 GB baked into each exploration's observable to warm a 20 s support.
    """
    return None if sol is None or not _STREAMING_WARMUP_STEPS else sol.ys[-_STREAMING_WARMUP_STEPS:]


def _compose_reducers(*reducers):
    """Fuse several (init, update, finalize) triples into one whose carry is the tuple
    of per-reducer carries; finalize returns the tuple of per-reducer values. Each
    reducer scans the block independently — no cross-talk, order matches ``reducers``."""
    def _init(template, n_steps):
        return tuple(_r[0](template, n_steps) for _r in reducers)
    def _update(accs, block):
        return tuple(_r[1](_a, block) for _r, _a in zip(reducers, accs))
    def _finalize(accs):
        return tuple(_r[2](_a) for _r, _a in zip(reducers, accs))
    return (_init, _update, _finalize)


# name -> (reducer_factory, source column index) for every Observation.dynamics observer.
_STREAMING_REDUCERS = {
% for _sname, _sidx in _streaming:
    ${repr(_sname)}: (_reduction_${_sname}, ${_sidx}),
% endfor
}


def _stream_reduction(names, dt, skip=0, settle=None, progress=False):
    """The fused reduction a set of streamed observables folds through, and the one place that builds it.

    Every site that streams -- a base run's measured window, an exploration cell, a bundle of trajectory-free observables, the fold after tuning -- differs only in which names it folds, where its settle rows come from, and whether it reports progress; each one composing the triples itself is how the four came to pass `skip` and `settle` in three different combinations. *names* are folded in the order given, which is the order `_compose_reducers` returns their values in, so a caller may zip its own name list against the result. Each factory takes `skip`, `settle` and `progress` whether or not it has any use for them, so no site has to know which kind of reducer a name resolves to.
    """
    return _compose_reducers(*[
        _STREAMING_REDUCERS[_n][0](_STREAMING_REDUCERS[_n][1], dt, skip=skip, settle=settle, progress=progress)
        for _n in names
    ])
% endif


_KERNEL_REACH_STEPS = max(${repr([0] + _kernel_reach)}${' + [_STREAMING_WARMUP_STEPS]' if _streaming else ''})
"""Integration steps of settle the longest kernel of any observation here convolves back over, streamed or not, which is what a settle folded to its tail has to keep for them."""
