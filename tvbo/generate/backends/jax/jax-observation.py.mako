<%!
from tvbo.specify.elaboration.observations import sampling_kind
from tvbo.generate.printing.code import render_expression
from tvbo.generate.printing.template_helpers import argument_literal
from tvbo.specify.elaboration.pipeline import obs_equation, obs_sources

def get_callable_info(func):
    return func.callable.module, func.callable.name

def pipeline_local(name):
    """The Python local a pipeline step's declared ``output`` is bound to.

    Prefixed rather than used verbatim: a step whose output carries its own function's name emits ``raw = raw(ts)``, which binds the name as a local for the whole function body and so raises ``UnboundLocalError`` on the call that was meant to produce it. Curated observations name a step after what it produces, so that collision is the normal case rather than an exotic one.
    """
    return f"_pipe_{name}" if name else None

def get_parameters(func, pipeline_outputs, obs_period=None, dt=None, sampling_overrides=None):
    """Return {arg_name: value_str} for arguments that have a resolved value.

    Arguments without an explicit value are skipped — they appear as required
    positional parameters in the generated function signature (see
    generate_function in jax-function.py.mako) and must be passed at the call
    site.

    ``obs_period`` and ``dt`` are used to derive windowing arguments
    (window_size, window) when the YAML omits an explicit value.

    ``sampling_overrides`` maps ``arg_name -> resolved integer`` for the temporal sampling arguments (interim window / subsample count) a step leaves undeclared, resolved once, backend-independently, by :func:`tvbo.specify.elaboration.observations.resolve_observation_sampling` (injected via the render adapter).
    """
    _WINDOW_ARGS = ('window_size', 'window')
    sampling_overrides = sampling_overrides or {}

    params = {}
    args = func.arguments or []
    # Handle dict-keyed arguments (from Function) or list (from FunctionCall)
    if hasattr(args, 'values'):
        args = args.values()
    for arg in args:
        # A sampling argument left undeclared takes the backend-shared resolved count.
        if arg.name in sampling_overrides:
            params[arg.name] = str(int(sampling_overrides[arg.name]))
            continue
        value = getattr(arg, 'value', None)
        if value is None:
            # Derive windowing parameters from observation period and integration dt
            if obs_period is not None and dt is not None and arg.name in _WINDOW_ARGS:
                value = str(int(round(float(obs_period) / float(dt))))
        if value is None:
            continue
        params[arg.name] = pipeline_local(value) if isinstance(value, str) and value in pipeline_outputs else argument_literal(value)
    return params

def get_equation_rhs(func):
    return func.equation.rhs

# Argument names that carry a temporal-sampling step count.
_SAMPLING_ARG_NAMES = ('stepsize', 'step', 'window_size', 'window')


def _sampling_arg_names(func):
    """Names of the step-size arguments on a sampling step."""
    args = getattr(func, 'arguments', None) or {}
    names = list(args.keys()) if hasattr(args, 'keys') else [getattr(a, 'name', None) for a in args]
    return [n for n in names if n in _SAMPLING_ARG_NAMES]


def _declared_values(func):
    """``{argument: value}`` for each argument of *func* declared with a ``value``."""
    args = getattr(func, 'arguments', None) or {}
    args = args.values() if hasattr(args, 'values') else args
    return {a.name: a.value for a in args if getattr(a, 'value', None) is not None}


def reads_tvb_stock(observation):
    """Whether *observation* stands for a BOLD monitor of TVB, whose stock buffer delays the kernel by one interim sample."""
    reference = getattr(observation, 'class_reference', None)
    return bool(reference) and str(reference.module) == 'tvb.simulator.monitors' and str(reference.name).startswith('Bold')


def build_sampling_overrides(resolved_pipeline, sampling):
    """Resolve sampling-step arguments to integer step counts.

    Uses the backend-shared :class:`ObservationSampling` (``sampling``) so the jax pipeline downsamples by exactly the same counts as tvboptim/tvb. Only the sampling arguments a step leaves undeclared are resolved; a stride declared with a ``value`` is applied as declared, as tvboptim applies it. The mapping from stage to count is derived from the pipeline structure:

      * two-stage (interim ``window_mean`` then ``subsample``, e.g. BOLD):
        window -> ``interim_istep``, subsample -> ``output_interim_count``
        (net factor = ``output_istep``);
      * single ``window_mean`` (e.g. TemporalAverage) -> ``output_istep``;
      * single ``subsample`` (e.g. SubSample)        -> ``output_istep``.

    Returns ``{id(func): {arg_name: int}}``. Empty when no sampling info.
    """
    if sampling is None:
        return {}

    stages = [(func, sampling_kind(getattr(getattr(func, 'equation', None), 'rhs', None))) for func in resolved_pipeline]
    stages = [(func, kind) for func, kind in stages if kind is not None]
    has_window = any(kind == 'window' for _, kind in stages)
    has_subsample = any(kind == 'subsample' for _, kind in stages)
    two_stage = has_window and has_subsample

    overrides = {}
    for func, kind in stages:
        if two_stage:
            count = sampling.interim_istep if kind == 'window' else sampling.output_interim_count
        else:
            count = sampling.output_istep
        declared = _declared_values(func)
        resolved = [name for name in _sampling_arg_names(func) if name not in declared]
        if resolved and int(count) <= 0:
            # Without this the pipeline emits `X[::0]`, which fails far from the missing declaration.
            raise ValueError(
                f"observation pipeline step {getattr(func, 'name', func)!r} needs a "
                f"sampling stride, but the observation declares no output period. "
                f"Add `period: <ms>` (or a `TR` parameter) to the observation so the "
                f"stride resolves from the integration step size, or declare the stride's `value`."
            )
        # A stride declared with a `value` is the stride applied, as tvboptim applies it; one left undeclared is resolved from the period.
        arg_map = {name: int(count) for name in resolved}
        # TVB emits the first subsample at step % istep == 0 (1-indexed), i.e. array index stride - 1; an undeclared ``start`` takes that index of the stride applied, so the jax subsample aligns with tvboptim/tvb.
        arg_names = getattr(func, 'arguments', None) or {}
        arg_names = list(arg_names.keys()) if hasattr(arg_names, 'keys') else [getattr(a, 'name', None) for a in arg_names]
        if kind == 'subsample' and 'start' in arg_names and 'start' not in declared:
            stride = next((int(declared[name]) for name in _sampling_arg_names(func) if name in declared), int(count))
            arg_map['start'] = stride - 1
        if arg_map:
            overrides[id(func)] = arg_map
    return overrides

JAX_MODULE_MAP = {
    'scipy.signal': 'jax.scipy.signal',
    'scipy.linalg': 'jax.scipy.linalg',
    'scipy.special': 'jax.scipy.special',
    'scipy.stats': 'jax.scipy.stats',
    'numpy': 'jax.numpy',
    'np': 'jax.numpy',
}

# Functions that don't exist in JAX - use scipy directly
JAX_UNAVAILABLE = {
    'scipy.signal': ['decimate'],
    'numpy': ['corrcoef'],
}

def get_jax_module(module, func_name=None):
    """Map module to JAX equivalent, but check if function is available."""
    # Check if this specific function is known to be unavailable in JAX
    if func_name:
        for mod_prefix, unavailable_funcs in JAX_UNAVAILABLE.items():
            if module.startswith(mod_prefix) and func_name in unavailable_funcs:
                return module  # Use original module

    # Otherwise try to map to JAX
    for prefix, jax_prefix in JAX_MODULE_MAP.items():
        if module.startswith(prefix):
            return module.replace(prefix, jax_prefix, 1)
    return module
%>
<%

pipeline_imports = set()
callable_names = []
for func in observation.pipeline:
    if func.callable:
        module, qualname = get_callable_info(func)
        pipeline_imports.add((module, qualname))
        callable_names.append(qualname)
%>
import jax
import jax.numpy as jnp
from tvbo.run.results.timeseries import TimeSeries
% for module, name in sorted(pipeline_imports):
<%
    jax_module = get_jax_module(module, name)
%>
from ${jax_module} import ${name} as ${name}
% endfor
<%namespace name="jaxfunc" file="jax-function.py.mako"/>
<%def name="create_observation_pipeline(observation, dt, functions=None, obs_sampling=None)" filter="trim">
<%
    if obs_equation(observation) is not None:
        raise ValueError(f"Observation {observation.name!r} declares an equation over its sources, which the jax backend has no path to evaluate; export it with the tvboptim backend.")

    # Helper to get function name from FunctionCall or resolved Function
    def get_func_name(func):
        if hasattr(func, 'function') and func.function:
            return str(func.function)
        if hasattr(func, 'name') and func.name:
            return str(func.name)
        if hasattr(func, 'callable') and func.callable and hasattr(func.callable, 'name'):
            return str(func.callable.name)
        return None

    def step_function(func):
        """The module-level name of a step's function, held apart from the step another observation gives the same name."""
        return f"{observation.name}_{get_func_name(func)}"

    # Resolve function references: if a FunctionCall has only function: name,
    # look up the actual Function definition from experiment.functions
    resolved_pipeline = []
    for fc in observation.pipeline:
        fname = str(fc.function) if fc.function else None
        if fname and functions and fname in functions:
            # Use the resolved Function object for code generation,
            # but carry over FunctionCall-specific fields (output, arguments, apply_on_dimension)
            resolved = functions[fname]
            # If FunctionCall specifies output, use it (override Function default)
            if fc.output and not getattr(resolved, 'output', None):
                resolved.output = fc.output
            # If FunctionCall specifies arguments, merge them
            if fc.arguments:
                resolved._fc_arguments = fc.arguments
            resolved_pipeline.append(resolved)
        else:
            resolved_pipeline.append(fc)

    if not resolved_pipeline:
        raise ValueError(
            f"Observation {observation.name!r} declares no pipeline. The jax backend "
            "renders observations as a post-scan pipeline and has no path for an "
            "Observation.dynamics observer or a bare class_reference; export it with the "
            "tvboptim backend, which folds an observer into the integrator carry."
        )

    # `output:` is optional; an unnamed step needs a name anyway (`None = f(...)` is not Python).
    step_names = [pipeline_local(f.output) or f"_step{i}" for i, f in enumerate(resolved_pipeline)]
    function_locals = {get_func_name(func): local for func, local in zip(resolved_pipeline, step_names) if get_func_name(func)}
    # Resolve temporal-sampling step counts once, backend-independently.
    sampling_overrides_map = build_sampling_overrides(resolved_pipeline, obs_sampling)
    # Resolved once for both the definition and the call: a name here is a signature parameter, one absent is bound from the TimeSeries.
    pipeline_outputs = set(f.output for f in resolved_pipeline if f.output)
    params_map = {
        id(func): get_parameters(
            func, pipeline_outputs,
            obs_period=getattr(observation, 'period', None),
            dt=dt,
            sampling_overrides=sampling_overrides_map.get(id(func)),
        )
        for func in resolved_pipeline
    }
    # Collect imports for this observation
    obs_imports = set()
    for func in resolved_pipeline:
        if func.callable:
            module, qualname = get_callable_info(func)
            obs_imports.add((module, qualname))
%>
# Import callable functions for ${observation.name}
% for module, name in sorted(obs_imports):
<%
    jax_module = get_jax_module(module, name)
%>
from ${jax_module} import ${name}
% endfor

# Generate all transform functions from schema
% for func in resolved_pipeline:
% if func.callable:
_jax_${func.callable.name} = ${func.callable.name}  # Store reference to avoid recursion
% endif
% endfor

% for func in resolved_pipeline:
${jaxfunc.generate_function(func, step_function(func), get_func_name(func), supplied=params_map[id(func)], tvb_stock=reads_tvb_stock(observation))}

% endfor

<%
    # Every source in the order listed: one state variable is selected by its label, several by the list of theirs.
    _src = obs_sources(observation)
    _state_default = repr(_src[0] if len(_src) == 1 else _src) if _src else 'None'
%>
# Compose functions into observation pipeline
def ${observation.name}(ts: TimeSeries, state=${_state_default}):
    # Extract state variable if specified
    if state is not None:
        ts = ts.get_state(state)

% for i_step, func in enumerate(resolved_pipeline):
<%
    _func_input = getattr(func, 'input', None)

    if _func_input:
        if _func_input in pipeline_outputs:
            # Direct reference to an output variable name.
            input_name = pipeline_local(_func_input)
        elif _func_input in function_locals:
            # A step named by its function reads the local that step's result is bound to.
            input_name = function_locals[_func_input]
        # Check if input matches the observation's source_observation (cross-observation dependency)
        elif hasattr(observation, 'source_observation') and _func_input == observation.source_observation:
            # Need to call the source observation function
            input_name = f"{_func_input}(ts)"
        else:
            # Unknown input - use as variable name
            input_name = _func_input
    elif i_step > 0:
        # Auto-chain: use previous step's result, named or positional
        input_name = step_names[i_step - 1]
    else:
        input_name = 'ts'

    params_dict = params_map[id(func)]
    # Build argument list: input + schema arguments
    args = [input_name]
    for arg_name, arg_value in params_dict.items():
        args.append(f"{arg_name}={arg_value}")
    args_str = ', '.join(args)
%>
    ${step_names[i_step]} = ${step_function(func)}(${args_str})
% endfor
    return ${step_names[-1]}
</%def>

% if 'observation' in context.keys():
${create_observation_pipeline(observation, dt if 'dt' in context.keys() else 0.1, obs_sampling=context.get('obs_sampling', {}).get(observation.name) if hasattr(context.get('obs_sampling', {}), 'get') else None)}
% endif

<%def name="create_all_observations(experiment, obs_sampling=None)" filter="trim">
<%
    dt = experiment.integration.step_size
    exp_functions = getattr(experiment, 'functions', None) or {}
    obs_sampling = obs_sampling or {}
%>
% for name, obs in experiment.observations.items():

${create_observation_pipeline(obs, dt, functions=exp_functions, obs_sampling=obs_sampling.get(name))}

% endfor

def apply_observations(trace, time_steps, dt=${dt}, params=None):
    results = {}
    % for name in experiment.observations.keys():
    results['${name}'] = observe_${name}(trace, time_steps, dt=dt, params=params)
    % endfor
    return results

</%def>
