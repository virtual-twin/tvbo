# -*- coding: utf-8 -*-
<%doc>
TVB-Optim Dynamics (dfun) Template
==================================

Generates an AbstractDynamics subclass for tvboptim.experimental.network_dynamics.

Context Variables:
- experiment: SimulationExperiment instance (optional)
- model: Dynamics instance (required if no experiment)

Output:
- Python class inheriting from AbstractDynamics
</%doc>
<%namespace name="fn" file="/base/function-def.mako"/>
<%
import textwrap
from tvbo.codegen import render_expression
from tvbo.codegen.templater import entry_point_name
from tvbo.codegen.dims import dynamics_sizes
from tvbo.templates.base.utils import referenced_parameters, samples_over_time
from tvbo.templates.tvboptim.utils import get_param_info, get_recorded_variable_names, render_jax_default, get_mode_layout, resolve_distribution
from tvbo.utils import initial_value as _initial_value

# Get model from context
if 'experiment' in context.keys():
    _experiment_ctx = experiment
    model = experiment.dynamics
    # Also collect experiment-level functions if available
    _exp_functions = getattr(experiment, 'functions', None) or {}
else:
    _experiment_ctx = None
    model = context['model']
    _exp_functions = {}

# The run's seed (`run_seed`), which a distribution's own seed overrides: the experiment render hands it, a model rendered alone runs on 0.
_random_seed = context.get('random_seed', 0)

# Collect user-defined functions from model.functions and experiment.functions
# These are functions defined in YAML that need to be recognized by the code printer.
# Map function name -> function name (identity mapping) so printer emits them as-is.
_model_functions = getattr(model, 'functions', None) or {}
user_functions = {}
if hasattr(_model_functions, 'keys'):
    user_functions.update({str(fname): str(fname) for fname in _model_functions.keys()})
if hasattr(_exp_functions, 'items'):
    user_functions.update({str(fname): str(fname) for fname in _exp_functions.keys()})

## preserve_order: keep authored term order so generated dynamics match
## hand-written reference dynamics operation-for-operation (float byte-identity).
jaxcode = lambda expr: render_expression(expr, format='jax', user_functions=user_functions, preserve_order=True)
jaxcode_obj = lambda obj: model.render_equation(obj, format='jax', preserve_order=True)

# Extract metadata. For number_of_modes>1 the per-node mode axis is folded into
# the state axis (see get_mode_layout): each variable occupies n_modes scalar
# slots and the dfun reconstructs the (n_nodes, n_modes) mode-vector per variable.
# Single-mode models are unchanged (state_names == variable names).
n_modes, state_names, var_slots = get_mode_layout(model)
var_names = list(model.state_variables.keys())
_init_value = {
    sv_name: _initial_value(sv)
    for sv_name, sv in model.state_variables.items()
}
initial_state = [_init_value[v] for v in var_names for _ in range(n_modes)]

# Determine auxiliaries to record. Includes:
#   * derived variables listed in model.output, and
#   * derived variables referenced as observation sources (auto-included so that
#     observing an auxiliary does not require also adding it to model.output).
# all_aux_names = every derived variable defined by the model (the AUXILIARY_NAMES tuple).
# requested_aux = subset that the solver should record (extends VARIABLES_OF_INTEREST).
all_aux_names = list(model.in_dependency_order('derived_variables').keys()) if model.derived_variables else []
_, requested_aux, recorded_var_names = get_recorded_variable_names(model, _experiment_ctx)
aux_names = all_aux_names

# Extract parameter info using shared utility
param_names, param_defaults, param_shapes = get_param_info(model.parameters)
# Sizes fix array extents when the module is compiled, so they are integer constants of the dynamics rather than traced parameters.
_sizes = dynamics_sizes(model, context.get('experiment'))
param_names = [name for name in param_names if name not in _sizes]
derived_param_names = [p.name for p in model.in_dependency_order('derived_parameters').values()] if model.derived_parameters else []

# Detect parameters with distribution.axis == 'time' — these are stochastic
# time-varying inputs pre-generated as arrays and indexed per integration step.
# This avoids per-step RNG calls (fast) and works with vmap/pmap (pure arrays).
stochastic_params = {}
regular_param_names = []
# Get dt from experiment context (available when included from experiment template)
if 'experiment' in context.keys():
    _stoch_dt = float(experiment.integration.step_size)
else:
    _stoch_dt = 0.001  # fallback for standalone dfun rendering
_stoch_inv_dt = 1.0 / _stoch_dt
# The settle a scan of this experiment may run before t = 0, which is where the pre-generated draws start; zero when the dynamics render on their own.
_stoch_settle = float((context.get('settle') or {}).get('transient_time', 0.0) or 0.0)
for pname in param_names:
    p_obj = (model.parameters[pname] if pname in model.parameters else None) if model.parameters else None
    if p_obj and getattr(p_obj, 'distribution', None):
        dist = p_obj.distribution
        if samples_over_time(dist):
            stochastic_params[pname] = {
                **resolve_distribution(dist, _random_seed),
                'default': float(p_obj.value) if p_obj.value is not None else 0.0,
                'shape': str(getattr(p_obj, 'shape', '')) if getattr(p_obj, 'shape', None) else '',
            }
            continue
    regular_param_names.append(pname)
param_names = regular_param_names

# Each coupling input unpacks by its declared dimension, a dimension > 1 with keys into one name per key (coupling: {dimension: 2, keys: [lre, ffi]} gives lre = coupling.coupling[0]).
coupling_inputs_dict = {}
coupling_keys = {}  # ci_name -> list of key names (for unpacking)

if hasattr(model, 'coupling_inputs') and model.coupling_inputs:
    for ci_name, ci in model.coupling_inputs.items():
        dim = getattr(ci, 'dimension', 1) or 1
        coupling_inputs_dict[ci_name] = dim
        keys = getattr(ci, 'keys', None)
        if keys:
            coupling_keys[ci_name] = list(keys)

# COUPLING_INPUTS declares the channels of the coupling the network wires to each input, which tvboptim checks when it builds the network; a model rendered on its own wires none.
if 'experiment' in context.keys():
    from tvbo.adapters.tvboptim import TvboptimAdapter
    from tvbo.templates.tvboptim.utils import coupling_input_channels, coupling_input_rows
    _wired_couplings = context.get('all_couplings') or TvboptimAdapter(experiment).resolve_couplings()
    coupling_input_channels_dict = coupling_input_channels(model, _wired_couplings)
    coupling_input_rows_dict = coupling_input_rows(model, _wired_couplings)
else:
    coupling_input_channels_dict = coupling_inputs_dict
    coupling_input_rows_dict = {}

class_name = entry_point_name(model, 'tvboptim')

# Build EXTERNAL_INPUTS from experiment.events (stimulus-type events)
# Each stimulus event name → dimension 1 (scalar signal per node)
external_inputs_dict = {}  # event_name -> dimension
if 'experiment' in context.keys():
    _events = list(experiment.events.values()) if experiment.events else []
    for ev in _events:
        ev_type = str(getattr(ev, 'event_type', 'stimulus'))
        if ('stimul' in ev_type) or (ev_type in ('continuous', 'discrete')):
            external_inputs_dict[str(ev.name)] = 1

# An event named after a model symbol binds that symbol, which is how a drive reaches an equation that already carries an input term (Deco's `I_external`). An event named after a STATE VARIABLE is a current injected into that state, so it is bound under a private name and added to the state's derivative — binding it plainly would rebind the state itself and silently integrate a different model.
injected_states = {name for name in external_inputs_dict if name in set(var_names)}
external_local = {name: ('_ext_' + name if name in injected_states else name) for name in external_inputs_dict}
%>

class ${class_name}(AbstractDynamics):
    """${class_name} neural mass model."""

    STATE_NAMES = ${tuple(state_names)}
    INITIAL_STATE = ${tuple(initial_state)}
    % if aux_names:
    AUXILIARY_NAMES = ${tuple(aux_names)}
    % else:
    AUXILIARY_NAMES = ()
    % endif
<%
    # VARIABLES_OF_INTEREST: all states (in order) + only auxiliaries that are
    # explicitly requested via model.output OR referenced by an observation source.
    # Empty tuple = tvboptim default (record all states only).
    voi = tuple(state_names + requested_aux) if requested_aux else ()
%>\
    % if voi:
    VARIABLES_OF_INTEREST = ${voi}
    % endif

    DEFAULT_PARAMS = Bunch(
        % for name in param_names:
        ${name}=${render_jax_default(param_defaults.get(name, 1.0))},
        % endfor
    )

    COUPLING_INPUTS = {
        % for ci_name, ci_dim in coupling_input_channels_dict.items():
        '${ci_name}': ${ci_dim},
        % endfor
    }

    % if external_inputs_dict:
    EXTERNAL_INPUTS = {
        % for ei_name, ei_dim in external_inputs_dict.items():
        '${ei_name}': ${ei_dim},
        % endfor
    }
    % endif

    def dynamics(
        self,
        t: float,
        state: jnp.ndarray,
        params: Bunch,
        coupling: Bunch,
        external: Bunch,
    ) -> Tuple[jnp.ndarray, jnp.ndarray]:
        % for name in referenced_parameters(model, param_names):
        ${name} = params.${name}
        % endfor
        % for name in referenced_parameters(model, list(_sizes)):
        ${name} = ${_sizes[name]}
        % endfor
        % for sp_name, sp_info in stochastic_params.items():
        % if _stoch_settle:
        # ${sp_name} ~ ${sp_info['dist'].capitalize()}(${sp_info['lo']}, ${sp_info['hi']}), one pre-generated array over the settle and the measured window, indexed by step from the settle's start at t = ${-_stoch_settle}; rounded, because a step time on a grid that starts off zero lands a hair under its index about one time in ten
        ${sp_name} = params._stoch_${sp_name}[jnp.int32(jnp.clip(jnp.round((t + ${_stoch_settle}) * ${_stoch_inv_dt}), 0, params._stoch_${sp_name}.shape[0] - 1))]
        % else:
        # ${sp_name} ~ ${sp_info['dist'].capitalize()}(${sp_info['lo']}, ${sp_info['hi']}), pre-generated array indexed per step
        ${sp_name} = params._stoch_${sp_name}[jnp.int32(jnp.clip(t * ${_stoch_inv_dt}, 0, params._stoch_${sp_name}.shape[0] - 1))]
        % endif
        % endfor

        % if derived_param_names:
        % for dp in model.in_dependency_order('derived_parameters').values():
        ${dp.name} = ${jaxcode_obj(dp)}
        % endfor
        % endif

        % if n_modes > 1:
        ## Mode fold: rebuild each variable's (n_nodes, n_modes) mode-vector from
        ## its per-mode scalar slots so the mode-aware equations (mode_dot/mode_sum)
        ## see a real mode axis.
        % for v in var_names:
        ${v} = jnp.stack([${', '.join('state[%d]' % i for i in var_slots[v])}], axis=-1)
        % endfor
        % else:
        % for i, svar in enumerate(state_names):
        ${svar} = state[${i}]
        % endfor
        % endif

        % for ci_name, ci_dim in coupling_inputs_dict.items():
        % if n_modes > 1:
        ## Mode fold: the coupling emits per-mode output (n_modes, n_nodes); present
        ## it as (n_nodes, n_modes) so the mode-aware equations (mode_sum over the
        ## trailing axis) reduce it exactly as TVB's coupling[cvar].sum(over modes).
        ${ci_name} = jnp.moveaxis(coupling.${ci_name}, 0, -1) if hasattr(coupling, '${ci_name}') else 0.0
        % elif ci_name in coupling_keys:
        ## Multi-dimensional with named keys: unpack each key
        % for idx, key_name in enumerate(coupling_keys[ci_name]):
        ${key_name} = coupling.${ci_name}[${idx}] if hasattr(coupling, '${ci_name}') else 0.0
        % endfor
        % elif ci_dim == 1:
        ## An unsatisfied coupling input arrives as a scalar, so atleast_1d makes it indexable and is a no-op for a real array.
        ${ci_name} = jnp.atleast_1d(coupling.${ci_name})[${coupling_input_rows_dict.get(ci_name, 0)}] if hasattr(coupling, '${ci_name}') else 0.0
        % else:
        ${ci_name} = coupling.${ci_name} if hasattr(coupling, '${ci_name}') else jnp.zeros(${ci_dim})
        % endif
        % endfor

        % for ei_name in external_inputs_dict:
        ${external_local[ei_name]} = jnp.atleast_1d(external.${ei_name})[0] if hasattr(external, '${ei_name}') else 0.0
        % endfor

        % if model.functions:
        % for f in model.functions.values():
<%
    _fdef = capture(fn.function_def, f, format='jax', render_func=jaxcode_obj).strip()
    _fdef = textwrap.indent(textwrap.dedent(_fdef), '        ')
%>\
${_fdef}
        % endfor
        % endif

        % if model.derived_variables:
        % for dv in model.in_dependency_order('derived_variables').values():
        ${dv.name} = ${jaxcode_obj(dv)}
        % endfor
        % endif

        % for sv in model.state_variables.values():
        d${sv.name}_dt = ${jaxcode_obj(sv)}${' + ' + external_local[sv.name] if sv.name in injected_states else ''}
        % endfor

        % if n_modes > 1:
        # Mode fold-back: split each variable's (n_nodes, n_modes) derivative into
        # its n_modes scalar slots, in the same (variable, mode) order as STATE_NAMES.
        _mode_ref = jnp.atleast_2d(d${var_names[0]}_dt)
        derivatives = jnp.concatenate([
            % for v in var_names:
            jnp.moveaxis(jnp.broadcast_to(jnp.atleast_2d(d${v}_dt), _mode_ref.shape), -1, 0),
            % endfor
        ], axis=0)
        % else:
        # Determine per-node shape from the first state variable; broadcast
        # any scalar derivatives or auxiliaries so jnp.stack sees uniform
        # rank-1 arrays.
        _per_node_shape = jnp.atleast_1d(d${list(model.state_variables.keys())[0]}_dt).shape

        derivatives = jnp.stack([
            % for sv in model.state_variables.values():
            jnp.broadcast_to(jnp.atleast_1d(d${sv.name}_dt), _per_node_shape),
            % endfor
        ], axis=0)
        % endif

        % if aux_names:
        % if n_modes > 1:
        # Fold auxiliaries per-mode too (same layout as the derivatives), so a
        # multi-mode model with recorded derived variables produces a valid,
        # mode-consistent auxiliary array (``_mode_ref`` from the derivative fold).
        auxiliaries = jnp.concatenate([
            % for aux in aux_names:
            jnp.moveaxis(jnp.broadcast_to(jnp.atleast_2d(${aux}), _mode_ref.shape), -1, 0),
            % endfor
        ], axis=0)
        % else:
        auxiliaries = jnp.stack([
            % for aux in aux_names:
            jnp.broadcast_to(jnp.atleast_1d(${aux}), _per_node_shape),
            % endfor
        ], axis=0)
        % endif
        % else:
        auxiliaries = jnp.array([])
        % endif

        return derivatives, auxiliaries
