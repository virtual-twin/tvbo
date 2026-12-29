# -*- coding: utf-8 -*-
<%
    from tvbo.codegen import render_expression
    jaxcode = lambda expr: render_expression(expr, format='jax')
    # For rendering model objects (DerivedParameter, DerivedVariable, etc.)
    jaxcode_obj = lambda obj: experiment.dynamics.render_equation(obj, format='jax')
    import numpy as np
    import networkx as nx
    from sympy import Symbol

    integration = experiment.integration if hasattr(experiment, 'integration') else None
    # Per-state sigma from experiment as a fallback; runtime can override via state.noise.sigma_vec
    sw = np.asarray(experiment.noise_sigma_array).reshape((-1,))
    # Always run the stochastic path; when sigma is zero, noise will be zero.
    # This enables vmapping over sigma by passing it through SimulationState.noise.sigma_vec.
    stochastic = True
    import builtins as _builtins
    is_delayed = experiment.horizon > 1
    length_factor = experiment.derived_delay_clock_factor()
    # Obtain monitors regardless of whether experiment.monitors is a field (dict/list) or a method
    _mon = getattr(experiment, 'monitors', None)
    try:
        monitors_seq = experiment.monitors() if callable(_mon) else (_mon.values() if hasattr(_mon, 'values') else (_mon or []))
    except TypeError:
        monitors_seq = _mon.values() if hasattr(_mon, 'values') else (_mon or [])
    model = experiment.dynamics
    coupling = context['coupling']
    integration = experiment.integration

    dt = integration.step_size if integration is not None else 0.1
    n_transient = settle['n_transient']
    settling = f' + {n_transient}' if n_transient else ''
    from tvbo.templates.base.utils import gathered_state_indices
    from tvbo.utils import coupling_parameters_path
    cvar = gathered_state_indices(model, coupling)
    vois = [sv.name for sv in experiment.dynamics.state_variables.values() if getattr(sv, 'record', True)]

    svars = list(model.state_variables.keys())
    svars_is_vois = svars == vois

    # Identify output derived variables that depend on dfun arguments (coupling, t, noise, stimulus)
    # These must be computed inside integrate and returned as part of scan output
    dfun_args = set(model.coupling_inputs.keys()) | {'t', 'noise', 'stimulus'}
    derived_var_names = list(model.in_dependency_order('derived_variables').keys())
    derived_param_names = list(model.in_dependency_order('derived_parameters').keys())
    param_names = [p.name for p in model.parameters.values()]
    output_vars = list(model.output) if model.output else svars
    has_output = len(output_vars) > 0

    # Get dependency graph
    G = model.get_dependency_tree()

    # Categorize output derived vars: those needing integrate vs those computable from trace
    output_derived_in_integrate = []  # Must be computed in integrate (depend on coupling/t/noise)
    output_derived_from_trace = []    # Can be computed post-hoc from trace

    for var_name in output_vars:
        if var_name in derived_var_names:
            var_sym = Symbol(var_name)
            if var_sym in G.nodes():
                ancestors = nx.ancestors(G, var_sym)
                dfun_deps = [str(a) for a in ancestors if str(a) in dfun_args]
                if dfun_deps:
                    output_derived_in_integrate.append(var_name)
                else:
                    output_derived_from_trace.append(var_name)
            else:
                output_derived_from_trace.append(var_name)

    # Collect ALL derived variables needed in integrate (in dependency order)
    all_integrate_derived_vars = []
    for var_name in output_derived_in_integrate:
        var_sym = Symbol(var_name)
        if var_sym in G.nodes():
            ancestors = nx.ancestors(G, var_sym)
            for anc in ancestors:
                anc_name = str(anc)
                if anc_name in derived_var_names and anc_name not in all_integrate_derived_vars:
                    all_integrate_derived_vars.append(anc_name)
            if var_name not in all_integrate_derived_vars:
                all_integrate_derived_vars.append(var_name)

    # Sort by topological order
    if all_integrate_derived_vars:
        all_syms = [Symbol(n) for n in all_integrate_derived_vars]
        subG = G.subgraph([s for s in all_syms if s in G.nodes()])
        try:
            topo_order = list(nx.topological_sort(subG))
            all_integrate_derived_vars = [str(s) for s in topo_order if str(s) in all_integrate_derived_vars]
        except:
            pass

    ## print('simulation delayed:', is_delayed)
%>

import logging

import jax
from tvbo.data.types import TimeSeries
from tvbo.utils import Bunch
## Usefull shorthands
import jax.numpy as jnp

logger = logging.getLogger("tvbo.run")

<%include file="/tvbo-jax-coupling.py.mako" />
<%include file="/tvbo-jax-dfuns.py.mako" />
<%include file="/tvbo-jax-integrate.py.mako" />
## <%include file="/jax-monitors.py.mako" />
<%include file="/jax-noise.py.mako" />
<%namespace name="monitors" file="/jax-monitors.py.mako"/>
<%namespace name="utils" file="/jax-utils.py.mako"/>
<%namespace name="obs" file="/jax-observation.py.mako"/>
<%namespace name="fn" file="/base/function-def.mako"/>

## Monitors
## % for i, monitor in enumerate(monitors_seq):
## ${monitors.create_monitor(i, monitor, dt)}
## % endfor
def monitor_raw(time_steps, trace, params, t_offset = 0):
    dt = ${dt}
    return TimeSeries(time=(time_steps + t_offset) * dt, data=trace, title = "Raw")

## Observations
% if hasattr(experiment, 'observations') and experiment.observations:
${obs.create_all_observations(experiment, obs_sampling=context.get('obs_sampling'))}
% endif

## Transformation for derived parameters
<%
    import textwrap

    from tvbo.templates.base.utils import called_functions, referenced_parameters
    derived_params = list(experiment.dynamics.in_dependency_order('derived_parameters').values())
    ## Unpack only what the derived expressions read; the rest would be dead bindings.
    unpacked_params = referenced_parameters(
        experiment.dynamics, within=experiment.dynamics.derived_parameters or {}
    )
%>
def transform_parameters(_p):
% if unpacked_params:
    ${", ".join(unpacked_params)} = _p.${", _p.".join(unpacked_params)}

% endif
% for f in called_functions(experiment.dynamics, experiment.dynamics.derived_parameters or {}):
${textwrap.indent(capture(fn.function_def, f, format='jax', render_func=jaxcode_obj).strip(), '    ')}

% endfor
% for par in derived_params:
    ${par.name} = ${jaxcode_obj(par)}
% endfor
% if derived_params:
    _p.${", _p.".join([p.name for p in derived_params])} = ${", ".join([p.name for p in derived_params])}
% endif
    return _p
c_vars = ${utils.array_input(np.array(cvar))}.astype(jnp.int32)

## Main Function
## def kernel(initial_conditions, weights, delay_indices, dt, nt, noise, params_integrate, params_monitors):
## TODO: provide def kernel_n(state, noise) for explicitly providing noise, ...
def kernel(state):
    # problem dimensions
    n_nodes = ${getattr(experiment.network, 'number_of_nodes', None) or experiment.network.number_of_regions}
    n_svar = ${len(experiment.dynamics.state_variables)}
## n_cvar sizes the delay-history pad and nh slices it and the returned ICs, so emitting either outside the branch that reads it leaves a binding nothing consumes.
% if is_delayed and small_dt:
    n_cvar = ${len(cvar) if len(cvar) > 0 else len(experiment.dynamics.state_variables)}
% endif
    n_modes = ${experiment.dynamics.number_of_modes}
% if is_delayed or return_new_ics:
    nh = ${experiment.horizon}
% endif

    %if is_delayed:
    %if len(cvar) > 0:
    current_state, history = (state.initial_conditions.data[-1], state.initial_conditions.data[-nh:, c_vars].transpose(1, 0, 2, 3))
    %else:
    ## When no coupling variables are defined, use all state variables for history
    current_state, history = (state.initial_conditions.data[-1], state.initial_conditions.data[-nh:, :].transpose(1, 0, 2, 3))
    %endif
    % if small_dt:
        history = jnp.concatenate([jnp.empty((n_cvar, state.nt${settling}, n_nodes, n_modes)), history], axis = 1)
    %endif
    %else:
    current_state, history = (state.initial_conditions.data[-1], None) ## history = current_state
    %endif

    ics = (history, current_state)
    weights = state.network.matrix("weight", format="dense")

    dn = jnp.arange(int(n_nodes)) * jnp.ones((int(n_nodes), int(n_nodes))).astype(jnp.int32)
    idelays = jnp.round(state.network.lengths_matrix${'' if length_factor == 1.0 else f' * {length_factor!r}'} / state.network.conduction_speed.value / state.dt).astype(jnp.int32) if state.network.lengths_matrix is not None and state.network.conduction_speed.value > 0 else jnp.zeros((int(n_nodes), int(n_nodes)), dtype=jnp.int32)
    di = -1 * idelays - 1
    delay_indices = (di, dn)

    dt = state.dt
    nt = state.nt${settling}
    time_steps = jnp.arange(0, nt)

    # Generate batch noise using xi with per-state sigma_vec.
    # Prefer state-provided sigma_vec (supports vmapped sweeps); fallback to experiment-level constants.
    seed = getattr(state.noise, 'seed', 0)
    sigma_vec_runtime = getattr(state.noise, 'sigma_vec', None)
    sigma_vec = sigma_vec_runtime if sigma_vec_runtime is not None else ${utils.array_input(sw)}
    noise = g(dt, nt, n_svar, n_nodes, n_modes, seed=seed, sigma_vec=sigma_vec)

    ## initial conditions go through the carry of scan

% if experiment.dynamics.parameters or experiment.dynamics.derived_parameters:
    p = transform_parameters(state.parameters.dynamics)
% else:
    p = Bunch()  # No parameters for this model
% endif
    params_integrate = (p, ${'state.parameters.' + coupling_parameters_path(experiment.network, coupling) if coupling and coupling.parameters else 'Bunch()'}, state.stimulus)

    op = lambda ics, external_input: integrate(ics, weights, dt, params_integrate, delay_indices, external_input)
    latest_carry, res = jax.lax.scan(op, ics, (time_steps, noise))

    ## Extract trace and derived vars from scan output
    % if output_derived_in_integrate:
    ## Integrate returned (next_state, _output_derived) or (next_state, cX, _output_derived)
        % if monitor_node_coupling:
    trace, node_coupling, output_derived = res
        % else:
    trace, output_derived = res
        % endif
    % else:
    trace = res
    % endif

    ## Extract new initial conditions if needed
    % if return_new_ics:
    ## valid if nt > nh - does not error
    new_ics = TimeSeries(time = jnp.linspace(nt-nh+1, nt, nh) * dt, data = trace[-nh:, :, :, :], title = "New initial conditions")
    ## ics = namedtuple("initial_conditions", ["current_state", "history"])
    ## % if not small_dt:
    ## new_ics = ics(latest_carry[1], latest_carry[0])
    ## % else:
    ## new_current_state = trace[-1, :, :, :]
    ## % if is_delayed:
    ## cvar = ${utils.array_input(np.array(cvar))}
    ## new_history = jnp.transpose(trace[-nh:, cvar, :, :], (1, 0, 2, 3))
    ## % else:
    ## new_history = trace[-1, :, :, :]
    ## % endif
    ## new_ics = ics(new_current_state, new_history)
    ## % endif
    % endif

    ## Apply output transformations - output is the declarative specification
    <%
    # svars and output_vars already computed at top of template
    # output_derived_in_integrate and output_derived_from_trace also already computed
    %>
    % if has_output:
    % if (output_derived_from_trace or output_derived_in_integrate) and (param_names + derived_param_names):
    ## Need parameters for derived variable computations; an empty unpack does not parse.
    ${", ".join(param_names + derived_param_names)} = p.${", p.".join(param_names + derived_param_names)}
    % endif

    % if output_derived_from_trace:
    ## Extract state variables from trace for computing derived vars that don't need coupling
    % for i, svar in enumerate(svars):
    ${svar} = trace[:, [${i}], :]
    % endfor
    ## Emit model function definitions needed by derived variables
    % for f in (model.functions or {}).values():
${textwrap.indent(capture(fn.function_def, f, format='jax', render_func=jaxcode_obj).strip(), '    ')}
    % endfor

    ## Compute derived vars that only depend on state vars (can be done from trace)
    <%
    # Get dependency-ordered list of needed derived vars for output_derived_from_trace
    trace_derived_deps = []
    for var_name in output_derived_from_trace:
        var_sym = Symbol(var_name)
        if var_sym in G.nodes():
            ancestors = nx.ancestors(G, var_sym)
            for anc in ancestors:
                anc_name = str(anc)
                if anc_name in derived_var_names and anc_name not in trace_derived_deps:
                    trace_derived_deps.append(anc_name)
            if var_name not in trace_derived_deps:
                trace_derived_deps.append(var_name)
    # Sort by topo order
    if trace_derived_deps:
        all_syms = [Symbol(n) for n in trace_derived_deps]
        subG = G.subgraph([s for s in all_syms if s in G.nodes()])
        try:
            topo_order = list(nx.topological_sort(subG))
            trace_derived_deps = [str(s) for s in topo_order if str(s) in trace_derived_deps]
        except:
            pass
    %>
    % for dv_name in trace_derived_deps:
    <%
        dv = experiment.dynamics.derived_variables[dv_name]
        rendered_eq = jaxcode_obj(dv)
    %>
    ${dv_name} = ${rendered_eq}
    % endfor
    % endif

    % if output_derived_in_integrate:
    ## Extract output derived vars computed in integrate (from scan output)
    % for i, var_name in enumerate(output_derived_in_integrate):
    ${var_name} = output_derived[:, ${i}:${i+1}, :]
    % endfor
    % endif

    ## Build final output trace
    trace = jnp.hstack((
        % for var_name in output_vars:
            % if var_name in svars:
        trace[:, [${svars.index(var_name)}], :],
            % else:
        ${var_name},
            % endif
        % endfor
        ))
    % endif

    % if n_transient:
    ## The settle is integrated and not measured
    trace = trace[${n_transient}:]
    % endif
    t_offset = ${experiment.integration.current_step}
    time_steps = jnp.arange(1, state.nt + 1)

    ## Apply monitors to trace
    ## params_monitors = state.monitor_parameters
    ## ${('result = [' if (len(experiment.monitors()) > 1) else 'result = ')} \
    ## % for i, monitor in enumerate(experiment.monitors()):
    ## ${monitors.apply_monitor(i, monitor)}
    ## % endfor
    ## ${']' if (len(experiment.monitors()) > 1) else ''}
    ## ${'result = [result[0]]' if (len(experiment.monitors()) == 1) else ''}
    % if not return_new_ics:
    ## Build labels for TimeSeries so indexing and plotting work robustly
    <%
    # Use output if specified, otherwise fall back to all state variables
    output_labels = list(experiment.dynamics.output) if experiment.dynamics.output else [sv.name for sv in experiment.dynamics.state_variables.values()]
    %>
    labels_dimensions = {
        "Time": None,
        "State Variable": ${output_labels},
        "Space": ${node_labels},
        "Mode": ${[f"m{i}" for i in range(experiment.dynamics.number_of_modes)]},
    }
    return TimeSeries(time=(time_steps + t_offset) * dt, data=trace, title = "Raw", sample_period=dt, labels_dimensions=labels_dimensions)
    % else:
    return (result, new_ics)
    % endif


% if not return_new_ics:
def run_experiment(state):
    """Run simulation, apply observations, and return a fully typed ExperimentResult.

    Mirrors the tvboptim backend: the generated script constructs
    ``SimulationResult`` / ``ExperimentResult`` objects directly, without any
    post-hoc ``from_timeseries`` transformation in the Python caller.
    """
    from tvbo.data.types import SimulationResult, ExperimentResult, _to_dataarray

    ts = kernel(state)

    # ── Integration result ─────────────────────────────────────────────────
    ld = ts.labels_dimensions if isinstance(ts.labels_dimensions, dict) else {}
    integration_da = _to_dataarray(
        ts.data,
        raw_time=ts.time,
        state_names=ld.get("State Variable"),
        nodes=list(ts.space_labels),
    )

    # ── Observations ───────────────────────────────────────────────────────
    observations = {}
% if hasattr(experiment, 'observations') and experiment.observations:
% for obs_name in experiment.observations.keys():
    _obs_ts = ${obs_name}(ts)
    _obs_ld = _obs_ts.labels_dimensions if isinstance(_obs_ts.labels_dimensions, dict) else {}
    observations['${obs_name}'] = SimulationResult(data=_to_dataarray(
        _obs_ts.data,
        raw_time=_obs_ts.time,
        state_names=_obs_ld.get("State Variable"),
        nodes=list(_obs_ts.space_labels),
    ))
% endfor
% endif

    integration = SimulationResult(data=integration_da, observations=observations)
    return ExperimentResult(integration=integration, name=${repr(experiment.label or "")})
% endif


# ---------------------------------------------------------------------------
# Standalone entry point (executed when this script is run directly).
# Reconstructs the experiment from the frozen YAML spec and invokes kernel().
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import argparse
    from pathlib import Path as _Path
    from tvbo.log import configure_logging

    # Standalone run: progress on stderr, controlled by TVBO_LOG_LEVEL (default INFO).
    configure_logging()

    _parser = argparse.ArgumentParser(description="Run JAX-generated TVBO simulation")
    _parser.add_argument("--spec", type=_Path, default=None,
                         help="YAML experiment spec (default: ../spec/*.yaml next to this script)")
    _parser.add_argument("-o", "--output", type=_Path, default=None,
                         help="Output directory for the result")
    _args = _parser.parse_args()

    _spec = _args.spec
    if _spec is None:
        _candidates = sorted((_Path(__file__).resolve().parent.parent / "spec").glob("*.yaml"))
        if not _candidates:
            raise SystemExit("No spec found; pass --spec PATH")
        _spec = _candidates[0]

    from tvbo import SimulationExperiment
    _experiment = SimulationExperiment.from_yaml(str(_spec))
    _state = _experiment.collect_state()
    _result = kernel(_state)
    logger.info("Done: %s, shape=%s", type(_result).__name__, getattr(_result, "shape", None))

    if _args.output is not None:
        _args.output.mkdir(parents=True, exist_ok=True)
        if hasattr(_result, "save"):
            _result.save(str(_args.output))
        else:
            import numpy as _np
            _np.savez(_args.output / "result.npz", data=getattr(_result, "data", _result))
        logger.info("Wrote results to %s", _args.output)
