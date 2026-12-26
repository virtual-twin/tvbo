<%!
from tvbo.specify.elaboration.values import initial_value as _initial_value
%>\
## -*- coding: utf-8 -*-
<%doc>
Standalone ModelingToolkit.jl experiment template.

Generates a self-contained Julia script using pure MTK (no NetworkDynamics.jl):
  1. Package imports (ModelingToolkit + ODE solver)
  2. @component function from Dynamics definition
  3. System instantiation + mtkcompile
  4. ODEProblem + solve
  5. Plot

This template handles single-model ODE systems. For network simulations,
use the NetworkDynamics.jl backend.

Context: Pre-computed dict from BaseAdapter.prepare_context()
</%doc>
<%page args="experiment, model, integration, \
dynamics_dict, sv_names, n_sv, \
dt, duration, solver_method, solve_kwargs, needs_stiff, \
tstops, \
**kwargs"/>
<%!
from tvbo.generate.printing.code import render_expression
from tvbo.specify.equations.expression import parse_eq, states_an_expression
from tvbo.specify.elaboration.values import run_seed
from tvbo.generate.backends.julia.model import (
    equation_rhs_text, initial_state_stream, julia_ode_package, make_renderer, needs_special_functions, symbol_names,
)
from tvbo.generate.printing.template_helpers import julia_string_text
%>
<%
# Check if any parameter or state variable has units
has_units = False
unit_map = {}
for p_name, p in (model.parameters or {}).items():
    u = getattr(p, 'unit', None)
    if u:
        has_units = True
        unit_map[p_name] = str(u)
for sv_name, sv in (model.state_variables or {}).items():
    u = getattr(sv, 'unit', None)
    if u:
        has_units = True
        unit_map[sv_name] = str(u)

# Prepare expression renderer (symbol lists shared with the other Julia backends)
_sv, param_names, ct_names, dv_names, dp_names = symbol_names(model)
all_symbols = sv_names + param_names + ct_names + dv_names + dp_names
func_names = {str(fname): str(fname) for fname in (getattr(model, 'functions', None) or {}).keys()}

# Compute extra parameters for custom functions (free symbols in body minus declared args)
# These must be passed explicitly in MTK because functions are top-level, not inside @component
func_extra_params = {}
for fname, f in (getattr(model, 'functions', None) or {}).items():
    if not states_an_expression(f.equation):
        continue
    extra = sorted({str(s) for s in parse_eq(f.equation, symbols=list(f.arguments)).free_symbols} - set(f.arguments))
    if extra:
        func_extra_params[str(fname)] = extra

def _expand_func_calls(code):
    """Replace f(args) with f(args, extra1, extra2, ...) for functions that need extra params."""
    for fname, extras in func_extra_params.items():
        suffix = ', '.join(extras)
        i = 0
        result = []
        while i < len(code):
            if code[i:].startswith(fname + '('):
                result.append(fname + '(')
                i += len(fname) + 1
                depth = 1
                while i < len(code) and depth > 0:
                    if code[i] == '(':
                        depth += 1
                    elif code[i] == ')':
                        depth -= 1
                        if depth == 0:
                            break
                    result.append(code[i])
                    i += 1
                result.append(', ' + suffix + ')')
                i += 1  # skip the closing ')'
            else:
                result.append(code[i])
                i += 1
        code = ''.join(result)
    return code

juliacode_raw = make_renderer(model, fmt='mtk')
juliacode = lambda expr: _expand_func_calls(juliacode_raw(expr))

# Detect higher-order ODEs: equation_order > 1
higher_order_svs = {}
for sv_name, sv in model.state_variables.items():
    order = getattr(sv, 'equation_order', None)
    if order and int(order) > 1:
        higher_order_svs[sv_name] = int(order)
has_higher_order = len(higher_order_svs) > 0

# Detect if any equation uses special functions (shared across Julia backends)
model_needs_special = needs_special_functions(equation_rhs_text(model))

%>

## ── Packages ────────────────────────────────────────────────────────────────
using ModelingToolkit
% if has_units:
using ModelingToolkit: t_unitful as t, D_unitful as Dt
using DynamicQuantities
% else:
using ModelingToolkit: t_nounits as t, D_nounits as Dt
% endif
using ${julia_ode_package(solver_method)}
% if needs_stiff:
using OrdinaryDiffEqSDIRK
% endif
% if model_needs_special:
using SpecialFunctions
% endif

## ── Custom functions ─────────────────────────────────────────────────────────
% if model.functions:
% for f in (model.functions or {}).values():
<%
    from tvbo.generate.printing.template_helpers import get_func_args
    fargs = get_func_args(f)
    extras = func_extra_params.get(str(f.name), [])
    all_fargs = fargs + extras
%>\
function ${f.name}(${', '.join(all_fargs)})
    return ${juliacode_raw(f.equation)}
end
@register_symbolic ${f.name}(${', '.join(all_fargs)})
% endfor
% endif

## ── Model definition ────────────────────────────────────────────────────────
@component function ${model.name}(; name)
% if param_names or ct_names:
    @parameters begin
% for p_name, p in model.parameters.items():
<%
    p_val = p.value if p.value is not None else ''
    p_desc = julia_string_text(p.description or p.label or '')
    meta = []
    if p_desc:
        meta.append(f'description="{p_desc}"')
    meta_str = ', [' + ', '.join(meta) + ']' if meta else ''
    default_str = f' = {p_val}' if p_val != '' else ''
%>\
        ${p_name}${default_str}${meta_str}
% endfor
## Coupling terms as parameters (zero for single-node, overridden for network)
% for ct_name in ct_names:
        ${ct_name} = 0.0, [description="coupling input"]
% endfor
    end
% endif
    @variables begin
% for sv_name, sv in model.state_variables.items():
<%
    sv_init = _initial_value(sv)
    sv_desc = julia_string_text(sv.description or sv.label or '')
    meta = []
    if sv_desc:
        meta.append(f'description="{sv_desc}"')
    meta_str = ', [' + ', '.join(meta) + ']' if meta else ''
    default_str = f'={sv_init}'
%>\
        ${sv_name}(t)${default_str}${meta_str}
% endfor
## Derived parameters as algebraic variables (declared here, defined in eqs)
% for dp_name in dp_names:
        ${dp_name}(t)
% endfor
% for dv_name, dv in model.in_dependency_order('derived_variables').items():
<%
    dv_desc = julia_string_text(getattr(dv, 'description', '') or '')
    dv_meta = []
    if dv_desc:
        dv_meta.append(f'description="{dv_desc}"')
    dv_meta_str = ', [' + ', '.join(dv_meta) + ']' if dv_meta else ''
%>\
        ${dv_name}(t)${dv_meta_str}
% endfor
    end
    eqs = [
## Derived parameters (algebraic definitions that use parameters only)
% for dp in model.in_dependency_order('derived_parameters').values():
        ${dp.name} ~ ${juliacode(dp.equation)},
% endfor
## Derived variables (algebraic equations involving t-dependent variables)
% for dv in model.in_dependency_order('derived_variables').values():
        ${dv.name} ~ ${juliacode(dv.equation)},
% endfor
## State variable equations
% for sv_name, sv in model.state_variables.items():
<%
    eq_type = getattr(sv, 'equation_type', None)
    is_algebraic = str(eq_type) == 'algebraic' if eq_type else False
    order = higher_order_svs.get(sv_name, 1)
%>\
% if is_algebraic:
        ${sv_name} ~ ${juliacode(sv.equation)},
% elif order > 1:
<%
    # Build nested Dt: D(D(x)) for order 2, D(D(D(x))) for order 3, etc.
    dt_chain = sv_name
    for _ in range(order):
        dt_chain = f'Dt({dt_chain})'
%>\
        ${dt_chain} ~ ${juliacode(sv.equation)},
% else:
        Dt(${sv_name}) ~ ${juliacode(sv.equation)},
% endif
% endfor
    ]
    return System(eqs, t; name, checks=false)
end

## ── Instantiate and compile ─────────────────────────────────────────────────
@named sys_model = ${model.name}()
sys = mtkcompile(sys_model)

## ── Initial conditions ──────────────────────────────────────────────────────
<%
# Collect initial conditions that need to be set explicitly
# For higher-order ODEs, we may need D(x) initial conditions too
seed, draws = initial_state_stream(model, run_seed(experiment), "ModelingToolkit.jl")
u0_entries = [(f'sys.{sv_name}', draw) for sv_name, draw in draws.items()]
for sv_name, sv in model.state_variables.items():
    if sv.initial_value is not None:
        # Already set via default in @variables block
        pass
    order = higher_order_svs.get(sv_name, 1)
    if order > 1:
        # Need derivative initial conditions: D(x)(0) etc.
        deriv_init = getattr(sv, 'derivative_initial_value', None)
        if deriv_init is not None:
            u0_entries.append((f'Dt(sys.{sv_name})', deriv_init))
%>\
% if draws:
using Random
rng = MersenneTwister(${seed})
% endif
% if u0_entries:
u0 = [${', '.join(f'{name} => {val}' for name, val in u0_entries)}]
% else:
u0 = []
% endif

## ── Problem + solve ─────────────────────────────────────────────────────────
tspan = (${-transient_time or 0.0}, ${duration})
<%
    tstops_str = ""
    if tstops:
        tstops_str = ", tstops=[" + ", ".join(str(t) for t in tstops) + "]"
%>\
prob = ODEProblem(sys, u0, tspan, jac=true)
sol = solve(prob, ${solver_method}(); ${solve_kwargs}${tstops_str})

## ── What a run reports: mtkcompile picks and orders the unknowns, so each row goes under the unknown it holds, an auxiliary one such as xˍt as x_t ──
unknown_names = [replace(string(name), "(t)" => "", "ˍ" => "_") for name in unknowns(sys)]
recorded = Dict{String,Any}(
    "time" => collect(sol.t),
    "data" => permutedims(reshape(Array(sol), length(unknown_names), 1, :), (3, 1, 2)),
    "variables" => unknown_names,
    "sol" => sol,
)

## ── Plot ────────────────────────────────────────────────────────────────────
using Plots
plot(sol; title="${model.name}")
