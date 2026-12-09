## -*- coding: utf-8 -*-
<%!
from tvbo.adapters.base import BaseAdapter, run_seed
from tvbo.adapters.julia_model import build_model_context, initial_state_stream, julia_solve
%>
<%
experiment = context.get('experiment', None)
model = experiment.dynamics if experiment is not None else context['model']
dt = context.get('dt', experiment.integration.step_size if experiment is not None else 0.01)
duration = context.get('duration', experiment.integration.duration if experiment is not None else 1000)
plot = context.get('plot', False)
fout = context.get('fout', False)

# All metadata→Julia translation is prepared here; the includes only emit syntax.
seed, draws = initial_state_stream(model, run_seed(experiment) if experiment is not None else 0, "DifferentialEquations.jl")
mc = build_model_context(model, draws=draws)
# Each state variable's noise amplitude: the experiment's, which applies an integration-level noise to the states it targets, else the bare model's own.
sigmas = [float(s) for s in (experiment.noise_sigma_array if experiment is not None else BaseAdapter.get_noise_sigmas(model))]
solve = julia_solve(sigmas, experiment.integration if experiment is not None else None, dt)
%>
% if draws:
using Random
rng = MersenneTwister(${seed})
% endif
% if solve['stochastic']:
<%include file="/tvbo-julia-SDEProblem.jl.mako" args="model=model, mc=mc, duration=duration, sigmas=sigmas" />
% else:
<%include file="/tvbo-julia-model.jl.mako" args="mc=mc" />
<%include file="/tvbo-julia-ODEProblem.jl.mako" args="mc=mc, duration=duration, package=solve['package']" />
% endif

# Solve
sol = solve(prob, ${solve['solver']}(); ${solve['kwargs']})

%if plot:
# Plot the solution
using Plots
plot(
    sol,
    linewidth = 5,
    title = "Solution to ${model.name} ODE",
    xaxis = "Time (t)",
    yaxis = "u(t) (units)",
    label = "Simulation"
)
%endif

%if fout:

%endif
