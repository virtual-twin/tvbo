## -*- coding: utf-8 -*-
<%!
from tvbo.specify.elaboration.values import run_seed
from tvbo.generate.backends.julia.model import build_model_context, initial_state_stream, julia_solve
from tvbo.specify.elaboration.noise import noise_sigmas
%>
<%
experiment = context.get('experiment', None)
model = experiment.dynamics if experiment is not None else context['model']
dt = context.get('dt', experiment.integration.step_size if experiment is not None else 0.01)
duration = context.get('duration', experiment.integration.duration if experiment is not None else 1000)
plot = context.get('plot', False)

# All metadata→Julia translation is prepared here; the includes only emit syntax.
seed, draws = initial_state_stream(model, run_seed(experiment) if experiment is not None else 0, "DifferentialEquations.jl")
mc = build_model_context(model, draws=draws)
# Each state variable's noise amplitude: its own, else the integration noise's on the states it targets; a bare model carries its own alone.
sigmas = noise_sigmas(model, experiment.integration.noise if experiment is not None else None)
solve = julia_solve(any(sigmas.values()), experiment.integration if experiment is not None else None, dt)
%>
% if draws:
using Random
rng = MersenneTwister(${seed})
% endif
% if solve['stochastic']:
<%include file="/tvbo-julia-SDEProblem.jl.mako" args="model=model, mc=mc, duration=duration, sigmas=sigmas, transient_time=context.get('transient_time', 0.0)" />
% else:
<%include file="/tvbo-julia-model.jl.mako" args="mc=mc" />
<%include file="/tvbo-julia-ODEProblem.jl.mako" args="mc=mc, duration=duration, transient_time=context.get('transient_time', 0.0), package=solve['package']" />
% endif

# Solve
sol = solve(prob, ${solve['solver']}(); ${solve['kwargs']})
<%include file="/tvbo-julia-recorded.jl.mako" args="variables=list(model.state_variables), modes=model.number_of_modes or 1" />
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

