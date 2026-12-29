## -*- coding: utf-8 -*-
## SDEProblem setup (additive diagonal noise). ``mc`` = build_model_context(model); ``sigmas`` maps each state variable to its noise standard deviation, in model order.
<%page args="model, mc, duration, sigmas, transient_time=0.0"/>
using StochasticDiffEq
<%include file="/tvbo-julia-model.jl.mako" args="mc=mc" />

# Initial conditions (flat state vector)
u0 = [
    % for val in mc['u0']:
        ${val},
    % endfor
    ]

# Define time span
tspan = (${-transient_time or 0.0}, ${duration})

# Per-state noise standard deviation (diagonal diffusion)
sigma_vec = [
    % for name, sigma in sigmas.items():
    ${sigma}, # ${name}
    % endfor
]

# Drift and diffusion
f! = ${model.name}!
function g!(du, u, p, t)
    @inbounds for i in eachindex(u)
        du[i] = sigma_vec[i]
    end
    return nothing
end

prob = SDEProblem(f!, g!, u0, tspan, p)
