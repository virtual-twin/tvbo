// -*- coding: utf-8 -*-
//
// RateML-style CUDA Kernel Template
// ==================================
//
// Generates GPU-accelerated simulation kernel from TVBO specification.
// Compatible with TVB's CUDA simulation framework.
//
<%doc>
Context Variables:
- model: Dynamics instance (required)
- experiment: SimulationExperiment (optional)
- swept_params: list of parameter names to sweep (optional, defaults to global_speed, global_coupling)

Output:
- CUDA kernel for parallel brain network simulation
</%doc>
<%
from tvbo.specify.elaboration.starts import baked_opening
from tvbo.specify.elaboration.nodes import declared_node_count
from tvbo.specify.elaboration.values import run_seed
from tvbo.specify.elaboration.coupling import get_coupling_terms
from tvbo.specify.records import get_func_name
from tvbo.specify.elaboration.coupling import accumulated_states
from tvbo.generate.backends.rateml.utils import cuda_code, get_boundary_str, right_sides
from tvbo.specify.elaboration.connections import network_couplings

# Model name: the one sanitized identifier.
model_name = get_func_name(model)

# State variables, every node opening on the run's draw.
state_vars = list(model.state_variables.items())
n_states = len(state_vars)
_experiment = context.get('experiment', None)
seed = run_seed(_experiment)
opening = baked_opening(model, seed, "rateml-cuda", declared_node_count(getattr(_experiment, 'network', None)))

# Parameters (constants)
params = list(model.parameters.items()) if model.parameters else []

# Derived parameters (computed from other params)
derived_params = list(model.in_dependency_order('derived_parameters').items()) if model.derived_parameters else []

# Derived variables (intermediate calculations)
derived_vars = list(model.in_dependency_order('derived_variables').items()) if model.derived_variables else []

# All inputs are declared and zeroed; those a coupling feeds accumulate its transmitted state from the connectome.
_all_ct, _global_ct, _local_ct = get_coupling_terms(model)
coupling_terms = _all_ct or ['c_glob']
accumulated = accumulated_states(model, network_couplings(getattr(_experiment, 'network', None)))

right_side = right_sides(model)

# Swept parameters (for parameter space exploration)
if 'swept_params' not in context.keys():
    swept_params = ['global_speed', 'global_coupling']

# Each driven state variable's noise amplitude, by the reader every backend shares.
sigmas = _experiment.noise_driven if _experiment is not None else {}
noisepresent = bool(sigmas)

# Variables of interest (exposures)
exposures = [(name, sv) for name, sv in state_vars if getattr(sv, 'record', True)]
%>
#include <stdio.h>
#define PI_2 (2 * M_PI_F)
#define PI M_PI_F
#define INF INFINITY

// Buffer length defaults to the argument to the integrate kernel
#ifndef NH
#define NH nh
#endif

#ifndef WARP_SIZE
#define WARP_SIZE 32
#endif

#include <curand_kernel.h>
#include <curand.h>
#include <stdbool.h>

// State variable boundary wrapping functions
% for sv_name, sv in state_vars:
% if get_boundary_str(sv):
__device__ float wrap_it_${sv_name}(float ${sv_name})
{
    float ${sv_name}dim[] = {${get_boundary_str(sv)}};
    if (${sv_name} < ${sv_name}dim[0]) ${sv_name} = ${sv_name}dim[0];
    else if (${sv_name} > ${sv_name}dim[1]) ${sv_name} = ${sv_name}dim[1];
    return ${sv_name};
}
% endif
% endfor

extern "C" __global__ void ${model_name}(
    // Config
    unsigned int i_step, unsigned int n_node, unsigned int nh, unsigned int n_step, unsigned int n_work_items,
    float dt, float * __restrict__ weights, float * __restrict__ lengths,
    float * __restrict__ params_pwi,  // per work item swept params
    // State
    float * __restrict__ state_pwi,
    // Outputs
    float * __restrict__ tavg_pwi
)
{
    // Work id & size
    const unsigned int id = (blockIdx.x * blockDim.x) + threadIdx.x;
    const unsigned int size = n_work_items;

#define params(i_par) (params_pwi[(size * (i_par)) + id])
#define state(time, i_node) (state_pwi[((time) * ${n_states} * n_node + (i_node))*size + id])
#define tavg(i_node) (tavg_pwi[((i_node) * size) + id])

    // Only process valid work items
    if (id >= size) return;

    // Unpack swept parameters
    % for i, sp in enumerate(swept_params):
    const float ${sp} = params(${i});
    % endfor

    // Model constants (parameters)
    % for p_name, param in params:
    const float ${p_name} = ${param.value if param.value is not None else 1.0}f;
    % endfor

    // Derived parameters
    const float rec_speed_dt = 1.0f / global_speed / dt;
    % for dp_name, dp in derived_params:
    const float ${dp_name} = ${cuda_code(right_side[dp_name])};
    % endfor

    % if noisepresent:
    // The run's seed, one subsequence per work item, skipped past the draws of every earlier launch (at most two per state per node per step).
    curandState crndst;
    curand_init(${seed}ULL, id, 2ULL * i_step * n_node * ${n_states}, &crndst);
    const float sqrt_dt = sqrtf(dt);
    % endif

    // State variable declarations
    % for sv_name, sv in state_vars:
    float ${sv_name} = ${opening[sv_name]}f;
    % endfor

    // Derivative declarations
    % for sv_name, sv in state_vars:
    float d${sv_name} = 0.0f;
    % endfor

    // Derived variable declarations
    % for dv_name, dv in derived_vars:
    float ${dv_name} = 0.0f;
    % endfor

    // Coupling variable declarations
    % for ct in coupling_terms:
    float ${ct} = 0.0f;
    % endfor

    unsigned int dij_i = 0;
    float dij = 0.0f;
    float wij = 0.0f;

    // Seed the ring from the opening — the time loop reads it back at t == i_step.
    for (unsigned int i_node = 0; i_node < n_node; i_node++)
    {
        tavg(i_node) = 0.0f;
        if (i_step == 0) {
            % for i, (sv_name, sv) in enumerate(state_vars):
            state(i_step, i_node + ${i} * n_node) = ${sv_name};
            % endfor
        }
    }

    // Time loop
    for (unsigned int t = i_step; t < (i_step + n_step); t++)
    {
        // Node loop
        for (int i_node = 0; i_node < n_node; i_node++)
        {
            // Reset coupling
            % for ct in coupling_terms:
            ${ct} = 0.0f;
            % endfor

            // Initialize tavg at start of integration window
            if (t == i_step) {
                % for i, (sv_name, sv) in enumerate(state_vars):
                tavg(i_node + ${i} * n_node) = 0;
                % endfor
            }

            // Load current state
            % for i, (sv_name, sv) in enumerate(state_vars):
            ${sv_name} = state((t) % nh, i_node + ${i} * n_node);
            % endfor

            // Coupling computation
            unsigned int i_n = i_node * n_node;
            for (unsigned int j_node = 0; j_node < n_node; j_node++)
            {
                float wij = weights[i_n + j_node];
                if (wij == 0.0f)
                    continue;

                // Get delay
                dij = lengths[i_n + j_node] * rec_speed_dt;
                dij = dij + 0.5f;
                dij_i = (int)dij;

                // Get delayed state from source node
                % for i, (sv_name, sv) in enumerate(state_vars):
                % if sv_name in accumulated.values():
                float ${sv_name}_j = state(((t - dij_i + nh) % nh), j_node + ${i} * n_node);
                % endif
                % endfor

                // Accumulate coupling (linear coupling: c_pop0 += wij * S_j)
                % for ct, sv_name in accumulated.items():
                ${ct} += wij * global_coupling * ${sv_name}_j;
                % endfor
            }

            // Compute derived variables
            % for dv_name, dv in derived_vars:
            ${dv_name} = ${cuda_code(right_side[dv_name])};
            % endfor

            // Compute derivatives (forward Euler)
            % for i, (sv_name, sv) in enumerate(state_vars):
            d${sv_name} = dt * (${cuda_code(right_side[sv_name])});
            % endfor

            // Update state: the Euler step, plus sigma * sqrt(dt) * N(0, 1) where the state declares noise.
            % for sv_name, sv in state_vars:
            % if sv_name in sigmas:
            ${sv_name} += ${sigmas[sv_name]}f * sqrt_dt * curand_normal(&crndst) + d${sv_name};
            % else:
            ${sv_name} += d${sv_name};
            % endif
            % endfor

            // Apply boundaries
            % for sv_name, sv in state_vars:
            % if get_boundary_str(sv):
            ${sv_name} = wrap_it_${sv_name}(${sv_name});
            % endif
            % endfor

            // Store updated state
            % for i, (sv_name, sv) in enumerate(state_vars):
            state((t + 1) % nh, i_node + ${i} * n_node) = ${sv_name};
            % endfor

            // Accumulate observable (time average)
            % for i, (sv_name, sv) in enumerate(exposures):
            tavg(i_node + ${i} * n_node) += ${sv_name} / n_step;
            % endfor

            __syncthreads();
        } // for i_node
    } // for t

#undef params
#undef state
#undef tavg
} // kernel ${model_name}
<%
# Check for BOLD observation and find its hemodynamic model among the network's dynamics
bold_obs = None
bold_model = None
if 'experiment' in context.keys() and experiment:
    obs = getattr(experiment, 'observations', None)
    if obs:
        for obs_name, obs_val in obs.items():
            modality = getattr(obs_val, 'imaging_modality', None)
            if modality and str(modality) == 'BOLD':
                bold_obs = obs_val
                break
    # `experiment.dynamics` is the ONE model this kernel integrates, not a library.
    dyn_dict = getattr(getattr(experiment, 'network', None), 'dynamics', None) or {}
    if hasattr(dyn_dict, 'items'):
        for dyn_name, dyn in dyn_dict.items():
            if 'balloon' in dyn_name.lower() or 'bold' in dyn_name.lower() or 'windkessel' in dyn_name.lower():
                bold_model = dyn
                break
%>
% if bold_model:
<%
# Extract from dynamics metadata - use names exactly as defined
bold_params = dict(bold_model.parameters.items()) if bold_model.parameters else {}
bold_states = list(bold_model.state_variables.items()) if bold_model.state_variables else []
bold_derived_params = dict(bold_model.in_dependency_order('derived_parameters').items()) if bold_model.derived_parameters else {}
bold_derived_vars = list(bold_model.in_dependency_order('derived_variables').items()) if bold_model.derived_variables else []

bold_right_side = right_sides(bold_model)

def get_bold_param_val(name, default):
    p = bold_params.get(name)
    if p is None:
        return default
    return p.value if hasattr(p, 'value') and p.value is not None else default
%>

// BOLD Hemodynamic Model (${bold_model.name})
// Generated from experiment.dynamics metadata

// Parameters (names exactly as defined in YAML)
% for pname, param in bold_params.items():
<% pval = get_bold_param_val(pname, 1.0) %>\
#define ${pname} ${pval}f
% endfor

// Derived constants
% for dp_name, dp in bold_derived_params.items():
#define ${dp_name} (${cuda_code(bold_right_side[dp_name])})
% endfor

extern "C" __global__ void bold_update(int n_node, float dt,
            // bold_state.shape = (${len(bold_states)}, n_nodes, n_threads)
            float * __restrict__ bold_state,
            // neural_state.shape = (n_nodes, n_threads)
            float * __restrict__ neural_state,
            // out.shape = (n_nodes, n_threads)
            float * __restrict__ out)
{
    const unsigned int it = (blockIdx.x * blockDim.x) + threadIdx.x;
    const unsigned int nt = blockDim.x * blockDim.y * gridDim.x * gridDim.y;

    int var_stride = n_node * nt;
    for (int i_node=0; i_node < n_node; i_node++)
    {
        float *node_bold = bold_state + i_node * nt + it;

        // Load BOLD state variables
        % for i, (sv_name, sv) in enumerate(bold_states):
        float ${sv_name} = node_bold[${i} * var_stride];
        % endfor

        // Neural input (from dynamics model)
        float x = neural_state[i_node * nt + it];

        // Compute derivatives
        % for sv_name, sv in bold_states:
        float d${sv_name} = ${cuda_code(bold_right_side[sv_name])};
        % endfor

        // Integrate with forward Euler
        % for sv_name, sv in bold_states:
        ${sv_name} += dt * d${sv_name};
        % endfor

        // Store updated BOLD state
        % for i, (sv_name, sv) in enumerate(bold_states):
        node_bold[${i} * var_stride] = ${sv_name};
        % endfor

        // Compute BOLD signal output
        % for dv_name, dv in bold_derived_vars:
        out[i_node * nt + it] = ${cuda_code(bold_right_side[dv_name])};
        % endfor
    } // i_node
} // kernel bold_update
% endif
