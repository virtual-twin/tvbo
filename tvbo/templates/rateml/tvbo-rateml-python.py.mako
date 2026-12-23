## -*- coding: utf-8 -*-
##
## RateML-style Python/Numba Model Template
## =========================================
##
## Generates TVB-compatible Python model with Numba gufunc for performance.
## Uses TVBO SimulationExperiment/Dynamics metadata directly.
##
<%doc>
Context Variables:
- model: Dynamics instance (required)
- experiment: SimulationExperiment (optional, for coupling info)

Output:
- TVB-compatible Model class with Numba-accelerated dfun
</%doc>
<%
from tvbo.templates.base.utils import coupling_array_rows, docstring_text, get_coupling_terms, get_func_name
from tvbo.utils import network_couplings
from tvbo.templates.rateml.utils import (
    python_code, right_sides, has_boundaries,
    get_domain_str, get_boundary_str, get_range_str
)

# Model name: the one sanitized identifier, plus RateML's 'T' suffix.
model_name = get_func_name(model) + 'T'

# State variables
state_vars = list(model.state_variables.items())
n_states = len(state_vars)

# Parameters (constants in RateML terminology)
params = list(model.parameters.items()) if model.parameters else []

# Derived variables
derived_vars = list(model.in_dependency_order('derived_variables').items()) if model.derived_variables else []

# Only the global inputs read the coupling array; a local one is bound to 0, as elsewhere.
_all_ct, _global_ct, _local_ct = get_coupling_terms(model)
coupling_terms = _global_ct or (_all_ct or ['c_glob'])
coupling_rows = coupling_array_rows(model, next(iter(network_couplings(getattr(context.get('experiment', None), 'network', None)).values()), None))
extra_local_terms = [ct for ct in _local_ct if ct != 'local_coupling']

right_side = right_sides(model)

# Check for state variable boundaries
svboundaries = has_boundaries(model)

# Variables of interest (exposures)
exposures = [name for name, sv in state_vars if getattr(sv, 'record', True)]
%>
from tvb.simulator.models.base import Model, ModelNumbaDfun
import numpy
from numpy import *
from numba import guvectorize, float64
from tvb.basic.neotraits.api import NArray, Final, List, Range


class ${model_name}(ModelNumbaDfun):
    """
    ${model.name} model generated from TVBO specification.

    ${docstring_text(model.description or '')}
    """

    % for p_name, param in params:
    ${p_name} = NArray(
        label=":math:`${p_name}`",
        default=numpy.array([${param.value if param.value is not None else 1.0}]),
        % if get_range_str(param):
        domain=Range(${get_range_str(param)}),
        % endif
        doc="""${docstring_text((param.description or param.definition or '')[:100])}"""
    )
    % endfor

    state_variable_range = Final(
        label="State Variable ranges [lo, hi]",
        default={
            % for sv_name, sv in state_vars:
            "${sv_name}": numpy.array([${get_domain_str(sv)}])${',' if not loop.last else ''}
            % endfor
        },
        doc="""state variables"""
    )

    % if svboundaries:
    state_variable_boundaries = Final(
        label="State Variable boundaries [lo, hi]",
        default={
            % for sv_name, sv in state_vars:
            % if get_boundary_str(sv):
            "${sv_name}": numpy.array([${get_boundary_str(sv)}])${',' if not loop.last else ''}
            % endif
            % endfor
        },
    )
    % endif

    variables_of_interest = List(
        of=str,
        label="Variables or quantities available to Monitors",
        choices=(${', '.join(f"'{e}'" for e in exposures)}),
        default=(${', '.join(f"'{e}'" for e in exposures)}),
        doc="Variables to monitor"
    )

    state_variables = [${', '.join(f"'{name}'" for name, _ in state_vars)}]

    _nvar = ${n_states}
    cvar = numpy.array([${', '.join(str(i) for i in range(n_states))}], dtype=numpy.int32)

    def dfun(self, vw, c, local_coupling=0.0):
        vw_ = vw.reshape(vw.shape[:-1]).T
        c_ = c.reshape(c.shape[:-1]).T
        deriv = _numba_dfun_${model_name}(vw_, c_, \
% for p_name, _ in params:
self.${p_name}, \
% endfor
local_coupling)

        return deriv.T[..., numpy.newaxis]


## Numba signature: (n) for state, (m) for coupling, then scalar params, output (n)
@guvectorize([(float64[:], float64[:], \
% for _ in range(len(params) + 1):
float64, \
% endfor
float64[:])], '(n),(m)' + ',()'*${len(params) + 1} + '->(n)', nopython=True)
def _numba_dfun_${model_name}(vw, coupling, \
% for p_name, _ in params:
${p_name}, \
% endfor
local_coupling, dx):
    "Gufunc for ${model_name} model equations."

    # Long-range coupling
    % for ct in coupling_terms:
    ${ct} = ${f'coupling[{coupling_rows[ct]}]' if ct in coupling_rows else '0.0'}
    % endfor
% for ct in extra_local_terms:
    ${ct} = 0.0
% endfor

    # Unpack state variables
    % for i, (sv_name, sv) in enumerate(state_vars):
    ${sv_name} = vw[${i}]
    % endfor

    % if derived_vars:
    # Derived variables
    % for dv_name, dv in derived_vars:
    ${dv_name} = ${python_code(right_side[dv_name])}
    % endfor
    % endif

    # Time derivatives
    % for i, (sv_name, sv) in enumerate(state_vars):
    dx[${i}] = ${python_code(right_side[sv_name])}
    % endfor
