# -*- coding: utf-8 -*-
<%doc>
The coupling classes of a tvboptim program, laid out from `coupling_classes` (`tvbo.generate.backends.tvboptim.couplings.coupling_class`).
</%doc>
<%namespace name="compact" file="tvbo-tvboptim-compact-coupling.py.mako"/>
% if has_delay:
${compact.render_compact_delayed_coupling()}
% endif
% for coupling in coupling_classes.values():

class ${coupling.name}(${coupling.base}):
    """${coupling.name} coupling function."""

    N_OUTPUT_STATES = ${coupling.n_output_states}
    % if coupling.uses_local:
    PRE_USES_LOCAL = True    # pre() reads target-local state (x_i/<state>_i); base class aligns local_states to the message axes
    % endif
    % if coupling.edge_params:
    EDGE_PARAMS = ${coupling.edge_params}    # graph-shaped (n_nodes, n_nodes) params; base class aligns them to the message axes
    % endif

    DEFAULT_PARAMS = Bunch(
        % for name, default in coupling.defaults.items():
        ${name}=${default},
        % endfor
    )

    def __init__(self, **kwargs):
        super().__init__(${', '.join([*coupling.init, '**kwargs'])})

    % if coupling.pre:
    def pre(self, incoming_states, local_states, params):
        ${function_body(*coupling.pre)}
    % endif

    def post(self, summed_inputs, local_states, params):
        ${function_body(*coupling.post)}

% endfor
<%def name="function_body(binds, value)" filter="trim">
% for name, bound in binds:
        ${name} = ${bound}
% endfor
        return ${value}
</%def>
