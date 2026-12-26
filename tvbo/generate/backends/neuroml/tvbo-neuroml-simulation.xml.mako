## -*- coding: utf-8 -*-
<%doc>
TVBO → LEMS Simulation Template
=================================
Renders a LEMS document containing only the Simulation block.
Optionally includes a network file via <Include file="..."/>.

Inject network_file=None or a filename string from NeuroMLAdapter.render_simulation().
All other template variables from tvbo.generate.backends.neuroml.adapter.build_lems_context().
</%doc>
<Lems>

  <Include file="Simulation.xml"/>

% if network_file:
  <Include file="${network_file}"/>
% endif

  <Target component="${sim_id}"/>

  <!-- ════════════════════════════════════════════════════════════════
       Simulation
       length=${length}${time_scale}   step=${dt}${time_scale}
       ════════════════════════════════════════════════════════════════ -->
  <Simulation id="${sim_id}" length="${length}${time_scale}" step="${dt}${time_scale}" target="net">

    <OutputFile id="of1" fileName="results/${dyn_id}.dat">
% for sv_name in svs:
      <OutputColumn id="${sv_name}_0" quantity="pop0[0]/${sv_name}"/>
% endfor
    </OutputFile>

  </Simulation>

</Lems>
