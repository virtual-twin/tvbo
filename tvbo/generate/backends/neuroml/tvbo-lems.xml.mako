## -*- coding: utf-8 -*-
<%doc>
A LEMS file: any of the target, the files it includes, its component types and components, its network and its simulation, each left out where the caller passes none.
</%doc>\
<%! import re %>\
<%page args="target=None, includes=(), blocks=(), simulation=None"/>\
<Lems>
% if target:
  <Target component="${target}"/>

% endif
% for name in includes:
  <Include file="${name}"/>
% endfor
% for block in blocks:

${block}
% endfor
% if simulation:

  <Simulation id="${simulation.id}" length="${simulation.clock.length}${simulation.clock.unit}" step="${simulation.clock.step}${simulation.clock.unit}" target="${simulation.target}"${f' seed="{simulation.seed}"' if simulation.seed else ""}>
% for number, (name, quantities) in enumerate(simulation.outputs.items()):
    <OutputFile id="of${number}" fileName="results/${name}">
% for quantity in quantities:
      <OutputColumn id="${re.sub(r'\W+', '_', quantity)}" quantity="${quantity}"/>
% endfor
    </OutputFile>
% endfor
  </Simulation>
% endif
</Lems>
