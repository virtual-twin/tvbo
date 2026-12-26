${"%" + "YAML 1.2"}
---
# Written by tvbo: a complete PyRates circuit.
% for operator in operators:

${operator["op_name"]}:
  base: OperatorTemplate
  description: "${operator["description"]}"
  equations:
% for equation in operator["equations"]:
    - "${equation}"
% endfor
  variables:
% for name, value in operator["variables"].items():
    ${name}: ${value}
% endfor

${operator["op_name"].removesuffix("_op")}:
  base: NodeTemplate
  operators:
    - ${operator["op_name"]}
% endfor
<%
    # A label may hold a dot, which PyRates reads as a path to a template, so the template of a node with values of its own is numbered.
    templates = [f"{node['model']}_op_{row}" if node["values"] else node["model"] for row, node in enumerate(nodes)]
%>\
% for node, template in zip(nodes, templates):
% if node["values"]:

${template}:
  base: NodeTemplate
  operators:
    ${node["op"]}: {${", ".join(f"{name}: {value}" for name, value in node["values"].items())}}
% endif
% endfor

${circuit}:
  base: CircuitTemplate
  nodes:
% for node, template in zip(nodes, templates):
    ${node["label"]}: ${template}
% endfor
% if joins:
  edges:
% for source, target, weight, delay in joins:
    - [${source}, ${target}, null, {weight: ${weight}, delay: ${delay}}]
% endfor
% endif
