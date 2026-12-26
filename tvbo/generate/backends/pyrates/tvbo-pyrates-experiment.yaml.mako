## -*- coding: utf-8 -*-
##
## PyRates Experiment Template (Complete Runnable YAML)
## =====================================================
## Combines Model (OperatorTemplate) + Network (Node/Circuit) into a
## complete, self-contained PyRates YAML file ready for simulation.
##
## This is the template to use when exporting for actual PyRates execution.
##
<%namespace name="pyrates_model" file="tvbo-pyrates-model.yaml.mako"/>
<%
import numpy as np

from tvbo.generate.backends.pyrates.circuit import circuit_label, joined, network_operator, node_values
from tvbo.specify.elaboration.connections import network_couplings

# Can be used with either:
# - A single Dynamics model (creates single-node experiment)
# - A Network object (creates multi-node experiment)

# Check what we received
if 'network' in context.keys() and context['network'] is not None:
    network = context['network']
    is_network = True
else:
    model = context.get('model')
    is_network = False

def get_node_labels(network, n_nodes):
    """Get node labels from Network."""
    if hasattr(network, 'node_labels') and network.node_labels:
        return list(network.node_labels)
    elif hasattr(network, 'region_labels') and network.region_labels:
        return list(network.region_labels)
    else:
        return [f"node_{i}" for i in range(n_nodes)]

# Collect all operators (dynamics models) and nodes
operators = {}  # op_name -> Dynamics model (not dict anymore)
models = {}  # model name -> the model
nodes = {}
own_values = {}  # node label -> what the node states over its model's operator (`node_values`)
edge_list = []
channels = {}  # model name -> the variables its nodes send and those they receive on (`joined`)


def add_operator(model_name, dyn):
    """Declare the operator of the nodes running *dyn*, and the variables their edges join."""
    if model_name not in channels:
        models[model_name] = dyn
        operators[f"{model_name}_op"], channels[model_name] = network_operator(dyn, network)


def add_edge(src, tgt, weight, delay):
    """Join two nodes by the variables of their models."""
    bare = ({0: "x"}, {0: "x"})
    for sent, received in joined(channels.get(nodes[src], bare)[0], channels.get(nodes[tgt], bare)[1]):
        edge_list.append({'src': src, 'tgt': tgt, 'src_op': f"{nodes[src]}_op", 'tgt_op': f"{nodes[tgt]}_op", 'src_var': sent, 'tgt_var': received, 'weight': weight, 'delay': delay})


def add_matrix_edges(labels, weights, delays):
    """Join the nodes *labels* names as the weight and delay matrices state."""
    for i, j in np.argwhere(np.asarray(weights) != 0):
        add_edge(labels[j], labels[i], float(weights[i, j]), 0.0 if delays is None else float(delays[i, j]))


if is_network:
    circuit_name = circuit_label(getattr(network, 'label', None) or getattr(network, 'name', None) or "tvbo_circuit")

    # Check if network has schema-based nodes with individual dynamics
    dynamics_library = context.get('dynamics') or {}

    # Get default dynamics (first in library) for nodes without explicit dynamics
    default_dyn = None
    if dynamics_library:
        default_dyn = next(iter(dynamics_library.values()))

    if hasattr(network, 'nodes') and network.nodes:
        # Schema-based Network with nodes list
        for node in network.nodes:
            node_id = node.id
            node_label = getattr(node, 'label', None) or f"node_{node_id}"
            safe_label = circuit_label(node_label)

            # Get dynamics for this node
            dyn = None
            if hasattr(node, 'dynamics') and node.dynamics:
                if isinstance(node.dynamics, str):
                    # Reference to dynamics library
                    dyn = dynamics_library.get(node.dynamics)
                else:
                    # Inline dynamics object
                    dyn = node.dynamics

            # Fall back to default dynamics if none specified
            if dyn is None:
                dyn = default_dyn

            if dyn:
                model_name = getattr(dyn, 'name', None) or f"model_{node_id}"
                add_operator(model_name, dyn)
                nodes[safe_label] = model_name
            else:
                nodes[safe_label] = "node"

        for model_name, dyn in models.items():
            running = [label for label in nodes if nodes[label] == model_name]
            stated = dict(zip(nodes, node_values(dyn, network, seed, len(running))))
            own_values.update({label: stated[label] for label in running if stated[label]})

        def get_edge_param(edge, name, default=0.0):
            """Edge weight/delay/distance as a float, via the shared reader."""
            from tvbo.specify.elaboration.connections import edge_param
            val = edge_param(edge, name)
            return float(val) if val is not None else default

        # Collect edges from network.edges, or from its matrices where it places none
        if edges and weights is not None:
            add_matrix_edges(list(nodes), weights, delays)
        elif edges and getattr(network, 'edges', None):
            placed = [edge for edge in network.edges if edge.source is not None and edge.target is not None]
            listed = {(edge.source, edge.target) for edge in placed}
            coupled = bool(network_couplings(network))
            row = {node.id: k for k, node in enumerate(network.nodes)}
            labels = list(nodes)
            for edge in placed:
                source, target = row[edge.source], row[edge.target]
                delay = 0.0 if delays is None else float(delays[target, source])
                weight = get_edge_param(edge, 'weight', 1.0)
                add_edge(labels[source], labels[target], weight, delay)
                if coupled and not edge.directed and (edge.target, edge.source) not in listed:
                    add_edge(labels[target], labels[source], weight, delay)

    # Check if network has a .graph attribute (NetworkX graph-based) - DEPRECATED
    elif hasattr(network, 'graph') and network.graph is not None:
        # NetworkX-based network (deprecated _Network style)
        for node_id in network.graph.nodes:
            node_data = network.graph.nodes[node_id]
            if 'model' in node_data:
                m = node_data['model']
                model_name = m.name or f"model_{node_id}"
                add_operator(model_name, m)
                nodes[node_id] = model_name

        # Collect edges from graph
        for edge in (network.graph.edges(data=True) if edges else ()):
            if len(edge) == 3:
                src, tgt, data = edge
            else:
                src, tgt, key, data = edge

            add_edge(src, tgt, data.get('weight', 1.0), data.get('delay', 0.0))
    else:
        # Base Network/Connectome class (datamodel-based)
        # Get model from context or use a default operator name
        base_model = context.get('model')
        stored = network.matrix("weight", format="dense") if weights is None and hasattr(network, 'matrix') else weights
        n_nodes = getattr(network, 'number_of_nodes', None) or getattr(network, 'number_of_regions', 1)
        if stored is not None:
            n_nodes = stored.shape[0]
        node_labels = get_node_labels(network, n_nodes)

        if base_model:
            model_name = base_model.name or "tvbo_model"
            add_operator(model_name, base_model)
        else:
            model_name = "node"

        # Create nodes
        for i, label in enumerate(node_labels):
            safe_label = circuit_label(label)
            nodes[safe_label] = model_name

        if edges and weights is not None:
            add_matrix_edges(list(nodes), weights, delays)
else:
    # Single model case
    name = model.name or "tvbo_model"
    op_name = f"{name}_op"
    circuit_name = f"{name}_circuit"
    operators[op_name] = model  # Store the model
    nodes['p'] = name
%>\
${"%" + "YAML 1.2"}
---
# PyRates Experiment Template
# Generated from TVBO ${"Network" if is_network else "Dynamics"}
# This file is self-contained and ready for PyRates simulation.

#############################################
# OPERATORS (Model Dynamics)
#############################################
% for op_name, dyn_model in operators.items():

${pyrates_model.render_operator(dyn_model, op_name, fortran=fortran, seed=seed, instances=list(nodes.values()).count(op_name.removesuffix("_op")))}
% endfor

#############################################
# NODES (Network Topology)
#############################################
<%
# Get unique model names to avoid duplicate NodeTemplate definitions
unique_models = set(nodes.values())
# A label may hold a dot, which PyRates reads as a path to a template, so the template of a node with values of its own is numbered.
templates = {label: f"{name}_op_{row}" if label in own_values else name for row, (label, name) in enumerate(nodes.items())}
%>
% if is_network:
% for model_name in sorted(unique_models):

${model_name}:
  base: NodeTemplate
  operators:
    - ${model_name}_op
% endfor
% for label, values in own_values.items():

${templates[label]}:
  base: NodeTemplate
  operators:
    ${nodes[label]}_op: {${", ".join(f"{name}: {value}" for name, value in values.items())}}
% endfor
% else:

${name}:
  base: NodeTemplate
  operators:
    - ${op_name}
% endif

#############################################
# CIRCUIT (Complete Network)
#############################################

${circuit_name}:
  base: CircuitTemplate
  nodes:
% for node_id, model_name in nodes.items():
    ${node_id}: ${templates[node_id]}
% endfor
% if edge_list:
  edges:
% for e in edge_list:
    - [${e['src']}/${e['src_op']}/${e['src_var']}, ${e['tgt']}/${e['tgt_op']}/${e['tgt_var']}, null, {weight: ${e['weight']}, delay: ${e['delay']}}]
% endfor
% endif
