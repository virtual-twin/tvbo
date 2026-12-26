"""What each node of a network states for itself: its model, its parameter values and its opening state."""

from __future__ import annotations

from collections import OrderedDict
from typing import Any

import numpy as np

from tvbo.specify.elaboration.connections import dense_matrix
from tvbo.specify.elaboration.values import initial_value, is_array_valued
from tvbo.specify.records import keyed_items


def node_dynamics_name(node, default_dyn_name):
    """The ``Dynamics`` name a node runs.

    ``Node.dynamics`` is a name-reference slot, so it may arrive as a bare name or as a resolved ``Dynamics``; a node that declares none falls back to *default_dyn_name* — the experiment's top-level dynamics. One rule, shared by every backend, so they cannot disagree about which model a node runs.
    """
    node_dyn = getattr(node, "dynamics", None)
    if not node_dyn:
        return default_dyn_name
    return getattr(node_dyn, "name", None) or str(node_dyn)


def group_nodes_by_dynamics(nodes, default_dyn_name):
    """Group nodes by their ``Dynamics`` name, preserving first-encounter order."""
    from collections import OrderedDict

    groups = OrderedDict()
    for node in nodes:
        groups.setdefault(node_dynamics_name(node, default_dyn_name), []).append(node)
    return groups


def get_node_state_overrides(
    network: Any, n_nodes: int, state_names: list[str], default_initial_state: list[float]
) -> dict[str, list[float]]:
    """Scan network.nodes for per-node initial state overrides.

    When nodes define ``state: {theta: {value: 0.8}}`` in the YAML, build per-node arrays for state variables that differ across nodes. Entry ``k`` is the ``k``-th declared node's, the connectome matrices' row order (`Network.node_index_map`), whatever ``id`` the node carries.

    Args:
        network: Network object with .nodes list
        n_nodes: number of nodes
        state_names: ordered list of state variable names
        default_initial_state: default initial value per state variable

    Returns:
        dict of sv_name -> list of per-node values (length n_nodes)
    """
    if not network or not getattr(network, "nodes", None):
        return {}

    nodes = list(network.nodes) if not isinstance(network.nodes, list) else network.nodes
    if len(nodes) != n_nodes:
        return {}

    overrides = {}
    for i, sv_name in enumerate(state_names):
        default = default_initial_state[i]
        arr = [default] * n_nodes
        has_override = False
        for row, node in enumerate(nodes):
            node_state = getattr(node, "state", None)
            if node_state and sv_name in node_state:
                sv_obj = node_state[sv_name]
                val = float(sv_obj.value) if hasattr(sv_obj, "value") else float(sv_obj)
                arr[row] = val
                has_override = True
        if has_override:
            overrides[sv_name] = arr

    return overrides


def get_node_param_overrides(network: Any, n_nodes: int, dyn_param_defaults: dict[str, float]) -> dict[str, list[float]]:
    """Scan network.nodes for per-node parameter overrides.

    When nodes define parameters that differ from the dynamics defaults, build per-node arrays. Only parameters that differ on at least one node are returned. Entry ``k`` is the ``k``-th declared node's, the connectome matrices' row order (`Network.node_index_map`), whatever ``id`` the node carries. A parameter whose value is a vector (`is_array_valued`), such as the ``orientation`` `from_tvb` stores, holds no per-node scalar and is skipped.

    Args:
        network: Network object with .nodes list
        n_nodes: number of nodes
        dyn_param_defaults: dict of param_name -> scalar default from dynamics

    Returns:
        dict of param_name -> list of per-node values (length n_nodes)
    """
    if not network or not getattr(network, "nodes", None):
        return {}

    nodes = list(network.nodes) if not isinstance(network.nodes, list) else network.nodes
    if len(nodes) != n_nodes:
        return {}

    # Collect per-node values for every scalar parameter defined on any node
    node_params = {}  # param_name -> {row: value}
    for row, node in enumerate(nodes):
        if not getattr(node, "parameters", None):
            continue
        params = node.parameters
        if hasattr(params, "values"):
            params = params.values()
        for p in params:
            if p.value is not None and not is_array_valued(p.value):
                node_params.setdefault(str(p.name), {})[row] = float(p.value)

    # Build per-node arrays using dynamics defaults as base
    overrides = {}
    for pname, node_vals in node_params.items():
        base = dyn_param_defaults.get(pname, 1.0)
        arr = [base] * n_nodes
        for row, val in node_vals.items():
            arr[row] = val
        # Only include if at least one node differs from default
        if any(v != base for v in arr):
            overrides[pname] = arr

    return overrides


def declared_node_count(network) -> int:
    """How many nodes a network declares, whichever of the equivalent forms declared them.

    A matrix-only or parcellation-only connectome must not read as a single node, so every form `to_yaml_with_network` accepts is consulted: an explicit count, explicit node objects, edges, a data file, a parcellation, or a weight matrix with more than one entry. A network declaring none of them, or no network at all, is one node.
    """
    if network is None:
        return 1
    count = int(getattr(network, "number_of_nodes", None) or getattr(network, "number_of_regions", None) or 0)
    if count > 1:
        return count
    nodes = getattr(network, "nodes", None) or []
    if len(nodes) > 1:
        return len(nodes)
    if getattr(network, "edges", None) or getattr(network, "data_file", None) or getattr(network, "parcellation", None):
        return max(count, 2)
    weights = dense_matrix(network, "weight")
    if weights is not None and weights.size > 1:
        return int(weights.shape[0])
    return max(count, 1)


def node_parameter_arrays(network, dynamics) -> dict[str, np.ndarray]:
    """``{parameter: (n_nodes,) values}`` for each of *dynamics*' own parameters a declared node of *network* sets, one row per node in declaration order, the connectome matrices' order (`Network.node_index_map`); every other node keeps the dynamics' value. The values are the tvboptim backend's reader's (`get_node_param_overrides`), one per row."""
    from tvbo.specify.elaboration.nodes import get_node_param_overrides

    n_nodes = getattr(network, "number_of_nodes", None) or 0
    defaults = {name: float(p.value) for name, p in dynamics.parameters.items() if np.isscalar(p.value)}
    overrides = get_node_param_overrides(network, n_nodes, defaults) if n_nodes else {}
    return {name: np.asarray(values, dtype=float) for name, values in overrides.items() if name in defaults}


def node_initial_states(network, dynamics, states) -> np.ndarray:
    """*states*, an ``(n_state_variables, n_nodes)`` initial state of *dynamics* with one column per node of *network* in declaration order (`Network.node_index_map`), with each state a declared node sets for itself (``nodes: [{state: {x: {value: 2.0}}}]``) in that node's column. The values are the tvboptim backend's reader's (`get_node_state_overrides`), one per row; every entry no node declares is kept, so a sampled initial state survives."""
    from tvbo.specify.elaboration.nodes import get_node_state_overrides

    states = np.array(states, dtype=float)
    names = list(dynamics.state_variables)
    defaults = [initial_value(sv) for sv in dynamics.state_variables.values()]
    nodes = list(getattr(network, "nodes", None) or [])
    for name, values in get_node_state_overrides(network, states.shape[1], names, defaults).items():
        declared = [name in (getattr(node, "state", None) or {}) for node in nodes]
        row = names.index(name)
        states[row] = np.where(declared, np.asarray(values, dtype=float), states[row])
    return states


def dynamics_library(experiment) -> OrderedDict:
    """Every distinct Dynamics of *experiment* by name: its own model first, then each further entry of the network's dynamics library (a heterogeneous network), one per name."""
    model, network = getattr(experiment, "dynamics", None), getattr(experiment, "network", None)
    library = OrderedDict()
    if model:
        library[model.name] = model
    net_dynamics = getattr(network, "dynamics", None) if network else None
    if isinstance(net_dynamics, dict):
        for name, dyn in net_dynamics.items():
            if name not in library:
                library[name] = dyn
    return library


def node_declared_parameters(network) -> set[str]:
    """The names of the dynamics parameters any declared node of *network* sets to a value, the dynamics' own value included: each pins the parameter on that node."""
    nodes = getattr(network, "nodes", None) or []
    return {name for node in nodes for name, value in parse_node_parameters(node).items() if value is not None}


def nodes_stating_values(experiment) -> dict[str, list[str]]:
    """The nodes of *experiment*'s network that set a parameter or an initial state of their dynamics to another value than it has, by label, each with the names it sets."""
    from tvbo.specify.elaboration.nodes import node_dynamics_name

    models = dynamics_library(experiment)
    stating = {}
    for node in getattr(getattr(experiment, "network", None), "nodes", None) or []:
        model = models.get(node_dynamics_name(node, next(iter(models), None)))
        if model is None:
            continue
        own = {name: value for name, value in parse_node_parameters(node).items() if name in model.parameters}
        names = [name for name, value in own.items() if value is not None and value != model.parameters[name].value]
        for name, stated in (getattr(node, "state", None) or {}).items():
            if name in model.state_variables and stated.value != initial_value(model.state_variables[name]):
                names.append(name)
        if names:
            stating[str(node.label or node.id)] = names
    return stating


def parse_node_parameters(node) -> dict:
    """The value each parameter *node*, a node or an edge, states for itself, by name."""
    return {str(name): parameter.value for name, parameter in keyed_items(getattr(node, "parameters", None), "parameters")}
