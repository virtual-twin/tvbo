"""Writes an experiment as a program that runs it on PyRates: its circuit as PyRates' own YAML and the models on its nodes, handed to `tvbo.run.runtimes.pyrates.simulate`."""

from __future__ import annotations

import numpy as np

from tvbo.generate.backends.base import BaseAdapter
from tvbo.generate.backends.pyrates.circuit import (
    PYRATES_REPL,
    circuit_label,
    circuit_yaml,
    coupling_reads,
    driven_input,
    joined,
    network_operator,
)
from tvbo.generate.printing.code import render_expression
from tvbo.specify.elaboration.connections import connections_delayed, dense_matrix
from tvbo.specify.elaboration.exploration import cell_values, swept_output
from tvbo.specify.elaboration.integration import declared_integration, integration_window
from tvbo.specify.elaboration.nodes import node_dynamics_name, node_parameter_arrays
from tvbo.specify.equations.dependencies import time_dependent_equations
from tvbo.specify.equations.expression import function_bodies, inline_functions, parse_eq
from tvbo.specify.methods.network.edges import _holds_tract
from tvbo.specify.records import as_list, keyed_items


def connection_delays(experiment):
    """The delay of each connection of *experiment*'s network as it is integrated (`SimulationExperiment.network_delays`), or ``None`` where no coupling it declares is delayed and for a network that states no delay and has no tract of positive length. A connection that states no delay beside others that do has none."""
    network = experiment.network
    if network is None or not connections_delayed(network):
        return None
    if not network.states_delays() and not _holds_tract(getattr(network, "lengths_matrix", None)):
        return None
    return np.nan_to_num(experiment.network_delays())


class PyRatesAdapter(BaseAdapter):
    """Writes a `SimulationExperiment` as a PyRates program."""

    DELAY_CARRIERS = ("delay", "length")
    """Explicit per-edge delays are used as they are; tract lengths are converted through `Network.calculate_delays`."""

    TEMPLATE = "tvbo-pyrates-experiment.py.mako"

    def prepare_context(self) -> dict:
        """What the program states beside the circuit: the window, the models of the nodes, what their connections join and the sweeps."""
        experiment = self.experiment
        placed = self._node_models()
        channels = [network_operator(model, experiment.network)[1] for model, _ in placed]
        joints = [
            (sending, receiving, f"{placed[sending][1]['op']}/{sent}", f"{placed[receiving][1]['op']}/{received}")
            for sending in range(len(placed))
            for receiving in range(len(placed))
            for sent, received in joined(channels[sending][0], channels[receiving][1])
        ]
        sweeps = {}
        for name, exploration in keyed_items(experiment.explorations, "explorations"):
            grid, places = self._grid(exploration)
            if grid:
                sweeps[str(name)] = {
                    "grid": grid,
                    "map": places,
                    "permute": str(getattr(exploration, "mode", None) or "product") != "zip",
                    "observable": swept_output(exploration),
                }
        network = experiment.network
        return {
            "experiment": experiment,
            "circuit": circuit_yaml(experiment, edges=False),
            "window": integration_window(experiment),
            "coupling_evaluation": str(declared_integration(experiment.integration, "coupling_evaluation")),
            "models": [self._node_model(model, info) for model, info in placed],
            "joints": joints if dense_matrix(network, "weight") is not None else [],
            "delayed": connection_delays(experiment) is not None,
            "labels": list(map(str, network.node_labels)) if getattr(network, "node_labels", None) else None,
            "sweeps": sweeps,
        }

    def _node_model(self, model, info: dict) -> dict:
        """The arguments of the `tvbo.run.runtimes.pyrates.NodeModel` of the nodes *info* that run *model*, with the source of each equation its outputs read or its connections send."""
        network = self.experiment.network
        operator, (sent, _) = network_operator(model, network)
        rows = info["rows"]
        own = node_parameter_arrays(network, model) if getattr(network, "nodes", None) else {}
        shared = {name: parameter.value for name, parameter in model.parameters.items() if parameter.value is not None}
        outputs = [str(name) for name in operator.output or [] if name in operator.derived_variables]
        scope, bodies = operator.get_symbolic_elements(), function_bodies(operator)
        stated = {**(operator.derived_parameters or {}), **(operator.derived_variables or {})}
        equations, pending = {}, [*outputs, *map(str, sent.values())] if outputs else []
        while pending:
            name = pending.pop()
            if name in equations or name not in stated:
                continue
            expression = inline_functions(parse_eq(stated[name].equation, local_dict=scope), bodies)
            read = sorted(map(str, expression.free_symbols))
            equations[name] = read, render_expression(expression, format="numpy", parameters=read)
            pending += read
        written = coupling_reads(model, network)
        return {
            "operator": info["op"],
            "nodes": info["nodes"],
            "rows": rows,
            "states": [str(name) for name in model.state_variables],
            "outputs": outputs,
            "parameters": {**shared, **{name: [float(values[row]) for row in rows] for name, values in own.items()}}
            if outputs
            else {},
            "equations": equations,
            "driven": {str(name): driven_input(str(name)) for name in written},
            "received": [str(name) for name in model.coupling_inputs or {}],
            "timed": bool(time_dependent_equations(model)),
        }

    def _grid(self, expl) -> tuple:
        """The points of *expl* as PyRates' ``grid_search`` takes them: the values of each axis by its reference, and the variables and nodes each one sets."""
        dynamics_dict = self.build_dynamics_dict()
        nmap = self._pyrates_node_map()

        param_grid: dict = {}
        param_map: dict = {}

        for axis in as_list(expl.space):
            ref = str(axis.parameter)
            # Dotted ref "Dynamics.param": the prefix names the dynamics class and the suffix the parameter. Keep them separate — the parameter name drives variable resolution while the full ref stays the unique grid key.
            if "." in ref:
                dyn_class, param_name = ref.split(".", 1)
            else:
                dyn_class, param_name = None, ref
            values = np.array([float(value) for value in cell_values(axis)])
            if not values.size and getattr(axis, "values", None) is not None:
                raise NotImplementedError(
                    f"Exploration '{getattr(expl, 'name', '')}': the axis '{ref}' takes its points from another result's array (`values`), and the pyrates backend sweeps only the points an axis lists or bounds. List them under `explored_values`, or run the exploration on tvboptim."
                )
            if not values.size:
                continue

            # Grid key = the full dotted ref. PyRates treats it as an opaque label (grid_search only ever looks up param_map[key]), so it stays unique even when two axes sweep the same parameter name on different dynamics. A repeated key means the same axis was listed twice.
            grid_key = ref
            if grid_key in param_grid:
                raise ValueError(
                    f"Exploration '{getattr(expl, 'name', '')}' lists the axis "
                    f"'{ref}' more than once; each swept parameter must be unique."
                )
            param_grid[grid_key] = values.tolist()

            # Prefer the class the prefix names, so `A.w` and `B.w` reach their own nodes.
            py_name = PYRATES_REPL.get(param_name, param_name)
            resolved = None
            if dyn_class and dyn_class in dynamics_dict and param_name in (dynamics_dict[dyn_class].parameters or {}):
                resolved = dyn_class
            else:
                for dyn_name, dyn in dynamics_dict.items():
                    if param_name in (dyn.parameters or {}):
                        resolved = dyn_name
                        break
            if resolved is None:
                raise NotImplementedError(
                    f"Exploration '{getattr(expl, 'name', '')}': the axis '{ref}' is no parameter of a model, and the pyrates backend sweeps those alone. Run the exploration on tvboptim."
                )
            info = nmap.get(resolved) or next(iter(nmap.values()))
            param_map[grid_key] = {
                "vars": [f"{info['op']}/{py_name}"],
                "nodes": info["nodes"],
            }

        return param_grid, param_map

    def _pyrates_node_map(self) -> dict:
        """Map each dynamics model to its PyRates operator name and node labels.

        Mirrors the naming conventions of the PyRates YAML template exactly, so output paths and param_map entries resolve correctly.

        Returns:
        -------
        dict
            ``{dyn_name: {'op': str, 'nodes': list[str], 'rows': list[int]}}``, ``rows`` the place of each node in the network's matrices.
        """
        dynamics_dict = self.build_dynamics_dict()
        exp = self.experiment
        network = getattr(exp, "network", None)

        nmap: dict[str, dict] = {}

        if network and hasattr(network, "nodes") and network.nodes:
            # Schema-based Network: each node declares its dynamics
            default_dyn = next(iter(dynamics_dict), None)
            for row, node in enumerate(network.nodes):
                label = circuit_label(getattr(node, "label", None) or f"node_{node.id}")
                dyn_name = node_dynamics_name(node, default_dyn)
                if dyn_name:
                    nmap.setdefault(dyn_name, {"op": f"{dyn_name}_op", "nodes": [], "rows": []})
                    nmap[dyn_name]["nodes"].append(label)
                    nmap[dyn_name]["rows"].append(row)
        elif network is not None:
            # Base Network/Connectome: all nodes share the default dynamics
            n_nodes = getattr(network, "number_of_nodes", 0)
            weights = dense_matrix(network, "weight")
            if weights is not None:
                n_nodes = weights.shape[0]
            if hasattr(network, "node_labels") and network.node_labels:
                labels = [circuit_label(lbl) for lbl in network.node_labels]
            elif hasattr(network, "region_labels") and network.region_labels:
                labels = [circuit_label(lbl) for lbl in network.region_labels]
            else:
                labels = [f"node_{i}" for i in range(n_nodes)]
            dyn_name = next(iter(dynamics_dict))
            nmap[dyn_name] = {"op": f"{dyn_name}_op", "nodes": labels, "rows": list(range(len(labels)))}
        else:
            # Single dynamics → node 'p' (matches YAML template)
            for dyn_name in dynamics_dict:
                nmap[dyn_name] = {"op": f"{dyn_name}_op", "nodes": ["p"], "rows": [0]}

        return nmap

    def _node_models(self) -> list[tuple]:
        """Each model of the circuit with the operator and the nodes that run it (`_pyrates_node_map`)."""
        models = self.build_dynamics_dict()
        return [(models[name], info) for name, info in self._pyrates_node_map().items()]
