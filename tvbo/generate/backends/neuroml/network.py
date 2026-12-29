"""The nodes and edges of a network as the populations, components and connections a LEMS document holds."""

from __future__ import annotations

import warnings

from tvbo.generate.backends.neuroml.cells import event_children, subtree
from tvbo.generate.backends.neuroml.clock import on_the_run_clock
from tvbo.generate.backends.neuroml.contracts import component_references
from tvbo.generate.backends.neuroml.types import (
    CONTINUOUS_SYNAPSE_TYPES,
    ELECTRICAL_SYNAPSE_TYPES,
    ROLES,
    SYNAPSE_TYPES,
    element,
    has_own_equations,
    quantity,
)
from tvbo.specify.elaboration.nodes import group_nodes_by_dynamics
from tvbo.specify.elaboration.populations import (
    assign_cell_population,
    classify_node_role,
    expand_edge_connections,
    expand_input_targets,
    merge_params,
    nml_type,
    safe_id,
    unique_component_id,
)
from tvbo.specify.records import normalize_params

_TARGETING = {
    "segmentId": int,
    "fractionAlong": float,
    "preSegmentId": int,
    "preFractionAlong": float,
    "postSegmentId": int,
    "postFractionAlong": float,
}
"""The edge parameters that say where on a cell of several segments a connection or an input lands."""


class NetworkParts:
    """What both kinds of LEMS document of a network are written from.

    A node of a current input is no population: it is a component of its own, applied to its targets by an input. An event source, such as a `spikeGenerator`, and a cell are populations of `Node.size` members. A node's parameters override those of its dynamics, and nodes that agree on every value share one component; those that differ get one each.

    An edge between two cells is a connection through the synapse its `coupling` or its `dynamics` names, one per pair of cells where the edge states a `connectivity` rule and a single one otherwise. Its `weight`, its `delay` and the segments it lands on belong to the connection, and every other parameter to the synapse, whose own values it overrides.

    Attributes:
        components: The component of each input and event source, by id: its NeuroML `type`, its `params` as written and its `xml`.
        populations: The populations, `is_input` for one of an event source.
        cells: The dynamics of each cell population, by name.
        synapses: The synapses, by id: the NeuroML `type`, the `dynamics` with the edge's values and `params`, the edge's values as written.
        connections: One entry for each connection of two cells.
        inputs: One entry for each cell an input acts on.
    """

    def __init__(self, experiment, clock, default_name: str):
        network = experiment.network
        self.clock = clock
        self.library = network.dynamics or {}
        self.default = experiment.dynamics
        self.components, self.populations, self.cells = {}, [], {}
        self.synapses, self.connections, self.inputs = {}, [], []
        self._input_of, self._place, self._size, self._synapse_ids = {}, {}, {}, {}
        for name, nodes in group_nodes_by_dynamics(network.nodes or [], default_name).items():
            role, type_name = classify_node_role(name, self.library.get(name), ROLES)
            if role == "cell":
                self._cells(name, nodes)
            else:
                self._sources(name, type_name, nodes, populated=role == "event_source")
        for edge in network.edges or []:
            self._edge(edge)
        self._referenced_synapses()

    def _cells(self, name, nodes):
        """The population of the cells *nodes* of the dynamics *name*."""
        from tvbo.specify.datamodel import Dynamics

        stated = self.library.get(name)
        if stated is None:
            stated = self.default if name == getattr(self.default, "name", None) else Dynamics.from_db(name)
        self.cells[name] = stated
        self._populate(name, nodes, dyn_name=name)

    def _populate(self, name, nodes, **more):
        pop_id, _, size = assign_cell_population(name, nodes, self._place, self._size)
        self.populations.append(
            {"id": pop_id, "component": safe_id(name), "size": size, "nodes": nodes, "is_input": False, **more}
        )

    def _sources(self, name, type_name, nodes, populated: bool):
        """A component for each parameterisation of the input or event source *name* among *nodes*, and a population of each where *populated*."""
        dynamics = self.library.get(name)
        stated = normalize_params(getattr(dynamics, "parameters", None))
        alike = {}
        for node in nodes:
            params = on_the_run_clock(type_name, merge_params(stated, normalize_params(node.parameters)), self.clock)
            written = {str(key): text for key, param in params.items() if (text := quantity(param))}
            alike.setdefault(tuple(sorted(written.items())), (written, []))[1].append(node)
        for written, sharing in alike.values():
            ident = unique_component_id(name, self.components, kind="input")
            children = event_children(dynamics, self.clock, 4)
            if type_name == "compoundInput":
                children = [
                    line
                    for key, part in dynamics.components.items()
                    for line in subtree(part, key, 4, clock=self.clock, type_name=key)
                ]
            self.components[ident] = {"id": ident, "type": type_name, "params": written, "children": children}
            if populated:
                self._populate(ident, sharing, dyn_name=name, is_input=True)
            else:
                self._input_of.update(dict.fromkeys((node.id for node in sharing), ident))

    def _edge(self, edge):
        """The connections of *edge*, or the cells the input it starts from acts on."""
        if edge.source is None or edge.target is None:
            return
        source, target = int(edge.source), int(edge.target)
        if target not in self._place:
            return
        params = {str(key): param for key, param in normalize_params(edge.parameters).items()}
        weight = quantity(params.pop("weight", None)) or None
        placed = {
            "weight": float(weight) if weight else None,
            **{key: read(float(params.pop(key).value)) for key, read in _TARGETING.items() if key in params},
        }
        population, base = self._place[target]
        if source in self._input_of:
            for index in expand_input_targets(base, self._size[target], edge.connectivity):
                self.inputs.append(
                    {"input_id": self._input_of[source], "target_pop": population, "target_idx": index, **placed}
                )
        elif source in self._place:
            delay = params.pop("delay", None)
            if delay is not None:
                placed["delay"] = quantity(delay, unit=self.clock.unit) or None
            synapse = self._synapse(edge, params)
            from_population, from_base = self._place[source]
            ends = {"src_pop": from_population, "src_base": from_base, "src_size": self._size[source]}
            ends |= {"tgt_pop": population, "tgt_base": base, "tgt_size": self._size[target]}
            for from_index, to_index, from_rule in expand_edge_connections(edge, **ends):
                self.connections.append(
                    {
                        "from_pop": from_population,
                        "from_idx": from_index,
                        "to_pop": population,
                        "to_idx": to_index,
                        "synapse": synapse,
                        "from_rule": from_rule,
                        **placed,
                    }
                )

    def _synapse(self, edge, params) -> str:
        """The id of the synapse *edge* connects through, with the values *params* the edge gives it.

        Raises:
            NotImplementedError: The edge names none.
        """
        from tvbo.specify.datamodel import Dynamics

        coupling, stated = edge.coupling, edge.dynamics
        if not coupling and not stated:
            raise NotImplementedError(
                f"LEMS connects two cells by a synapse, and the edge {edge.source} -> {edge.target} names none. Name one under `dynamics` of the edge, or run the network on a backend that applies the coupling function of the network (tvb, tvboptim, jax, python, pyrates)."
            )
        named = [getattr(slot, "name", None) or str(slot) for slot in (coupling, stated) if slot]
        dynamics = next((self.library[name] for name in reversed(named) if name in self.library), None)
        if dynamics is None and stated:
            try:
                dynamics = Dynamics.from_db(named[-1])
            except FileNotFoundError:
                pass
        params = {
            **{key: p for key, p in normalize_params(getattr(coupling, "parameters", None)).items() if key != "weight"},
            **params,
        }
        return self._add_synapse(named[0], dynamics, params)

    def _add_synapse(self, name, dynamics, params) -> str:
        """The id of the synapse *name* with the values *params* in place of those of its *dynamics*, one for each set of values."""
        written = {key: quantity(param) for key, param in params.items()}
        key = (name, tuple(sorted(written.items())))
        if key not in self._synapse_ids:
            ident = self._synapse_ids[key] = unique_component_id(name, self.synapses, kind="synapse")
            type_name = nml_type(dynamics, name)
            if dynamics is not None and params:
                known = dynamics.parameters or {}
                kept = params if not has_own_equations(dynamics) else {k: p for k, p in params.items() if k in known}
                dynamics = dynamics.model_copy(update={"parameters": {**known, **kept}})
            self.synapses[ident] = {"id": ident, "type": type_name, "dynamics": dynamics, "params": written}
        return self._synapse_ids[key]

    def _referenced_synapses(self):
        """The synapses no edge names: those an input refers to, such as the one of a `poissonFiringSynapse`, and every other standard synapse of the library, which another component may."""
        wanted = [name for name, dynamics in self.library.items() if nml_type(dynamics) in SYNAPSE_TYPES]
        for component in self.components.values():
            for slot, kind in component_references(component["type"]).items():
                target = component["params"].get(slot, "").strip()
                if not target:
                    warnings.warn(
                        f"NeuroML type {component['type']!r} (component {component['id']!r}) requires a {slot!r} reference to a {kind!r} component, but none was given. Declare it as a parameter, e.g. {slot}: {{value: <DynamicsName>}}.",
                        stacklevel=4,
                    )
                elif safe_id(target) not in self.synapses and target not in self.library:
                    warnings.warn(
                        f"{component['id']!r} references {slot}={target!r}, which is not in the network's dynamics library — the reference will not resolve.",
                        stacklevel=4,
                    )
                else:
                    wanted.append(target)
        for name in wanted:
            if safe_id(name) not in self.synapses:
                self._add_synapse(name, self.library[name], {})

    def synapse_xml(self, synapse, indent: int = 2) -> str:
        """*synapse* as the element of a standard type."""
        if synapse["dynamics"] is None:
            return element(synapse["type"], {"id": synapse["id"], **synapse["params"]}, indent=indent)
        return "\n".join(subtree(synapse["dynamics"], synapse["id"], indent, clock=self.clock, type_name=synapse["type"]))

    def component_xml(self, component, indent: int = 2) -> str:
        """*component*, an input or an event source, as an element."""
        return element(component["type"], {"id": component["id"], **component["params"]}, component["children"], indent)


def _grouped(entries, *keys) -> dict[tuple, list]:
    """*entries* by the values of their *keys*, in the order of the first of each."""
    groups = {}
    for entry in entries:
        groups.setdefault(tuple(entry[key] for key in keys), []).append(entry)
    return groups


class NetworkXml:
    """The ``<network>`` element of *parts*, whose cells are the components *component_of* names, by dynamics, and whose synapses are those *synapse_of* names, by id.

    A connection through a graded synapse or a gap junction belongs to a projection of its kind. One through any other synapse is written on its own, unless it lands on a segment or comes from a rule for whole populations, which is written as one projection.
    """

    def __init__(self, parts: NetworkParts, component_of: dict[str, str], synapse_of: dict[str, str]):
        self.parts, self.synapse_of = parts, synapse_of
        self.component = {p["id"]: p["component"] if p["is_input"] else component_of[p["dyn_name"]] for p in parts.populations}
        self.positions = {population["id"]: self._positions(population) for population in parts.populations}

    @staticmethod
    def _positions(population) -> list:
        """The position of each cell of *population*, empty where no node states one or a node is several cells."""
        nodes = population.get("nodes", [])
        if population["size"] != len(nodes) or not any(node.position for node in nodes):
            return []
        return [[getattr(node.position, axis, None) or 0 for axis in "xyz"] for node in nodes]

    def cell(self, population: str, index: int) -> str:
        """The path of the cell *index* of *population*."""
        return f"{population}/{index}/{self.component[population]}" if self.positions[population] else f"{population}[{index}]"

    def xml(self, ident: str = "net1") -> str:
        """The element."""
        ordered = sorted(self.parts.populations, key=lambda population: population["is_input"])
        lines = [self._population(population) for population in ordered]
        kinds = {"chemical": [], "electrical": [], "continuous": []}
        for connection in self.parts.connections:
            type_name = self.parts.synapses[connection["synapse"]]["type"]
            graded = "continuous" if type_name in CONTINUOUS_SYNAPSE_TYPES else "chemical"
            kinds["electrical" if type_name in ELECTRICAL_SYNAPSE_TYPES else graded].append(connection)
        lines += self._chemical(kinds["chemical"])
        for kind in ("electrical", "continuous"):
            groups = _grouped(kinds[kind], "from_pop", "to_pop", "synapse")
            lines += [self._projection(kind, i, *key, group) for i, (key, group) in enumerate(groups.items())]
        return element("network", {"id": ident}, [*lines, *self._inputs()], 2)

    def _population(self, population) -> str:
        ident, component = population["id"], self.component[population["id"]]
        placed = [
            element("instance", {"id": i}, [element("location", dict(zip("xyz", at, strict=True)), indent=8)], 6)
            for i, at in enumerate(self.positions[ident])
        ]
        kind = {"type": "populationList"} if placed else {"size": population["size"]}
        return element("population", {"id": ident, "component": component, **kind}, placed)

    def _chemical(self, connections) -> list[str]:
        """The connections through synapses a spike acts on; one that states a weight or a delay states both."""

        def timed(connection):
            weight, delay = connection["weight"], connection.get("delay")
            if weight is None and delay is None:
                return "", {}
            return "WD", {"weight": 1.0 if weight is None else weight, "delay": delay or f"0 {self.parts.clock.unit}"}

        def segments(connection):
            return {key: connection[key] for key in _TARGETING if key in connection}

        if not any(connection["from_rule"] or segments(connection) for connection in connections):
            lines = []
            for connection in connections:
                kind, values = timed(connection)
                ends = {end: self.cell(connection[f"{end}_pop"], connection[f"{end}_idx"]) for end in ("from", "to")}
                stated = {**ends, "synapse": self.synapse_of[connection["synapse"]], "destination": "synapses", **values}
                lines.append(element(f"synapticConnection{kind}", stated))
            return lines
        lines = []
        for i, ((source, target, synapse), group) in enumerate(_grouped(connections, "from_pop", "to_pop", "synapse").items()):
            members = []
            for j, connection in enumerate(group):
                kind, values = timed(connection)
                ends = {"preCellId": f"../{self.cell(source, connection['from_idx'])}"}
                ends["postCellId"] = f"../{self.cell(target, connection['to_idx'])}"
                members.append(element(f"connection{kind}", {"id": j, **ends, **values, **segments(connection)}, indent=6))
            joined = {"presynapticPopulation": source, "postsynapticPopulation": target, "synapse": self.synapse_of[synapse]}
            lines.append(element("projection", {"id": f"projection{i}", **joined}, members))
        return lines

    def _projection(self, kind: str, number: int, source: str, target: str, synapse: str, connections) -> str:
        """The projection of *connections* from *source* to *target* through *synapse*, which acts on the voltage of both cells."""
        through = self.synapse_of[synapse]
        through = (
            {"synapse": through} if kind == "electrical" else {"preComponent": f"silent_{synapse}", "postComponent": through}
        )
        members = []
        for i, connection in enumerate(connections):
            ends = {"preCell": connection["from_idx"], "postCell": connection["to_idx"]}
            tag, weight = f"{kind}Connection", connection["weight"]
            if weight is not None:
                ends = {
                    "preCell": f"../{self.cell(source, ends['preCell'])}",
                    "postCell": f"../{self.cell(target, ends['postCell'])}",
                }
                tag += "InstanceW"
            members.append(element(tag, {"id": i, **ends, **through, "weight": weight}, indent=6))
        joined = {"presynapticPopulation": source, "postsynapticPopulation": target}
        return element(f"{kind}Projection", {"id": f"{kind}Projection{number}", **joined}, members)

    def silent_synapses(self) -> list[str]:
        """The silent synapse each graded synapse has on its presynaptic side."""
        used = dict.fromkeys(connection["synapse"] for connection in self.parts.connections)
        graded = [name for name in used if self.parts.synapses[name]["type"] in CONTINUOUS_SYNAPSE_TYPES]
        return [element("silentSynapse", {"id": f"silent_{name}"}, indent=2) for name in graded]

    def _inputs(self) -> list[str]:
        """What acts on the cells from outside: a list for each component and population where one of them states a weight or a segment or a population has positions, else one input at a time."""
        inputs = self.parts.inputs
        if not any(
            entry["weight"] is not None or set(entry) & set(_TARGETING) or self.positions[entry["target_pop"]]
            for entry in inputs
        ):
            return [
                element(
                    "explicitInput",
                    {"target": self.cell(e["target_pop"], e["target_idx"]), "input": e["input_id"], "destination": "synapses"},
                )
                for e in inputs
            ]
        lines = []
        for i, ((component, population), group) in enumerate(_grouped(inputs, "input_id", "target_pop").items()):
            members = []
            for j, entry in enumerate(group):
                placed = {key: entry[key] for key in ("segmentId", "fractionAlong") if key in entry}
                stated = {
                    "id": j,
                    "target": f"../{self.cell(population, entry['target_idx'])}",
                    **placed,
                    "destination": "synapses",
                }
                weighted = entry["weight"] is not None
                members.append(element("inputW" if weighted else "input", {**stated, "weight": entry["weight"]}, indent=6))
            lines.append(
                element("inputList", {"id": f"inputList_{i}", "component": component, "population": population}, members)
            )
        return lines
