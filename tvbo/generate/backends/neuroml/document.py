"""An experiment as a LEMS or NeuroML document: its models, their components, the network they form and the simulation that records it."""

from __future__ import annotations

import itertools
from typing import NamedTuple

from tvbo.generate.backends.neuroml.cells import PULSE_PARAMETERS, channel_population, pulses, render_cell
from tvbo.generate.backends.neuroml.clock import lems_clock, shifted
from tvbo.generate.backends.neuroml.component_type import CELL_BASE, SYNAPSE_BASE, ComponentType
from tvbo.generate.backends.neuroml.contracts import component_references, extends_base
from tvbo.generate.backends.neuroml.network import NetworkParts, NetworkXml
from tvbo.generate.backends.neuroml.types import (
    CHANNEL_LINKING_PARAMETERS,
    PYNN_TYPES,
    ROLE_SLOTS,
    element,
    has_own_equations,
    quantity,
)
from tvbo.specify.elaboration.populations import nml_type, safe_id
from tvbo.specify.elaboration.values import run_seed


class Model(NamedTuple):
    """A model as the components a document holds of it.

    Attributes:
        types: The component types it is written with.
        blocks: The components, its own last.
        component: The id of its own.
        recorded: The variables a run records, each with the path below the cell.
        inputs: The ids of the inputs the model carries itself.
        segments: The ids of its segments, where it has several.
    """

    types: list[str]
    blocks: list[str]
    component: str
    recorded: list[str]
    inputs: list[str] = []
    segments: list[int] = []


def _resolved(dynamics):
    """*dynamics*, or the curated model of its name where it states neither a variable nor a parameter and names no NeuroML type."""
    from tvbo.explore.database import DATABASE_ROOT, _build_name_index
    from tvbo.specify.datamodel import Dynamics

    if dynamics is None:
        return Dynamics(name="dynamics")
    stated = dynamics.state_variables or dynamics.parameters or nml_type(dynamics)
    if (
        dynamics.name
        and not stated
        and DATABASE_ROOT is not None
        and dynamics.name in _build_name_index(DATABASE_ROOT / "models")
    ):
        return Dynamics.from_db(dynamics.name)
    return dynamics


class Document:
    """The parts of the LEMS document of *experiment*.

    A model whose IRI names a standard NeuroML type is written as that type where *standard* asks for it or the model states no equations of its own, and as a component type of its own otherwise. The two sit side by side in one network.

    Attributes:
        id: The id of the simulation.
        name: The name its output files carry where a model has none.
        clock: The clock of the run.
        includes: The files of NeuroML's own types the document reads.
        types: The component types of its models.
        blocks: The components.
        network: The ``<network>``, or the tissue around it.
        target: What the simulation runs.
        outputs: The quantities recorded into each output file, by file name.
    """

    def __init__(self, experiment, standard: bool = False):
        self.experiment, self.standard = experiment, standard
        self.clock, self.seed = lems_clock(experiment), run_seed(experiment)
        network = experiment.network
        nodes, edges = (network.nodes or [], network.edges or []) if network else ([], [])
        self.several = len(nodes) > 1 or bool(edges)
        dynamics = experiment.dynamics if self.several else _resolved(experiment.dynamics)
        self.name = safe_id(getattr(dynamics, "name", None) or ("network" if self.several else "dynamics"))
        self.id = f"sim_{safe_id(experiment.label) if experiment.label else self.name}"
        self.includes = ["Cells.xml", "Networks.xml", "Inputs.xml", "Simulation.xml"]
        self.types, self.blocks, self.outputs, self.target = [], [], {}, "net1"
        if self.several:
            self._network()
        else:
            self._one_cell(dynamics)

    def _model(self, dynamics, ident: str, instances: int = 1) -> Model:
        """*dynamics* as the cell *ident* of the document, which has *instances* of it."""
        if self.standard or not has_own_equations(dynamics):
            cell = render_cell(dynamics, self.clock, self.seed, ident)
            if cell is not None:
                blocks = [*cell.parts, *cell.inputs.values(), cell.xml]
                return Model(list(cell.types.values()), blocks, ident, cell.recorded, list(cell.inputs), cell.segments)
        own = dict(dynamics.parameters or {})
        inputs = pulses(own, self.clock) if extends_base(dynamics.iri) else {}
        if inputs:
            own = {name: param for name, param in own.items() if not name.startswith(PULSE_PARAMETERS)}
        base = CELL_BASE if self.several else None
        kind = ComponentType(dynamics, ident, self.clock, self.seed, base=base, params=own, instances=instances)
        channels = {key: part for key, part in (dynamics.components or {}).items() if extends_base(part.iri)}
        parts = [self._part(part, key, f"{ident}_{key}", CHANNEL_LINKING_PARAMETERS) for key, part in channels.items()]
        carried = [channel_population(key, part) for key, part in channels.items()]
        blocks = ["\n".join(xml) for _, xml in parts] + [*inputs.values(), kind.component_xml(carried)]
        types = [xml for types, _ in parts for xml in types]
        return Model([*types, kind.xml()], blocks, kind.component, list(kind.states), list(inputs))

    def _part(self, dynamics, key: str, name: str, linking=(), indent: int = 2) -> tuple[list[str], list[str]]:
        """The component types and the element of *dynamics*, the part *key* of a cell or of one of its parts, whose type is called *name*; the parameters *linking* it to its parent are written there."""
        params = {name: param for name, param in (dynamics.parameters or {}).items() if name not in linking}
        kind = ComponentType(dynamics, name, self.clock, self.seed, params=params)
        types, children = [], []
        for part, model in (dynamics.components or {}).items():
            if extends_base(model.iri):
                below, xml = self._part(model, part, f"{name}_{part}", indent=indent + 2)
                types += below
                children += xml
        tag, named = (key, {"type": name}) if key in ROLE_SLOTS else (name, {"id": safe_id(key)})
        return [*types, kind.xml()], [element(tag, {**named, **kind.values()}, children, indent)]

    def _one_cell(self, dynamics):
        """The network of one cell of *dynamics*, at the temperature its parameters state, one for the run or one that changes on the way."""
        model = self._model(dynamics, self.name)
        self.types, self.blocks = model.types, model.blocks
        lines = [element("population", {"id": "pop", "component": model.component, "size": 1})]
        for ident in model.inputs:
            lines.append(element("explicitInput", {"target": "pop[0]", "input": ident, "destination": "synapses"}))
        params = dynamics.parameters or {}
        steady, change = params.get("network_temperature"), params.get("tissue_changeTime")
        changing = change and params.get("tissue_startTemperature") and params.get("tissue_endTemperature")
        attributes = {"id": self.target}
        if steady and not changing:
            attributes |= {"type": "networkWithTemperature", "temperature": quantity(steady)}
        self.network = element("network", attributes, lines, 2)
        path = "pop[0]"
        if changing:
            self.types.append(_TISSUE)
            stated = {f"{end}Temperature": quantity(params[f"tissue_{end}Temperature"]) for end in ("start", "end")}
            stated["changeTime"] = quantity(shifted(change, self.clock))
            self.network = element("tissueWithVaryingTemperature", {"id": "slice", **stated}, [self.network], 2)
            self.target, path = "slice", f"{self.target}/pop[0]"
        self.outputs = {f"{self.name}.dat": [f"{path}/{variable}" for variable in model.recorded]}

    def _network(self):
        """The network of the nodes and edges the experiment declares."""
        parts = NetworkParts(self.experiment, self.clock, self.name)
        models, synapses, blocks = {}, {}, []
        for name, dynamics in parts.cells.items():
            cells = sum(population["size"] for population in parts.populations if population.get("dyn_name") == name)
            models[name] = self._model(dynamics, safe_id(name), cells)
        for ident, synapse in parts.synapses.items():
            if synapse["dynamics"] is None or not has_own_equations(synapse["dynamics"]):
                synapses[ident] = ident
                blocks.append(parts.synapse_xml(synapse))
                continue
            served = sum(connection["synapse"] == ident for connection in parts.connections)
            kind = ComponentType(
                synapse["dynamics"], ident, self.clock, self.seed, base=SYNAPSE_BASE, instances=max(served, 1)
            )
            synapses[ident] = kind.component
            self.types.append(kind.xml())
            blocks.append(kind.component_xml())
        for component in parts.components.values():
            for slot in component_references(component["type"]):
                named = safe_id(component["params"].get(slot, ""))
                if named in synapses:
                    component["params"][slot] = synapses[named]
        for population in parts.populations:
            model = models.get(population.get("dyn_name"))
            for ident in model.inputs if model and not population["is_input"] else ():
                parts.inputs += [
                    {"input_id": ident, "target_pop": population["id"], "target_idx": index, "weight": None}
                    for index in range(population["size"])
                ]
        network = NetworkXml(parts, {name: model.component for name, model in models.items()}, synapses)
        self.types = [xml for model in models.values() for xml in model.types] + self.types
        self.blocks = [block for model in models.values() for block in model.blocks]
        self.blocks += [*map(parts.component_xml, parts.components.values()), *blocks, *network.silent_synapses()]
        self.network = network.xml(self.target)
        named = {nml_type(dynamics) for dynamics in parts.cells.values()}
        named |= {part["type"] for part in (*parts.components.values(), *parts.synapses.values())}
        if named & PYNN_TYPES:
            self.includes.insert(1, "PyNN.xml")
        for population in parts.populations:
            if not population["is_input"]:
                self._record(population, models[population["dyn_name"]], network)

    def _record(self, population, model: Model, network: NetworkXml):
        """The output file of *population*, a column for each variable of each cell whose node is recorded, and a file for each cell where the cells have several segments."""
        cells = itertools.chain.from_iterable([node.record is not False] * int(node.size or 1) for node in population["nodes"])
        paths = [network.cell(population["id"], index) for index in itertools.compress(itertools.count(), cells)]
        if len(model.segments) > 1 and network.positions[population["id"]]:
            for i, path in enumerate(paths):
                recorded = [f"{path}/{segment}/{variable}" for segment in model.segments for variable in model.recorded]
                self.outputs[f"{model.component}_{i}.dat"] = recorded
        elif paths:
            self.outputs[f"{model.component}.dat"] = [f"{path}/{variable}" for path in paths for variable in model.recorded]


_TISSUE = element(
    "ComponentType",
    {"name": "tissueWithVaryingTemperature"},
    [
        element("Child", {"name": "network", "type": "network"}),
        element("Exposure", {"name": "temperature", "dimension": "temperature"}),
        *(element("Parameter", {"name": f"{end}Temperature", "dimension": "temperature"}) for end in ("start", "end")),
        element("Parameter", {"name": "changeTime", "dimension": "time"}),
        element(
            "Dynamics",
            {},
            [
                element(
                    "StateVariable", {"name": "temperature", "dimension": "temperature", "exposure": "temperature"}, indent=6
                ),
                element(
                    "OnStart",
                    {},
                    [element("StateAssignment", {"variable": "temperature", "value": "startTemperature"}, indent=8)],
                    6,
                ),
                element(
                    "OnCondition",
                    {"test": "t .gt. changeTime"},
                    [element("StateAssignment", {"variable": "temperature", "value": "endTemperature"}, indent=8)],
                    6,
                ),
            ],
        ),
    ],
    2,
)
"""A tissue around a network, whose temperature steps from one value to another."""
