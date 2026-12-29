"""A standard NeuroML cell, its channels, inputs and custom types, as XML."""

from __future__ import annotations

import ast
import re
from typing import NamedTuple

from tvbo.generate.backends.neuroml.clock import on_the_measurement_clock, on_the_run_clock, shifted
from tvbo.generate.backends.neuroml.expressions import comparisons_to_lems, comparisons_to_python
from tvbo.generate.backends.neuroml.types import (
    CHANNEL_LINKING_PARAMETERS,
    CHANNEL_TYPES,
    CONCENTRATION_MODEL_TYPES,
    FLAT_CELL_TYPES,
    ROLE_BASES,
    ROLE_SLOTS,
    element,
    has_own_equations,
    quantity,
)
from tvbo.generate.printing.lems import LEMSPrinter
from tvbo.specify.elaboration.populations import CURRENT_INPUT_TYPES, nml_type, safe_id, shift_onset
from tvbo.specify.elaboration.starts import baked_opening, refuse_state_distribution
from tvbo.specify.units import unit_to_lems_dimension

_SCALES = {"TIME_SCALE": "time", "VOLT_SCALE": "voltage", "CONC_SCALE": "concentration", "offset": "voltage"}
"""The dimension of the constants NeuroML's own types name, where the model states no unit for one."""

_REQUIREMENTS = {
    "alpha": "per_time",
    "beta": "per_time",
    "caConc": "concentration",
    "iCa": "current",
    "temperature": "temperature",
}
"""The dimension of the quantities a type may require from the component it is part of."""

_BUILTINS = LEMSPrinter.LEMS_FUNCTIONS | {"Piecewise", "True", "False", *_SCALES} - {"offset"}
"""The names an expression reads that no component has to supply."""


def parameter_dimension(name, param) -> str:
    """The LEMS dimension of the constant *param*: that of its unit, else the one NeuroML's types give the *name*."""
    return unit_to_lems_dimension(param.unit) if param.unit else _SCALES.get(name, "none")


def _pieces(rhs: str) -> list[tuple[str, str | None]] | None:
    """The value and the condition of each piece of *rhs* as they are written, the comparisons in LEMS's spelling and ``None`` for a condition that always holds, or ``None`` where *rhs* is no `Piecewise`."""
    text = comparisons_to_python(rhs).strip()
    if not text.startswith("Piecewise("):
        return None
    call = ast.parse(text, mode="eval").body
    if not isinstance(call, ast.Call):
        return None
    pieces = []
    for piece in call.args:
        value, condition = (ast.get_source_segment(text, part) for part in piece.elts)
        pieces.append((comparisons_to_lems(value), None if condition == "True" else comparisons_to_lems(condition)))
    return pieces


def _component_type(dynamics, role: str | None, clock) -> str:
    """The ``<ComponentType>`` of *dynamics*, a part that states equations of its own, on the base type of its *role*.

    Its parameters are constants, each in its own unit; the scales NeuroML's types divide by are added where it states none, and every reading of ``t`` is on the measurement clock (`on_the_measurement_clock`). What its expressions read and nothing here defines is required of the component it is part of.
    """
    params, derived = dynamics.parameters, dynamics.in_dependency_order("derived_variables")
    extends, exposed, exposed_dimension = ROLE_BASES.get(role, ("baseComponent", None, None))
    texts = {name: getattr(getattr(variable, "equation", None), "rhs", None) or "" for name, variable in derived.items()}
    read = {name for text in texts.values() for name in re.findall(r"\b([a-zA-Z_]\w*)\b", text)}
    required = sorted(read - set(params) - set(derived) - {"v", "t"} - _BUILTINS)
    if "caConc" in required and extends == "baseVoltageDepRate":
        extends = "baseVoltageConcDepRate"

    constants = [("TIME_SCALE", "time", "1 ms"), ("VOLT_SCALE", "voltage", "1 mV")]
    if "caConc" in required:
        constants.append(("CONC_SCALE", "concentration", "1 mol_per_m3"))
    constants = [constant for constant in constants if constant[0] not in params]
    if clock.settle_constant:
        constants.append(("SETTLE", "time", clock.settle_constant))
    constants += [(name, parameter_dimension(name, p), text) for name, p in params.items() if (text := quantity(p))]

    lines = [element("Constant", {"name": n, "dimension": d, "value": v}, indent=8) for n, d, v in constants]
    lines += [element("Requirement", {"name": n, "dimension": _REQUIREMENTS.get(n, "none")}, indent=8) for n in required]
    variables = []
    for name, text in texts.items():
        exposure = {"exposure": name} if exposed == name else {}
        stated = {"name": name, **exposure, "dimension": exposed_dimension if exposure else "none"}
        pieces = _pieces(text)
        if pieces is None:
            value = on_the_measurement_clock(text, clock)
            variables.append(element("DerivedVariable", {**stated, "value": value}, indent=12))
            continue
        cases = [
            element(
                "Case", {k: on_the_measurement_clock(v, clock) for k, v in (("condition", c), ("value", x)) if v}, indent=16
            )
            for x, c in pieces
        ]
        variables.append(element("ConditionalDerivedVariable", stated, cases, indent=12))
    lines += ["        <Dynamics>", *variables, "        </Dynamics>"]
    return element("ComponentType", {"name": nml_type(dynamics), "extends": extends}, lines)


def subtree(dynamics, key: str, indent: int = 8, types: dict | None = None, skip=(), *, clock, type_name=None) -> list[str]:
    """The lines of *dynamics*, a part of a cell or a component of its own, and of its components.

    A *key* that names a role (`ROLE_SLOTS`) is the element, with the NeuroML type beside it; under any other key the type is the element and the key its id. A part that states equations carries no attributes: its component type, collected in *types*, holds its values.

    Args:
        dynamics: The part.
        key: Its name among the components of its parent.
        indent: The spaces its element is indented by.
        types: The component types written so far, by name, which the part's own is added to.
        skip: Parameters its parent writes instead (`CHANNEL_LINKING_PARAMETERS`).
        clock: The run's clock: the onset of a timed input is moved onto it (`on_the_run_clock`).
        type_name: The NeuroML type, where the part's IRI names none.
    """
    type_name = nml_type(dynamics, type_name)
    if not type_name:
        return []
    is_role, own = key in ROLE_SLOTS, has_own_equations(dynamics)
    if own and types is not None and type_name not in types:
        types[type_name] = _component_type(dynamics, key if is_role else None, clock)
    params = {} if own else on_the_run_clock(type_name, dynamics.parameters, clock)
    attributes = {"type": type_name} if is_role else {"id": safe_id(key)}
    attributes |= {name: quantity(param) for name, param in params.items() if name not in skip}
    children = [
        line for name, part in dynamics.components.items() for line in subtree(part, name, indent + 4, types, clock=clock)
    ]
    return element(key if is_role else type_name, attributes, children, indent).split("\n")


def event_children(dynamics, clock, indent: int = 8) -> list[str]:
    """The ``<spike>`` of each trigger time the events of *dynamics* preset, declared on the measurement clock and written on the run's, a settle later (`shift_onset`)."""
    times = [
        shift_onset((time, clock.unit), (clock.settle, clock.unit))
        for event in (getattr(dynamics, "events", None) or {}).values()
        if str(event.event_type or "") == "preset_time"
        for time in event.trigger_times or []
    ]
    return [element("spike", {"id": i, "time": f"{time} {unit}"}, indent=indent) for i, (time, unit) in enumerate(times)]


class Cell(NamedTuple):
    """A standard cell as XML.

    Attributes:
        id: The id of its component.
        xml: Its definition.
        parts: Its channels and concentration models, each a component of its own.
        inputs: The inputs it carries, by id.
        types: The component types of the parts that state equations, by name.
        segments: The ids of its segments, empty for a cell without a morphology.
        recorded: The variables a run records.
    """

    id: str
    xml: str
    parts: list[str]
    inputs: dict[str, str]
    types: dict[str, str]
    segments: list[int] = []
    recorded: list[str] = ["v"]


def render_cell(dynamics, clock, seed: int, ident: str) -> Cell | None:
    """*dynamics* as the standard NeuroML cell *ident*, its inputs timed on *clock*, or ``None`` where its IRI names none of the cells written here.

    A FitzHugh-Nagumo cell records its two variables and every other cell its voltage. `fitzHughNagumo1969Cell` takes the values it opens on as parameters, which *seed* draws where the model declares a distribution.

    Raises:
        NotImplementedError: A state variable of any other cell opens on a distribution, which the type has no place for.
    """
    type_name = nml_type(dynamics)
    if type_name not in FLAT_CELL_TYPES | {"pointCellCondBased", "cell"}:
        return None
    states, params = dynamics.state_variables or {}, dynamics.parameters or {}
    attributes = {"id": ident, **{name: quantity(param) for name, param in params.items()}}
    if type_name == "fitzHughNagumo1969Cell":
        attributes |= {f"{name}0": value for name, value in baked_opening(dynamics, seed, "neuroml").items()}
    else:
        refuse_state_distribution(states, "neuroml", f"opens a standard {type_name} from the type's own start and parameters")
    if type_name in FLAT_CELL_TYPES:
        recorded = ["V", "W"] if type_name.startswith("fitzHughNagumo") else ["v"]
        return Cell(ident, element(type_name, attributes, indent=2), [], {}, {}, recorded=recorded)

    def parts(types):
        return {name: part for name, part in dynamics.components.items() if nml_type(part, "") in types}

    types = {}
    channels, models = parts(CHANNEL_TYPES), parts(CONCENTRATION_MODEL_TYPES)
    components = [
        "\n".join(subtree(part, name, 4, types, CHANNEL_LINKING_PARAMETERS, clock=clock)) for name, part in channels.items()
    ]
    models_xml = [_concentration_model(name, model) for name, model in models.items()]
    inputs = {
        safe_id(name): "\n".join(subtree(part, name, 4, types, clock=clock))
        for name, part in parts(CURRENT_INPUT_TYPES).items()
    } or pulses(params, clock)
    if type_name == "pointCellCondBased":
        defaults = {"C": "10pF", "v0": "-65mV", "thresh": "20mV"}
        attributes = {"id": ident, **{name: quantity(params.get(name), value) for name, value in defaults.items()}}
        xml = element(type_name, attributes, [channel_population(name, channel) for name, channel in channels.items()])
        return Cell(ident, xml, models_xml + components, inputs, types)
    segments = parts({"segment"})
    morphology, ids = _morphology(segments, parts({"segmentGroup"})) if segments else _soma(params)
    membrane = [_channel_density(name, channel) for name, channel in channels.items()]
    for tag, value in (
        ("specificCapacitance", quantity(params.get("specificCapacitance"), "1.0 uF_per_cm2")),
        ("initMembPotential", quantity(params.get("initMembPotential") or params.get("v0"), "-65.0 mV")),
        ("spikeThresh", quantity(params.get("spikeThresh"), "0 mV")),
    ):
        membrane.append(element(tag, {"value": value}, indent=16))
    inside = [_species(name, model) for name, model in models.items()]
    inside.append(element("resistivity", {"value": quantity(params.get("resistivity"), "0.1 kohm_cm")}, indent=16))
    biophysics = [
        element("membraneProperties", {}, membrane, 12),
        element("intracellularProperties", {}, inside, 12),
    ]
    body = [
        element("morphology", {"id": f"{ident}_morphology"}, morphology, 8),
        element("biophysicalProperties", {"id": "biophys"}, biophysics, 8),
    ]
    return Cell(ident, element("cell", {"id": ident}, body), models_xml + components, inputs, types, ids)


PULSE_PARAMETERS = ("pulse_delay", "pulse_duration", "I_amp")


def pulses(params, clock) -> dict[str, str]:
    """The pulses a cell states among its own parameters: `pulse_delay`, `pulse_duration` and `I_amp`, and the same names with ``_2`` to ``_4``."""
    stated_pulses = {}
    for suffix in ("", "_2", "_3", "_4"):
        delay, duration, amplitude = (params.get(f"{name}{suffix}") for name in PULSE_PARAMETERS)
        if delay and duration and amplitude:
            stated = {"delay": shifted(delay, clock), "duration": duration, "amplitude": amplitude}
            ident = f"pulseGen{len(stated_pulses) + 1}"
            stated_pulses[ident] = element("pulseGenerator", {"id": ident, **{key: quantity(p) for key, p in stated.items()}})
    return stated_pulses


def channel_population(name, channel) -> str:
    """The channels *name* on a cell without a morphology."""
    params = channel.parameters or {}
    return element(
        "channelPopulation",
        {
            "id": f"{safe_id(name)}_pop",
            "ionChannel": safe_id(name),
            "number": quantity(params.get("number"), "1"),
            "erev": quantity(params.get("erev"), "0mV"),
        },
        indent=8,
    )


def _channel_density(name, channel) -> str:
    """The channels *name* over the membrane of a cell with a morphology: by a permeability where the channel states one, else by a conductance."""
    params = channel.parameters or {}
    placed = {"id": f"{safe_id(name)}_all", "ionChannel": safe_id(name)}
    ion = quantity(params.get("ion"), "non_specific")
    if params.get("permeability"):
        return element(
            "channelDensityGHK", {"permeability": quantity(params["permeability"]), **placed, "ion": ion}, indent=16
        )
    density = quantity(params.get("condDensity"), "0.0003 S_per_cm2")
    reversal = quantity(params.get("erev"), "0mV")
    return element("channelDensity", {"condDensity": density, **placed, "erev": reversal, "ion": ion}, indent=16)


_INITIAL = {"initialConcentration": "5e-6 mM", "initialExtConcentration": "2 mM"}
"""The concentrations a cell opens an ion at where its model states none, written on the species rather than on the model."""


def _concentration_model(name, model) -> str:
    """The model *name* of an ion's concentration."""
    stated = {key: quantity(param) for key, param in (model.parameters or {}).items() if key not in _INITIAL}
    return element("concentrationModel", {"id": safe_id(name), "type": nml_type(model), **stated})


def _species(name, model) -> str:
    """The ion whose concentration the model *name* describes."""
    params = model.parameters or {}
    ion = quantity(params.get("ion"), "ca")
    opening = {key: quantity(params.get(key), value) for key, value in _INITIAL.items()}
    return element("species", {"id": ion, "ion": ion, "concentrationModel": safe_id(name), **opening}, indent=16)


def _soma(params) -> tuple[list[str], list[int]]:
    """The morphology of a cell that states no segments: one of the `diameter` and `length` of its parameters."""
    diameter, length = (float(quantity(params.get(name), value)) for name, value in (("diameter", "10"), ("length", "0")))
    ends = [
        element(tag, {"x": "0.0", "y": "0.0", "z": z, "diameter": diameter}, indent=16)
        for tag, z in (("proximal", "0.0"), ("distal", length))
    ]
    member = [element("member", {"segment": "0"}, indent=16)]
    groups = [element("segmentGroup", {"id": group}, member, 12) for group in ("all", "soma_group")]
    return [element("segment", {"id": "0", "name": "Soma"}, ends, 12), *groups], [0]


def _morphology(segments, groups) -> tuple[list[str], list[int]]:
    """The morphology of a cell's *segments* and segment *groups*, and the ids of the segments in order."""

    def number(params, name, default=0):
        return getattr(params.get(name), "value", default)

    lines, ids = [], []
    for name, segment in sorted(segments.items(), key=lambda item: int(number(item[1].parameters or {}, "id"))):
        params = segment.parameters or {}
        ids.append(int(number(params, "id")))
        parent = int(number(params, "parent", -1))
        ends = [element("parent", {"segment": parent}, indent=16)] if parent >= 0 else []
        for end in ("proximal", "distal"):
            if params.get(f"{end}_x") is not None:
                at = {axis: number(params, f"{end}_{axis}") for axis in "xyz"}
                ends.append(element(end, {**at, "diameter": number(params, f"{end}_diameter", 1)}, indent=16))
        lines.append(element("segment", {"id": ids[-1], "name": name}, ends, 12))
    for name, group in groups.items():
        params = dict(group.parameters or {})
        lexicon = getattr(params.pop("neuroLexId", None), "label", None)
        listed = {tag: params.pop(slot, None) for tag, slot in (("member", "members"), ("include", "includes"))}
        inside = [
            element("property", {"tag": tag, "value": int(param.value)}, indent=16)
            for tag, param in params.items()
            if param.value is not None
        ]
        for tag, key in (("member", "segment"), ("include", "segmentGroup")):
            names = str(getattr(listed[tag], "shape", None) or "").split(",")
            inside += [element(tag, {key: each.strip()}, indent=16) for each in names if each.strip()]
        lines.append(element("segmentGroup", {"id": name, "neuroLexId": lexicon}, inside, 12))
    return lines, ids
