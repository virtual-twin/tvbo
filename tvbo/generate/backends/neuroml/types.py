"""The standard NeuroML types tvbo writes by name, by the role they play in a document."""

from __future__ import annotations

import copy

from tvbo.specify.elaboration.populations import CURRENT_INPUT_TYPES, EVENT_SOURCE_TYPES
from tvbo.specify.units import unit_to_lems_symbol


def quantity(param, default: str = "", unit: str = "", joined: bool = False) -> str:
    """*param* as the value of an XML attribute: its value and its unit as LEMS spells it (``10 pS``), its description or label where it has no value, as a reference to another component or an ion has none, and *default* where it is unset or empty.

    A whole number is written without a decimal point, a value without a unit in *unit*, and value and unit without a space where *joined*.
    """
    value = getattr(param, "value", None)
    if value is None:
        return str(getattr(param, "description", None) or getattr(param, "label", None) or default)
    if isinstance(value, float) and value.is_integer() and abs(value) < 1e15:
        value = int(value)
    declared = str(getattr(param, "unit", None) or unit)
    return (" " if declared and not joined else "").join([str(value), unit_to_lems_symbol(declared) or declared])


def element(tag: str, attributes: dict, children=(), indent: int = 4) -> str:
    """The XML element *tag* with those of *attributes* that are not empty and the lines *children*."""
    pad = " " * indent
    head = " ".join([tag, *(f'{key}="{value}"' for key, value in attributes.items() if value not in (None, ""))])
    return "\n".join([f"{pad}<{head}>", *children, f"{pad}</{tag}>"]) if children else f"{pad}<{head}/>"


ROLE_SLOTS = frozenset(
    {"forwardRate", "reverseRate", "steadyState", "timeCourse", "q10Settings", "blockMechanism", "plasticityMechanism"}
)
"""The children a NeuroML type names by the role they play, written as an element of that name with the `type` beside it."""


ROLE_BASES = {
    "forwardRate": ("baseVoltageDepRate", "r", "per_time"),
    "reverseRate": ("baseVoltageDepRate", "r", "per_time"),
    "steadyState": ("baseVoltageDepVariable", "x", "none"),
    "timeCourse": ("baseVoltageDepTime", "t", "time"),
}
"""The base type of a custom type in each role, the quantity it exposes there and its dimension."""


CHANNEL_TYPES = frozenset({"ionChannelHH", "ionChannelKS", "ionChannelPassive"})
"""The ion channels."""


CHANNEL_LINKING_PARAMETERS = frozenset({"number", "erev", "condDensity", "ion", "permeability"})
"""The parameters of a channel that say how a cell carries it, written on the `channelPopulation` or the `channelDensity` rather than on the channel."""


CONCENTRATION_MODEL_TYPES = frozenset({"fixedFactorConcentrationModel", "decayingPoolConcentrationModel"})
"""The models of an ion's concentration."""


_STANDARD_TYPE_DYNAMICS = {
    "expOneSynapse": {
        "state_variables": {
            "g": {
                "name": "g",
                "label": "synaptic conductance",
                "equation": {"rhs": "-g / tauDecay"},
            },
        },
        "derived_variables": {
            "i": {
                "name": "i",
                "label": "synaptic current",
                "equation": {"rhs": "g * (erev - v)"},
            },
        },
        "events": {
            "spike": {
                "name": "spike",
                "label": "presynaptic spike",
                "affect": {"rhs": "g = g + weight * gbase"},
            },
        },
    },
}


def standard_type_dynamics(nml_type: str):
    """The canonical LEMS dynamics of a standard NeuroML type, or ``None`` if not indexed.

    Transcribed from the NeuroML2 core type definitions (``Synapses.xml``). A recipe that references such a type by ``neuroml:`` iri carries no equations of its own, so a consumer needing the symbolic system — the report's model cards — resolves it here. ``v`` is the postsynaptic membrane potential, bound at the projection target.

    Returns a datamodel-shaped dict (``state_variables`` / ``derived_variables`` / ``events``) ready to merge onto such a component. It is a fresh copy, so a caller may hand it straight to a constructor that normalises its argument in place.
    """
    spec = _STANDARD_TYPE_DYNAMICS.get(str(nml_type))
    return copy.deepcopy(spec) if spec is not None else None


SYNAPSE_TYPES = frozenset(
    {
        "expOneSynapse",
        "expTwoSynapse",
        "expThreeSynapse",
        "alphaSynapse",
        "alphaCurrentSynapse",
        "blockingPlasticSynapse",
        "doubleSynapse",
        "gapJunction",
        "linearGradedSynapse",
        "gradedSynapse",
        "silentSynapse",
        "expCondSynapse",
        "alphaCondSynapse",
        "expCurrSynapse",
        "alphaCurrSynapse",
    }
)
"""The synapses NeuroML and PyNN define, written as components of their own."""


ELECTRICAL_SYNAPSE_TYPES = frozenset({"gapJunction"})
"""The synapses an electrical projection connects through."""


CONTINUOUS_SYNAPSE_TYPES = frozenset({"linearGradedSynapse", "gradedSynapse", "silentSynapse"})
"""The graded synapses, which a continuous projection connects through."""


def has_own_equations(dynamics) -> bool:
    """Whether *dynamics* states equations, and so is a component type of its own rather than the values of a standard one."""
    return bool(dynamics.derived_variables or dynamics.state_variables)


ROLES = {
    "current_input": CURRENT_INPUT_TYPES,
    "event_source": EVENT_SOURCE_TYPES,
}
"""The types that make a node an input or an event source rather than a cell, for `classify_node_role`."""

PYNN_TYPES = frozenset(
    {
        "IF_curr_alpha",
        "IF_curr_exp",
        "IF_cond_alpha",
        "IF_cond_exp",
        "EIF_cond_exp_isfa_ista",
        "EIF_cond_alpha_isfa_ista",
        "HH_cond_exp",
        "expCondSynapse",
        "alphaCondSynapse",
        "expCurrSynapse",
        "alphaCurrSynapse",
        "SpikeSourcePoisson",
    }
)
"""The types PyNN names, which a document finds in ``PyNN.xml``."""

FLAT_CELL_TYPES = frozenset(
    {
        "iafCell",
        "iafRefCell",
        "iafTauCell",
        "iafTauRefCell",
        "izhikevichCell",
        "izhikevich2007Cell",
        "adExIaFCell",
        "fitzHughNagumoCell",
        "fitzHughNagumo1969Cell",
        "IF_curr_alpha",
        "IF_curr_exp",
        "IF_cond_alpha",
        "IF_cond_exp",
        "EIF_cond_exp_isfa_ista",
        "EIF_cond_alpha_isfa_ista",
        "HH_cond_exp",
    }
)
"""The cells that are one element with their parameters as attributes and no parts."""
