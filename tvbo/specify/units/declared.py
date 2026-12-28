"""The unit a record declares for each quantity a run of it can store.

Only a declaration counts. A quantity nobody gave a unit has none here, the clock included, although `tvbo.specify.units.time_unit_of` runs an undeclared clock in milliseconds: a label is a statement about the study, which a fallback would make in its name.
"""

from __future__ import annotations

from tvbo.specify.elaboration.integration import integration_window
from tvbo.specify.elaboration.pipeline import declared_aggregation
from tvbo.specify.records import as_list, slot_of
from tvbo.specify.units import DECLARING_SLOTS, time_unit_of
from tvbo.specify.units.names import normalize_unit

_KEEPS_UNIT = frozenset({"", "mean", "median", "std", "first", "last", "window"})
"""The aggregations whose result is in the unit of what they aggregate, the empty one for none declared; a variance is in its square and a first passage is a time."""

_RECOMPUTES = ("iri", "pipeline", "equation", "functions", "class_reference", "dynamics", "analysis", "environment")
"""What makes an observation another quantity than its source, so its unit is the one it declares or none."""


def members(holder, slot: str) -> dict:
    """The collection *holder* keeps in *slot* as ``{name: member}``, from a record or a parsed mapping, keyed or listed."""
    held = slot_of(holder, slot) or {}
    pairs = held.items() if hasattr(held, "items") else ((slot_of(member, "name"), member) for member in held)
    return {str(name): member for name, member in pairs}


def stated_unit(declared) -> str | None:
    """The unit *declared* states, itself a unit or a record with one, in the curated spelling where there is one."""
    unit = declared if isinstance(declared, str) else slot_of(declared, "unit")
    text = str(getattr(unit, "value", getattr(unit, "text", unit)) or "").strip()
    return normalize_unit(text) or text or None


def _quantities(holder) -> dict:
    """``{name: unit}`` of every quantity *holder* declares, ``None`` where it states no unit."""
    return {str(name): stated_unit(member) for slot in DECLARING_SLOTS for name, member in members(holder, slot).items()}


def _observed(observations: dict, quantities: dict) -> dict:
    """``{name: unit}`` of the *observations*: the unit each declares, else that of its one source where all it does is record or aggregate it."""

    def unit(name, seen=()):
        declared = observations[name]
        own = stated_unit(declared)
        sources = [str(s) for s in as_list(slot_of(declared, "source"))]
        kept = declared_aggregation(declared) in _KEEPS_UNIT
        if own or len(sources) != 1 or not kept or any(slot_of(declared, slot) for slot in _RECOMPUTES):
            return own
        source = sources[0]
        if source in quantities:
            return quantities[source]
        return unit(source, (*seen, name)) if source in observations and source not in seen else None

    return {name: unit(name) for name in observations}


def experiment_units(experiment) -> dict:
    """``{name: unit}`` of what a run of *experiment*, a record or its parsed mapping, can store: the clock as ``time``, the observations, and the parameters, states and derived variables of its model, a coupling's and an event's parameters also as ``<coupling>.<name>`` and ``<event>.<name>``. A quantity declared without a unit maps to ``None``."""
    network = slot_of(experiment, "network")
    held = {
        f"{key}.{name}": unit
        for slot, scope in (("coupling", network), ("events", experiment))
        for key, member in members(scope, slot).items()
        for name, unit in _quantities(member).items()
    }
    bare = {name.rsplit(".", 1)[-1]: unit for name, unit in held.items()}
    quantities = {**held, **bare, **_quantities(network), **_quantities(slot_of(experiment, "dynamics"))}
    observed = _observed(members(experiment, "observations"), quantities)
    return {**quantities, **observed, "time": time_unit_of(experiment, network, default=None)}


def stated_labels(experiment) -> dict:
    """The ``name``, the ``settle`` and the variables' ``units`` a program of *experiment* states of its run where it is started on its own, with no experiment beside it to read them from."""
    return {
        "name": experiment.label,
        "settle": integration_window(experiment)["transient_time"],
        "units": {name: unit for name, unit in experiment_units(experiment).items() if unit},
    }


def analysis_units(analysis) -> dict:
    """``{output or coordinate: unit}`` as *analysis* declares it: in ``units``, and on the variables and axes of the table it converts."""
    table = slot_of(analysis, "table")
    return {
        name: stated_unit(member)
        for slots in ((table, "index"), (table, "variables"), (analysis, "units"))
        for name, member in members(*slots).items()
    }
