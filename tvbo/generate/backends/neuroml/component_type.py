"""A model as a LEMS component type of its own, and the component that holds its values."""

from __future__ import annotations

import functools
import re

from tvbo.generate.backends.neuroml.cells import parameter_dimension
from tvbo.generate.backends.neuroml.contracts import base_type_meta, extends_base
from tvbo.generate.backends.neuroml.expressions import Expressions, negated
from tvbo.generate.backends.neuroml.types import element
from tvbo.specify.elaboration.events import affect_assignments, pure_resets
from tvbo.specify.elaboration.starts import baked_opening
from tvbo.specify.equations.expression import states_an_expression
from tvbo.specify.units import unit_has_time_dimension, unit_to_lems_dimension, unit_to_lems_symbol

CELL_BASE, SYNAPSE_BASE = "baseCellMembPot", "baseSynapse"


def _reads(name: str, text: str) -> bool:
    return bool(re.search(rf"\b{re.escape(name)}\b", text))


def _selection(label) -> dict | None:
    """What a derived variable collects from the parts of its component, where its label says so as ``select:populations[*]/i reduce:add``, or ``None``."""
    stated = dict(token.split(":", 1) for token in str(label or "").split() if ":" in token)
    return {key: stated[key] for key in ("select", "reduce", "required") if key in stated} if "select" in stated else None


class ComponentType:
    """*dynamics* as the component type *name*, extending the NeuroML base type its IRI names, else *base*, else none.

    **Dimensions.** A type is written with the dimensions LEMS knows or without any, since jLEMS converts each value to SI and checks each equation. One that stands alone (without a base type) has them where every quantity of the model has one, and one with a base type where its rates of change take time from the units of what they read.

    **Time.** With dimensions, LEMS turns `tau="30 ms"` into seconds itself and a right-hand side is already a rate. Without, every quantity is a plain number in its own unit and in the model's time unit, and each right-hand side is divided by `SEC`, one such unit. The refractory period is a time in both, since it is compared with the clock.

    **Spikes.** A cell emits a spike at each condition of its events. LEMS tests a condition at every step, so a spike is a transition between two regimes: a reset holds the variables it sets for `refract`, and a condition without a reset waits until it no longer holds. A type that stands alone does so only where it declares `refract`, as NeuroML's own `adExIaFCell` does and its `izhikevichCell` does not, because a regime starts a step later.

    **Start.** A state variable opens on the value the base type names for it, such as `v0` or the steady state `inf` of a gate, where the model has it and declares no distribution, and otherwise on the parameter ``<name>_0``.

    Args:
        dynamics: The model.
        name: The name of the type.
        clock: The run's clock.
        seed: The seed of the run, for a start drawn from a distribution.
        base: The base type where the model names none.
        params: The parameters the type holds, where they are not those of the model.
        instances: How many cells or connections its component serves.
    """

    def __init__(self, dynamics, name: str, clock, seed: int, base: str | None = None, params=None, instances: int = 1):
        self.name, self.clock = name, clock
        self.extends = extends_base(getattr(dynamics, "iri", "")) or base
        self.contract = base_type_meta(self.extends) if self.extends else {}
        self.is_cell = CELL_BASE in (self.extends, *self.contract.get("chain", ()))
        self.is_synapse = SYNAPSE_BASE in self.contract.get("chain", ())
        self.params = dict((dynamics.parameters if params is None else params) or {})
        self.states = dynamics.state_variables or {}
        derived = {**dynamics.in_dependency_order("derived_parameters"), **dynamics.in_dependency_order("derived_variables")}
        self.derived = {Expressions.renamed(name): variable for name, variable in derived.items()}
        self.events = dynamics.events or {}
        known = {*self.params, *self.states}
        self.inputs = [str(name) for name in dynamics.coupling_inputs or {} if str(name) not in known]
        quantities = [*self.params.values(), *self.states.values(), *self.derived.values()]
        if self.extends:
            consistent = not self.states or self._carries_time()
        else:
            consistent = all(unit_to_lems_dimension(q.unit) != "none" for q in quantities)
        self._dimensioned = consistent and any(q.unit for q in quantities)
        required = self.contract.get("requirements", {})
        self._write = Expressions(
            dynamics, [*known, *derived, *self.inputs, *required], clock, in_model_time=not self._dimensioned
        )
        self._opening = baked_opening(dynamics, seed, "neuroml", instances)
        self._starts_on = {
            state: reference
            for state, reference in self.contract.get("on_start_refs", {}).items()
            if state in self.states and reference in {*self.params, *self.derived} and not self.states[state].distribution
        }

    def _carries_time(self) -> bool:
        """Whether the rates of change take time from the unit of a state variable or of what they read; a parameter that only times a stimulus, in the condition of a `Piecewise`, says nothing about it."""

        def text(variable):
            return str(getattr(getattr(variable, "equation", None), "rhs", None) or "")

        rates = " ".join(text(state) for state in self.states.values())
        read = {name: variable for name, variable in self.derived.items() if _reads(name, rates)}
        rates = " ".join([rates, *(text(variable) for variable in read.values() if "Piecewise" not in text(variable))])
        reached = [param for name, param in self.params.items() if _reads(name, rates)]
        units = [quantity.unit for quantity in (*reached, *self.states.values(), *read.values())]
        return any(unit_has_time_dimension(unit) or unit_to_lems_dimension(unit) != "none" for unit in units)

    def _dimension(self, name, quantity) -> str:
        """The dimension *quantity* is written with."""
        if not self._dimensioned:
            return "none"
        return self.contract.get("exposures", {}).get(name) or parameter_dimension(name, quantity)

    def _value(self, name, value, quantity) -> str:
        """*value* of *quantity* as an attribute, in its unit where the type is written with dimensions.

        Raises:
            ValueError: The base type gives *name* a dimension and *quantity* states no unit.
        """
        symbol = unit_to_lems_symbol(quantity.unit) if self._dimensioned else ""
        dimension = self._dimension(name, quantity)
        if dimension != "none" and not symbol:
            raise ValueError(
                f"'{name}' of '{self.name}' is a {dimension} in NeuroML's '{self.extends}' and states no unit, so its value {value} says nothing; give it a `unit:`."
            )
        return f"{value} {symbol}" if symbol else str(value)

    def _refractory_period(self) -> str:
        """The time a reset holds, 0 where the model states none."""
        stated = self.params.get("refract")
        value, unit = (0, None) if stated is None else (stated.value, stated.unit)
        return f"{value} {unit_to_lems_symbol(unit) or self.clock.unit}"

    @functools.cached_property
    def _reset(self):
        """The event that resets the model at a spike, where its spikes are a transition between regimes, or ``None``."""
        stated = (
            event for event in self.events.values() if getattr(event.condition, "rhs", None) and affect_assignments(event)
        )
        return next(stated, None) if self.is_cell or "refract" in self.params else None

    def xml(self) -> str:
        """The ``<ComponentType>``."""
        inherited, exposed = self.contract.get("inherited_params", ()), self.contract.get("exposures", {})
        parameters = {name: self._dimension(name, param) for name, param in self.params.items() if name not in inherited}
        if self._reset:
            parameters["refract"] = "time"
        if not self.extends:
            parameters |= dict.fromkeys(self.inputs, "none")
        starts = {f"{name}_0": self._dimension(name, s) for name, s in self.states.items() if name not in self._starts_on}
        lines = [element("Parameter", {"name": n, "dimension": d}) for n, d in {**parameters, **starts}.items()]
        if self.is_synapse:
            lines.insert(0, element("Property", {"name": "weight", "dimension": "none", "defaultValue": "1"}))
        constants = {"SEC": f"1{self.clock.unit}" if not self._dimensioned else None, "SETTLE": self.clock.settle_constant}
        lines += [element("Constant", {"name": n, "dimension": "time", "value": v}) for n, v in constants.items() if v]
        if self.is_synapse and "v" in self.inputs and "v" not in self.contract.get("requirements", {}):
            lines.append(element("InstanceRequirement", {"name": "v", "type": "voltage"}))
        lines += [
            element("Exposure", {"name": name, "dimension": self._dimension(name, state)})
            for name, state in self.states.items()
            if name not in exposed and not self.is_synapse
        ]
        if self._reset and not self.is_cell:
            lines.append(element("EventPort", {"name": "spike", "direction": "out"}))
        for tag, slots in self.contract.get("declares", {}).items():
            lines += [element(tag, {"name": name, "type": kind}) for name, kind in slots.items()]
        lines.append(element("Dynamics", {}, [*self._variables(), *self._changes()]))
        return element("ComponentType", {"name": self.name, "extends": self.extends}, lines, 2)

    def _variables(self) -> list[str]:
        """The state variables and the derived ones."""
        exposed = self.contract.get("exposures", {})

        def stated(name, variable):
            shown = name in exposed or (name in self.states and not self.is_synapse)
            return {"name": name, "dimension": self._dimension(name, variable), "exposure": name if shown else None}

        lines = [element("StateVariable", stated(name, state), indent=6) for name, state in self.states.items()]
        if self._reset:
            lines.append(element("StateVariable", {"name": "lastSpikeTime", "dimension": "time"}, indent=6))
        if self.is_cell:
            total = {"dimension": "current", "select": "synapses[*]/i", "reduce": "add"}
            lines += [element("DerivedVariable", {"name": name, **total}, indent=6) for name in self.inputs]
        for name, variable in self.derived.items():
            selection = _selection(variable.label)
            if selection:
                lines.append(element("DerivedVariable", {**stated(name, variable), **selection}, indent=6))
            elif states_an_expression(variable.equation):
                lines.append(self._derived(stated(name, variable), variable.equation))
        return lines

    def _derived(self, stated: dict, equation) -> str:
        """The derived variable *stated*, by cases where its *equation* has some."""

        def weighed(value):
            """The current of a synapse carries the weight of its connection, which scales it outside a gate that saturates."""
            return f"weight * ({value})" if self.is_synapse and stated["name"] == "i" else value

        cases = self._write.cases(equation)
        if len(cases) > 1 or (cases and cases[0][0]):
            pieces = [element("Case", {"condition": when, "value": weighed(value)}, indent=8) for when, value in cases]
            return element("ConditionalDerivedVariable", stated, pieces, 6)
        value = cases[0][1] if cases else self._write.text(equation)
        return element("DerivedVariable", {**stated, "value": weighed(value)}, indent=6)

    def _changes(self) -> list[str]:
        """What moves the state: its start, its rates of change and its events."""
        starts = [self._assignment(name, self._starts_on.get(name, f"{name}_0")) for name in self.states]
        lines = [element("OnStart", {}, starts, 6)] if starts else []
        conditions = {name: event for name, event in self.events.items() if getattr(event.condition, "rhs", None)}
        if self._reset:
            assignments = affect_assignments(self._reset)
            entry = [self._assignment("lastSpikeTime", "t", 10)]
            entry += [self._assignment(name, self._write.text(value), 10) for name, value in assignments]
            wait = [element("OnEntry", {}, entry, 8), self._transition("t .gt. lastSpikeTime + refract", "integrating")]
            crossed = [self._transition(self._write.text(self._reset.condition.rhs), "refractory", spike=True)]
            return lines + self._regimes(crossed, wait, held=pure_resets(assignments))
        if self.is_cell and conditions:
            tests = [self._write.text(event.condition.rhs) for event in conditions.values()]
            crossed = [self._transition(test, "refractory", spike=True) for test in tests]
            return lines + self._regimes(crossed, [self._transition(negated(test), "integrating") for test in tests])
        lines += self._rates(6)
        for name, event in self.events.items():
            made = [self._assignment(variable, self._write.text(value)) for variable, value in affect_assignments(event)]
            if name in conditions:
                lines.append(element("OnCondition", {"test": self._write.text(event.condition.rhs)}, made, 6))
            elif self.is_synapse:
                lines.append(element("OnEvent", {"port": "in"}, made, 6))
        return lines

    def _rates(self, indent: int, held=()) -> list[str]:
        """The rate of change of each state variable but those *held*."""
        rates = {
            name: self._write.text(state.equation)
            for name, state in self.states.items()
            if name not in held and states_an_expression(state.equation)
        }
        return [
            element("TimeDerivative", {"variable": n, "value": f"({r}) / SEC" if not self._dimensioned else r}, indent=indent)
            for n, r in rates.items()
        ]

    def _regimes(self, crossed: list[str], waiting: list[str], held=()) -> list[str]:
        """The regime a cell integrates in until it spikes, and the one it waits in, where the variables *held* stand still."""
        return [
            element("Regime", {"name": "integrating", "initial": "true"}, [*self._rates(8), *crossed], 6),
            element("Regime", {"name": "refractory"}, [*self._rates(8, held), *waiting], 6),
        ]

    @staticmethod
    def _assignment(variable: str, value: str, indent: int = 8) -> str:
        return element("StateAssignment", {"variable": variable, "value": value}, indent=indent)

    @staticmethod
    def _transition(condition: str, regime: str, spike: bool = False) -> str:
        """The move into *regime* once *condition* holds, sending a *spike*."""
        sent = [element("EventOut", {"port": "spike"}, indent=10)] if spike else []
        return element("OnCondition", {"test": condition}, [*sent, element("Transition", {"regime": regime}, indent=10)], 8)

    def values(self) -> dict[str, str]:
        """The value of each parameter of the type, as attributes; one the model leaves unset is left out, for LEMS to name."""
        stated = {name: self._value(name, p.value, p) for name, p in self.params.items() if p.value is not None}
        if self._reset:
            stated["refract"] = self._refractory_period()
        if not self.extends:
            stated |= dict.fromkeys(self.inputs, "0")
        opened = {name: state for name, state in self.states.items() if name not in self._starts_on}
        return stated | {f"{name}_0": self._value(name, self._opening[name], state) for name, state in opened.items()}

    @property
    def component(self) -> str:
        """The id of its component."""
        return f"{self.name}_inst"

    def component_xml(self, children=()) -> str:
        """The component that holds the values, with the *children* it has."""
        named = {"id": self.component, **self.values()}
        if children:
            return element(self.name, named, children, 2)
        return element("Component", {"type": self.name, **named}, indent=2)
