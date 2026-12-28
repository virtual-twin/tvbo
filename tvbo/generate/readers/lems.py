"""Reads the derivatives a NeuroML or LEMS document states."""

from __future__ import annotations

import ast
import re
from xml.etree import ElementTree

import sympy as sp

from tvbo.generate.readers.expressions import FUNCTIONS, Readback, ReadingScope, Unreadable
from tvbo.generate.readers.python import PythonReader

_LEMS_OPERATORS = {
    "^": "**",
    ".lt.": "<",
    ".leq.": "<=",
    ".gt.": ">",
    ".geq.": ">=",
    ".eq.": "==",
    ".neq.": "!=",
    ".and.": " and ",
    ".or.": " or ",
}


_LEMS_OPERATOR = re.compile("|".join(re.escape(spelling) for spelling in _LEMS_OPERATORS))


class _LemsReader:
    """Resolves a LEMS component type's names on demand, since LEMS declares them in no particular order."""

    def __init__(self, scope: ReadingScope, dynamics):
        self.scope = scope
        self.definitions = {element.get("name"): element for element in dynamics if element.get("name")}
        self.resolved: dict = {"SEC": sp.Integer(1)}

    def expression(self, text: str):
        tree = ast.parse(_LEMS_OPERATOR.sub(lambda match: _LEMS_OPERATORS[match.group()], text).strip(), mode="eval")
        declared = self.definitions.keys() | self.scope.symbols.keys() | self.resolved.keys()
        names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)} - FUNCTIONS.keys()
        environment = {name: self.name(name) for name in names & declared}
        return PythonReader(self.scope, environment).value(tree.body)

    def name(self, name: str):
        if name not in self.resolved:
            definition = self.definitions.get(name)
            self.resolved[name] = self.scope.symbol(name) if definition is None else self.derived(definition)
        return self.resolved[name]

    def derived(self, element):
        if element.tag == "DerivedVariable":
            return self.expression(element.get("value"))
        if element.tag == "ConditionalDerivedVariable":
            cases = [(self.expression(c.get("value")), c.get("condition")) for c in element.findall("Case")]
            return sp.Piecewise(*[(value, self.expression(when) if when else True) for value, when in cases])
        return self.scope.symbol(element.get("name"))


def read_lems(code: str, model, format: str) -> Readback:
    """Recover the time derivatives a generated LEMS component type declares.

    `SEC`, the constant the emitter divides by to convert model time to seconds, is read as one unit of model time. Regimes and event handlers are not read: this compares the flow between events.
    """
    component = ElementTree.fromstring(code).find("ComponentType")
    dynamics = component.find("Dynamics") if component is not None else None
    if dynamics is None:
        raise Unreadable("no ComponentType with a Dynamics block")
    if dynamics.find("Regime") is not None:
        raise Unreadable("the dynamics are split into regimes")
    reader = _LemsReader(ReadingScope(model), dynamics)
    derivatives = {d.get("variable"): reader.expression(d.get("value")) for d in dynamics.findall("TimeDerivative")}
    return Readback(derivatives)
