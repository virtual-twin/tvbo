"""Reads the operators of a PyRates YAML file back as models."""

from __future__ import annotations

import re

from tvbo.generate.backends.pyrates.circuit import PYRATES_REPL, tvbo_name


def _expression(text: str) -> str:
    """The right-hand side *text* of a PyRates equation as tvbo writes it: ``**`` for ``^``, and its own names (`tvbo_name`)."""
    names = "|".join(map(re.escape, PYRATES_REPL.values()))
    return re.sub(rf"\b({names})\b", lambda name: tvbo_name(name[0]), text.replace("^", "**"))


def _number(spec, kind: str) -> float | None:
    """The number a variable *spec* such as ``variable(0.5)`` states under one of the words *kind*, or None."""
    stated = re.match(rf"(?:{kind})\(([\d.e+-]+)\)", str(spec))
    return float(stated[1]) if stated else None


def _operator(name: str, template: dict) -> dict:
    """The operator template *name* as the fields of a `Dynamics`: a differential equation is a state variable, any other equation a derived one, and a number, or an input with a value, a parameter."""
    equations, variables = template.get("equations", []), template.get("variables", {})
    states, derived, parameters, output, written = {}, {}, {}, [], set()
    for equation in [equations] if isinstance(equations, str) else equations:
        stated = re.match(r"(?:(\w+)'|d/dt\s*\*\s*(\w+)|(\w+))\s*=\s*(.+)", str(equation).strip())
        if stated is None:
            continue
        spelled = stated[1] or stated[2] or stated[3]
        variable, spec = tvbo_name(spelled), variables.get(spelled)
        written.add(spelled)
        entry = {"name": variable, "equation": {"lhs": variable, "rhs": _expression(stated[4])}}
        if stated[3]:
            derived[variable] = entry
            if str(spec).startswith("output"):
                output.append(variable)
        else:
            states[variable] = entry | {"initial_value": _number(spec, "variable|output")}
    for spelled, spec in variables.items():
        value = float(spec) if isinstance(spec, (int, float)) else _number(spec, "input")
        if spelled not in written and value is not None:
            parameters[tvbo_name(spelled)] = {"name": tvbo_name(spelled), "value": value}
    return {
        "name": re.sub("(_op|_Op|Op)$", "", name),
        "description": template.get("description"),
        "state_variables": states,
        "parameters": parameters,
        "derived_variables": derived,
        "output": output,
    }


def read_operators(path: str) -> dict[str, dict]:
    """Every operator template of the PyRates YAML file *path* as the fields of a `Dynamics`, by its name without ``_op``."""
    import yaml

    with open(path, encoding="utf-8") as file:
        templates = yaml.safe_load(file)
    operators = [
        _operator(name, template)
        for name, template in templates.items()
        if isinstance(template, dict) and template.get("base") == "OperatorTemplate"
    ]
    return {operator["name"]: operator for operator in operators}


def read_operator(path: str, name: str | None = None) -> dict:
    """The operator *name* of the PyRates YAML file *path*, without its ``_op``, else the first (`read_operators`).

    Raises:
        ValueError: The file holds no operator, or none called *name*.
    """
    operators = read_operators(path)
    if not operators:
        raise ValueError(f"No OperatorTemplate found in {path}")
    if name is None:
        return next(iter(operators.values()))
    if name not in operators:
        raise ValueError(f"Operator '{name}' not found in {path}. Available: {list(operators)}")
    return operators[name]
