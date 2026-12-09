# Copyright © 2026 Charité Universitätsmedizin Berlin — Brain Simulation Section.
# SPDX-License-Identifier: EUPL-1.2

"""The Python that builds a record from its YAML document, constructor by constructor.

A page that shows a TVB-O document beside the Python that builds the same record states the record twice, and two hand-kept copies drift. :func:`python_source` derives the Python from the document instead, so the YAML is the only copy anyone edits.
"""

from __future__ import annotations

import json
import math
from datetime import date
from typing import get_args

from pydantic import BaseModel


def python_source(source, target_class: type[BaseModel]) -> str:
    """The Python that builds the *target_class* record the YAML document *source* describes.

    The document is read as the loader reads it (anchors, merge keys and ``!include`` resolved, the terse spellings it lifts lifted) and then written as constructors: a mapping in a slot that holds a class becomes that class's call, a keyed collection becomes the list of its members each stating its own key, a slot written under an alias is written under its canonical name, and any other value is the literal the document wrote. The record is bound to the class name in snake case, and the code is laid out as every generated Python source is (:func:`tvbo.codegen.style.format_source`). For a self-contained document the code builds the record ``target_class.from_file`` loads from it, which is what lets a page show both without the two drifting apart; what a class assigns each record as it is built, such as an experiment's running ``id``, is assigned on both paths alike. What only the file loader settles is not reproduced: a relative path resolves against the working directory rather than the document's folder, and a nested entity named by ``iri`` is not filled from the database as the loader fills it.

    Args:
        source: A path to a YAML document, the YAML text itself, or the mapping already parsed.
        target_class: The datamodel class the document describes, such as `tvbo.datamodel.Figure`.

    Returns:
        Python source: the import of every class the expression calls, then one assignment.
    """
    from tvbo.codegen.style import format_source
    from tvbo.templates import lookup
    from tvbo.utils.yaml_loader import load_as_dict, strip_envelope

    classes: set[str] = set()
    expression = _call(target_class, strip_envelope(load_as_dict(source)), classes)
    code = lookup.get_template("generic_python/tvbo-python-source.py.mako").render(
        expression=expression,
        classes=sorted(classes),
        variable=_snake(target_class.__name__),
    )
    return format_source(code, "python")


def _call(cls: type[BaseModel], mapping: dict, classes: set[str]) -> str:
    """The constructor call of *cls* stating every slot *mapping* states, under its canonical name, a keyed collection of records as the list of its members, each stating its key."""
    from tvbo.datamodel.dialect import KEYED_COLLECTIONS, fold_aliases, key_members

    name = cls.__name__
    classes.add(name)
    keyed = KEYED_COLLECTIONS.get(name, {})
    arguments = []
    for slot, value in key_members(name, fold_aliases(name, dict(mapping))).items():
        if not (isinstance(slot, str) and slot.isidentifier()):
            raise ValueError(f"{name} states {slot!r}, which is not a slot a constructor can take as a keyword.")
        info = cls.model_fields.get(slot)
        annotation = info.annotation if info else None
        if slot in keyed and isinstance(value, dict):
            if all(isinstance(member, dict) for member in value.values()):
                value = list(value.values())
            else:
                annotation = None  # members written as values, such as `sel: {node: [...]}`, stay as written
        arguments.append(f"{slot}={_value(value, annotation, classes)}")
    return f"{name}({', '.join(arguments)})"


def _value(value, annotation, classes: set[str]) -> str:
    """*value* as the slot whose type is *annotation* takes it: a class's call where the slot holds one, else a literal."""
    if isinstance(value, list):
        return f"[{', '.join(_value(v, annotation, classes) for v in value)}]"
    if isinstance(value, dict):
        model = _model(annotation)
        if model is not None:
            return _call(model, value, classes)
        return "{" + ", ".join(f"{_literal(str(k))}: {_value(v, None, classes)}" for k, v in value.items()) + "}"
    return _literal(value)


def _model(annotation) -> type[BaseModel] | None:
    """The one datamodel class *annotation* admits, through ``Optional``, unions, lists and dicts, or ``None`` when it admits none or several."""
    found = set(_models(annotation))
    return found.pop() if len(found) == 1 else None


def _models(annotation) -> list[type[BaseModel]]:
    """Every datamodel class *annotation* admits."""
    if isinstance(annotation, type):
        return [annotation] if issubclass(annotation, BaseModel) else []
    return [model for arg in get_args(annotation) for model in _models(arg)]


def _literal(value) -> str:
    """The Python source of a scalar the document wrote: a string as a double-quoted literal, a date as its ISO string, an infinite or NaN float as ``float("inf")``, every other scalar as its ``repr``."""
    if isinstance(value, date):
        value = value.isoformat()
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, float) and not math.isfinite(value):
        return f'float("{value}")'
    return repr(value)


def _snake(name: str) -> str:
    """*name* in snake case: ``SimulationStudy`` becomes ``simulation_study``."""
    return "".join(f"_{c.lower()}" if c.isupper() and i else c.lower() for i, c in enumerate(name))
