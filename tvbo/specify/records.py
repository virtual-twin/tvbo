"""Readers and helpers for any record: its collections, its plain form and what a value is written as."""

import copy
import json
import keyword
import numbers
from collections.abc import Mapping

import numpy as np


def slot_of(record, name: str, default=None):
    """What *record*, a datamodel object or the mapping a recipe states it by, holds in the slot *name*; *default* where it holds nothing there or there is no record."""
    value = record.get(name) if isinstance(record, Mapping) else getattr(record, name, None)
    return default if value is None else value


def value_of(entry):
    """The ``value`` of *entry*, a parameter or an argument as an object or a mapping, or *entry* itself where it is a bare value."""
    return entry.get("value", entry) if isinstance(entry, Mapping) else getattr(entry, "value", entry)


def as_list(obj) -> list:
    """Normalize a keyed-dict-or-list collection to a list of its members.

    TVBO keyed collections (``parameters``, ``space``, …) are dicts keyed by each member's identifier, but may also appear as plain lists. Returns the member values in either case (``None`` -> ``[]``).

    A scalar becomes a one-element list. Strings especially: they are iterable, so ``list("/data")`` would silently yield one entry *per character* — which is how a single ``--set container_binds=/data/cephfs-1`` turned into a bind of ``/,d,a,t,a,…``. No caller ever wants a string split into characters. A record is one member, not its field list, though a Pydantic model iterates its fields.
    """
    from pydantic import BaseModel

    if obj is None:
        return []
    if isinstance(obj, (str, bytes, BaseModel)):
        return [obj]
    if hasattr(obj, "values"):
        return list(obj.values())
    try:
        return list(obj)
    except TypeError:  # a genuine scalar (int, float, …)
        return [obj]


def mappings(node, path: tuple = ()):
    """Every `(path, mapping)` of nested data, a list entry under its index."""
    if isinstance(node, dict):
        yield path, node
        children = node.items()
    elif isinstance(node, list):
        children = enumerate(node)
    else:
        return
    for key, value in children:
        yield from mappings(value, (*path, key))


def keyed_items(collection, kind: str = "collection") -> list:
    """A keyed collection's ``(key, member)`` pairs, whichever spelling holds it.

    A keyed collection is a mapping; the schema also allows the list spelling, whose members carry their own ``name``. Anything else raises: a reader that answers "nothing here" for a shape it did not recognise reports an empty collection as an empty *result*, which is how an unchecked ``from_datamodel`` load went unchecked.
    """
    if collection is None:
        return []
    if hasattr(collection, "items"):
        return list(collection.items())
    if isinstance(collection, (list, tuple)):
        return [(getattr(member, "name", None), member) for member in collection]
    raise TypeError(f"cannot read {kind} names from {type(collection).__name__}")


def normalize_params(params) -> dict:
    """Normalize a ``parameters`` collection to a flat ``{name: param}`` dict.

    Accepts the keyed mapping ``{weight: Parameter(...)}``, the list-of-mappings ``[{weight: {value: 1.0}}, ...]`` that raw YAML may produce, and a list of ``Parameter`` objects. Applies to edge, node and dynamics parameter collections alike.
    """
    if not params:
        return {}
    if isinstance(params, (list, tuple)):
        out = {}
        for item in params:
            if isinstance(item, dict):
                out.update({str(k): v for k, v in item.items()})
            elif getattr(item, "name", None) is not None:
                out[str(item.name)] = item
        return out
    try:
        return {str(k): v for k, v in params.items()}
    except AttributeError:
        return {}


def sanitize_name(name) -> str:
    """Sanitise a name into a filesystem- and rule-safe token (keep alnum, ``_``, ``-``)."""
    import re

    return re.sub(r"[^0-9A-Za-z_-]+", "_", str(name))


def is_int(value) -> bool:
    """Whether *value* is an int, a ``bool`` not counting as one."""
    return isinstance(value, numbers.Integral) and not isinstance(value, bool)


def coerce_value(raw: str):
    """A command-line value as the type it spells: a JSON list or object, a bool, an int, a float, else the string unchanged."""
    text = raw.strip()
    if text[:1] in ("[", "{"):
        try:
            return json.loads(text)
        except ValueError:
            return raw
    if text.lower() in ("true", "false"):
        return text.lower() == "true"
    for cast in (int, float):
        try:
            return cast(text)
        except ValueError:
            pass
    return raw


def deep_merge(base: dict, override: dict, *, drop_null: bool = False) -> dict:
    """Recursively merge ``override`` onto ``base``, returning a new dict.

    Nested dicts are merged key-by-key, so an override can replace a single leaf while inheriting its siblings from ``base`` — e.g. ``{parameters: {a: {value: 1}}}`` overrides only ``a.value`` and keeps every other parameter from ``base``. Any key whose two sides are not both dicts is taken from ``override``. Neither input is mutated.

    This is the field-level precedence used when a spec sourced by ``iri`` is refined by inline metadata: the inline value supervenes and the source (registry entry / ontology default) fills the gaps.

    With ``drop_null`` an override value of ``None`` removes the key at that level instead of setting it, which is how a variant declared as the difference from a curated record drops a slot it does not want (``optimizations: null``).
    """
    out = dict(base)
    if not override:
        return out
    for k, v in override.items():
        if v is None and drop_null:
            out.pop(k, None)
        elif isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v, drop_null=drop_null)
        else:
            out[k] = v
    return out


# ---- YAML utilities ----
def is_unset(value) -> bool:
    """Whether *value* carries no declaration: ``None``, or an empty list, tuple or mapping, which LinkML leaves a multivalued slot nobody filled in; checked by type, since an array cannot be compared with ``[]``."""
    return value is None or (isinstance(value, (list, tuple, dict)) and not value)


INHERITING_SLOTS = {("Optimization", "integration")}
"""The ``(class, slot)`` pairs whose record takes what it does not state from another record, a fit's integration from its experiment's, so that only the slots it states are written."""


def record_dict(model, stated_only: bool = False) -> dict:
    """A generated Pydantic model as the mapping a record states it by.

    The identifier first, then the schema's own slot order, which is the order the generated class declares its fields in. A slot holding ``None`` or an empty collection is omitted: a record states what it says, and a slot nobody wrote is not part of it. A slot the record states as null, which its recipe wrote as null over the value the curated record its ``iri`` names gives it or an override set to none over a value, is written as ``null`` while it holds none (:func:`tvbo.specify.datamodel.dialect.stated_nulls`), so the record read back under that ``iri`` does not take the value again. With *stated_only*, a default nobody wrote is omitted too, as it is for the records of `INHERITING_SLOTS`. Nested models recurse, a date becomes its ISO form, and every other value is passed through — an ``inf`` bound stays ``inf`` rather than becoming the ``null`` a JSON round-trip makes of it.

    The one place the Pydantic form of a record is turned into data, so `to_yaml` and any other consumer cannot disagree about what the record says.
    """
    import datetime
    from enum import Enum

    from pydantic import BaseModel

    from tvbo.specify.datamodel.dialect import identifier_field, stated_nulls

    def value_of(value):
        if isinstance(value, BaseModel):
            return record_dict(value)
        if isinstance(value, dict):
            return {k: value_of(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [value_of(v) for v in value]
        if isinstance(value, (datetime.date, datetime.datetime)):
            return value.isoformat()
        if isinstance(value, Enum):
            return value.value
        if isinstance(value, (np.generic, np.ndarray)):
            return value.tolist()
        return value

    fields = type(model).model_fields
    identifier = identifier_field(type(model))
    names = ([identifier] if identifier in fields else []) + [n for n in fields if n != identifier]
    nulls = stated_nulls(model)
    classes = {cls.__name__ for cls in type(model).__mro__}
    record = {}
    for name in names:
        if stated_only and name not in model.model_fields_set:
            continue
        held = getattr(model, name, None)
        inherits = isinstance(held, BaseModel) and any((cls, name) in INHERITING_SLOTS for cls in classes)
        stated = record_dict(held, stated_only=True) if inherits else value_of(held)
        if (stated is None and name not in nulls) or (isinstance(stated, (list, dict)) and not stated):
            continue
        record[fields[name].alias or name] = stated
    return record


def to_dict(obj) -> dict:
    """A datamodel object as the mapping its record states: the data `to_yaml` writes, before it is text.

    One entry point, so a caller that needs the record as data — to add a file envelope, to write a companion beside it — does not serialise to YAML and parse it back.
    """
    return record_dict(obj)


def to_yaml(obj, filepath: str | None = None) -> str:
    """Dump a datamodel object to canonical TVBO YAML, the record `to_dict` states.

    Args:
        obj (object): Datamodel object to serialize.
        filepath (str | None): Optional path to write YAML.

    Returns:
        str: File path when written to disk, otherwise the YAML string.
    """
    import pathlib

    import yaml as _yaml

    produced = _yaml.safe_dump(to_dict(obj), sort_keys=False, allow_unicode=True)
    if filepath:
        pathlib.Path(filepath).write_text(produced, encoding="utf-8")
        return filepath
    return produced


def is_name(text: str) -> bool:
    """Whether *text* can stand as an identifier: Python's own rule, minus its keywords.

    The one definition of the question, so the boundary that rewrites a string to satisfy it and the boundary that refuses a string for failing it cannot drift apart.
    """
    return bool(text) and text.isidentifier() and not keyword.iskeyword(text)


def safe_name(name: str, fallback: str = "item") -> str:
    r"""A spec string as a valid Python identifier, preserving case.

    For the free-prose slots — a stimulus ``label`` above all — which carry a human title and are rightly unconstrained. A generator that concatenates one straight into a ``class`` or ``def`` emits a module that will not parse, and the failure surfaces at import of the generated file rather than at the spelling that caused it. That constraint belongs to Python, so it is applied here where Python is emitted.

    A slot the rest of the spec *addresses* something by is the other case and not this one: it is a name in TVBO's own grammar, is held to being one where it is authored, and arrives here already an identifier — see `_reject_unnamed`. Explorations, algorithms and optimizations are addressed that way (``res.explorations.<name>``) but are still only sanitized here, so a title with a space is silently a different key on the result than in the recipe.

    Each character is tested against Python's own rule rather than against ``\W``. The two disagree — ``²`` is ``isalnum`` and so a word character, but is not valid in an identifier — and a name that survived the regex only to fail the check had to be discarded whole. Discarding is what collides: ``sweep²`` and ``run²`` both became the fallback, and two entries then share one key. Per character, they stay distinct.

    The result is still checked rather than assumed, and a name with nothing left in it falls back.
    """
    text = str(name or "")
    cleaned = "".join(char if ("a" + char).isidentifier() else "_" for char in text)
    if cleaned and cleaned[0].isdigit():
        cleaned = f"_{cleaned}"
    if keyword.iskeyword(cleaned):
        cleaned = f"{cleaned}_"
    if not is_name(cleaned) or not cleaned.strip("_"):
        return fallback
    return cleaned


DECLARING_SLOTS = (
    "parameters",
    "derived_parameters",
    "derived_variables",
    "coupling_inputs",
    "state_variables",
    "functions",
    "arguments",
)
"""The slots of a model, a coupling, an experiment or a function whose entries the code generated from it declares by name: an experiment's own `functions` among them, a coupling's `parameters`."""


def declared_names(model, slots=DECLARING_SLOTS):
    """Every name *model* declares, a model, a coupling, an experiment or a function: each entry of its *slots* and each argument of a function among them."""
    for slot in slots:
        for name, item in keyed_items(getattr(model, slot, None), slot):
            yield name
            yield from (argument for argument, _ in keyed_items(getattr(item, "arguments", None), "arguments"))


def get_func_name(model, override=None, fallback="dfun"):
    """The identifier generated code binds *model* to.

    A function for the dfun backends and a class for TVB and tvboptim, but one name either way, so the name a template emits and the name [`Dynamics.execute`](#tvbo.specify.methods.dynamics.DynamicsMethods.execute) looks up in the executed namespace cannot drift apart.

    Sanitizing is [`safe_name`](#tvbo.specify.records.safe_name)'s per-character rule rather than deletion of the two separators that happen to be common: a model named after a paper carries whatever its author wrote, and deleting separators collides (``AB-C`` and ``A-BC`` both become ``ABC``) where substituting them does not.
    """
    return override or safe_name(getattr(model, "name", None), fallback)


def jsonable(value):
    """*value* as JSON can carry it: arrays to lists, numpy scalars to Python ones, enums and generated records to their dict form, anything else to its string."""
    from jax import Array as JaxArray
    from pydantic import BaseModel

    if isinstance(value, BaseModel):
        return record_dict(value)
    if isinstance(value, JaxArray):
        value = np.asarray(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, tuple):
        return list(value)
    if hasattr(value, "__dict__"):
        return {k: v for k, v in value.__dict__.items() if not k.startswith("_")}
    return str(value)


def schema_class_of(cls) -> str:
    """The schema class *cls* is, which is not always what Python calls it.

    Every table read here is keyed by the schema — the curated database's categories, the keyed collections — and a runtime subclass is still the schema class it extends, which the generated base names.
    """
    for base in cls.__mro__:
        if base.__module__.startswith("tvbo.specify.datamodel."):
            return base.__name__
    return cls.__name__


def fields(holder) -> dict:
    """The datamodel fields of *holder*, a record or a record class; none for anything else."""
    return getattr(holder if isinstance(holder, type) else type(holder), "model_fields", {})


def strip_private_yaml_keys(text: str) -> str:
    """Drop private/runtime keys (``_source_file``, a codegen ``_coupling_key`` on a Parameter, …) from a serialized YAML at any depth, so the spec round-trips through ``from_file``. A private key line and its whole value block go too. The value block includes deeper-indented lines and a block-sequence value whose ``-`` items YAML writes at the key's own indentation (not deeper); without that case a private list-valued cache (e.g. ``_model_labels_from_bids``) would leave its items orphaned as a bare list at the document root."""
    import re as _re

    key = _re.compile(r"^(\s*)_[A-Za-z]\w*\s*:")
    kept, drop_indent = [], None
    for line in text.splitlines():
        if drop_indent is not None:
            stripped = line.strip()
            indent = len(line) - len(line.lstrip())
            same_indent_seq_item = indent == drop_indent and (stripped == "-" or stripped.startswith("- "))
            if stripped == "" or indent > drop_indent or same_indent_seq_item:
                continue
            drop_indent = None
        m = key.match(line)
        if m:
            drop_indent = len(m.group(1))
            continue
        kept.append(line)
    return "\n".join(kept) + "\n"


def shared_copy(record):
    """A deep copy of *record* that holds the same arrays as *record*: a NumPy array, a JAX array or an xarray object it reaches through records, mappings and sequences is the copy's as well, everything else is copied."""
    return copy.deepcopy(record, {id(value): value for value in everything_in(record) if _is_array(value)})


def everything_in(record):
    """Every value *record* reaches through records, mappings and sequences, itself included, once each."""
    from pydantic import BaseModel

    seen: set[int] = set()
    pending = [record]
    while pending:
        value = pending.pop()
        if id(value) in seen:
            continue
        seen.add(id(value))
        yield value
        if isinstance(value, dict):
            pending.extend(value.values())
        elif isinstance(value, (list, tuple, set, frozenset)):
            pending.extend(value)
        elif isinstance(value, BaseModel):
            pending.extend(vars(value).values())
            pending.extend((value.__pydantic_private__ or {}).values())


def _is_array(value) -> bool:
    """Whether *value* is array data that a copy shares rather than duplicates."""
    if isinstance(value, np.ndarray):
        return True
    module = type(value).__module__
    return module.startswith(("jax", "jaxlib", "xarray"))
