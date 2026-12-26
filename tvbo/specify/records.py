"""Readers and helpers for any record: its collections, its plain form and what a value is written as."""

import json
import numbers

import numpy as np

from tvbo.common.pytree import Bunch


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


def record_dict(model) -> dict:
    """A generated Pydantic model as the mapping a record states it by.

    The identifier first, then the schema's own slot order, which is the order the generated class declares its fields in. A slot holding ``None`` or an empty collection is omitted: a record states what it says, and a slot nobody wrote is not part of it. A slot the record states as null, which its recipe wrote as null over the value the curated record its ``iri`` names gives it or an override set to none over a value, is written as ``null`` while it holds none (:func:`tvbo.specify.datamodel.dialect.stated_nulls`), so the record read back under that ``iri`` does not take the value again. Nested models recurse, a date becomes its ISO form, and every other value is passed through — an ``inf`` bound stays ``inf`` rather than becoming the ``null`` a JSON round-trip makes of it.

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
    record = {}
    for name in names:
        stated = value_of(getattr(model, name, None))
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


def add_to_parameters_collection(key, value, path, parameters):
    """Adds a value to a Bunch object using the provided path, without inserting a redundant sub-level.

    A Parameter may carry both a scalar ``value`` AND a nested ``distribution`` (e.g.
    ``omega_mean_hz = 10 Hz + Normal(mean, std)``): its scalar and the distribution's sub-parameters navigate through the same name. The two must coexist rather than overwrite — a scalar already stored at a name is preserved under a reserved ``value`` key when that name has to become a sub-Bunch, and a scalar written onto a name that is already a sub-Bunch is stored under ``value`` instead of clobbering the sub-tree.
    """
    current_level = parameters
    for part in path:
        if part == "parameters":
            continue
        if part == key:
            continue  # the final leaf is written after the loop; never turn it into a Bunch
        part_key = str(part) if isinstance(part, int) else part
        existing = current_level.get(part_key)
        if not isinstance(existing, Bunch):
            nested = Bunch()
            if existing is not None:
                nested["value"] = existing  # keep a scalar leaf already stored at this name
            current_level[part_key] = nested
        current_level = current_level[part_key]
    final_key = str(key) if isinstance(key, int) else key
    existing = current_level.get(final_key)
    if isinstance(existing, Bunch):
        existing["value"] = value.value  # a nested sub-tree already occupies this slot
    else:
        current_level[final_key] = value.value


def traverse_metadata(
    metadata,
    target_instance=None,
    path=None,
    callback=None,
    callback_kwargs=None,
    keys_to_exclude=(),
):
    """Recursively traverses the attributes of a metadata object, calling a callback on each Parameter."""
    if target_instance is None:
        from tvbo.specify import datamodel as tvbo_datamodel

        target_instance = tvbo_datamodel.Parameter
    if callback is None:
        callback = add_to_parameters_collection
    if callback_kwargs is None:
        callback_kwargs = {}
    if path is None:
        path = []

    def _is_datamodel_like(obj):
        try:
            mod = getattr(type(obj), "__module__", "")
            if mod.startswith("tvbo.specify.datamodel."):
                return True
            for base in type(obj).mro():
                if getattr(base, "__module__", "").startswith("tvbo.specify.datamodel."):
                    return True
        except Exception:
            pass
        return False

    if hasattr(metadata, "__dict__"):
        if isinstance(metadata, target_instance):
            if callback:
                callback(path[-1], metadata, path, **callback_kwargs)

        for attr_name, attr_value in metadata.__dict__.items():
            if attr_name in keys_to_exclude or attr_value is None:
                continue

            current_path = path + [attr_name]
            if _is_datamodel_like(attr_value):
                traverse_metadata(
                    attr_value,
                    target_instance,
                    current_path,
                    callback,
                    callback_kwargs,
                    keys_to_exclude,
                )
            elif isinstance(attr_value, list):
                for i, item in enumerate(attr_value):
                    traverse_metadata(
                        item,
                        target_instance,
                        current_path + [i],
                        callback,
                        callback_kwargs,
                        keys_to_exclude,
                    )
            elif isinstance(attr_value, dict):
                for key, value in attr_value.items():
                    traverse_metadata(
                        value,
                        target_instance,
                        current_path + [key],
                        callback,
                        callback_kwargs,
                        keys_to_exclude,
                    )
