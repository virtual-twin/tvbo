"""The one JAX pytree registration in tvbo: a class declares which attributes are leaves and what is static, and this module flattens and rebuilds it.

A leaf is anything JAX may trace — an array, a tracer, a nested pytree such as a `Network` — and travels as a child keyed by attribute name, so the order a class lists them in never decides a treedef. Everything static travels as one canonical JSON string, which is hashable and compares by value, so two objects that differ only in their arrays share a compiled trace and two that differ in metadata do not. `register` is the only entry point; `Pytree` supplies the declaration by field name, and a class whose leaves are not fixed attributes — `Network`, whose leaves are whatever it has materialised — implements the three hooks itself.
"""

from __future__ import annotations

import functools
import json
from typing import ClassVar

import numpy as np

from tvbo.specify.records import jsonable, record_dict


class Pytree:
    """Declares a class's pytree, and registers every subclass as one when the subclass is created.

    `LEAVES` are the children, `STATIC` the metadata, and the class is rebuilt by handing both back to its constructor as keywords. A class whose leaves are not fixed attributes — a mapping, or a `Network` whose leaves are whatever it has materialised — inherits this and overrides the three hooks instead; it still registers itself by being a subclass. Registration is on the exact type, so a subclass of a pytree registers again, which is what JAX requires of it.

    Subclassing is the whole registration mechanism, so a generated class becomes a pytree by taking a behaviour mixin that inherits this, at the moment the class is created, rather than by a decorator some import has to reach first.

    Both declarations are `ClassVar`s. A bare annotation here would be collected as a field by every generated Pydantic class that takes such a mixin, which would put ``LEAVES`` in the record's dump and accept it as input.
    """

    LEAVES: ClassVar[tuple[str, ...]] = ()
    STATIC: ClassVar[tuple[str, ...]] = ()

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        register(cls)

    def _pytree_leaves(self) -> dict:
        """The children, keyed by attribute name."""
        return {name: getattr(self, name, None) for name in self.LEAVES}

    def _pytree_static(self) -> str:
        """The metadata as one canonical JSON string."""
        return json.dumps({name: getattr(self, name, None) for name in self.STATIC}, sort_keys=True, default=jsonable)

    @classmethod
    def _pytree_build(cls, static: str, leaves: dict):
        """The object again, from what `_pytree_static` and `_pytree_leaves` gave."""
        return cls(**leaves, **json.loads(static))


def _flatten(obj):
    return (obj._pytree_leaves(),), (obj._pytree_static(),)


def _unflatten(cls, aux, children):
    (static,), (leaves,) = aux, children
    return cls._pytree_build(static, leaves)


def register(cls):
    """Register *cls* with JAX through the one flatten/unflatten pair.

    JAX registers exact types, so a subclass registers itself again — which `Pytree.__init_subclass__` does for it. Registering the same class twice raises, so this is called once per class creation and nowhere else.
    """
    from jax.tree_util import register_pytree_node

    register_pytree_node(cls, _flatten, functools.partial(_unflatten, cls))
    return cls


class Bunch(Pytree, dict):
    """Dictionary with attribute access and optional JAX PyTree support.

    Extends dict to allow both ``bunch["key"]`` and ``bunch.key`` access.
    Registered as a JAX pytree whose children are its values, keyed by name, so traversal order is the sorted keys.

    Based on scikit-learn's ``sklearn.utils.Bunch``.

    See Also:
        https://scikit-learn.org/stable/modules/generated/sklearn.utils.Bunch.html
    """

    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError:
            raise AttributeError(f"'{type(self).__name__}' has no attribute '{key}'") from None

    def __setattr__(self, key, value):
        self[key] = value

    def __delattr__(self, key):
        try:
            del self[key]
        except KeyError:
            raise AttributeError(f"'{type(self).__name__}' has no attribute '{key}'") from None

    def __dir__(self):
        return list(super().__dir__()) + list(self.keys())

    def __repr__(self):
        items = ", ".join(f"{k}={v!r}" for k, v in self.items())
        return f"{type(self).__name__}({items})"

    def copy(self):
        """Return a shallow copy as a new `Bunch`.

        Returns:
            A `Bunch` containing the same key/value pairs as this instance.
        """
        return Bunch(self)

    def _pytree_leaves(self) -> dict:
        return dict(self)

    def _pytree_static(self) -> str:
        return ""

    @classmethod
    def _pytree_build(cls, static, leaves):
        return cls(leaves)


def format_pytree_as_string(
    pytree,
    name: str = "root",
    prefix: str = "",
    is_last: bool = False,
    show_numerical_only: bool = False,
    is_root: bool = True,
    hide_none: bool = False,
    show_array_values: bool = False,
) -> str:
    """Recursively formats a JAX pytree structure as a string with Unicode box-drawing characters.

    An object is shown by its attributes, leaving out the slots a record states as null (:data:`tvbo.specify.datamodel.dialect.NULLS_ATTRIBUTE`), which are bookkeeping, not state.

    Args:
        pytree (Any): The pytree to format.
        name (str): The name of the current node.
        prefix (str): Current line prefix.
        is_last (bool): Whether the current node is the last child of its parent.
        show_numerical_only (bool): If True, only show arrays and numerical types (float, int, etc.).
        is_root (bool): Whether this node is the root of the tree.
        hide_none (bool): If True, fields with None values will be hidden.
        show_array_values (bool): If True, print full array values instead of summaries.

    Returns:
        str: The formatted string representation of the pytree.
    """
    import equinox as eqx
    import jax
    import jax.numpy as jnp

    # Unicode box-drawing characters for the tree structure
    space = "    "
    branch = "│   "
    tee = "├── "
    last = "└── "

    # Initialize the result string
    result = []

    # Special handling for root element
    if is_root:
        current_prefix = ""  # Root has no prefix
        next_prefix = ""  # Children of root start without vertical bars
    else:
        # Determine the current line prefix
        current_prefix = prefix + (last if is_last else tee)
        # Determine the prefix for children
        next_prefix = prefix + (space if is_last else branch)

    # Check if the object is a string
    if isinstance(pytree, str):
        if not show_numerical_only:
            result.append(f'{current_prefix}{name}: "{pytree}"')
        return "\n".join(result)

    # Check if the object is None
    if pytree is None:
        if not hide_none and not show_numerical_only:
            result.append(f"{current_prefix}{name}: NoneType")
        return "\n".join(result)

    # Check if the object is a JAX array
    if isinstance(pytree, (jnp.ndarray, np.ndarray)):
        if show_array_values:
            result.append(f"{current_prefix}{name}: {pytree}")
        else:
            result.append(f"{current_prefix}{name}: {eqx.tree_pformat(pytree)}")
        return "\n".join(result)

    # Try to flatten the pytree
    try:
        leaves, _ = jax.tree_util.tree_flatten(pytree)
        # If it's a leaf (i.e., it has no children), format its type
        if not leaves or (len(leaves) == 1 and pytree is leaves[0]):
            # For numerical types, always display the value
            if isinstance(pytree, (int, float, bool, complex)):
                result.append(f"{current_prefix}{name}: {pytree}")
            # For other types, check filter setting
            elif not show_numerical_only:
                result.append(f"{current_prefix}{name}: {type(pytree).__name__}")
            return "\n".join(result)

        # Otherwise, format it as a container and process its children
        result.append(f"{current_prefix}{name}")

        # If it's a dictionary, iterate through its key-value pairs
        if isinstance(pytree, dict):
            items = list(pytree.items())
            for i, (key, value) in enumerate(items):
                child_result = format_pytree_as_string(
                    value,
                    str(key),
                    next_prefix,
                    i == len(items) - 1,
                    show_numerical_only,
                    False,
                    hide_none,
                    show_array_values,
                )
                if child_result:  # Only append if there's content (might be empty with show_numerical_only)
                    result.append(child_result)

        # If it's a dataclass or a custom class with __dict__ attribute
        elif hasattr(pytree, "__dict__"):
            from tvbo.specify.datamodel.dialect import NULLS_ATTRIBUTE

            items = [(key, value) for key, value in pytree.__dict__.items() if key != NULLS_ATTRIBUTE]
            for i, (key, value) in enumerate(items):
                child_result = format_pytree_as_string(
                    value,
                    key,
                    next_prefix,
                    i == len(items) - 1,
                    show_numerical_only,
                    False,
                    hide_none,
                    show_array_values,
                )
                if child_result:
                    result.append(child_result)

        # If it's a sequence (like list or tuple)
        elif hasattr(pytree, "__len__") and not isinstance(pytree, (str, bytes, bytearray)):
            for i, item in enumerate(pytree):
                child_result = format_pytree_as_string(
                    item,
                    f"[{i}]",
                    next_prefix,
                    i == len(pytree) - 1,
                    show_numerical_only,
                    False,
                    hide_none,
                    show_array_values,
                )
                if child_result:
                    result.append(child_result)

        # For other types of containers
        else:
            result.append(f"{current_prefix}{name}: {type(pytree).__name__} (unknown structure)")

    except Exception:
        # Not flattenable as a pytree, so it is a leaf.
        if isinstance(pytree, str):
            if not show_numerical_only:
                result.append(f'{current_prefix}{name}: "{pytree}"')
        # For numerical types, always display the value
        elif isinstance(pytree, (int, float, bool, complex)):
            result.append(f"{current_prefix}{name}: {pytree}")
        # For other types, check filter setting
        elif not show_numerical_only:
            result.append(f"{current_prefix}{name}: {type(pytree).__name__}")

    return "\n".join(result)


def static_spec(record, held_out=()) -> str:
    """A generated record's fields as canonical JSON, without *held_out*: the static half of its pytree, which its constructor takes back. A slot the record states as null is in it as ``null`` (:func:`~tvbo.specify.records.record_dict`), and :func:`static_record` rebuilds the record stating it. An `Equation`'s ``_code`` collapses to its text, which its constructor takes back."""

    def strip(obj):
        if isinstance(obj, dict):
            if "_code" in obj and isinstance(obj["_code"], dict) and "text" in obj["_code"]:
                return obj["_code"]["text"]
            return {k: strip(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [strip(x) for x in obj]
        return obj

    meta = record_dict(record)
    held = set(held_out)
    return json.dumps(
        strip({k: v for k, v in meta.items() if not str(k).startswith("_") and k not in held}),
        sort_keys=True,
        default=jsonable,
    )


def static_record(cls, static: str):
    """The record of class *cls* rebuilt from *static* (:func:`static_spec`), stating the nulls the flattened record stated (:func:`tvbo.specify.datamodel.dialect.restate_nulls`), so it flattens to the same static spec and JAX finds the two treedefs equal."""
    from tvbo.specify.datamodel.dialect import STATED_NULLS, restate_nulls, state_nulls
    from tvbo.specify.records import schema_class_of

    fields = restate_nulls(schema_class_of(cls), json.loads(static))
    nulls = fields.pop(STATED_NULLS, ())
    record = cls(**fields)
    state_nulls(record, nulls)
    return record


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


class LazyMaterializationWarning(UserWarning):
    """A `Network` entered a JAX transformation with arrays its companion offers still unread.

    The solver then traces nothing and reads the connectome as a constant inside the trace. Set ``TVBO_JAX_STRICT`` to make it an error.
    """
