"""Values as the Python source a program states them by."""

import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from tvbo.generate.printing.template_helpers import array_literal
from tvbo.specify.records import keyed_items, slot_of


def literal_code(value: Any) -> str:
    """The code of a literal *value* (:func:`spells_literal`): a string as it spells, anything else as its ``repr``, and NaN or an infinity, which have no literal, as ``float('nan')`` or ``float('-inf')``."""
    if isinstance(value, (str, float)) and not math.isfinite(float(value)):
        return f"float({str(value)!r})"
    return value if isinstance(value, str) else repr(value)


def observed_code(held: str, output: str | None = None) -> str:
    """The code that reads an observation the program holds as *held*: its named *output*, else its data, or the value itself where it is no container."""
    return f"{held}.{output}" if output and output != "data" else f"_obs_data({held})"


def kwargs_code(kwargs: Mapping[str, Any]) -> str:
    """*kwargs* as the code that continues a call's argument list: ``, name=value`` per entry, in order, each value as its ``repr``."""
    return "".join(f", {name}={value!r}" for name, value in kwargs.items())


def get_param_info(parameters: dict) -> tuple[list[str], dict[str, float], dict[str, str]]:
    """Extract parameter names, defaults, and shapes from a parameters collection.

    Works for both model.parameters and coupling.parameters.

    Args:
        parameters: dict-like of Parameter objects

    Returns:
        tuple: (param_names, param_defaults, param_shapes)
            - param_names: list of parameter names
            - param_defaults: dict of name -> scalar value (for DEFAULT_PARAMS)
            - param_shapes: dict of name -> shape string (only for params with shape attribute)
    """
    if not parameters:
        return [], {}, {}

    params = list(parameters.values()) if hasattr(parameters, "values") else list(parameters)
    # Consistent, deterministic parameter ordering (by name). Every emission site binds params by name (DEFAULT_PARAMS Bunch, params.<name>, override dicts) so order is purely cosmetic — sorting makes it stable across models and codegen paths, independent of how the source parameter collection was built.
    params = sorted(params, key=lambda p: str(p.name))
    param_names = [p.name for p in params]
    param_defaults = {}
    param_shapes = {}

    for p in params:
        if isinstance(p.value, (list, tuple)):
            # Array-valued constant (e.g. a mode-coupling matrix): keep the nested list; the codegen wraps it as a jnp.array, not a scalar default.
            param_defaults[p.name] = list(p.value)
        elif p.value is not None:
            param_defaults[p.name] = float(p.value)
        # A parameter with no literal `value` is simply ABSENT from the defaults: it may be free, or sourced/produced (resolved from storage, never inlined). Emission sites supply their own fallback via `.get(name, 1.0)`; inventing one here instead would erase the difference between "undeclared" and "1.0" and let a resolved operator silently emit as a scalar.
        shape = getattr(p, "shape", None)
        if shape:
            param_shapes[p.name] = str(shape)

    return param_names, param_defaults, param_shapes


def render_jax_default(value: Any) -> str:
    """Render a parameter default as a JAX-ready source literal.

    Array-valued constants (mode-coupling matrices, Gaussian-quadrature vectors) must be wrapped in ``jnp.array(...)`` so the generated dfun's arithmetic broadcasts; emitting the bare Python list would make ``scalar * list`` raise ``TypeError`` at runtime (:func:`array_literal`). A list of labels stays the list it is, and a scalar renders as its full-precision ``repr`` literal (``str``/``repr`` of a float are equivalent in Python 3, so no precision is lost).
    """
    if hasattr(value, "tolist") and not isinstance(value, (str, bytes)):
        value = value.tolist()
    return array_literal(value, "jnp") or repr(value)


def free_parameter_ref(free: dict[str, Any]) -> str:
    """The dotted reference a parsed free parameter (`parse_free_param`) was declared under, its scope joined back to its name, which `parameter_keypath` resolves to the keypath the optimizer binds."""
    scope = free.get("coupling_key") or free.get("dynamics_key")
    return f"{scope}.{free['name']}" if scope else free["name"]


def format_channel_index(indices: list[int], n_channels: int) -> str:
    """Render axis-1 channel indices as the narrowest correct index expression.

    A contiguous run yields a slice, a single channel included, so the variable dimension stays, so the common all-auxiliaries case emits the same ``n_states:`` slice as before; anything else yields an explicit index list, which preserves the declared output order under advanced indexing. An empty selection yields ``:`` (all channels) rather than raising.
    """
    if not indices:
        return ":"
    lo, hi = indices[0], indices[-1] + 1
    if indices == list(range(lo, hi)):
        return f"{lo}:" if hi == n_channels else f"{lo}:{hi}"
    return "[" + ", ".join(str(i) for i in indices) + "]"


def shape_ndim(shape_str) -> int:
    """Rank of a declared parameter shape string, e.g. ``"(n_nodes, n_nodes)"`` → 2.

    Counts the comma-separated dimensions inside the parentheses so a graph-shaped (2-D, per-edge) parameter can be told apart from a per-node (1-D) or scalar one.
    Returns 0 for an absent/empty shape.
    """
    from tvbo.specify.elaboration.shapes import shape_terms

    return len(shape_terms(shape_str) or ())


def set_literal(names: Any) -> str:
    """Python source for the set of *names*, its members sorted so the emitted bytes do not depend on ``PYTHONHASHSEED``.

    An empty collection is ``set()``, since ``{}`` is an empty dict and would change what a consumer's membership test means.
    """
    members = sorted({str(n) for n in names})
    return "{" + ", ".join(repr(n) for n in members) + "}" if members else "set()"


def materialise_lazy_params(parameters: Any, experiment: Any = None) -> dict[str, tuple]:
    """Resolve every sourced/produced parameter to a content-addressed artifact.

    A `Parameter` carrying `producer:`, `source:` or `used:` has no literal `value`, so the emission sites would otherwise fall back to a scalar default and silently drop the array — a per-node operator would become ``jnp.full(shape, 1.0)`` and the model would run with the geometry erased. Materialising here writes the array once at codegen time and lets the generated module read it back, so an operator of any size costs nothing in the generated source.

    Returns ``{param_name: (path, key)}`` for the lazy parameters only; literals and free parameters are absent. Empty when *experiment* is None, because materialising runs the producer and this must stay side-effect-free when called as a predicate.
    """
    from tvbo.specify.sources import param_io

    if not parameters or experiment is None:
        return {}
    src_file = getattr(experiment, "_source_file", None)
    src_dir = Path(src_file).parent if src_file else None

    params = list(parameters.values()) if hasattr(parameters, "values") else list(parameters)
    out: dict[str, tuple] = {}
    for p in params:
        if not param_io.is_lazy(p):
            continue
        path, key = param_io.materialise(p, source_dir=src_dir, context=experiment)
        out[str(p.name)] = (str(path), key)
    return out


def format_bounds_array(bounds: list, format: str = "jax") -> str:
    """Render a list of SymPy bound values as a code-level list literal.

    Uses the appropriate TVBO code printer so infinity is rendered correctly for any backend (``jnp.inf``, ``np.inf``, ``Inf``, …).

    Args:
        bounds: list of sympy expressions (Float / oo / -oo)
        format: target backend (``'jax'``, ``'numpy'``, ``'julia'``, …)

    Returns:
        String like ``[-10.0, -jnp.inf]`` ready for code generation.
    """
    from tvbo.generate.printing.code import get_printer

    printer = get_printer(format)
    parts = [printer.doprint(v) for v in bounds]
    return "[" + ", ".join(parts) + "]"


def coupling_param_keys(couplings: Any, key_fn: Any = None) -> dict[str, Any]:
    """Each coupling parameter's name mapped to the key of the coupling that declares it.

    *key_fn* turns a coupling's key into the one the caller addresses it by (the coupling-input name tvboptim's state is keyed on, say); without it the coupling's own key is kept. A name two couplings declare maps to the later one.
    """
    keys: dict[str, Any] = {}
    for coupling_key, coupling in keyed_items(couplings, "couplings"):
        for name, _param in keyed_items(slot_of(coupling, "parameters"), "parameters"):
            if name:
                keys[str(name)] = key_fn(coupling_key) if key_fn else coupling_key
    return keys


def max_of(terms) -> str:
    """The emitted expression for the largest of *terms*, each an emitted expression: the one term itself, or ``max(...)`` over several."""
    return f"max({', '.join(terms)})" if len(terms) > 1 else terms[0]


def times(factor) -> str:
    """The emitted suffix that scales a value by *factor*, empty at 1."""
    return "" if factor == 1.0 else f" * {factor!r}"
