#
# Module: utils.py
#
# Author: Leon Martin
# Copyright © 2024 Charité Universitätsmedizin Berlin.
# Licensed under the EUPL-1.2
#
"""TVB-Optim Template Utilities.

Reusable Python functions for tvboptim Mako templates.
Import these in template blocks to avoid code duplication.

Usage in templates:
    <%
    from tvbo.templates.tvboptim.utils import (
        safe_name, as_list, is_network_observation,
        parse_loss_function, get_observation_refs
    )
    %>
"""

import ast
import difflib
import inspect
import math
import re
from collections import ChainMap
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, NamedTuple

from tvbo.codegen.dims import (
    EDGE_DIMS,
    PositionalPairing,
    axis_symbols,
    broadcast_by_name,
    declared_output_dims,
    expression_dims,
    text_arguments,
)
from tvbo.codegen.templater import canonical_observation_ref, model_names
from tvbo.export.registry import StartKind
from tvbo.parse.text import mathematical_values, sympify
from tvbo.templates.base.utils import (  # noqa: F401  re-exported for the mako templates
    array_literal,
    distribution_family,
    initial_state_distribution,
    parse_list_elements,
    referenced,
    renders_equation,
    resolve_distribution,
    samples_over_time,
)
from tvbo.templates.base.utils import safe_name as _base_safe_name
from tvbo.utils import (  # noqa: F401  re-exported for the mako templates
    _NETWORK_EDGE_ALIASES,
    NOISE_SCOPE,
    as_list,
    edge_label,
    is_array_valued,
    keyed_items,
)

# Basic Helpers

# Import roots whose callables are JAX-traceable, so a pipeline stage calling one still fits inside a jitted/vmapped observable; anything else is host code (numpy/scipy/sklearn/...).
_JAX_TRACEABLE_MODULE_ROOTS = ("jax", "jnp", "jaxlib", "tvboptim", "tvbo", "equinox", "optax", "diffrax")


def pipeline_stage_is_host(stage: Any) -> bool:
    """True when an observation pipeline stage calls code that cannot trace under ``jit``.

    A stage's ``callable`` is emitted as ``<module>.<name>(...)`` inside the observation monitor, so whether the whole observable can be jitted/vmapped is decided by the code it names. ``Callable.traceable`` states that outright and wins when set; otherwise the import root decides, a JAX-native one (``jax.scipy.signal.fftconvolve``, ``tvboptim.observations.observation.compute_fc``) tracing and a host one (``scipy.signal``, ``numpy``) not. Inference by import root cannot see a study-local module written against the backend's array API — ``code/`` is never a library root — so a study that writes its observations in ``jax.numpy`` must say ``traceable: true`` to be believed. A wrong claim is not caught here: a host NumPy/SciPy callable declared traceable fails inside the trace instead. A stage with no ``callable`` is a rendered equation and always traces.
    """
    call = getattr(stage, "callable", None)
    declared = getattr(call, "traceable", None) if call is not None else None
    if declared is not None:
        return not bool(declared)
    module = str(getattr(call, "module", "") or "") if call is not None else ""
    if not module:
        return False
    return module.split(".", 1)[0] not in _JAX_TRACEABLE_MODULE_ROOTS


def observation_closure(observations: Mapping, roots: Iterable[str]) -> set:
    """*roots* and every observation of *observations* they reach through a ``source`` or a pipeline argument, so an observable traces only what it reads.

    *observations* maps each declared observation's name to its member. A pipeline argument reaches an observation by its bare name or by a dotted reference to one of its named outputs.
    """

    def reads(observation: Any) -> set:
        sources = (str(s.name) if hasattr(s, "name") else str(s) for s in (getattr(observation, "source", None) or []))
        found = {name for name in sources if name in observations}
        for stage in getattr(observation, "pipeline", None) or []:
            for argument in (getattr(stage, "arguments", None) or {}).values():
                if getattr(argument, "value", None) is None:
                    continue
                value = str(canonical_observation_ref(argument.value, observations))
                base = value.split(".", 1)[0]
                if value in observations:
                    found.add(value)
                elif base in observations:
                    found.add(base)
        return found

    needed: set = set()
    stack = list(roots)
    while stack:
        name = stack.pop()
        if name in needed:
            continue
        needed.add(name)
        observation = observations.get(name)
        if observation is not None:
            stack.extend(reads(observation) - needed)
    return needed


def data_source_arrays(experiment: Any) -> dict:
    """Every array an observation declares through ``data_source``, keyed by the name a pipeline argument uses to reach it (``data_source.<key>``).

    A ``data_source`` naming a Network YAML is a projection: an EEG/MEG gain, a sensor array, any matrix that links the simulated nodes to something else. Each entry records the path and the edge to read, never the numbers -- the generated module loads them once at run time, so the array is a traced constant inside the observable instead of a file the pipeline opens per cell. Paths stay as declared and are resolved against the spec directory at run time, which is what lets the same module run from the study and from an emitted kit whose ``spec/`` holds the frozen companion.

    Returns ``{key: {"path": str, "edge": str, "observation": str}}``. Keyed by edge label, so two observations projecting through the same gain share one bound array; two naming the same edge of *different* networks are a name collision the pipeline reference ``data_source.<key>`` cannot resolve, and raise here rather than binding whichever came last. The collection is read through :func:`tvbo.utils.keyed_items`, so either spelling of it is read.
    """
    out: dict[str, dict] = {}
    for name, obs in keyed_items(getattr(experiment, "observations", None), "observations"):
        ds = getattr(obs, "data_source", None)
        path = str(getattr(ds, "path", "") or "") if ds is not None else ""
        if not path or not path.endswith((".yaml", ".yml")):
            continue
        edge = str(getattr(ds, "key", "") or "gain")
        entry = {"path": path, "edge": edge, "observation": str(name or getattr(obs, "name", ""))}
        prior = out.get(edge)
        if prior is not None and prior["path"] != path:
            raise ValueError(
                f"observations {prior['observation']!r} and {entry['observation']!r} both declare "
                f"data_source key {edge!r} but name different networks ({prior['path']!r} vs {path!r}); "
                f"`data_source.{edge}` would be ambiguous — give one of them its own `key`."
            )
        out[edge] = entry
    return out


def forward_traced_observations(observations: dict, functions: Mapping | None = None) -> set[str]:
    """Names of the raw observations a forward run evaluates under ``jax.jit``, as a loss evaluates them.

    Traced and eager evaluation differ in the last bit wherever XLA folds a constant, a kernel generated from the monitor's own parameters for one, so a monitor evaluated eagerly after the run would not give the value a fit sees. A pipeline monitor whose every stage is JAX code is traced; a class reference, a dynamics observer, a streaming reduction and a pipeline with a host stage are evaluated as they are. A stage is a host stage through its own callable or through the callable of the declared Function it names in *functions*, the experiment's functions by name.
    """
    functions = functions or {}

    def is_host(index, stage):
        return pipeline_stage_is_host(stage) or pipeline_stage_is_host(functions.get(pipeline_step_name(stage, index)))

    return {
        str(name)
        for name, obs in observations.items()
        if getattr(obs, "pipeline", None)
        and not getattr(obs, "class_reference", None)
        and not getattr(obs, "dynamics", None)
        and not getattr(obs, "reduce", None)
        and not any(is_host(index, stage) for index, stage in enumerate(obs.pipeline))
    }


def has_host_pipeline(observations: Any) -> bool:
    """True when any of *observations* reaches a host callable in its pipeline.

    The collection is read through :func:`tvbo.utils.keyed_items`, so either spelling of it is read.
    """
    return any(
        pipeline_stage_is_host(stage)
        for _name, obs in keyed_items(observations, "observations")
        for stage in (getattr(obs, "pipeline", None) or [])
    )


def active_stimulus_events(experiment: Any) -> list:
    """Return the events this experiment integrates as time-domain external inputs.

    Selects stimulus/continuous/discrete events from ``experiment.events``, excluding any event that a ``fisher`` analysis observation names as its ``target``: that event is metadata for the linear-response computation (stimulated variable, node mask, swept amplitude) and is never integrated in time, so it must not emit an ExternalInput class.
    Raises ``ValueError`` when an active event's name cannot spell the ``<name>Input`` class the stimulus template emits for it, which would otherwise land as a syntax error in the generated module rather than as a message about the recipe.
    """
    items = keyed_items(getattr(experiment, "events", None), "events")

    def _is_input(ev):
        et = str(getattr(ev, "event_type", "stimulus") or "stimulus").lower()
        return ("stimul" in et) or (et in ("continuous", "discrete"))

    targets = set()
    for _name, obs in keyed_items(getattr(experiment, "observations", None), "observations"):
        an = getattr(obs, "analysis", None)
        if an is not None and str(getattr(an, "type", "") or "") == "fisher":
            t = getattr(an, "target", None)
            if t:
                targets.add(str(t))

    active = [ev for k, ev in items if _is_input(ev) and str(k) not in targets]

    for ev in active:
        cn = str(ev.name) + "Input"
        if not cn.isidentifier():
            raise ValueError(
                f"stimulus event {str(ev.name)!r} emits input class {cn!r}, which is not a "
                f"Python identifier. Name the event so that '<name>Input' is one."
            )
    return active


def is_data_driven_event(event: Any) -> bool:
    """True when an event's signal is read from a file and interpolated, rather than evaluated from an equation.

    Such an event is emitted as a ``DataInput`` subclass, so the module that holds it needs that import; a condition-triggered event keeps its own bespoke class whatever it carries.
    """
    if str(getattr(event, "event_type", "stimulus")) in ("continuous", "discrete"):
        return False
    return bool(getattr(event, "dataLocation", None))


#: One definition, shared with every other backend that has to emit an identifier.
safe_name = _base_safe_name


def get_attr(obj: Any, name: str, default: Any = None) -> Any:
    """Safe attribute access."""
    return getattr(obj, name, default) if obj else default


def spells_literal(value: Any) -> bool:
    """Whether an argument *value* is a literal, passed as written: a number, boolean or list, or a string spelling a number. Any other string names an observation or is a string of its own."""
    if not isinstance(value, str):
        return True
    try:
        float(value)
    except ValueError:
        return False
    return True


def literal_code(value: Any) -> str:
    """The code of a literal *value* (:func:`spells_literal`): a string as it spells, anything else as its ``repr``, and NaN or an infinity, which have no literal, as ``float('nan')`` or ``float('-inf')``."""
    if isinstance(value, (str, float)) and not math.isfinite(float(value)):
        return f"float({str(value)!r})"
    return value if isinstance(value, str) else repr(value)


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


def get_mode_layout(model: Any) -> tuple[int, list[str], dict[str, list[int]]]:
    """Compute the folded scalar-state layout for a (possibly multi-mode) model.

    tvboptim's solver carries a 2-D state ``(n_states, n_nodes)`` and its coupling contracts the node axis with a plain matmul, so it has no place for a third per-node mode axis. A model with ``number_of_modes > 1`` (the Stefanescu-Jirsa ReducedSet models) folds that mode axis into the state axis: each state variable ``v`` occupies ``n_modes`` contiguous scalar slots ``v__mode0 .. v__mode{M-1}``. The dfun reconstructs the ``(n_nodes, n_modes)`` mode-vector for each variable from its slots, evaluates the mode-aware equations (``mode_dot``/``mode_sum``), and scatters the per-mode derivatives back into those slots; per-mode coupling falls out of the existing 2-D matmul because each ``(var, mode)`` slot couples to the same slot across nodes.

    For a single-mode model this is the identity (one slot per variable), so the generated code is byte-for-byte unchanged.

    Returns ``(n_modes, slot_names, var_slots)`` where ``slot_names`` is the flat solver state ordering (grouped by variable, then mode) and ``var_slots`` maps each variable name to the slot indices of its modes.
    """
    var_names = list(model.state_variables.keys()) if model and model.state_variables else []
    n_modes = int(getattr(model, "number_of_modes", None) or 1)
    if n_modes <= 1:
        return 1, list(var_names), {v: [i] for i, v in enumerate(var_names)}
    slot_names: list[str] = []
    var_slots: dict[str, list[int]] = {}
    for v in var_names:
        var_slots[v] = []
        for m in range(n_modes):
            var_slots[v].append(len(slot_names))
            slot_names.append(f"{v}__mode{m}")
    return n_modes, slot_names, var_slots


def render_jax_default(value: Any) -> str:
    """Render a parameter default as a JAX-ready source literal.

    Array-valued constants (mode-coupling matrices, Gaussian-quadrature vectors) must be wrapped in ``jnp.array(...)`` so the generated dfun's arithmetic broadcasts; emitting the bare Python list would make ``scalar * list`` raise ``TypeError`` at runtime (:func:`array_literal`). A list of labels stays the list it is, and a scalar renders as its full-precision ``repr`` literal (``str``/``repr`` of a float are equivalent in Python 3, so no precision is lost).
    """
    if hasattr(value, "tolist") and not isinstance(value, (str, bytes)):
        value = value.tolist()
    return array_literal(value, "jnp") or repr(value)


def stochastic_moments(info: Mapping[str, Any]) -> tuple[float, float]:
    """The mean and spread a stochastic parameter's draw over time takes from its resolved distribution *info*: the explicit moments, else the parameter's ``default`` value and a quarter of the domain's width."""
    mean = info["mean"] if info.get("mean") is not None else info["default"]
    std = info["std"] if info.get("std") is not None else (info["hi"] - info["lo"]) / 4.0
    return mean, std


def draw_expression(
    family: str,
    key: str,
    shape: str,
    *,
    lo: float | None = None,
    hi: float | None = None,
    mean: float | None = None,
    std: float | None = None,
) -> str:
    """JAX source drawing *shape* values of one *family* under the PRNG key expression *key*: the single place a declared distribution becomes a ``jax.random`` call.

    ``uniform`` draws on [*lo*, *hi*), ``normal`` around *mean* with spread *std*, ``truncated_normal`` the same kept inside [*lo*, *hi*]. Which family a declaration means, and what stands in for a moment it leaves out, is the caller's reading (`resolve_distribution`, `distribution_family`).
    """
    if family == "uniform":
        return f"jax.random.uniform({key}, {shape}, minval={lo}, maxval={hi})"
    if family == "normal":
        return f"{mean} + {std} * jax.random.normal({key}, {shape})"
    if family == "truncated_normal":
        spread = max(std, 1e-6)
        return f"{mean} + {std} * jax.random.truncated_normal({key}, lower={(lo - mean) / spread}, upper={(hi - mean) / spread}, shape={shape})"
    raise ValueError(f"no draw is implemented for the distribution family {family!r}")


def initial_state_key(info: Mapping[str, Any]) -> str:
    """JAX source of the key one state variable's initial condition is drawn with, from *info*, its `initial_state_distribution`: the distribution's own seed, else the run's, which the emitted local ``seed`` stands in for where it is not ``None``."""
    seed = info["seed"] if info["own_seed"] else f"jnp.asarray({info['seed']} if seed is None else seed, dtype=jnp.uint32)"
    return f"jax.random.key({seed})"


def initial_condition_draw(info: Mapping[str, Any], key: str, shape: str) -> str:
    """JAX source drawing one state variable's initial condition from *info*, its `initial_state_distribution`."""
    if info["family"] == "normal":
        return draw_expression("normal", key, shape, mean=info["loc"], std=info["scale"])
    return draw_expression("uniform", key, shape, lo=info["lo"], hi=info["hi"])


_START_FILLS = {"dynamics": ("(n_nodes,)",), "coupling": ("(n_nodes,)", "(n_nodes,n_nodes)")}


def _start_shape(start: Any) -> tuple[int, str | None]:
    """The rank and the shape source a parameter start fills: the declared `shape`, one value per node for a dynamics parameter drawn without one, or none for an equation that declares none, which keeps the shape of what it reads.

    Raises where the emitted start function, which knows only ``n_nodes``, cannot size the declaration: a shape other than one value per node or, on a coupling parameter, one per connection, and a coupling parameter drawn without a shape.
    """
    from tvbo.codegen.dims import shape_code, shape_terms

    declared = getattr(start.parameter, "shape", None)
    shape = shape_code(declared) if shape_terms(declared) else None
    if shape is None and start.kind == StartKind.EQUATION:
        return 0, None
    if shape is None and start.owner_kind == "dynamics":
        return 1, "(n_nodes,)"
    if shape not in _START_FILLS[start.owner_kind]:
        raise ValueError(
            f'{start.label}: a start fills one value per node (`shape: "(n_nodes,)"`, or no shape on a dynamics parameter) or, on a coupling parameter, one per connection '
            f'(`shape: "(n_nodes, n_nodes)"`), and the parameter declares shape {declared!r}.'
        )
    return _shape_ndim(shape), shape


def _draw_code(start: Any, random_seed: int) -> tuple[str, bool, int]:
    """The JAX source that draws one parameter start, whether it follows the run's seed, and its rank; raises where the declaration does not say what to draw (`start_draw`) or a shape a draw cannot fill (`_start_shape`). A draw per trial folds the module's ``_trial`` index into its key through ``_trial_key``."""
    import zlib

    from tvbo.adapters.base import start_draw

    parameter = start.parameter
    family, spec = start_draw(start, random_seed)
    rank, shape = _start_shape(start)
    # Folded into the key so two parameters under one seed draw independently and a parameter keeps its draw when another is added.
    tag = zlib.crc32(f"{start.owner if start.owner_kind == 'coupling' else 'dynamics'}.{start.name}".encode()) & 0x7FFFFFFF
    base_key = f"jax.random.key({spec['seed']})" if spec["own_seed"] else "_key"
    key = f"jax.random.fold_in({base_key}, {tag})"
    if start.per_trial:
        key = f"_trial_key({key}, _trial)"
    moments = {field: spec[field] for field in ("lo", "hi", "mean", "std")}
    if rank == 1:
        return draw_expression(family, key, shape, **moments), not spec["own_seed"], rank
    if getattr(parameter, "value", None) is None:
        raise ValueError(
            f"{start.label}: a draw per connection fills the network's edges, and the entries off them keep the parameter's `value`, which it does not declare."
        )
    return (
        f"jnp.full({shape}, {float(parameter.value)}).at[_edges[:, 0], _edges[:, 1]].set({draw_expression(family, key, '(_edges.shape[0],)', **moments)})",
        not spec["own_seed"],
        rank,
    )


def _owner_parameter_starts(
    owner_kind: str,
    owner: str,
    starts: list,
    declared: Mapping[str, Any],
    random_seed: int,
    *,
    experiment: Any,
) -> tuple[list[dict[str, Any]], list[tuple[str, str]]]:
    """The starts of one owner in evaluation order, and the literal parameters their equations read as ``(name, source)``.

    *declared* is every parameter of the owner by name. A draw resolves through `_draw_code`; an equation is parsed against the owner's parameters, resolved after everything it reads, and rendered to JAX in the order it is written. A literal it reads is the constant `create_network` gives that parameter, so one whose value on the network comes from elsewhere (`value_elsewhere`) is refused.
    """
    from tvbo.adapters.base import value_elsewhere
    from tvbo.codegen.code import render_expression
    from tvbo.parse.expression import parse_eq

    by_name = {start.name: start for start in starts}
    resolved: dict[str, dict[str, Any]] = {}
    inputs: dict[str, str] = {}
    ranks: dict[str, int] = {}

    def literal(name: str, reader: Any) -> None:
        """Register the literal parameter *name* that *reader*'s equation reads, as the source `create_network` gives it."""
        parameter = declared[name]
        distribution = getattr(parameter, "distribution", None)
        elsewhere = value_elsewhere(parameter, owner_kind, name, experiment)
        if elsewhere is not None:
            raise ValueError(
                f"{reader.label}: its equation reads {name!r}, whose value on the network comes from {elsewhere}, while the equation is evaluated once from the declared `value`. Declare {name!r} by `value` alone, or give the parameter a `value` instead of the equation."
            )
        if getattr(parameter, "value", None) is None or (distribution is not None and samples_over_time(distribution)):
            raise ValueError(f"{reader.label}: its equation reads {name!r}, which has no literal `value` to evaluate it from.")
        shape = getattr(parameter, "shape", None)
        value = list(parameter.value) if isinstance(parameter.value, (list, tuple)) else float(parameter.value)
        ranks[name] = _shape_ndim(shape) if shape else 0
        inputs[name] = f"jnp.full({shape}, {value})" if shape and not isinstance(value, list) else render_jax_default(value)

    def resolve(name: str, chain: tuple[str, ...]) -> None:
        """Resolve the start *name* after everything its equation reads, so the emitted assignments run in order."""
        if name in resolved:
            return
        start = by_name[name]
        if name in chain:
            raise ValueError(
                f"{start.label}: its equation reads itself through {' -> '.join((*chain[chain.index(name) :], name))}."
            )
        if start.kind != StartKind.EQUATION:
            code, seeded, rank = _draw_code(start, random_seed)
            ranks[name] = rank
            resolved[name] = {
                "name": name,
                "kind": "draw",
                "code": code,
                "seeded": seeded,
                "trial": start.per_trial,
                "rank": rank,
                "reads": (),
            }
            return
        rhs = str(getattr(start.parameter.equation, "rhs", None) or "")
        reads = sorted(str(symbol) for symbol in parse_eq(rhs, parameters=list(declared)).free_symbols) if rhs else []
        unknown = [symbol for symbol in reads if symbol not in declared]
        if not rhs or unknown:
            fault = (
                f"reads {', '.join(unknown)}, which {owner_kind} {owner!r} does not declare"
                if unknown
                else "has no right-hand side"
            )
            raise ValueError(
                f"{start.label}: its equation {rhs!r} {fault}. A parameter's equation is evaluated once from the other parameters of its owner ({', '.join(sorted(declared))})."
            )
        for symbol in reads:
            if symbol in by_name:
                resolve(symbol, (*chain, name))
            elif symbol not in inputs:
                literal(symbol, start)
        rank, shape = _start_shape(start)
        needed = max((ranks[symbol] for symbol in reads), default=0)
        if needed > max(rank, 1 if owner_kind == "dynamics" else 0):
            widest = next(symbol for symbol in reads if ranks[symbol] == needed)
            holds = "one value per connection" if needed == 2 else "one value per node"
            raise ValueError(
                f"{start.label}: its equation reads {widest!r}, which holds {holds}; declare the same `shape` on the parameter."
            )
        expression = render_expression(rhs, format="jax", parameters=list(declared), preserve_order=True)
        ranks[name] = max(rank, needed)
        resolved[name] = {
            "name": name,
            "kind": "equation",
            "code": f"jnp.broadcast_to({expression}, {shape})" if shape else expression,
            "seeded": any(resolved[symbol]["seeded"] for symbol in reads if symbol in resolved),
            "trial": any(resolved[symbol]["trial"] for symbol in reads if symbol in resolved),
            "rank": ranks[name],
            "reads": tuple(reads),
        }

    for start in starts:
        resolve(start.name, ())
    return list(resolved.values()), list(inputs.items())


def resolve_parameter_starts(
    experiment: Any,
    random_seed: int,
    *,
    couplings: Mapping[str, Any],
    coupling_inputs: Mapping[str, list[str]],
) -> list[dict[str, Any]]:
    """The parameter starts a tvboptim module computes when it builds the network, one group per owner, or a refusal naming the declaration it cannot honour.

    A start is a parameter of the experiment's dynamics or of one of its couplings that declares a distribution sampled over space, drawn per node or per connection, or an equation, evaluated once from the other parameters of the same owner (`tvbo.adapters.base.parameter_starts`); a draw at every step (`per_step`) is the stochastic input the dfun and stimulus templates draw, and is left to them. Each group carries the function the module emits for its owner (``function``) and the name `create_network` binds its result to (``variable``), the literal parameters its equations read (``inputs``), its starts in evaluation order (``starts``: ``name``, ``kind``, ``code``, ``seeded``, ``trial``, ``rank``, ``reads``), whether any start follows the run's seed (``seeded``) or is drawn again for each trial of an ensemble (``trial``), whether a draw is keyed by the run's seed (``run_key``) or fills the network's edges (``edges``), and for a coupling the coupling inputs it serves (``inputs_served``, from *coupling_inputs*). A coupling start is grouped under its coupling's key in *couplings*, the couplings the template integrates, whatever alias the network declares that coupling under.

    Refused, by name: a start on a dynamics the module does not integrate, a parameter whose value something else declares as well (`tvbo.adapters.base.refuse_second_definition`), a distribution that does not say what to draw or a shape a draw cannot fill (`_draw_code`), and an equation that reads a symbol that is not a parameter of its owner, a parameter with no literal value or one whose value comes from elsewhere, or itself through other equations (`_owner_parameter_starts`).
    """
    from tvbo.adapters.base import parameter_starts, refuse_second_definition

    model = getattr(experiment, "dynamics", None)
    owners = {("dynamics", str(getattr(model, "name", None) or "dynamics")): model}
    owners.update({("coupling", str(key)): coupling for key, coupling in couplings.items()})
    declared = {
        owner: {
            str(getattr(q, "name", None) or key): q
            for key, q in keyed_items(getattr(holder, "parameters", None), "parameters")
        }
        for owner, holder in owners.items()
    }
    grouped: dict[tuple[str, str], list] = {}
    for start in (start for start in parameter_starts(experiment) if not start.per_step):
        owner = next((o for o, params in declared.items() if any(q is start.parameter for q in params.values())), None)
        if owner is None or owner[0] != start.owner_kind:
            raise NotImplementedError(
                f"{start.label}: the tvboptim module integrates the experiment's own dynamics over its couplings, and this parameter belongs to neither."
            )
        if any(seen.parameter is start.parameter for seen in grouped.get(owner, [])):
            continue
        start = start._replace(owner=owner[1])
        refuse_second_definition(start, experiment)
        grouped.setdefault(owner, []).append(start)

    groups = []
    for (owner_kind, owner), starts in grouped.items():
        ordered, inputs = _owner_parameter_starts(
            owner_kind,
            owner,
            starts,
            declared[(owner_kind, owner)],
            random_seed,
            experiment=experiment,
        )
        slug = "dynamics" if owner_kind == "dynamics" else owner
        groups.append(
            {
                "owner_kind": owner_kind,
                "owner": owner,
                "function": f"_{slug}_parameter_starts",
                "variable": f"_{slug}_starts",
                "inputs": inputs,
                "starts": ordered,
                "names": [entry["name"] for entry in ordered],
                "seeded": any(entry["seeded"] for entry in ordered),
                "trial": any(entry["trial"] for entry in ordered),
                "run_key": any(entry["kind"] == "draw" and entry["seeded"] for entry in ordered),
                "edges": any(entry["kind"] == "draw" and entry["rank"] == 2 for entry in ordered),
                "inputs_served": list(coupling_inputs.get(owner, [])) if owner_kind == "coupling" else [],
            }
        )
    return groups


def refuse_axis_on_parameter_start(
    axis: str, owner_kind: str, owner: str | None, name: str, groups: list[dict[str, Any]]
) -> None:
    """Raise where an exploration axis sweeps a parameter that declares its start, or one a start is computed from.

    The start is written when the network is built and again in every cell of a seed axis, so a swept value on the same parameter has a second claimant; and an equation is evaluated once, from the declared values, so a swept value of something it reads would not reach it.
    """
    for group in groups:
        if group["owner_kind"] != owner_kind or (owner_kind == "coupling" and group["owner"] != owner):
            continue
        for entry in group["starts"]:
            if entry["name"] == name:
                declares, does = ("equation", "computes") if entry["kind"] == "equation" else ("distribution", "draws")
                raise ValueError(
                    f"exploration axis '{axis}': parameter '{name}' also declares a{'n' if declares == 'equation' else ''} {declares}, which {does} its value when the network is built and would overwrite the swept value. "
                    f"Drop the {declares} to sweep the parameter, or drop the axis to keep the declared start."
                )
            if name in entry["reads"]:
                raise ValueError(
                    f"exploration axis '{axis}': parameter '{entry['name']}' is computed from '{name}' by its equation once, when the network is built, so the swept value would not reach it. "
                    f"Sweep '{entry['name']}' itself after dropping its equation, or drop the axis."
                )


def refuse_unknown_axis_parameter(axis: str, owner: str, name: str, declared: Iterable[str]) -> None:
    """Raise where an exploration axis sweeps a parameter its *owner* does not declare.

    The swept value would bind on a state leaf nothing reads, so every cell of the grid would run the declared values and return the same result.
    """
    known = sorted({str(n) for n in declared})
    if name in known:
        return
    close = difflib.get_close_matches(name, known, n=3)
    raise ValueError(
        f"exploration axis '{axis}': {owner} declares no parameter '{name}'"
        + (f"; did you mean {' or '.join(repr(n) for n in close)}?" if close else ".")
        + f" Declared: {', '.join(known) or 'none'}."
    )


def free_parameter_ref(free: dict[str, Any]) -> str:
    """The dotted reference a parsed free parameter (`parse_free_param`) was declared under, its scope joined back to its name, which `parameter_keypath` resolves to the keypath the optimizer binds."""
    scope = free.get("coupling_key") or free.get("dynamics_key")
    return f"{scope}.{free['name']}" if scope else free["name"]


def resolve_optimization_starts(
    optimization: Any, stage: dict[str, Any], explorations: dict[str, dict], keypath: Callable[[str], str], has_noise: bool
) -> dict[str, Any]:
    """What the code generator emits for the `starts` of *optimization* (`OptimizationStarts`), or a refusal naming what cannot be honoured.

    *stage* is its one parsed stage (`parse_free_param` entries under ``free_parameters``), *explorations* the parsed explorations by name, *keypath* the experiment's `parameter_keypath`. The result holds the optimization's ``name``, the start ``source`` (``exploration``: the best cells of the grid exploration ``exploration``, by ``criterion``, ``mode`` and ``count`` or ``fraction``, with ``ranks_observable`` true where the criterion is the exploration's observable, which its result holds under its own label; ``uniform``: ``count`` draws over every free parameter's bounds; ``declared``: one start at the declared values), ``repetitions``, ``n_parallel`` and the ``free_parameters``, each with its ``path``, ``name``, bounds (``lo``, ``hi``) and for an exploration the ``axis`` whose cell values start it, or None where it keeps its declared start.

    Refused: an exploration axis that does not sweep one of the free parameters whole, a draw for a free parameter without finite bounds, and repetitions on an experiment without noise, where every repetition would integrate the same trajectory.
    """
    from tvbo.classes.optimization import seed_name

    starts = optimization.starts
    name = str(optimization.name)
    seed = seed_name(optimization)
    seed = safe_name(seed) if seed is not None else None
    exploration = explorations.get(seed)
    if starts.repetitions > 1 and not has_noise:
        raise ValueError(
            f"optimization {name!r}: starts.repetitions {starts.repetitions} repeat each start with its own noise realisation, and the experiment declares no noise, so every repetition would be the same fit."
        )
    free = [
        {
            "path": keypath(free_parameter_ref(fp)),
            "name": fp["name"],
            "lo": fp.get("lower_bound"),
            "hi": fp.get("upper_bound"),
            "axis": None,
        }
        for fp in stage["free_parameters"]
    ]
    by_path = {fp["path"]: fp for fp in free}
    info = {
        "name": name,
        "repetitions": starts.repetitions,
        "n_parallel": normalize_n_parallel(starts),
        "free_parameters": free,
        "count": starts.n,
    }
    if exploration is not None:
        for axis in exploration["axes"]:
            label = axis.get("label", axis["name"])
            whole = not any(axis.get(flag) for flag in ("is_seed", "is_ic", "is_branch")) and axis.get("element_idx") is None
            path = axis_keypath(axis) if whole else None
            if path not in by_path:
                raise ValueError(
                    f"optimization {name!r} starts from the cells of exploration {seed!r}, and its axis {label!r} does not sweep a whole free parameter of the fit; sweep only free parameters, or fit the axis's parameter too."
                )
            by_path[path]["axis"] = label
        return {
            **info,
            "source": "exploration",
            "exploration": seed,
            "criterion": str(starts.criterion),
            "ranks_observable": str(starts.criterion) == exploration.get("observable_func"),
            "mode": starts.mode,
            "fraction": starts.fraction,
        }
    if starts.n is None:
        return {**info, "source": "declared"}
    for fp in free:
        if fp["lo"] is None or fp["hi"] is None or not math.isfinite(fp["lo"]) or not math.isfinite(fp["hi"]):
            raise ValueError(
                f"optimization {name!r}: starts.n {starts.n} draws every start uniformly over each free parameter's domain, and free parameter {fp['name']!r} declares no finite domain (lo and hi)."
            )
    return {**info, "source": "uniform"}


def refuse_initial_value_on_parameter_start(
    stages: list[dict[str, Any]], groups: list[dict[str, Any]], keypath: Callable[[str], str]
) -> None:
    """Raise where an optimization stage gives a parameter that declares its start an `initial_value` of its own.

    The declared draw or equation is where the optimizer starts, so a free parameter's `initial_value` is a second definition of that start. A free parameter is matched by the keypath it binds, *keypath* being the experiment's `parameter_keypath`, so ``noise.sigma`` never matches a dynamics ``sigma``. *stages* are the parsed optimization stages (`parse_free_param` entries under ``free_parameters``), *groups* the resolved parameter starts.
    """
    for stage in stages:
        for free in stage["free_parameters"]:
            if free.get("initial_value") is None:
                continue
            bound = keypath(free_parameter_ref(free))
            for group in groups:
                owner = f"{group['owner']}." if group["owner_kind"] == "coupling" else ""
                if bound in {keypath(owner + name) for name in group["names"]}:
                    raise ValueError(
                        f"optimization stage {stage['name']!r}: free parameter {free['name']!r} declares an `initial_value`, and the parameter also declares where it starts (a distribution or an equation of {group['owner_kind']} {group['owner']!r}), which is where the optimizer starts. "
                        "A parameter has one definition: drop the `initial_value`, or the parameter's distribution or equation."
                    )


def refuse_trial_starts_under_algorithms(exploration: str, groups: list[dict[str, Any]]) -> None:
    """Raise where *exploration* wires an algorithm into each cell and runs a trial ensemble over a parameter start drawn per trial.

    The algorithm tunes each cell once, from the cell's draw, and the cell's trials then integrate what it tuned; a trial that draws its own start would integrate a value the tuning never saw.
    """
    drawn = [
        f"parameter {entry['name']!r} of {group['owner_kind']} {group['owner']!r}"
        for group in groups
        for entry in group["starts"]
        if entry["trial"]
    ]
    if drawn:
        raise ValueError(
            f"exploration {exploration!r}: {', '.join(drawn)} is drawn per trial, and the wired algorithm tunes each cell once, from the cell's draw, so each trial would integrate a start the tuning never saw. "
            "Declare `axis: space` to tune and measure one draw per cell, or run the trial ensemble without the algorithm."
        )


def one_noise_sigma(driven: dict) -> float:
    """The one sigma at which tvboptim's `AdditiveNoise` drives every state of *driven* (state name to positive amplitude); ``0.0`` when it is empty.

    Raises:
        ValueError: *driven* holds different amplitudes, which one sigma cannot carry without losing the declared ratio between them.
    """
    if len(set(driven.values())) > 1:
        from tvbo.export import noise_backends

        raise ValueError(
            f"The noise drives {driven} at different amplitudes, and tvboptim's AdditiveNoise takes one sigma for every state it drives. "
            f"Declare one sigma shared by the driven state variables, or run the experiment on a backend that takes a per-state amplitude ({noise_backends('per_state')})."
        )
    return next(iter(driven.values()), 0.0)


_SEED_RANGE = 2**32


def refuse_seed_outside_key_range(seed: Any, where: str) -> None:
    """Raise where *seed*, which the generated module casts to the 32-bit unsigned integer that keys its PRNG, does not fit in one; *where* names the declaration for the message."""
    if not 0 <= int(seed) < _SEED_RANGE:
        raise ValueError(
            f"{where} = {seed} is outside 0 to {_SEED_RANGE - 1}: the generated module keys its draws with the seed as a 32-bit unsigned integer, which cannot hold it. Declare a seed in that range."
        )


def get_recorded_variable_names(model: Any, experiment: Any = None) -> tuple[list[str], list[str], list[str]]:
    """Compute the variable layout recorded by tvboptim's solver.

    The generated dynamics class declares ``VARIABLES_OF_INTEREST = state_names + recorded_aux`` where ``recorded_aux`` is the union of:
      * derived variables with ``record: true``,
      * model.output entries that are derived (auxiliary) variables, and
      * derived variables referenced as the ``source`` of any experiment observation (so observations of auxiliaries work without requiring users to also list them in ``model.output``).

    Returns ``(state_names, recorded_aux, all_var_names)`` where ``all_var_names`` is the runtime ordering on axis 1 of ``solution.ys`` / ``result.data`` and matches ``solution.variable_names`` produced by tvboptim >= 0.2.7.

    Args:
        model: Dynamics object (with state_variables and derived_variables), or None; a field it lacks contributes no names.
        experiment: Optional SimulationExperiment; observations are scanned when present.
    """
    # Recorded state channels follow the solver's (possibly mode-folded) layout: for number_of_modes>1 each variable contributes n_modes scalar slots.
    _, state_names, _ = get_mode_layout(model) if get_attr(model, "state_variables") else (1, [], {})
    aux_names = list(model.derived_variables.keys()) if model and getattr(model, "derived_variables", None) else []

    output_vars = get_attr(model, "output") or []
    if isinstance(output_vars, str):
        output_vars = [output_vars]
    requested_aux = [v for v in output_vars if v in aux_names]

    # Include derived variables marked with record: true
    if model and getattr(model, "derived_variables", None):
        for dv_name, dv in model.derived_variables.items():
            if getattr(dv, "record", False) and dv_name not in requested_aux:
                requested_aux.append(dv_name)

    if experiment is not None and getattr(experiment, "observations", None):
        for _, obs in keyed_items(experiment.observations, "observations"):
            # `source` is multivalued (a list) and its entries may be objects with `.name` or plain strings; unwrap each so an auxiliary read by an observation is recorded even when it is record: false (its trajectory is streamed, not a user output) and not listed in model.output. A raw str(src) would stringify the whole list and never match a derived-variable name.
            for src in as_list(getattr(obs, "source", None)):
                src_name = str(getattr(src, "name", src))
                if src_name in aux_names and src_name not in requested_aux:
                    requested_aux.append(src_name)

    all_var_names = state_names + requested_aux
    return state_names, requested_aux, all_var_names


def _state_recomputable_derived(model: Any) -> set[str]:
    """Names of derived variables recomputable from the recorded state alone.

    Each derived variable's expression — as the model's symbolic layer parsed it, in the model's own scope — is fully expanded via sympy substitution, in dependency order, so a variable is substituted into only after it has itself been expanded — down to its primitive symbols. A variable is state-recomputable iff every remaining symbol is one the post-solve realignment binds from the recorded state: a state variable, a non-stochastic parameter, a derived parameter, or ``t``.

    A whitelist, not a coupling-name blacklist: coupling inputs surface as their per-key symbols (an ``EIBLinearCoupling`` unpacks to ``c_lre`` / ``c_ffi``), not under the coupling's declared name, so a blacklist would miss them. Time-varying (stochastic) parameters are excluded too — the realignment cannot resolve them host-side. Conservative: a variable the symbolic layer holds no equation for is not recomputable, and a forward reference or a cyclic one leaves an unexpanded derived-variable symbol behind and so falls out as *not* recomputable, without a hand-rolled traversal or cycle guard.

    Shared by :func:`state_only_recorded_aux` and :func:`state_only_derived_var_names` so the two never disagree on which auxiliaries are recomputable from the state.
    """
    import sympy as sp

    dvars = model.in_dependency_order("derived_variables")
    if not dvars:
        return set()
    dparams = model.derived_parameters
    params = model.parameters
    state_vars = model.state_variables or {}

    safe = set(state_vars.keys())
    safe |= {name for name, p in params.items() if not samples_over_time(getattr(p, "distribution", None))}
    safe |= set(dparams.keys())
    safe.add("t")

    parsed = model.symbolic_system.form(notation="symbol")["derived-variables"]
    expanded: dict[str, Any] = {}
    for name in dvars:
        equation = parsed.get(str(name))
        if equation is None:
            continue
        expr = equation.rhs
        subs = {sp.Symbol(n): x for n, x in expanded.items() if sp.Symbol(n) in expr.free_symbols}
        if subs:
            expr = expr.subs(subs)
        expanded[name] = expr

    return {name for name, expr in expanded.items() if {str(s) for s in expr.free_symbols} <= safe}


def state_only_derived_var_names(model: Any) -> list[str]:
    """Derived-variable names that are provably functions of the state alone.

    Returned in dependency order, so each may only reference earlier ones — which is what the post-solve realignment needs when it binds them as locals, so a recorded auxiliary can reach the *intermediate* derived variables it depends on (e.g. a firing rate that is a function of a synaptic-current derived variable) without a ``NameError``.
    """
    recomputable = _state_recomputable_derived(model)
    return [name for name in model.in_dependency_order("derived_variables") if name in recomputable]


def state_only_dependencies(model: Any, names: Iterable[str]) -> list[str]:
    """The state-only derived variables that code computing *names* from the state has to bind, in dependency order.

    Those of *names* that are state-only (`state_only_derived_var_names`) and every derived variable they read, directly or through each other, read in the evaluated and the authored view alike, as `in_dependency_order` reads them. A state-only variable reads only state-only ones, so the walk never leaves that set.
    """
    order = state_only_derived_var_names(model)
    views = [
        model.symbolic_system.form(notation="symbol", evaluate=evaluate)["derived-variables"] for evaluate in (True, False)
    ]
    needed = set(names) & set(order)
    for name in reversed(order):
        if name in needed:
            needed |= {str(symbol) for view in views for symbol in view[name].rhs.free_symbols}
    return [name for name in order if name in needed]


def state_only_recorded_aux(model: Any, experiment: Any = None) -> list[tuple[str, int]]:
    """Recorded derived variables that are provably functions of the state alone.

    Returns ``[(name, aux_offset), ...]`` for each recorded derived variable that is state-recomputable (see :func:`_state_recomputable_derived`); ``aux_offset`` is the variable's index within the recorded-auxiliary block (trajectory channel ``len(state_names) + aux_offset``). These can be recomputed from the recorded post-step state to undo the solver's one-step auxiliary lag; coupling-dependent ones cannot (they need the in-scan coupling) and are omitted.
    """
    _, requested_aux, _ = get_recorded_variable_names(model, experiment)
    if not requested_aux or not (model.derived_variables or {}):
        return []

    recomputable = _state_recomputable_derived(model)
    return [(name, offset) for offset, name in enumerate(requested_aux) if name in recomputable]


def get_output_channels(model: Any, experiment: Any = None) -> tuple[list[int], list[str], bool]:
    """Resolve the ``sv.record``-honoring output channels for the presented result.

    tvboptim's solver records ALL states (``VARIABLES_OF_INTEREST`` = states + recorded aux) because the full trajectory is needed for observations and the algorithm warmup. The user-facing ``SimulationResult`` should instead present only ``record=True`` state channels (+ recorded auxiliaries), matching the tvb backend's ``variables_of_interest``.

    Returns ``(output_indices, output_names, is_subset)`` — the indices/names of the kept channels within the full recorded ordering (:func:`get_recorded_variable_names`), and whether that is a strict subset. For the common all-``record`` model this is the identity (``is_subset`` False), so the template emits the result unsliced.
    Modes are honored: each ``v__mode{m}`` slot inherits ``v``'s record flag.
    """
    _, _requested_aux, all_var_names = get_recorded_variable_names(model, experiment)
    n_modes, _, _ = get_mode_layout(model)
    record_flag: dict[str, bool] = {}
    for var_name, sv in (model.state_variables or {}).items():
        rec = bool(getattr(sv, "record", True))
        slots = [f"{var_name}__mode{m}" for m in range(n_modes)] if n_modes > 1 else [var_name]
        for slot in slots:
            record_flag[slot] = rec
    # Non-state channels (auxiliaries) are always kept — they are recorded only when explicitly requested, so record_flag.get(nm, True) leaves them in.
    output_indices = [i for i, nm in enumerate(all_var_names) if record_flag.get(nm, True)]
    output_names = [all_var_names[i] for i in output_indices]
    is_subset = output_indices != list(range(len(all_var_names)))
    return output_indices, output_names, is_subset


def resolve_model_output_indices(model: Any, experiment: Any = None) -> tuple[list[int], list[str]]:
    """Resolve ``model.output`` entries to channel indices in the recorded ordering.

    ``model.output`` may name state variables, auxiliary (derived) variables, or a mix of the two. The recorded ordering is the state channels followed by the auxiliaries that were actually requested (:func:`get_recorded_variable_names`), so an output's position cannot be inferred from its kind — a state output sits *before* the auxiliaries, not after them. Multi-mode state variables expand to all of their ``v__mode{m}`` slots.

    Returns ``(indices, names)`` in the declared output order, so the emitted channel order and the reported ``output_names`` always agree.

    Args:
        model: Dynamics object (with state_variables and derived_variables).
        experiment: Optional SimulationExperiment, forwarded to the layout resolver.

    Raises:
        ValueError: if an output names neither a recorded state nor a recorded auxiliary. Model construction already rejects unknown output names and every listed auxiliary is recorded by construction, so this guards the invariant against future changes to the recorded layout rather than a reachable input.
    """
    _, _, all_var_names = get_recorded_variable_names(model, experiment)
    n_modes, _, _ = get_mode_layout(model)
    state_vars = (model.state_variables or {}) if model else {}

    output_vars = model.output
    if isinstance(output_vars, str):
        output_vars = [output_vars]

    indices: list[int] = []
    names: list[str] = []
    for var in output_vars:
        if n_modes > 1 and var in state_vars:
            slots = [f"{var}__mode{m}" for m in range(n_modes)]
        else:
            slots = [var]
        for slot in slots:
            if slot not in all_var_names:
                raise ValueError(
                    f"output {var!r} is neither a state variable nor a recorded "
                    f"derived variable; recorded channels are {all_var_names}"
                )
            indices.append(all_var_names.index(slot))
            names.append(slot)
    return indices, names


def format_channel_index(indices: list[int], n_channels: int) -> str:
    """Render axis-1 channel indices as the narrowest correct index expression.

    A single channel yields a scalar index (dropping the variable dimension); a contiguous run yields a slice, so the common all-auxiliaries case emits the same ``n_states:`` slice as before; anything else yields an explicit index list, which preserves the declared output order under advanced indexing. An empty selection yields ``:`` (all channels) rather than raising.
    """
    if not indices:
        return ":"
    if len(indices) == 1:
        return str(indices[0])
    lo, hi = indices[0], indices[-1] + 1
    if indices == list(range(lo, hi)):
        return f"{lo}:" if hi == n_channels else f"{lo}:{hi}"
    return "[" + ", ".join(str(i) for i in indices) + "]"


def _shape_ndim(shape_str) -> int:
    """Rank of a declared parameter shape string, e.g. ``"(n_nodes, n_nodes)"`` → 2.

    Counts the comma-separated dimensions inside the parentheses so a graph-shaped (2-D, per-edge) parameter can be told apart from a per-node (1-D) or scalar one.
    Returns 0 for an absent/empty shape.
    """
    from tvbo.codegen.dims import shape_terms

    return len(shape_terms(shape_str) or ())


def graph_selection(network, has_delay: bool) -> tuple[bool, bool]:
    """Pick the tvboptim graph type for a (possibly delayed) network, by the source `Network.delay_source` names for its delays.

    Returns ``(use_length_graph, use_delay_graph)``:

    - **delays the network states** (`Network.states_delays`: a ``delay`` layer, a transform on ``delay``, or a delay on its explicit edges) → a delay graph over `Network.integrated_delays`, whatever else the network measures → ``(False, True)``.
    - **otherwise** → ``DenseLengthGraph`` (delays = lengths / conduction_speed, so the conduction speed is a live, sweepable and differentiable graph leaf) → ``(True, False)``.
    - **no delays** (``has_delay`` False) → ``DenseGraph`` → ``(False, False)``.
    """
    if not has_delay:
        return False, False
    use_delay_graph = network.states_delays()
    return not use_delay_graph, use_delay_graph


def refuse_interpolated_delay_function(network, every_coupling: bool = False) -> None:
    """Raise where a coupling of *network* reads between two stored steps of its history (`interpolate_delays`, or *every_coupling* for a caller that switches it on for all of them) and the network rewrites its ``delay`` by a transform.

    The function is evaluated once before the graph is built, a rounding for one, and has no slope for an interpolated delay to follow. A stored ``delay`` layer is read as it is and passes.
    """
    from tvbo.utils import network_couplings

    transforms_for = get_attr(network, "transforms_for", None)
    if not callable(transforms_for) or not transforms_for("delay"):
        return
    named = [
        str(name) for name, coupling in network_couplings(network).items() if get_attr(coupling, "interpolate_delays", False)
    ]
    if not (named or every_coupling):
        return
    asked = (
        f"coupling {', '.join(named)} declares interpolate_delays"
        if named
        else "interpolate_delays is asked of every delayed coupling"
    )
    raise NotImplementedError(
        f"{asked}, and {network} declares a transform on `delay`, which is evaluated once before the graph is built and has no slope for an interpolated delay to follow. "
        "Drop interpolate_delays, or store the delays as a `delay` layer."
    )


def _writers_of_graph_leaves(experiment, leaves: tuple, sweeps=lambda exploration: True) -> list[str]:
    """The exploration axes and free parameters of *experiment* that write one of the graph *leaves* (``speed``, ``lengths``), each named for a message; the axes only of the explorations *sweeps* admits."""
    asked = []
    for name, exploration in keyed_items(get_attr(experiment, "explorations", None), "explorations"):
        if not sweeps(exploration):
            continue
        for key, axis in keyed_items(get_attr(exploration, "space", None), "space"):
            ref = get_attr(axis, "parameter", None) or key
            if network_axis_leaf(str(ref)) in leaves:
                asked.append(f"the exploration axis {ref} of {name}")
    for name, optimization in keyed_items(get_attr(experiment, "optimizations", None), "optimizations"):
        for stage in [optimization, *as_list(get_attr(optimization, "stages", None))]:
            for free in as_list(get_attr(stage, "free_parameters", None)):
                ref = free if isinstance(free, str) else get_attr(free, "parameter", None) or get_attr(free, "name", None)
                if network_axis_leaf(str(ref)) in leaves:
                    asked.append(f"the free parameter {ref} of {name}")
    return asked


def length_clock_factor(experiment) -> float:
    """The factor that brings tract lengths onto the integration's clock, so that length over conduction speed is a delay on it (`SimulationExperiment.derived_delay_clock_factor`).

    The graph's ``lengths`` leaf holds lengths on that clock and its ``speed`` leaf the speed as declared, so a swept or fitted conduction speed stays in its own unit. Every writer of the ``lengths`` leaf scales by this factor: `create_network`, a grid exploration axis on the tract lengths, and each trial's realisation of a network built anew per trial; a writer that does not (`_unscaled_writers`) is refused where the factor is not 1. With such a writer the units alone decide the factor (`Network.length_over_speed_factor`), since the lengths the run integrates are not the ones the network holds when it is rendered.
    """
    from tvbo.classes.network import realised_per_trial

    network = get_attr(experiment, "network", None)
    if not (realised_per_trial(network) or _writers_of_graph_leaves(experiment, ("lengths",))):
        return experiment.derived_delay_clock_factor()
    factor = network.length_over_speed_factor(experiment._clock())
    _refuse_unscaled(
        experiment,
        "lengths",
        factor,
        f"the units of {network} state tract length over conduction speed",
        "Sweep the tract lengths on a grid, state the conduction speed in distance per unit of the integration's clock, or integrate in the unit length over speed gives.",
    )
    return factor


def edge_delay_clock_factor(experiment) -> float:
    """The factor that brings a delay stated on an edge, in the network's time unit, onto the integration's clock (`Network.edge_delay_clock_factor`), which the graph's ``delays`` leaf is on; a grid exploration axis on ``network.edges.delay`` is scaled by it, and a writer that does not scale (`_unscaled_writers`) is refused where it is not 1."""
    network = experiment.network
    factor = network.edge_delay_clock_factor(experiment._clock())
    _refuse_unscaled(
        experiment,
        "delays",
        factor,
        f"{network} states its delays",
        "Sweep the delays on a grid, or integrate in the network's time unit.",
    )
    return factor


def _refuse_unscaled(experiment, leaf: str, factor: float, stated: str, remedy: str) -> None:
    """Raise, naming each, where the graph's *leaf* has writers that do not scale it (`_unscaled_writers`) and *factor* is not 1; *stated* says what states the unit, *remedy* what to do instead."""
    if factor != 1.0 and (unscaled := _unscaled_writers(experiment, leaf)):
        raise NotImplementedError(
            f"{', '.join(unscaled)}: {stated} in a time unit that is {factor:g} units of the integration's clock, and these would set or report the {leaf} on that clock rather than in the unit the network states, as a grid axis is scaled. {remedy}"
        )


def restarts_over_a_branch(experiment) -> bool:
    """Whether *experiment* restarts over another experiment's recorded branch (``initial_state: {method: from_experiment, source_point: branch}``), so that each exploration cell is seeded from one branch point."""
    initial = get_attr(experiment, "initial_state", None)
    return (
        str(get_attr(initial, "method", None) or "") == "from_experiment"
        and str(get_attr(initial, "source_point", None) or "") == "branch"
    )


def bypasses_grid(experiment, exploration) -> bool:
    """Whether *exploration* runs a body that never reaches the grid binding: a strategy other than ``grid`` (``nsga2``, ``adiabatic_scan``), a sequential scan (``sweep_seeding: from_previous``), or a restart over a recorded branch (`restarts_over_a_branch`)."""
    return (
        restarts_over_a_branch(experiment)
        or str(get_attr(exploration, "strategy", None) or "grid") != "grid"
        or str(get_attr(exploration, "sweep_seeding", None) or "") == "from_previous"
    )


def _unscaled_writers(experiment, leaf: str) -> list[str]:
    """The writers of the graph's per-edge *leaf* (``lengths`` or ``delays``) that do not keep its values in the unit the network states, each named for a message: an axis of an exploration that bypasses the grid binding (`bypasses_grid`), which sets the leaf as stated, and a free parameter on the leaf, whose fitted values and history the result reports as the leaf holds them."""
    return _writers_of_graph_leaves(experiment, (leaf,), sweeps=lambda exploration: bypasses_grid(experiment, exploration))


def refuse_unrenderable_declared_delays(experiment) -> None:
    """Raise where *experiment* runs a network that states its delays (`Network.states_delays`) and the statement cannot be read, or leaves no room for something else the experiment asks.

    The emitted graph of such a network holds the stated delays themselves, computed once before it is built. A declared delay (`Network.declares_delays`) is read here once as the experiment integrates it (`SimulationExperiment.network_delays`): a ``delay`` layer in a unit that is no time, or one without values, is refused where the code is rendered and not met as an undelayed run. A layer read through a ``used:`` reference has no values until a run binds it and is read then. A network that declares its delays and is built anew for each trial (``realisation: trial``) is refused, because every trial would integrate the delays read from the first realisation. A `network.conduction_speed` or tract-length exploration axis, or a fitted conduction speed or tract length, would write a graph leaf that does not exist and move nothing, whether the delays are declared or stated on the edges. And a transform on ``delay`` under `interpolate_delays` is refused by `refuse_interpolated_delay_function`. A network that states no delay is not asked anything, and neither is one none of whose couplings is delayed, since nothing then reads a delay.
    """
    from tvbo.classes.network import realised_per_trial
    from tvbo.utils import network_couplings

    network = get_attr(experiment, "network", None)
    states_delays = get_attr(network, "states_delays", None)
    if not (callable(states_delays) and states_delays()):
        return
    if not any(get_attr(coupling, "delayed", False) for coupling in network_couplings(network).values()):
        return
    declared = network.delay_declaration()
    if declared is not None:
        if realised_per_trial(network):
            raise NotImplementedError(
                f"{network} declares its delays itself, by {declared}, and `realisation: trial`: the declared delays are read once before the graph is built, so every trial would integrate those of the first realisation. "
                "Drop `realisation: trial`, or drop the declaration to derive each trial's delays as length over conduction_speed."
            )
        if not network.delays_await_binding():
            experiment.network_delays()

    stated = " and ".join(s for s in ("a delay on its edges" if network.delay_source() == "edges" else None, declared) if s)
    asked = _writers_of_graph_leaves(experiment, ("speed", "lengths"))
    if asked:
        raise NotImplementedError(
            f"{', '.join(asked)}: {network} states its delays itself, by {stated}, so they do not follow the conduction_speed or the tract lengths while a run is under way. "
            f"Sweep or fit the delays themselves (network.edges.delay), or drop {stated} to derive them as length over conduction_speed."
        )
    refuse_interpolated_delay_function(network)


def graph_representation(network, use_length_graph: bool, has_weight_transforms: bool) -> str:
    """``"sparse"`` or ``"dense"``: the connectome representation the emitted code builds, from `Network.graph_representation` and what the network stores.

    ``sparse`` stores the connectome as BCOO so each coupling reduction is an O(nnz) edge-sum, and a companion holding the weights in csr or coo reaches the solver without a dense N x N ever being allocated. ``auto`` is sparse exactly when the stored weight matrix is sparse and nothing forces dense; ``dense`` is dense. Two things force dense: tract lengths, whose delays are ``lengths / conduction_speed`` recomputed on every pass and need ``DenseLengthGraph``'s live ``speed`` leaf, and declared weight ``transforms:``, which the emitted ``create_network`` applies as dense JAX algebra. Asked for explicitly against either, sparse is refused here rather than downgraded, since a silent downgrade discards the memory characteristic the recipe asked for.
    """
    asked = str(getattr(network, "graph_representation", None) or "auto")
    if asked == "sparse" and use_length_graph:
        raise ValueError(
            "network.graph_representation: sparse is not available for a network with tract lengths: delays are derived as lengths / conduction_speed on every forward pass, which requires DenseLengthGraph's live `speed` leaf (swept by a `network.conduction_speed` axis and differentiable), and tvboptim has no sparse length-graph counterpart. Either drop graph_representation to keep the live conduction speed, or supply explicit per-edge `delay` edge attributes instead of lengths, which sparse does support (SparseDelayGraph)."
        )
    if asked == "sparse" and has_weight_transforms:
        raise ValueError(
            "network.graph_representation: sparse is not available for a network with declared weight transforms: the emitted create_network applies them as dense algebra on the weights. Either drop graph_representation, or apply the transform to the stored matrix and drop `transforms:`."
        )
    if asked == "sparse":
        return "sparse"
    if asked == "dense" or use_length_graph or has_weight_transforms:
        return "dense"
    stored = getattr(network, "stored_format", None)
    return "sparse" if callable(stored) and stored("weight") not in (None, "dense") else "dense"


def emitted_graph(network, has_delay: bool | None = None) -> tuple[bool, bool, str]:
    """``(use_length_graph, use_delay_graph, representation)`` for *network*: the one decision the template and the run path share.

    The run path hands the emitted code its weights in the form the emitted graph takes — a BCOO for a sparse graph, a dense array otherwise — and the two cannot disagree because both ask here. *has_delay* is read off the network's couplings when not given.
    """
    from tvbo.utils import network_couplings

    if has_delay is None:
        has_delay = any(getattr(c, "delayed", False) for c in network_couplings(network).values())
    use_length_graph, use_delay_graph = graph_selection(network, has_delay)
    has_transforms = bool(weight_transform_codegen(network)[0])
    return use_length_graph, use_delay_graph, graph_representation(network, use_length_graph, has_transforms)


def resolve_coupling_spec(coupling, coupling_key, model, coupling_inputs_info, func_to_ci, n_modes=1) -> dict[str, Any]:
    """Resolve every derived field a tvboptim coupling class needs from a Coupling.

    Keeps the cfun mako template emission-only (resolution lives here, per the resolve-in-Python-not-mako convention). Covers: output dimension, incoming/local states (explicit, inferred from the pre-expression, or the model's coupling_variable states), the mode fold (a multi-mode cvar → its per-node mode slots, one output per mode), pre-expression term parsing (list decomposition + n_pre), vectorized-vs-per-edge selection, class/base names, the differentiable- delay kwarg, state-subscript aliases (``{state}_j``/``_i``) and post-recombination symbols, plus the symbol list for the JAX expression printer. Expression rendering (``jaxcode``) stays in the template.
    """
    ci_key = func_to_ci.get(coupling_key, coupling_key)
    ci_info = coupling_inputs_info.get(ci_key, {"dimension": 1, "keys": None})
    n_output = ci_info["dimension"]
    has_delay = getattr(coupling, "delayed", False)
    param_names, param_defaults, param_shapes = get_param_info(getattr(coupling, "parameters", None))

    incoming_states = getattr(coupling, "incoming_states", None) or []
    if isinstance(incoming_states, str):
        incoming_states = [incoming_states]
    incoming_states = list(incoming_states) if incoming_states else []
    local_states = getattr(coupling, "local_states", None) or []
    if isinstance(local_states, str):
        local_states = [local_states]
    local_states = list(local_states) if local_states else []

    pre_expr = getattr(coupling, "pre_expression", None) or None
    post_expr = getattr(coupling, "post_expression", None) or None

    # Infer incoming_states from the pre-expression when not explicit: match model state-variable names in the RHS, else fall back to the coupling_variable states.
    if not incoming_states and not local_states and pre_expr:
        svar_names = set()
        if model and getattr(model, "state_variables", None):
            svar_names = {
                sv if isinstance(sv, str) else getattr(sv, "name", str(sv))
                for sv in (model.state_variables.keys() if hasattr(model.state_variables, "keys") else model.state_variables)
            }
        pre_rhs = str(pre_expr.rhs) if pre_expr else ""
        for sv in svar_names:
            if sv in pre_rhs:
                incoming_states.append(sv)
        if not incoming_states:
            cvars = []
            if model and getattr(model, "state_variables", None):
                for sv_name, sv_obj in model.state_variables.items():
                    if getattr(sv_obj, "coupling_variable", False):
                        cvars.append(sv_name)
            incoming_states = cvars if cvars else [pre_rhs.strip()]

    # Mode fold (number_of_modes>1): a coupling reading a multi-mode cvar emits one coupled output per mode; resolve the source cvar to its n_modes per-node slots.
    mode_coupling = bool(n_modes > 1 and incoming_states and not local_states)
    if mode_coupling:
        src_cvar = incoming_states[0]
        incoming_states = [f"{src_cvar}__mode{m}" for m in range(n_modes)]
        n_output = n_modes

    _pre_rhs0 = str(pre_expr.rhs).strip() if pre_expr else ""
    pre_is_list = _pre_rhs0.startswith("[") and _pre_rhs0.endswith("]")
    pre_terms = parse_list_elements(_pre_rhs0) if pre_is_list else ([_pre_rhs0] if _pre_rhs0 else [])
    n_pre = len(pre_terms)
    if n_pre > 1 and n_output == 1 and referenced(["gx"], getattr(post_expr, "rhs", None)):
        raise ValueError(
            f"coupling {getattr(coupling, 'name', coupling_key)!r} sums the {n_pre} terms of its list pre-expression into the model's one coupling input, so its post-expression must recombine them from {', '.join(f'gx_{k}' for k in range(n_pre))}; `{post_expr.rhs}` reads the whole stack `gx`."
        )

    # Vectorized (matmul) vs per-edge reduction. The identity-sentinel pre() — no pre_expr, or the bare `local_states`/`incoming_states` keyword meaning "sources unchanged" — is a pure linear incoming sum (gx = W @ source): it takes the vectorized incoming-identity path however its states are declared — local-only (FastLinearCoupling), incoming-only, or both (e.g. c_glob: incoming+local same cvar). Source-only phase couplings with a real pre-expression stay per-edge (exact for any connectome) unless the coupling opts in with `vectorized: true`.
    vectorized = getattr(coupling, "vectorized", False)
    vec_identity_sentinel = (not pre_expr) or (_pre_rhs0 in ("local_states", "incoming_states"))
    if (
        not vectorized
        and (incoming_states or local_states)
        and (vec_identity_sentinel or (local_states and not incoming_states))
    ):
        vectorized = True
    vec_states = list(dict.fromkeys(incoming_states + local_states))
    # Identity source-only pre(): the sentinel resolves to "return incoming_states".
    vec_identity = vectorized and vec_identity_sentinel
    # Graph-shaped (n_nodes, n_nodes) params are per-edge; tvboptim requires them declared in EDGE_PARAMS. Read from the declared shape so it holds for optimised weights.
    edge_params = tuple(sorted(n for n in param_names if _shape_ndim(param_shapes.get(n)) == 2))

    class_name = coupling_key.replace(" ", "").replace("-", "")
    # A delayed coupling integrates over the connectome's nonzero edges (tvbo-tvboptim-compact-coupling.py.mako).
    base_class = "CompactDelayedCoupling" if has_delay else "InstantaneousCoupling"
    interp_kw = (
        "history_interpolation='linear', " if (has_delay and bool(getattr(coupling, "interpolate_delays", False))) else ""
    )

    # Target-state aliases (theta_i) referenced in post_expression.
    post_aliases_i = []
    post_is_list = False
    if post_expr:
        _post_rhs_str = str(post_expr.rhs).strip()
        post_is_list = _post_rhs_str.startswith("[") and _post_rhs_str.endswith("]")
        _post_state_list = vec_states if vectorized else local_states
        for idx, s in enumerate(_post_state_list):
            if f"{s}_i" in _post_rhs_str:
                post_aliases_i.append((f"{s}_i", idx))

    # Source/target subscript aliases ({state}_j / {state}_i) in the pre-expression.
    state_aliases_j = []
    state_aliases_i = []
    if pre_expr:
        _pre_rhs_str = str(pre_expr.rhs)
        for idx, s in enumerate(incoming_states):
            if f"{s}_j" in _pre_rhs_str:
                state_aliases_j.append((f"{s}_j", idx))
        for idx, s in enumerate(local_states):
            if f"{s}_i" in _pre_rhs_str:
                state_aliases_i.append((f"{s}_i", idx))
    alias_symbols = [a[0] for a in state_aliases_j] + [a[0] for a in state_aliases_i]
    # pre() reads a target-local state: a <state>_i alias, or x_i / local_states as whole tokens.
    uses_local = (
        bool(state_aliases_i) or bool(re.search(r"\bx_i\b", _pre_rhs0)) or bool(re.search(r"\blocal_states\b", _pre_rhs0))
    )
    gx_symbols = [f"gx_{k}" for k in range(n_pre)] if n_pre > 1 else []
    post_alias_symbols = [a[0] for a in post_aliases_i]

    all_symbols = (
        param_names
        + incoming_states
        + local_states
        + ["gx", "G", "x_i", "x_j", "incoming_states", "local_states"]
        + alias_symbols
        + gx_symbols
        + post_alias_symbols
    )
    description = getattr(coupling, "description", None) or "Auto-generated coupling function."

    return {
        "n_output": n_output,
        # The class's N_OUTPUT_STATES: pre()'s leading axis, so a factored pre that post() recombines (n_pre > 1, n_output == 1) reduces over n_pre.
        "n_output_states": n_pre if (n_pre > 1 and n_output == 1) else n_output,
        "has_delay": has_delay,
        "param_names": param_names,
        "param_defaults": param_defaults,
        "param_shapes": param_shapes,
        "incoming_states": incoming_states,
        "local_states": local_states,
        "pre_expr": pre_expr,
        "post_expr": post_expr,
        "mode_coupling": mode_coupling,
        "pre_is_list": pre_is_list,
        "pre_terms": pre_terms,
        "n_pre": n_pre,
        "vectorized": vectorized,
        "vec_states": vec_states,
        "vec_identity": vec_identity,
        "edge_params": edge_params,
        "class_name": class_name,
        "base_class": base_class,
        "interp_kw": interp_kw,
        "post_aliases_i": post_aliases_i,
        "post_is_list": post_is_list,
        "state_aliases_j": state_aliases_j,
        "state_aliases_i": state_aliases_i,
        "uses_local": uses_local,
        "gx_symbols": gx_symbols,
        "all_symbols": all_symbols,
        "description": description,
    }


def resolve_coupling_input_map(model, all_couplings):
    """Map *model*'s coupling inputs to coupling functions, the one pairing the tvboptim network dict and the coupling classes read.

    tvboptim keys coupling by coupling-input name; the schema keys by function name. Resolution order: (1) explicit ``CouplingInput.source``, (2) same name, (3) a single unmapped function broadcasts to all remaining inputs, (4) equal counts zip positionally. LOCAL inputs (``CouplingInput.local=True``, e.g. ``local_coupling``) are then dropped from the network mapping — a local term is TVB's surface/local coupling, zero for the region-based simulations tvboptim supports, so it must not be wired to the long-range connectome (the dfun binds it to 0 via its fallback).

    Returns ``(ci_coupling_map, func_to_first_ci)`` where ``ci_coupling_map`` maps ci_name -> (func_name, coupling_obj) and ``func_to_first_ci`` maps func_name to the first ci_name using it, which names the coupling's parameters in the network state and whose dimension and keys its coupling class is rendered with.
    """
    ci_coupling_map = {}
    func_to_first_ci = {}
    coupling_inputs_dict = (getattr(model, "coupling_inputs", None) or {}) if model is not None else {}
    if coupling_inputs_dict and all_couplings:
        funcs = list(all_couplings.items())
        ci_names = list(coupling_inputs_dict.keys())

        # 1. Explicit source attribute
        for ci_name in ci_names:
            ci_obj = coupling_inputs_dict[ci_name]
            src = getattr(ci_obj, "source", None)
            if src and src in all_couplings:
                ci_coupling_map[ci_name] = (src, all_couplings[src])
                func_to_first_ci.setdefault(src, ci_name)

        # 2. Same-name match
        for ci_name in ci_names:
            if ci_name not in ci_coupling_map and ci_name in all_couplings:
                ci_coupling_map[ci_name] = (ci_name, all_couplings[ci_name])
                func_to_first_ci.setdefault(ci_name, ci_name)

        # 3/4. Fallback for remaining unmapped
        unmapped_cis = [c for c in ci_names if c not in ci_coupling_map]
        unmapped_funcs = [(n, o) for n, o in funcs if n not in func_to_first_ci]
        if len(unmapped_funcs) == 1 and unmapped_cis:
            for ci_name in unmapped_cis:
                ci_coupling_map[ci_name] = unmapped_funcs[0]
            func_to_first_ci.setdefault(unmapped_funcs[0][0], unmapped_cis[0])
        elif len(unmapped_funcs) == len(unmapped_cis):
            for ci_name, (fn, co) in zip(unmapped_cis, unmapped_funcs, strict=True):
                ci_coupling_map[ci_name] = (fn, co)
                func_to_first_ci.setdefault(fn, ci_name)

    # Drop LOCAL coupling terms from the network wiring (they stay in coupling_inputs_dict so the dfun still binds the symbol to its 0.0 fallback).
    for ci_name, ci in coupling_inputs_dict.items():
        if getattr(ci, "local", False):
            ci_coupling_map.pop(ci_name, None)

    return ci_coupling_map, func_to_first_ci


def coupling_inputs_info(model) -> dict[str, dict[str, Any]]:
    """``{name: {"dimension": int, "keys": list | None}}`` for each coupling input *model* declares."""
    info = {}
    for ci_key, ci in (getattr(model, "coupling_inputs", None) or {}).items():
        keys = getattr(ci, "keys", None)
        info[ci_key] = {"dimension": getattr(ci, "dimension", 1) or 1, "keys": list(keys) if keys else None}
    return info


def coupling_input_channels(model, all_couplings) -> dict[str, int]:
    """The channel count the generated dynamics declares for each coupling input of *model* (its ``COUPLING_INPUTS``).

    An input the network wires a coupling to (`resolve_coupling_input_map`) receives that coupling's ``N_OUTPUT_STATES``, one channel per mode under the mode fold, which tvboptim checks against the declaration when it builds the network; an input no coupling feeds receives zeros of its declared ``dimension``.
    """
    info = coupling_inputs_info(model)
    channels = {name: ci["dimension"] for name, ci in info.items()}
    n_modes = get_mode_layout(model)[0]
    wired, func_to_ci = resolve_coupling_input_map(model, all_couplings)
    for ci_name, (func_name, coupling) in wired.items():
        channels[ci_name] = resolve_coupling_spec(coupling, func_name, model, info, func_to_ci, n_modes)["n_output_states"]
    return channels


def coupling_input_wiring(model: Any, couplings: Any) -> tuple[dict, Any]:
    """Which coupling feeds each of *model*'s coupling inputs, and the key tvboptim's state holds each coupling under.

    Returns ``(ci_coupling_map, state_key)``: the input → ``(coupling key, coupling)`` map of :func:`resolve_coupling_input_map`, and a function from a coupling's key to the name of the first input it feeds, which is how tvboptim keys ``state.coupling``. A coupling that feeds no input keeps its own key. Every template addressing a coupling on the state goes through this one resolution.
    """
    ci_coupling_map, first_input = resolve_coupling_input_map(model, couplings)
    return ci_coupling_map, lambda key: first_input.get(key, key) if key else None


def get_node_state_overrides(
    network: Any, n_nodes: int, state_names: list[str], default_initial_state: list[float]
) -> dict[str, list[float]]:
    """Scan network.nodes for per-node initial state overrides.

    When nodes define ``state: {theta: {value: 0.8}}`` in the YAML, build per-node arrays for state variables that differ across nodes. Entry ``k`` is the ``k``-th declared node's, the connectome matrices' row order (`Network.node_index_map`), whatever ``id`` the node carries.

    Args:
        network: Network object with .nodes list
        n_nodes: number of nodes
        state_names: ordered list of state variable names
        default_initial_state: default initial value per state variable

    Returns:
        dict of sv_name -> list of per-node values (length n_nodes)
    """
    if not network or not getattr(network, "nodes", None):
        return {}

    nodes = list(network.nodes) if not isinstance(network.nodes, list) else network.nodes
    if len(nodes) != n_nodes:
        return {}

    overrides = {}
    for i, sv_name in enumerate(state_names):
        default = default_initial_state[i]
        arr = [default] * n_nodes
        has_override = False
        for row, node in enumerate(nodes):
            node_state = getattr(node, "state", None)
            if node_state and sv_name in node_state:
                sv_obj = node_state[sv_name]
                val = float(sv_obj.value) if hasattr(sv_obj, "value") else float(sv_obj)
                arr[row] = val
                has_override = True
        if has_override:
            overrides[sv_name] = arr

    return overrides


def get_node_param_overrides(network: Any, n_nodes: int, dyn_param_defaults: dict[str, float]) -> dict[str, list[float]]:
    """Scan network.nodes for per-node parameter overrides.

    When nodes define parameters that differ from the dynamics defaults, build per-node arrays. Only parameters that differ on at least one node are returned. Entry ``k`` is the ``k``-th declared node's, the connectome matrices' row order (`Network.node_index_map`), whatever ``id`` the node carries. A parameter whose value is a vector (`is_array_valued`), such as the ``orientation`` `from_tvb` stores, holds no per-node scalar and is skipped.

    Args:
        network: Network object with .nodes list
        n_nodes: number of nodes
        dyn_param_defaults: dict of param_name -> scalar default from dynamics

    Returns:
        dict of param_name -> list of per-node values (length n_nodes)
    """
    if not network or not getattr(network, "nodes", None):
        return {}

    nodes = list(network.nodes) if not isinstance(network.nodes, list) else network.nodes
    if len(nodes) != n_nodes:
        return {}

    # Collect per-node values for every scalar parameter defined on any node
    node_params = {}  # param_name -> {row: value}
    for row, node in enumerate(nodes):
        if not getattr(node, "parameters", None):
            continue
        params = node.parameters
        if hasattr(params, "values"):
            params = params.values()
        for p in params:
            if p.value is not None and not is_array_valued(p.value):
                node_params.setdefault(str(p.name), {})[row] = float(p.value)

    # Build per-node arrays using dynamics defaults as base
    overrides = {}
    for pname, node_vals in node_params.items():
        base = dyn_param_defaults.get(pname, 1.0)
        arr = [base] * n_nodes
        for row, val in node_vals.items():
            arr[row] = val
        # Only include if at least one node differs from default
        if any(v != base for v in arr):
            overrides[pname] = arr

    return overrides


def _callable_wants(ref, argument: str, source_dir=None) -> bool:
    """Whether the transform callable *ref* points at declares *argument* by name.

    Mirrors ``Network._apply_transform`` exactly, because any difference means the kit and the runtime call the same callable with different arguments and quietly produce different matrices. That means two things beyond a plain signature lookup: ``network`` counts as wanted when the target declares ``**kwargs`` (the runtime injects it then too), and the import runs with the recipe's source dir on ``sys.path``, since a transform callable living beside the study YAML is the documented pattern and a bare import would answer False for it.

    An uninspectable target answers False: the render then emits the plain one-argument call it always did, rather than failing over a callable the kit may well resolve.

    Args:
        ref: The `Callable` reference declared on the transform.
        argument: Parameter name to test, ``"network"`` or ``"L"``.
        source_dir: The recipe's directory, put on the path for the import.
    """
    import importlib

    from tvbo.behaviour.network import _source_dir_on_path

    try:
        with _source_dir_on_path(source_dir):
            sig = inspect.signature(getattr(importlib.import_module(ref.module), ref.name))
    except Exception:
        return False
    if argument in sig.parameters:
        return True
    return argument == "network" and any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())


_KIT_EDGE_ARRAYS = {"weight": "weights", "length": "distances"}
"""Edge attributes a generated kit holds, and the `create_network` argument holding each.

A kit is self-contained, so it can only bind the matrices it is handed. The runtime can
resolve any label through `Network.matrix()`; a transform naming one of the others is
refused at render time rather than emitted as a name the kit lacks.
"""


def weight_transform_codegen(network) -> tuple[list[tuple[str, list[str]]], list[str], bool, bool]:
    """Render `transforms:` targeting weight to JAX for inlining in the generated script.

    A transform is a `Function`, so both of its forms are lowered: an `equation:` renders through the very expression the runtime evaluates (`Network.transform_expression`, which folds any mask into the reductions it scopes), and a `callable:` renders as an import of that callable plus a call. The kit therefore applies the declared transform exactly as the runtime does, but visibly, on the RAW weights the generated `create_network` is handed — raw SC stays in the network file, the transform stays declared in the spec, and the operation is in the script rather than hidden in the tvbo runtime. This helper runs only at render time, inside the tvbo environment.

    Args:
        network: The `Network` whose transforms are being lowered.

    Returns:
        A `(transforms, const_env, needs_lengths, needs_network)` tuple. `transforms` is a list of `(jax_expr, chained_env)`; `chained_env` rebinds the transform's own target from the current `weights`, so a chain composes. `const_env` binds everything bound once — other edge matrices, per-node parameter vectors, imported callables, and each argument declared with `used:`, which the script reads by name from the arrays its run hands it (`run_experiment(network_data=...)`) rather than embedding. `needs_lengths` reports whether `create_network` has to be handed real lengths. `needs_network` reports whether it has to be handed the run's `Network` as `transform_network`: a callable that takes the `network` the runtime injects is called with that object, which the run passes in (`run_experiment(transform_network=...)`) rather than the script rebuilding one of its own.

    Raises:
        ValueError: If a transform equation names a symbol that is neither an edge attribute this kit holds, a declared per-node parameter, nor a substituted argument. Failing here beats emitting an undefined name into a kit that only dies once it reaches a cluster.
    """
    import numpy as np

    from tvbo.codegen.code import render_expression
    from tvbo.codegen.transforms import edge_symbols, emit_env
    from tvbo.utils import edge_label, transform_target

    _source_dir = getattr(network, "_source_dir", None)
    node_vectors = getattr(network, "node_parameter_vectors", {}) or {}
    if hasattr(network, "sourced_transform_arguments"):
        network.sourced_transform_arguments("weight")  # raises on a name bound to two references across the chain
    if hasattr(network, "sources_layer") and network.sources_layer("weight"):
        # A sourced weight layer has no values until a run names its subject; the node list gives its size.
        n_nodes = len(network.nodes or []) or None
    else:
        raw = network.matrix("weight", apply_transforms=False) if hasattr(network, "matrix") else None
        n_nodes = None if raw is None else raw.shape[0]
    weight_names = network._layer_names("weight")
    transforms: list[tuple[str, list[str]]] = []
    const_env: list[str] = []
    const_seen: set[str] = set()
    labels_used: set[str] = set()
    needs_network = False

    def _add_const(name: str, line: str) -> None:
        if name not in const_seen:
            const_env.append(line)
            const_seen.add(name)

    def _sourced(t) -> dict:
        """The transform *t*'s own ``used:`` arguments, as the runtime binds them (:meth:`Network._sourced_arguments`)."""
        return network._sourced_arguments(t) if hasattr(network, "_sourced_arguments") else {}

    def _resolver(t):
        sourced = _sourced(t)

        def resolve(name: str) -> str:
            if name in sourced:
                return f"_network_datum({name!r})"
            label = edge_label(name) or name
            kit_label = "weight" if str(label).lower() in weight_names else label
            source = _KIT_EDGE_ARRAYS.get(kit_label)
            if source is not None:
                labels_used.add(kit_label)
                return source
            if name in node_vectors:
                vec = np.asarray(node_vectors[name]).ravel()
                if n_nodes is not None and vec.shape[0] != n_nodes:
                    raise ValueError(
                        f"weight transform {transform_target(t)!r} uses per-node parameter "
                        f"{name!r} with {vec.shape[0]} values, but the network has {n_nodes} "
                        f"nodes. The runtime skips a mismatched vector; a kit would embed it "
                        f"and broadcast it against another subject's connectome."
                    )
                return f"jnp.asarray([{', '.join(repr(float(v)) for v in vec)}]).reshape(-1, 1)"
            if network.matrix(label) is not None:
                raise ValueError(
                    f"weight transform {transform_target(t)!r} reads edge attribute {label!r}, "
                    f"which a self-contained kit is not handed. A kit holds "
                    f"{', '.join(sorted(_KIT_EDGE_ARRAYS))}; the runtime can read any label."
                )
            raise ValueError(
                f"weight transform {transform_target(t)!r} references {name!r}, which is "
                f"neither an edge attribute nor a declared per-node parameter of this network. "
                f"Declare it as a Function argument, or add it to the network."
            )

        return resolve

    for t in network.transforms_for("weight"):
        c = getattr(t, "callable", None)
        if c is not None:
            alias = "_tf_" + re.sub(r"\W", "_", f"{c.module}.{c.name}")
            _add_const(alias, f"from {c.module} import {c.name} as {alias}")
            sourced = _sourced(t)
            args = "".join(
                f", {n}=_network_datum({str(n)!r})" if str(n) in sourced else f", {n}={getattr(a, 'value', None)!r}"
                for n, a in keyed_items(getattr(t, "arguments", None), "arguments")
            )
            if _callable_wants(c, "network", _source_dir):
                needs_network = True
                args += ", network=transform_network"
            if _callable_wants(c, "L", _source_dir):
                labels_used.add("length")
                _add_const("L", f"L = {_KIT_EDGE_ARRAYS['length']}")
                args += ", L=L"
            transforms.append((f"{alias}(weights{args})", []))
            continue

        exp = network.transform_expression(t)
        if exp is None:
            continue
        expr = render_expression(exp, format="jax")
        if "jsp." in expr:
            _add_const("jsp", "import jax.scipy as jsp")
        chained, constant = emit_env(edge_symbols(exp), _resolver(t), targets=weight_names)
        for line in constant:
            _add_const(line.split(" = ", 1)[0], line)
        transforms.append((expr, chained))
    return transforms, const_env, "length" in labels_used, needs_network


def to_numeric(val: Any) -> int | float | Any:
    """Convert string to numeric if possible."""
    if isinstance(val, (int, float)):
        return val
    if isinstance(val, str):
        try:
            return int(val) if "." not in val else float(val)
        except ValueError:
            return val
    return val


def normalize_coupling_aliases(all_couplings: dict[str, Any], model: Any = None) -> dict[str, Any]:
    """Collapse duplicate keys that point to the same coupling object.

    tvbo can expose one coupling under multiple names such as the coupling function name, a coupling-input key, or an explicit CouplingInput.source. tvboptim only needs one key per distinct object, so prefer stable, user-meaningful aliases before attempting input-to-coupling mapping.
    """
    if not all_couplings:
        return {}

    ci_names = set()
    explicit_sources = set()
    if model is not None and getattr(model, "coupling_inputs", None):
        for ci_name, ci in model.coupling_inputs.items():
            ci_names.add(str(ci_name))
            source = getattr(ci, "source", None)
            if source:
                explicit_sources.add(str(source))

    def rank(key: str, coupling: Any) -> tuple[int, int, str]:
        """Rank an alias `key` for `coupling` so the preferred name sorts first.

        Builds a sort key ordering candidate aliases by preference: an explicit `CouplingInput.source` (0), a coupling-input key (1), the coupling's own `name` (2), then anything else (3). Ties break by key length and then the key string, so shorter, stable names win.

        Args:
            key: Candidate alias under which the coupling is exposed.
            coupling: The coupling object the alias points to.

        Returns:
            A `(priority, key_length, key)` tuple; lower compares as preferred.
        """
        key = str(key)
        coupling_name = str(getattr(coupling, "name", "") or "")
        if key in explicit_sources:
            return (0, len(key), key)
        if key in ci_names:
            return (1, len(key), key)
        if coupling_name and key == coupling_name:
            return (2, len(key), key)
        return (3, len(key), key)

    deduped = {}
    chosen_keys = {}
    for key, coupling in all_couplings.items():
        key = str(key)
        if coupling is None:
            deduped[key] = coupling
            continue

        coupling_id = id(coupling)
        current_key = chosen_keys.get(coupling_id)
        if current_key is None:
            chosen_keys[coupling_id] = key
            deduped[key] = coupling
            continue

        if rank(key, coupling) < rank(current_key, coupling):
            deduped.pop(current_key, None)
            deduped[key] = coupling
            chosen_keys[coupling_id] = key

    return deduped


def iter_parameter_values(parameters: Any):
    """Yield ``(name, value)`` pairs from schema Parameter collections."""
    if not parameters:
        return

    if hasattr(parameters, "items"):
        parameter_items = parameters.items()
    elif isinstance(parameters, (list, tuple)):
        parameter_items = ((getattr(parameter, "name", None), parameter) for parameter in parameters)
    else:
        parameter_items = []

    for parameter_key, parameter in parameter_items:
        parameter_name = getattr(parameter, "name", None) or parameter_key
        parameter_value = getattr(parameter, "value", parameter)
        if parameter_name is not None and parameter_value is not None:
            yield str(parameter_name), to_numeric(parameter_value)


def parameter_value(parameters: Any, name: str, default: Any = None) -> Any:
    """Return a named Parameter value from a schema collection."""
    for parameter_name, value in iter_parameter_values(parameters):
        if parameter_name == name:
            return value
    return default


def pipeline_equation_parameters(pipeline: Any) -> dict[str, Any]:
    """Collect equation parameters from all observation pipeline steps."""
    values = {}
    for step in pipeline or []:
        equation = getattr(step, "equation", None)
        if equation is None:
            continue
        for parameter_name, value in iter_parameter_values(getattr(equation, "parameters", None)):
            values[parameter_name] = value
    return values


def pipeline_argument(pipeline: Any, name: str) -> Any:
    """Return the named pipeline argument object (arguments are keyed by name)."""
    for step in pipeline or []:
        args = getattr(step, "arguments", None) or {}
        if name in args:
            return args[name]
    return None


def time_argument_ms(argument: Any, default: float) -> float:
    """Resolve a time-valued schema argument to milliseconds."""
    if argument is None or getattr(argument, "value", None) is None:
        return default
    value = float(to_numeric(argument.value))
    unit = str(getattr(argument, "unit", "") or "").lower()
    if unit in {"s", "sec", "second", "seconds"}:
        return value * 1000.0
    return value


def obs_sources(obs: Any) -> list[str]:
    """Every ``source`` entry of an observation as a string, in the order it lists them."""
    return [str(s) for s in as_list(get_attr(obs, "source"))]


def obs_source(obs: Any) -> str | None:
    """An observation's first ``source`` entry as a string, or None when it declares none."""
    return next(iter(obs_sources(obs)), None)


def obs_equation(obs: Any) -> Any:
    """The ``equation`` an observation computes over its sources, or None when it declares none with a right-hand side."""
    equation = get_attr(obs, "equation")
    return equation if get_attr(equation, "rhs") else None


def monitor_computed(obs: Any) -> bool:
    """True when only *obs*'s generated monitor computes it: a ``pipeline``, an ``equation`` or a second ``source`` stands between its value and one recorded column, so no shortcut that reads that column may stand in for it."""
    return bool(as_list(get_attr(obs, "pipeline")) or obs_equation(obs) is not None or len(obs_sources(obs)) > 1)


def is_streaming(obs: Any) -> bool:
    """True when an observation opts into streaming with ``reduce: streaming``."""
    rm = get_attr(obs, "reduce")
    return rm is not None and str(getattr(rm, "value", rm)) == "streaming"


def _integration_dt(experiment: Any) -> float | None:
    """The experiment's integration step in ms, or ``None`` when there is no grid.

    Every reducer that turns a declared period into a number of steps needs this, so it is read in one place rather than re-walking ``experiment.integration.step_size`` at each call site.
    """
    dt = get_attr(get_attr(experiment, "integration"), "step_size") if experiment is not None else None
    return float(to_numeric(dt)) if dt else None


def _reduction_init_value(sv: Any) -> float:
    """Initial scalar for an observer state: its declared ``initial_value``, else 0.0.

    An accumulator starts at its reduction identity (0.0 for a sum) and a memory state's init is irrelevant (it is overwritten on the first step), so 0.0 is the fallback — which is why this passes its own default rather than the model-state one. An observer that is a genuine ODE (the Balloon-Windkessel hemodynamics, whose blood inflow, volume and deoxyhaemoglobin rest at 1.0) declares ``initial_value`` and gets it.
    """
    from tvbo.utils import initial_value

    return initial_value(sv, default=0.0)


def _resolve_bold_stream(obs: Any, experiment: Any = None) -> dict[str, Any]:
    """Lift a streaming ``(init, update, finalize)`` BOLD reducer from an HRF-Volterra pipeline observation marked ``reduce: streaming``.

    The materialised ``bold`` pipeline (HRF kernel -> stride decimation -> prepend the downsampled transient -> ``'valid'`` HRF convolution -> Volterra scaling -> subsample at the TR) is recast as a block reducer: a downsampled-history ring buffer folds each integration block, ``strided_convolve`` evaluates the HRF convolution ONLY at the TR boundaries, and the Volterra-scaled samples are written into a preallocated BOLD buffer — so the full trajectory is never held. Byte-identical to the pipeline value to f64 rounding (``strided_convolve`` is ~1e-12 vs the FFT ``fftconvolve``), with no FFT buffer. Streamable only when the decimation is a pure ``subsample`` stride;
    ``temporal_average`` is an averaging window (even ``period_samples == 1`` shifts by one sample — it reproduces tvboptim TemporalAverage, not identity) and raises.

    Returns a reduction dict tagged ``kind: 'convolution'`` carrying the lifted constants (source, HRF-kernel call, decimation stride, TR stride, and the code of a declared ``volterra_transform`` step over the convolution, else ``None``); the convolution branch of ``render_reduction`` emits the reducer from it. Called bare (no ``experiment``) only as the ``is this streaming?`` predicate — that path stays side-effect-free and returns the tag without resolving function defaults.
    """
    name = str(get_attr(obs, "name", "observation"))
    source = obs_source(obs)
    red: dict[str, Any] = {"kind": "convolution", "source": source}
    if experiment is None:
        # Predicate call ("is this a streaming reduction?"): stay side-effect-free and skip the function-default lookups that need the experiment. Non-None is enough.
        return red

    pipeline = as_list(get_attr(obs, "pipeline"))
    if not pipeline:
        raise ValueError(
            f"Observation {name!r} declares reduce: streaming but has no pipeline; "
            "streaming is currently supported for the HRF-Volterra BOLD pipeline only."
        )
    _fns = functions_by_name(experiment)
    _func = _fns.get

    def _fname_of(step):
        fn = get_attr(step, "function")
        return str(get_attr(fn, "name", fn)) if fn is not None else None

    def _step_by_func(fname):
        return next((st for st in pipeline if _fname_of(st) == fname), None)

    def _arg_val(argcoll, key):
        for k, a in keyed_items(argcoll, "arguments"):
            if str(k) == key:
                return get_attr(a, "value", a)
        return None

    def _step_or_func_arg(fname, key, default=None):
        st = _step_by_func(fname)
        v = _arg_val(get_attr(st, "arguments"), key) if st is not None else None
        if v is None:
            v = _arg_val(get_attr(_func(fname), "arguments"), key)
        return default if v is None else v

    # HRF kernel: the kernel-generator step (its Function carries a `time_range`). Reuse the emitted kernel function so the streaming kernel is byte-identical to the pipeline's; forward the step's literal arguments, else the function's own defaults.
    kernel_step = next(
        (st for st in pipeline if _func(_fname_of(st)) is not None and get_attr(_func(_fname_of(st)), "time_range")),
        None,
    )
    if kernel_step is None:
        raise ValueError(
            f"Observation {name!r} declares reduce: streaming but its pipeline has no HRF "
            "kernel generator (a Function with a time_range); cannot lift a streaming BOLD reducer."
        )
    kernel_fname = _fname_of(kernel_step)
    _kw = []
    for _k, _a in (
        (get_attr(kernel_step, "arguments") or {}).items()
        if hasattr(get_attr(kernel_step, "arguments") or {}, "items")
        else []
    ):
        _v = get_attr(_a, "value", None)
        if _v is not None and not isinstance(_v, str):
            _kw.append(f"{_k}={_v}")
    red["kernel_call"] = f"{kernel_fname}({', '.join(_kw)})"

    from tvbo.adapters.observation_sampling import sampling_kind

    # The decimation MUST be a pure subsample stride: an averaging window, a `temporal_average` function or a `window_mean` equation, is not the sample the reducer keeps, so it cannot be streamed faithfully.
    if _step_by_func("temporal_average") is not None or any(
        sampling_kind(get_attr(get_attr(st, "equation"), "rhs")) == "window" for st in pipeline
    ):
        raise ValueError(
            f"Observation {name!r}: reduce: streaming requires a subsample decimation, but the "
            "pipeline decimates with an averaging window. Replace it with a subsample step, e.g. a function "
            "`subsample: {equation: {rhs: 'subsample(data, step - 1, step)'}}` and `step: <stride>`."
        )

    # Decimation stride (ds_steps, raw integration steps per downsampled sample) and TR stride (downsampled samples per BOLD repetition time) are GRID-DERIVED: the HRF kernel is sampled on the model's `downsample_period` grid, so on an integration grid with a different `dt` the neural signal must be decimated to that same grid before convolving, and the TR subsample counts downsampled samples. A pipeline's hardcoded subsample `step` / strided `stride` are grid-specific (they assume one dt) and wrong on another grid — so derive from `downsample_period`, the observation's TR (`period`) and `dt` when available, falling back to the declared strides only when they are not.
    _dt = _integration_dt(experiment)
    _dsp = get_attr(obs, "downsample_period")
    _dsp = float(to_numeric(_dsp)) if _dsp else None
    _period = get_attr(obs, "period")
    _period = float(to_numeric(_period)) if _period is not None else None

    if _dsp is not None and _dt:
        ds_steps = int(round(_dsp / _dt))
    else:
        ds_steps = int(to_numeric(_step_or_func_arg("subsample", "step", 1) or 1))
    red["ds_steps"] = max(1, ds_steps)
    if _dsp is None or not _dt:
        _ds_origin = "its subsample step"
    elif abs(red["ds_steps"] * _dt - _dsp) <= 1e-9 * _dsp:
        _ds_origin = "its downsample_period"
    else:
        _ds_origin = f"its downsample_period of {_dsp:g} ms rounded to {red['ds_steps']} integration steps of {_dt:g} ms; a step_size that divides it keeps the two grids one"
    _assert_kernel_on_decimated_grid(
        name, kernel_fname, get_attr(kernel_step, "arguments"), _fns, red["ds_steps"], _dt, _ds_origin
    )

    if _period is not None and _dt:
        red["tr_stride"] = int(round(_period / (red["ds_steps"] * _dt)))
    else:
        # Un-fused pipeline subsamples at the TR with a `subsample_bold` step (arg `s`); the fused strided pipeline folds it into the strided convolution `stride`.
        _tr = (
            _step_or_func_arg("subsample_bold", "s", None)
            or _step_or_func_arg("strided_hrf", "stride", None)
            or _step_or_func_arg("strided_convolve", "stride", None)
        )
        if _tr is None:
            raise ValueError(
                f"Observation {name!r}: reduce: streaming could not determine the TR stride "
                "(no `period`+`dt`, nor a subsample_bold `s` / strided `stride`, available)."
            )
        red["tr_stride"] = int(to_numeric(_tr))

    # The Volterra BOLD scaling, only where the pipeline declares a `volterra_transform` step: that step's own code over the convolution `_conv`, so the streamed samples are the materialised ones bit for bit.
    _vstep = next(
        (
            st
            for st in pipeline
            if str(get_attr(st, "name", "")) == "volterra_transform" or _fname_of(st) == "volterra_transform"
        ),
        None,
    )
    red["scaling"] = None if _vstep is None else _streamed_step_code(_vstep, obs, name, _fns, _dt, pipeline)
    # Resolved here rather than from the emitted kernel array, so the reducer can state its warm-up as a literal a caller reads before any kernel is built. Without a `dt` the span cannot be counted in steps, and the caller is told there is no bound rather than a wrong one.
    red["warmup_steps"] = (
        kernel_support_steps(_fname_of(kernel_step), get_attr(kernel_step, "arguments"), _fns, _dt) if _dt else 0
    )
    return red


def _streamed_step_code(step: Any, obs: Any, name: str, fns: dict[str, Any], dt: Any, pipeline: list) -> str:
    """The code a streaming reducer emits for a pointwise pipeline *step* over the convolution ``_conv``: what the materialised pipeline emits for the same step, with the step that feeds it read from ``_conv``.

    A step naming a declared Function is that function's call, as the materialised pipeline calls it; any other is its own equation in the authored operation order (:func:`equation_step_code`). Either way the streamed value is the materialised one bit for bit. An argument the reducer cannot supply, anything but the step's input or a literal, raises rather than being guessed.

    The step is followed on the axes the reducer computes the convolution on, :data:`_REDUCTION_DIMS` of a convolution, as the materialised step is followed on its own input (:func:`_step_axes`), and an equation whose operands that lays by name is laid on them, as the materialised monitor lays its own. A function whose equation would be laid there is refused: its laid copies are the materialised monitor's, made for that monitor's input, whose axes are not the convolution's.
    """
    position = next(i for i, st in enumerate(pipeline) if st is step)
    step_name = pipeline_step_name(step, position)
    where = f"Observation {name!r} step {step_name!r}"
    before = pipeline[position - 1] if position else None
    feeds = {"data"}
    for fed in (
        get_attr(step, "input"),
        before is not None and (get_attr(before, "output") or pipeline_step_name(before, position - 1)),
    ):
        if fed:
            feeds.add(str(fed))
    dims = _REDUCTION_DIMS["convolution"]
    try:
        laid = _step_axes(
            step,
            _step_holder(step, fns),
            [dims],
            dict.fromkeys(feeds, dims),
            obs_by_name={},
            read_as_input=(),
            carriers={},
            functions=fns,
        )[1]
    except ValueError as error:
        raise ValueError(f"{where}: {error}") from None
    if step_name in fns:
        if laid is not None:
            raise ValueError(
                f"{where}: a streamed reducer calls {step_name!r} on the convolution, on {list(dims)}, where its equation lays its operands by name, and only the materialised monitor's input has a copy laid for it; write the scaling as the step's own equation."
            )
        fdef = fns[step_name] if get_attr(step, "function") else None
        arguments = {}
        for source in (get_attr(fdef, "arguments"), get_attr(step, "arguments")):
            for key, argument in keyed_items(source, "arguments"):
                if get_attr(argument, "value") is not None:
                    arguments[str(key)] = get_attr(argument, "value")
        parts = []
        for key, value in arguments.items():
            if isinstance(value, str) and value in feeds:
                parts.append(f"{key}=_conv")
            elif isinstance(value, str) and value.replace(".", "").replace("-", "").replace("_", "").isdigit():
                parts.append(f"{key}={value}")
            elif not isinstance(value, str):
                parts.append(f"{key}={value!r}")
            else:
                raise ValueError(
                    f"{where}: a streamed reducer supplies only the step's input and literals, not {key}={value!r}."
                )
        return f"{step_name}({', '.join(parts) or '_conv'})"
    equation = get_attr(step, "equation")
    if equation is None or not get_attr(equation, "rhs"):
        raise ValueError(
            f"{where} declares no equation and names no declared Function, so a streamed reducer has nothing to emit for it."
        )
    literals, derived = equation_constants(equation)
    return equation_step_code(
        get_attr(equation, "rhs"),
        "_conv",
        {
            **dict(iter_parameter_values(get_attr(obs, "parameters"))),
            **literal_arguments(argument_values(get_attr(step, "arguments"))),
            **literals,
        },
        derived,
        observation_scalars(dt, get_attr(obs, "period"), get_attr(obs, "downsample_period")),
        where,
        functions=fns,
        dims=dims,
        laid_axes=getattr(laid, "env", None),
    )


def pipeline_step_name(func_call: Any, index: int) -> str:
    """The name the pipeline step at position *index* goes by: the function it references, else its inline callable's output or name, else its own name, else ``step<index>``, its place in the pipeline."""
    func_ref = get_attr(func_call, "function")
    if func_ref:
        return str(func_ref) if isinstance(func_ref, str) else str(get_attr(func_ref, "name", func_ref))
    inline_callable = get_attr(func_call, "callable")
    if inline_callable:
        return str(get_attr(func_call, "output") or get_attr(inline_callable, "name") or "callable_step")
    return get_attr(func_call, "name", "step") or f"step{index}"


def parse_reference(
    val: Any,
    observations: Any = (),
    var_names: Sequence[str] = (),
    step_names: Any = None,
    current_obs_name: str | None = None,
) -> tuple[str, Any]:
    """What a pipeline argument's value or a step's declared input *val* refers to, as ``(kind, reference)``.

    The kinds are ``input``, a pipeline local, ``integration``, the simulation's result or settle, ``network``, a network property, and ``data_source``, an array the observation declares through ``data_source`` and binds at run time, each read from ``<kind>.<key>`` as ``key``; ``step``, an earlier step's output among *step_names*, or ``<current_obs_name>.<key>``; ``observation``, a named output ``<observation>.<key>`` of one of *observations*, as ``(observation, key)``; ``source_data``, one of *observations* itself; ``statevar``, one of the recorded *var_names*, as its column; and ``literal``, the value itself, a number where text spells one.
    """
    if not isinstance(val, str):
        return ("literal", val)
    if "." in val and not val.replace(".", "").replace("-", "").replace("_", "").isdigit():
        prefix, key = val.split(".", 1)
        if prefix in ("input", "integration", "network", "data_source"):
            return (prefix, key)
        if current_obs_name and prefix == current_obs_name:
            return ("step", key)
        if prefix in observations:
            return ("observation", (prefix, key))
    if step_names and val in step_names:
        return ("step", val)
    if val in observations:
        return ("source_data", val)
    if val in var_names:
        return ("statevar", var_names.index(val))
    try:
        return ("literal", float(val) if "." in val else int(val))
    except ValueError:
        return ("literal", val)


def step_output_names(output: Any, name: str) -> list[str]:
    """The names a pipeline step's outputs go by, in order: those its declared *output* lists, comma-separated, else *name*, the name the step goes by (:func:`pipeline_step_name`)."""
    return [o.strip() for o in str(output or name).split(",")]


def observations_read(obs_list: Sequence[Mapping], observations: Any, var_names: Sequence[str]) -> dict[str, set[str]]:
    """The observations each of *obs_list*'s pipeline steps read through their arguments (:func:`parse_reference`), by bare name or by a named output (``psd.frequencies``), keyed by the reading observation's name; a monitor builds the monitors of those it reads.

    Raises:
        ValueError: Observations read one another in a ring, one reading itself included, so none of them can be computed first; naming the ring.
    """
    from graphlib import CycleError, TopologicalSorter

    reads = {}
    for info in obs_list:
        pipeline = info["pipeline"]
        steps = {s["name"] for s in pipeline} | {o for s in pipeline for o in step_output_names(s.get("output"), s["name"])}
        refs = [
            parse_reference(v, observations, var_names, steps, info["name"])
            for s in pipeline
            for v in (s.get("arguments") or {}).values()
        ]
        reads[info["name"]] = {
            ref if kind == "source_data" else ref[0] for kind, ref in refs if kind in ("observation", "source_data")
        }
    try:
        TopologicalSorter(reads).prepare()
    except CycleError as exc:
        raise ValueError(
            f"Observations {' -> '.join(map(repr, exc.args[1]))} read one another's values through their step arguments, so none of them can be computed first; read the source or an earlier step instead."
        ) from exc
    return reads


def step_input(declared: Any, names: Sequence[str], outputs: Sequence[Sequence[str]]) -> str | None:
    """The output a pipeline step reads, of the steps before it, which go by *names* and write *outputs* (:func:`step_output_names`), or None where it reads the pipeline's own input.

    A *declared* ``input`` names an earlier step, whose last output it reads, ``integration.*``, the pipeline's own input, or an output by its name. Without one the first step reads the pipeline's own input and every later one the last output of the step before it.
    """
    if not declared:
        return outputs[-1][-1] if outputs else None
    if str(declared) in names:
        return outputs[list(names).index(str(declared))][-1]
    return None if parse_reference(declared)[0] == "integration" else str(declared).strip()


def functions_by_name(experiment: Any) -> dict[str, Any]:
    """The experiment's functions keyed by name, whichever form the slot holds."""
    return {str(k): v for k, v in keyed_items(get_attr(experiment, "functions"), "functions")}


def kernel_time_range(
    step_name: str, step_arguments: Any, fns: dict[str, Any]
) -> tuple[float, float | None, float | None, str] | None:
    """``(lo, hi, spacing, form)`` of a kernel generator's ``time_range``, or ``None`` for a step that is not a kernel generator.

    The spacing follows the three ways the generator samples itself (``function-def.mako``): ``n`` samples ``linspace(lo, hi, n)``, spaced ``(hi - lo) / (n - 1)``; ``step`` samples ``arange(lo, hi, step)``, spaced ``step``; with neither, it steps by its own ``dt`` argument. Each quantity may be a literal, an argument's name or an expression over the arguments, resolved against the call's own arguments first, then the function's defaults; one that does not resolve is ``None``, and ``form`` names the declaration the spacing rests on so a caller can say which one, ``time_range.hi`` where an ``n`` spacing fails on its bound. Every declared argument is a symbol of its own, so one without a value stays unresolved even where its name is also a sympy constant (``E``, ``I``, ``N``).
    """
    import sympy

    fn_def = fns.get(str(step_name))
    time_range = get_attr(fn_def, "time_range") if fn_def is not None else None
    if not time_range:
        return None
    symbols, known = {}, {}
    for source in (get_attr(fn_def, "arguments"), step_arguments):
        for key, entry in keyed_items(source or {}, "arguments"):
            symbols[str(key)] = sympy.Symbol(str(key))
            value = to_numeric(get_attr(entry, "value", entry))
            if isinstance(value, (int, float)):
                known[str(key)] = float(value)

    def _resolved(expr, default=None):
        if expr is None:
            return default
        value = to_numeric(expr)
        if isinstance(value, (int, float)):
            return float(value)
        try:
            out = sympify(str(expr), locals=symbols).subs({symbols[k]: v for k, v in known.items()})
            return float(out) if getattr(out, "is_number", False) else default
        except (sympy.SympifyError, TypeError, ValueError, AttributeError):
            return default

    lo, hi = _resolved(get_attr(time_range, "lo"), 0.0), _resolved(get_attr(time_range, "hi"))
    n, step = get_attr(time_range, "n", None), get_attr(time_range, "step", None)
    if n:
        count = _resolved(n)
        spacing = (hi - lo) / (count - 1) if hi is not None and count is not None and count > 1 else None
        return lo, hi, spacing, f"time_range.n = {n}" if hi is not None else f"time_range.hi = {get_attr(time_range, 'hi')}"
    if step:
        return lo, hi, _resolved(step), f"time_range.step = {step}"
    return lo, hi, _resolved("dt"), "its dt argument (time_range declares neither n nor step)"


def _assert_kernel_on_decimated_grid(
    name: str, step_name: str, step_arguments: Any, fns: dict[str, Any], ds_steps: int, dt: float | None, origin: str
) -> None:
    """Require a streamed BOLD's decimated signal and its HRF kernel to be sampled on one grid.

    The reducer convolves the signal decimated to every ``ds_steps * dt`` with the kernel sample by sample, so a kernel sampled on any other spacing is the response stretched or compressed in time, with nothing raised. It happens when an experiment's own function shadows the helper of the same name an ``iri``-referenced observation model brings, since the model's ``downsample_period`` still sets the decimation: a study's 1 ms ``hrf_kernel`` under ``tvbo:observation_models/bold_hrf_strided``'s 4 ms grid stretched the response fourfold. Compared to 1%, so a ``linspace`` kernel whose ``n`` counts both ends of its support (20000 ms over 5000 samples is 4.0008 ms) still matches its intended grid.
    """
    span = kernel_time_range(step_name, step_arguments, fns)
    if span is None or not dt:
        return
    _lo, _hi, kernel_ms, form = span
    if kernel_ms is None or kernel_ms <= 0:
        raise ValueError(
            f"Observation {name!r}: reduce: streaming convolves the decimated signal with the HRF kernel {step_name!r} "
            f"sample by sample, but the kernel's grid, {form}, does not resolve to a positive spacing, so the two grids "
            "cannot be checked against each other. Give it a literal, or an argument with a value."
        )
    signal_ms = ds_steps * dt
    if abs(kernel_ms - signal_ms) > 0.01 * signal_ms:
        raise ValueError(
            f"Observation {name!r}: reduce: streaming decimates the signal to every {signal_ms:g} ms ({origin}), "
            f"but the HRF kernel {step_name!r} it convolves with is sampled every {kernel_ms:g} ms ({form}), "
            f"which stretches the response in time by a factor of {signal_ms / kernel_ms:.3g}. An experiment function named "
            f"{step_name!r} replaces the helper of that name an iri-referenced observation model brings. Declare "
            f"downsample_period: {kernel_ms:.4g} on the observation, or sample the kernel every {signal_ms:g} ms."
        )


def kernel_support_steps(step_name: str, step_arguments: Any, fns: dict[str, Any], dt: float) -> int:
    """Integration steps the kernel's own support spans — what a 'valid' convolution eats off the front.

    Read from the generator's ``time_range`` in time, not in samples, so it is right whatever grid the kernel is sampled on: a kernel decimated to n points over the same span consumes the same span of signal. Returns 0 for a step that is not a kernel generator.
    """
    span = kernel_time_range(step_name, step_arguments, fns)
    if span is None:
        return 0
    lo, hi, _spacing, _form = span
    if hi is None:
        raise ValueError(
            f"kernel generator {step_name!r}: time_range.hi does not resolve to a number, so the "
            "warm-up its convolution consumes cannot be counted. Give it a literal, or an argument with a value."
        )
    return int(round((hi - lo) / dt))


def kernel_arguments(fn_def: Any, step_arguments: Any = None, scalars: dict[str, Any] | None = None) -> dict[str, Any]:
    """The argument values a kernel generator is called with: its declared values, then the pipeline step's, then the observation's own scalar of the same name.

    The last is how a kernel is sampled on its observation's grid: one that declares a ``downsample_period`` argument is handed the observation's, as tvboptim's HRF kernels are handed their monitor's ``downsample_dt``. Only arguments the kernel declares are bound.
    """
    values = {}
    for name, entry in (get_attr(fn_def, "arguments") or {}).items():
        if get_attr(entry, "value") is not None:
            values[str(name)] = to_numeric(entry.value)
    for name, entry in step_arguments.items() if hasattr(step_arguments, "items") else ():
        value = get_attr(entry, "value", entry)
        if str(name) in values and value is not None:
            values[str(name)] = to_numeric(value)
    values.update({name: value for name, value in (scalars or {}).items() if name in values and value is not None})
    return values


def kernel_sample_count(
    step_name: str, step_arguments: Any, fns: dict[str, Any], scalars: dict[str, Any] | None = None
) -> int:
    """Samples the kernel itself holds: its declared ``time_range.n``, else the length of ``arange(lo, hi, step)``.

    A history joined per segment is kept at the rate the kernel convolves, so this is how many of its rows the join keeps. An expression ``n`` is evaluated on the arguments the kernel is called with (:func:`kernel_arguments`), printed as the generated kernel prints it, so the count is the one it computes. Bounds and step resolve on those same arguments through :func:`kernel_time_range`, so a ``step`` that names an argument, or the ``dt`` argument a kernel steps by when it declares neither, counts like a literal.
    """
    fn_def = fns.get(str(step_name))
    time_range = get_attr(fn_def, "time_range") if fn_def is not None else None
    if not time_range:
        return 0
    n = get_attr(time_range, "n")
    if isinstance(n, str) and not n.strip().isdigit():
        from tvbo.codegen.code import render_verbatim

        arguments = kernel_arguments(fn_def, step_arguments, scalars)
        texts = sorted(
            name for name, value in arguments.items() if isinstance(value, str) and re.search(rf"\b{re.escape(name)}\b", n)
        )
        if texts:  # a bound text would be printed into the code evaluated below
            raise ValueError(
                f"kernel generator {step_name!r}: time_range.n {n!r} reads {', '.join(texts)}, which holds text and not a number."
            )
        code = render_verbatim(n, format="python", bindings=arguments)
        if code is None:
            raise ValueError(f"kernel generator {step_name!r}: time_range.n {n!r} is not an expression over its arguments.")
        return int(eval(code, {"math": math}))
    if n:
        return int(n)
    lo, hi, spacing, form = kernel_time_range(step_name, kernel_arguments(fn_def, step_arguments, scalars), fns)
    if hi is None or not spacing or spacing <= 0:
        raise ValueError(
            f"kernel generator {step_name!r}: its support and {form} do not resolve to numbers, so its sample count, "
            "and with it the history a per-segment join keeps, cannot be counted. Give each a literal or an argument "
            "with a value, or declare history_join: continuous."
        )
    return max(0, math.ceil((hi - lo) / spacing))


def _assert_transient_on_sample_grid(experiment: Any, name: str, period_steps: int, kind: str) -> None:
    """Require the settle to be a whole number of an observation's output samples.

    The transient is integrated in-band and its leading OUTPUT samples are dropped at finalize, so the observation's sample grid is anchored to the scan while the reported one is anchored to measurement (t=0 is the settle's last step, the boundary the window opens after). The two coincide only when the settle spans whole output periods; otherwise every reported timestamp carries a fractional-period offset that silently changes whenever ``transient_time`` does. Raising here keeps one grid instead of two.

    Per consumer, not universal, because the two conventions are not equally forced. A consumer that emits on chunk boundaries taken from the scan can only be kept on one grid by this: the ``monitor``-kind observer, whose block reshape is what fixes its phase; the ``wave`` reducer, which decimates each block as ``block[period - 1 :: period]`` and refuses a block that is not a whole number of periods; and an external monitor class, which is a black box. A pipeline monitor is anchored to measurement whatever the settle is, since the cut moved to the input and the ``valid`` convolution's first output lands on measured step 0; so is the streaming stride/convolution reducer, which carries its own phase (see ``_measured_grid``). Raising for those would refuse a recipe for a misalignment that provably cannot reach it.

    ``kind`` names the consumer in the message, so it is passed rather than assumed: the observer resolver produces a monitor or a wave reducer from the same ``period``, and telling a modeller their wave detector is misaligned as a "monitor" sends them looking for an observation they do not have.

    What the guarded consumers have in common is that they drop the settle's samples with a floor -- ``skip // period`` -- which is right only when the settle spans whole periods and silently keeps one settle sample when it does not. The unguarded ones round that division up, because a sample straddling t=0 covers settle as well as measurement and belongs to neither window.
    """
    integ = get_attr(experiment, "integration")
    _dt = _integration_dt(experiment)
    _tt = get_attr(integ, "transient_time")
    _tt = float(to_numeric(_tt)) if _tt else 0.0
    if not _tt or not _dt or period_steps <= 0:
        return
    n_transient = int(round(_tt / _dt))
    if n_transient % period_steps == 0:
        return
    _period_time = period_steps * _dt
    _lo = (n_transient // period_steps) * _period_time
    _hi = _lo + _period_time
    raise ValueError(
        f"Observation {name!r}: transient_time {_tt:g} is {n_transient / period_steps:.4g} "
        f"{kind} samples, not a whole number. The settle is integrated in-band and its leading "
        f"{kind} samples are dropped, so an unaligned settle offsets every reported timestamp by "
        f"a fraction of a sample. Set integration.transient_time to a multiple of the "
        f"{_period_time:g} sample period — nearest are {_lo:g} and {_hi:g}."
    )


def assert_measured_window_is_stable(experiment: Any, name: str) -> None:
    """Require the measured window an observation subtracts to be the one every scan it sees actually runs.

    A monitor is handed a window and tells settle from measurement by subtracting the recipe's measured step count from that window's own length. The subtraction is sound because every scan the monitor sees runs either the declared window (settle prepended, so the excess IS the settle) or a shorter tuning window (so the excess is zero and nothing is cut). An ``optimization.integration`` override breaks exactly that: it re-prepares with its own ``duration`` and ``step_size``, so a longer or finer-stepped tuning scan carries an excess that is not settle, and the monitor cuts real measurement off the front of it without saying so.

    Refused rather than accommodated, because the alternative reads of the excess are not distinguishable from inside the monitor -- shape is the only signal it has -- and a silent cut of the front of a fitting window is the kind of error that shows up as a fit that will not converge. No recipe in the tree sets the override today, so this closes a footgun rather than a live break.
    """
    optimizations = as_list(get_attr(experiment, "optimization"))
    integration = get_attr(experiment, "integration")
    for optimization in optimizations:
        override = get_attr(optimization, "integration")
        if override is None:
            continue
        for slot in ("duration", "step_size"):
            declared, overridden = get_attr(integration, slot), get_attr(override, slot)
            if overridden is None or declared is None or float(to_numeric(overridden)) == float(to_numeric(declared)):
                continue
            raise ValueError(
                f"Observation {name!r} reads its settle off the length of the window it is handed, "
                f"against integration.{slot} {to_numeric(declared)}; but optimization.integration "
                f"overrides {slot} to {to_numeric(overridden)}, so a tuning scan's window means "
                f"something else and the monitor would cut the front off it. Give the optimization "
                f"the same {slot} as the experiment, or drop the observation from the fitting stage. "
                f"An optimization.integration block carries the schema's default for every slot it "
                f"does not name, so one written to change only the method re-times the scan too — "
                f"restate {slot} on it if that was not the intent."
            )


def _mean_accumulator(value):
    """The time mean of *value* as a reducer folds it: one running-sum state and the readout that divides it by the number of folded samples, ``count``."""
    import sympy as sp

    total = sp.Symbol("_s_sum")
    state = {"name": "_s_sum", "init": 0.0, "update": total + value, "evict": None, "is_accumulator": True}
    return [state], total / sp.Symbol("count")


def _resolve_stat_stream(obs: Any) -> dict[str, Any]:
    """Synthesize a cumulative streaming reducer from ``aggregation``.

    An observation marked ``reduce: streaming`` whose ``aggregation`` is ``mean``, ``std``, ``variance`` or ``first_passage`` — and which has no HRF/BOLD ``pipeline`` — folds into the integrator carry as an accumulator instead of materialising the source trajectory.
    ``mean`` carries one accumulator (a running sum, divided by the sample count at finalize); ``std``/``variance`` add a sum-of-squares and read ``sqrt(E[x^2] - E[x]^2)`` (variance without the ``sqrt``) — the ddof=0 form that matches the host ``jnp.std`` / ``jnp.var``. ``first_passage`` carries a latch and a counter, giving the same crossing index the post-scan ``argmax`` form returns; streaming it is what lets a first-passage sweep reach production size, since the host form needs every cell's whole trajectory. The returned dict is shaped exactly as the recurrence resolver's and tagged ``kind: recurrence``, so a stat stream reuses :func:`render_recurrence_reduction` unchanged and declares that kind's axes — folding over time leaves one value per node, which is what ``recurrence`` names.

    ``last`` carries a memory state rather than an accumulator: it overwrites instead of reading itself, so the carry holds the newest folded sample and the readout is that sample. In ``first_passage``, ``_fp_hit`` latches at the first crossing while ``_fp_idx`` counts the samples before it and then stops, landing on the crossing index and saturating at the sample count when the source never crosses. The latch is inlined into the counter rather than read from the state because both update from the previous carry, and a crossing on the very first sample has to yield 0.

    A declared trailing window (``tail_samples`` / ``tail_duration``) gates every accumulator to the last samples of the run; it is applied where the reducer is rendered, because its length in steps needs the step size.

    ``skip_inclusive`` marks the reduction a pure accumulator with no per-sample memory dependency, so the emitter folds the sample AT ``skip`` (``_gstep >= skip``) rather than the step after it — a running mean must not silently drop its first sample, unlike a phase-difference observer whose first step has no predecessor. Every RHS is parsed to a sympy ``Expr`` against {source, the accumulators, ``count``, ``dt``}, exactly as the recurrence path resolves its updates. Takes no ``experiment`` — the full dict resolves unconditionally, so the bare ``resolve_reduction(obs)`` streaming predicate stays truthy.
    """
    import sympy as sp

    name = str(get_attr(obs, "name", "observation"))
    source = obs_source(obs)
    if source is None:
        raise ValueError(f"Observation {name!r} declares aggregation + reduce: streaming but has no source to reduce over.")
    agg = get_attr(obs, "aggregation", None)
    agg = str(getattr(agg, "value", agg) or "mean").lower()

    allowed = {source, "_s_sum", "_s_sq", "_s_last", "_fp_hit", "_fp_idx", "count", "dt"}
    loc = {n: sp.Symbol(n) for n in allowed}

    def _parse(rhs: str) -> Any:
        expr = sympify(rhs, locals=loc)
        unknown = {str(s) for s in expr.free_symbols} - allowed
        if unknown:
            raise ValueError(
                f"Observation {name!r} stat-stream reduction: unknown symbol(s) "
                f"{sorted(unknown)}; available are the source {source!r}, the accumulators "
                "_s_sum/_s_sq, and count/dt."
            )
        return expr

    if agg == "last":
        states = [{"name": "_s_last", "init": 0.0, "update": _parse(source), "evict": None, "is_accumulator": False}]
        output = _parse("_s_last")
    elif agg == "first_passage":
        threshold = (dict(iter_parameter_values(get_attr(obs, "parameters"))) or {}).get("threshold")
        if threshold is None:
            raise ValueError(
                f"Observation {name!r} streams aggregation: first_passage but has no parameters.threshold to cross."
            )
        _hit = f"Max(_fp_hit, Piecewise((1, {source} >= {threshold}), (0, True)))"
        states = [
            {"name": "_fp_hit", "init": 0.0, "update": _parse(_hit), "evict": None, "is_accumulator": True},
            {
                "name": "_fp_idx",
                "init": 0.0,
                "update": _parse(f"_fp_idx + 1 - ({_hit})"),
                "evict": None,
                "is_accumulator": True,
            },
        ]
        output = _parse("_fp_idx")
    elif agg == "mean":
        states, output = _mean_accumulator(_parse(source))
    else:
        states = [
            {"name": "_s_sum", "init": 0.0, "update": _parse(f"_s_sum + {source}"), "evict": None, "is_accumulator": True},
            {"name": "_s_sq", "init": 0.0, "update": _parse(f"_s_sq + ({source})**2"), "evict": None, "is_accumulator": True},
        ]
        # ddof=0. Guard the one-pass co-moment with Abs: catastrophic f64 cancellation on a near-constant source can make it slightly negative, which two-pass jnp.var/jnp.std never return (and would NaN under the sqrt). Abs (unary → jnp.abs) is a no-op for real variance, so it stays byte-identical there while giving ~0 (not NaN) at the degenerate end.
        variance = "Abs(_s_sq / count - (_s_sum / count)**2)"
        output = _parse(f"sqrt({variance})" if agg == "std" else variance)

    return {
        "source": source,
        "states": states,
        "derived": [],
        "surrogates": [],
        "output_name": None,
        "parameters": {},
        "output": output,
        "functions": {},
        "statistic": "mean",
        "histogram": None,
        "windowed": False,
        "skip_inclusive": True,  # pure accumulator: fold the sample AT skip, not the next
        "kind": "recurrence",
    }


def streaming_recipe(step: Any, emit_kind: str) -> Any:
    """The tvboptim streaming spec registered for the pipeline *step* (:func:`step_identity`) when its ``emit_kind`` is *emit_kind* (``"window"`` emits every step), else ``None``: a spec of another kind, an unregistered step and ``TVBO_STREAMING_REDUCERS=0`` all keep the recompute path."""
    from tvbo.codegen.streaming_reducers import lookup_streaming_reducer

    spec = lookup_streaming_reducer("tvboptim", step_identity(step))
    return spec if spec is not None and spec.emit_kind == emit_kind else None


def _resolve_fc_stream(obs: Any) -> dict[str, Any] | None:
    """Lift a cumulative co-moment FC reducer from a ``compute_fc`` pipeline marked ``reduce: streaming``.

    A ``pipeline: [compute_fc]`` observation — a node-node Pearson-correlation FC over a recorded source (e.g. inp_corr over the excitatory input current ``x_e_pre``) — folds into the integrator carry as a Welford co-moment accumulator: the existing ``windowed_fc`` reducer recipe's ``add`` update and zero-diagonal Pearson ``emit``, WITHOUT its sliding-window ``evict`` (this reduction is *cumulative* over the whole run, not a moving window). The ``compute_fc`` ``skip_t`` (default 0) drops the first samples exactly as the materialised pipeline does. Byte-identical to ``compute_fc(source, skip_t=...)`` to f64 summation order, holding no trajectory (``O(n^2)`` co-moment state vs the ``O(n_time * n)`` trajectory).

    The reducer's assignments are lowered to backend source here (via the shared :func:`tvbo.codegen.reducers.resolve_streaming_reducer`) so the render partial emits from clean context; the dict is tagged ``kind: 'comoment'`` for the matrix-state render branch. Returns ``None`` when the pipeline's first reducer has no registered ``window`` streaming form (so the caller falls through to the BOLD path). Takes no ``experiment`` — side-effect-free, so the bare ``resolve_reduction(obs)`` streaming predicate stays truthy.
    """
    from tvbo.codegen.reducers import resolve_streaming_reducer

    name = str(get_attr(obs, "name", "observation"))
    source = obs_source(obs)
    if source is None:
        raise ValueError(
            f"Observation {name!r} declares a compute_fc pipeline + reduce: streaming but has no source to reduce over."
        )
    step = as_list(get_attr(obs, "pipeline"))[0]
    spec = streaming_recipe(step, "window")
    if spec is None:
        return None

    # compute_fc `skip_t` (initial samples dropped before correlating), read off the step arguments (dict-keyed or a legacy list of named args).
    skip_t = 0
    for aname, arg in keyed_items(get_attr(step, "arguments", None), "arguments"):
        if str(aname) == "skip_t":
            # a named-arg object carries `.value`; a plain keyed-dict entry IS the scalar.
            _v = get_attr(arg, "value", arg)
            if _v is not None:
                skip_t = int(to_numeric(_v))

    lowered = resolve_streaming_reducer(spec, "jax")
    return {
        "kind": "comoment",
        "source": source,
        "states": list(spec.state),  # e.g. ['count', 'mean', 'comoment']
        "add": lowered["add"],  # [(lhs, jax_rhs_src), ...] — sequential Welford update
        "emit": lowered["emit"],  # zero-diagonal Pearson correlation over the co-moment
        "skip_t": int(skip_t),
        "statistic": "mean",
        "windowed": False,
    }


def _resolve_run_stream(obs: Any) -> dict[str, Any] | None:
    """Lift a reducer recipe read out once over the run (``emit_kind: run``) from the pipeline step it replaces, on an observation marked ``reduce: streaming``.

    The recipe is registered for the step's callable, as ``windowed_fc`` is for ``compute_fc``, so a step naming ``tvbo:functions/PhaseLockingValue`` streams through the ``phase_locking_value`` recipe. Its ``add`` folds every sample after the transient into its state and its ``emit`` is read out once at finalize, so no trajectory is held. The assignments are lowered here (:func:`tvbo.codegen.reducers.resolve_streaming_reducer`) and the dict is tagged ``kind: 'run'`` for the observation template's ``render_run_reduction``. No kind names the emitted value's axes, so the observation declares them with ``dims:``. Returns ``None`` when the step's callable has no such recipe. Takes no ``experiment``, so the bare ``resolve_reduction(obs)`` streaming predicate stays side-effect-free.
    """
    from tvbo.codegen.reducers import resolve_streaming_reducer

    spec = streaming_recipe(as_list(get_attr(obs, "pipeline"))[0], "run")
    if spec is None:
        return None
    lowered = resolve_streaming_reducer(spec, "jax")
    return {
        "kind": "run",
        "source": obs_source(obs),
        "states": list(spec.state),
        "add": lowered["add"],
        "emit": lowered["emit"],
    }


def step_identity(step: Any) -> str:
    """What a pipeline *step* computes, the one key the streaming-reducer registry (:mod:`tvbo.codegen.streaming_reducers`) and :data:`_PIPELINE_STEP_KINDS` are looked up by: ``module.name`` for a ``callable``, the ``iri`` of the curated function a step without one names, else the name of its operation (:func:`_step_reducer_name`). A table falls back from the identity to its bare name, the part after the last dot (:func:`tvbo.codegen.streaming_reducers.by_identity`)."""
    call = get_attr(step, "callable")
    if get_attr(call, "name"):
        module = get_attr(call, "module")
        return f"{module}.{call.name}" if module else str(call.name)
    return str(get_attr(step, "iri") or _step_reducer_name(step))


def step_kind(step: Any) -> str | None:
    """The reduction kind :data:`_PIPELINE_STEP_KINDS` records for the pipeline *step* (:func:`step_identity`), else ``None``."""
    from tvbo.codegen.streaming_reducers import by_identity

    return by_identity(_PIPELINE_STEP_KINDS, step_identity(step))


def _step_reducer_name(step: Any) -> str:
    """Name of a pipeline step's operation.

    A step names its operation in one of three ways and all three occur in curated observation models: a ``callable`` reference, a ``function`` reference, or — for a step that carries its own ``equation`` — the step's own ``name``.
    """
    for slot in ("callable", "function"):
        ref = get_attr(step, slot)
        if ref is not None:
            return str(get_attr(ref, "name", ref))
    return str(get_attr(step, "name", "") or "")


_STRIDE_REDUCERS = {"subsampling", "subsample", "sub_sample"}


def _resolve_subsample_stream(obs: Any, experiment: Any = None) -> dict[str, Any] | None:
    """Lift a stride reducer from a pure-decimation pipeline marked ``reduce: streaming``.

    The simplest streamable pipeline is a *stride*: keep every ``k``-th sample of the source and drop the rest (``SubSampling(period=TR)``). Materialised it costs a full trajectory to produce a ``1/k`` slice of it; folded into the carry it costs only the slice. Every sample the reducer keeps is a sample the pipeline would have kept, so the streamed value is bit-identical rather than merely close.

    This is deliberately NOT the ``temporal_average`` case: averaging a window is a different operation (and tvboptim's emitted form shifts by one sample even at ``period_samples == 1``), so it is left on the materialise path.

    Returns a reduction dict tagged ``kind: 'stride'`` carrying the decimation in integration steps, or ``None`` when the pipeline is not a pure stride — in which case the caller falls through to the BOLD path, whose error message names what it needs.
    """
    pipeline = as_list(get_attr(obs, "pipeline"))
    if not pipeline or any(_step_reducer_name(st).lower() not in _STRIDE_REDUCERS for st in pipeline):
        return None

    name = str(get_attr(obs, "name", "observation"))
    source = obs_source(obs)
    red: dict[str, Any] = {"kind": "stride", "source": source, "windowed": False}
    if experiment is None:
        return red  # predicate call ("is this streaming?"): stay side-effect-free

    def _arg(step, key):
        for k, a in keyed_items(get_attr(step, "arguments", None), "arguments"):
            if str(k) == key:
                return get_attr(a, "value", a)
        return None

    dt = _integration_dt(experiment)
    period = next((_arg(st, "period") for st in pipeline if _arg(st, "period") is not None), get_attr(obs, "period"))
    if period is not None and dt:
        ds_steps = int(round(float(to_numeric(period)) / dt))
    else:
        step_arg = next((_arg(st, "step") for st in pipeline if _arg(st, "step") is not None), None)
        if step_arg is None:
            raise ValueError(
                f"Observation {name!r}: reduce: streaming could not determine the decimation "
                "stride (no `period` on the step or the observation with an integration "
                "`step_size`, and no explicit `step`)."
            )
        ds_steps = int(to_numeric(step_arg))
    red["ds_steps"] = max(1, ds_steps)
    return red


# The canonical symbol an observer's expressions use for the signal it observes, bound to whatever the observation's `source` names. It is what lets an observation model be curated once and pointed at any model's state variable, the same role `x_j` plays in a curated coupling's pre_expression.
OBSERVER_INPUT = "x"

_REDUCTION_DIMS = {
    "convolution": ("time", "node"),  # HRF-Volterra BOLD: one kept sample per TR, per node
    "stride": ("time", "node"),  # decimation: every k-th sample, per node
    "comoment": EDGE_DIMS,  # cumulative co-moment FC: a node-by-node matrix
    "recurrence": ("node",),  # a folded statistic: one value per node
    "monitor": ("time", "node"),  # a co-integrated observer emitting at its period
    "wave": ("group", "metric"),  # grouped wave detector: per-group scalar metrics
}


def emission_period_steps(red: dict[str, Any] | None) -> int | None:
    """Integration steps between two consecutive samples a reduction folds into, or ``None`` when it folds every step.

    One reduction, one answer, because two things need it and they must not drift: a reducer that writes into a sample-indexed buffer needs a block size a slot boundary never falls inside, and the values it reports need timestamps. The period differs by kind -- ``ds_steps * tr_stride`` for a convolution (BOLD), ``ds_steps`` for a plain stride, ``period_steps`` for a monitor observer or a ``wave`` detector.

    This is emphatically NOT the question "does the output carry a time axis". A ``wave`` reduction decimates on a period and then collapses those samples into per-group scalars: it needs the block alignment and it has no time axis. Gating this on :func:`reduction_dims` conflated the two and silently dropped a wave observation's block back to the 1000-step default, which is how the whole-trajectory vmap it exists to avoid comes back. :func:`emission_time_period` is where the time-axis question belongs.
    """
    if red is None:
        return None
    if red.get("period_steps"):
        return int(red["period_steps"])
    if not red.get("ds_steps"):
        return None
    return int(red["ds_steps"]) * int(red.get("tr_stride", 1))


def streaming_block_size(reductions: Any, declared: Any = None, default: int = 1000) -> int:
    """The solver block a set of streamed reductions folds on, and the one place that decides it.

    A reducer that writes into a sample-indexed buffer emits once per :func:`emission_period_steps`, so a block that is not a whole number of that period puts a slot boundary inside a block. The reducer's own guard then reads every block as the short *final* tail -- the branch that exists so a run may end mid-period -- which advances the observer, emits nothing, and hands back the buffer it preallocated: right shape, right dimensions, right sweep coordinates, no signal and no error. The unit is therefore the least common multiple over every slotted reducer, and a stream that folds time away carries no period and takes ``default``.

    ``declared`` is a recipe's own ``block_size``. It is honoured only as a whole multiple of that unit, which is the invariant the schema already states for it, and a violation raises here at codegen rather than emitting a run that quietly produces zeros.
    """
    import math

    slotted = [_p for _p in (emission_period_steps(r) for r in (reductions or [])) if _p]
    unit = 1
    for step in slotted:
        unit = unit * step // math.gcd(unit, step)
    unit = unit if slotted else int(default)
    if not declared:
        return unit
    declared = int(declared)
    if slotted and declared % unit:
        raise ValueError(
            f"block_size={declared} is not a whole number of the {unit}-step emission period the streamed "
            f"observations fold on, so every block would be read as a partial tail and emit nothing. "
            f"Declare {unit} or a multiple of it."
        )
    return declared


def emission_time_period(red: dict[str, Any] | None) -> int | None:
    """Integration steps between two consecutive samples of a reduction's ``time`` axis, or ``None`` for a reduction whose output has no time axis.

    Having a period is not the same as reporting one sample per period: a ``wave`` detector decimates on a period and then folds those samples away, so the time axis is asked of :data:`_REDUCTION_DIMS` and only then the period of :func:`emission_period_steps`. Every stamp a streamed value receives, at codegen or in the generated module, goes through this one gate.
    """
    if "time" not in reduction_dims(red):
        return None
    return emission_period_steps(red)


def emission_times(red: dict[str, Any] | None, n_samples: int, dt: float) -> list[float] | None:
    """The measurement-clock timestamp of each of ``n_samples`` output samples, or ``None`` for a reduction with no time axis.

    A sample covers the period that ENDS at its timestamp -- sample m spans ``(m*period, (m+1)*period]`` and is stamped at the last step of it, established by perturbation on the pipeline monitor (a delta at measured step 250 is the last that moves sample 0; step 251 is the first that moves sample 1). Anchored to measurement, so the first sample lands one whole period after t = 0 whatever settle preceded the window. The period is :func:`emission_time_period`'s.
    """
    period = emission_time_period(red)
    if period is None:
        return None
    return [(m + 1) * period * float(dt) for m in range(int(n_samples))]


def streaming_time_periods(obs_list: list[dict[str, Any]]) -> dict[str, int | None]:
    """Each streamed observation's :func:`emission_time_period`, keyed by name in declaration order.

    *obs_list* is the observation template's resolved list; an entry streams when it carries a ``reduction``. The generated module stamps its streamed values from this table and nothing else, so a reduction without a time axis is never handed a time coordinate.
    """
    return {o["name"]: emission_time_period(o["reduction"]) for o in obs_list if o.get("reduction") is not None}


def reduction_dims(red: dict[str, Any] | None) -> tuple:
    """The axis names a reduction's output carries.

    A reduction's output shape is fixed by its kind, so its axes are named here — where the reducer is chosen — and travel with it to the result container. Naming them at the point of production is what keeps a reduced observation keyed like every other tvbo array without anyone re-deriving the axes from shape afterwards, which cannot distinguish (say) a frequency-by-node spectrum from a node-by-node matrix. A monitor that stamps its samples reports a solution, so its readout keeps the variable axis of :data:`TRAJECTORY_DIMS`, in the materialised monitor and in a streamed fold alike.
    """
    if not red:
        return ()
    if red.get("kind") == "monitor" and red.get("variable_axis"):
        return TRAJECTORY_DIMS
    return _REDUCTION_DIMS.get(str(red.get("kind")), ())


_PIPELINE_STEP_KINDS = {
    "compute_fc": "comoment",
    "tvbo:functions/FCMatrix": "comoment",
}
"""Reduction kind a pipeline step computes, keyed by its :func:`step_identity`, for the steps that do not preserve their input's axes.

Keyed to a KIND rather than to axis names, so a step and the streaming reducer that replaces it (``compute_fc`` / ``windowed_fc``, which declares ``comoment``) cannot end up naming the same node-by-node matrix's axes differently. :data:`_REDUCTION_DIMS` stays the one place a kind's axes are spelled.

A step carrying only an ``equation`` has the axes :func:`equation_dims` follows by name through its expression, unless its identity has a kind here, as the curated ``FCMatrix`` has. A named step (``callable``/``function``, or a bare ``name``) is an opaque operation of the same rank or another: ``compute_fc`` turns a ``(time, node)`` trajectory into a node-by-node matrix, so propagating the source's axes through it would hang the node labels on the column axis and call the row axis ``time``. A named step absent from this table has the axes its function declares in ``output_dims`` (:func:`tvbo.codegen.dims.declared_output_dims`), and one that declares none leaves the observation unlabelled rather than guessed.
"""


TRAJECTORY_DIMS = ("time", "variable", "node")
"""The axes of the trajectory window a monitor reads, ``data[:, voi, :]``: a mode-coupled model's modes are folded into the variable axis, so the rank is three whatever the model."""


def _source_names(obs: Any) -> list[str]:
    """The names *obs* declares in its ``source``, in order."""
    return [str(get_attr(s, "name", s)) for s in as_list(get_attr(obs, "source"))]


def _transformed_after_pipeline(obs: Any) -> bool:
    """Whether something beyond its pipeline transforms *obs*'s value: an ``aggregation``, a ``reduce``, an observer's ``dynamics`` or an external ``class_reference`` monitor. A ``tail_samples`` slices the leading axis and keeps every axis, so it is not among them."""
    return any(get_attr(obs, slot) is not None for slot in ("aggregation", "reduce", "dynamics", "class_reference"))


def _reads_model(obs: Any, obs_by_name: Mapping[str, Any]) -> bool:
    """Whether *obs* sources model variables only: no other observation and no dotted reference."""
    sources = _source_names(obs)
    return bool(sources) and not any(s in obs_by_name or "." in s for s in sources)


def _input_axes(inputs: list) -> tuple | None:
    """The axes of what a step reads as its one input, of the *inputs* it is handed: those of its one input, or of several equal ones, ``None`` where they differ or there are none."""
    return inputs[0] if len(set(inputs)) == 1 else None


_IDENTIFIER = re.compile(r"[A-Za-z_]\w*")
"""A name as an equation's text writes it."""


class LaidEquation(NamedTuple):
    """A pipeline step's equation whose operands :func:`laid_equation` lays on one set of axes by name: the axes each symbol it reads carries, in the order :func:`laid_equation` lists them, the text each argument the step gives as text binds where it stands in an axis or a name position, and the experiment function the step calls for it, ``None`` for the step's own equation."""

    env: dict
    texts: dict
    function: str | None


def laid_function_name(function: str, observation: str, index: int) -> str:
    """The name of experiment *function* specialised to step *index* of *observation*, its equation laid on the axes its arguments carry there (:class:`LaidEquation`)."""
    return f"{function}__{observation}_s{index}"


def called_name(laid: LaidEquation | None, name: str, observation: str, index: int) -> str:
    """The name by which step *index* of *observation* calls its function *name*: the copy :func:`laid_functions` defines for that step where *laid*, the step's :class:`LaidEquation`, lays an experiment function, else *name*."""
    return name if laid is None or laid.function is None else laid_function_name(laid.function, observation, index)


def laid_functions(laid: Mapping[str, list], functions: Mapping[str, Any]) -> list[tuple[Any, dict]]:
    """Each experiment function of *functions* a pipeline step calls on arguments whose axes its equation lays by name, *laid* as :func:`observation_axes` gives it: a copy named for that step (:func:`laid_function_name`), with the axes its :class:`LaidEquation` lays it on.

    The copy computes the call the step makes: each argument the step gives as text in an axis or a name position (:attr:`LaidEquation.texts`) is written there in the copy's equation, as :func:`laid_equation` reads it.

    Raises:
        ValueError: A copy would be named as an experiment function or another copy is, naming the step and what else goes by the name.
    """
    copies: dict[str, str] = {}
    out = []
    for observation, steps in laid.items():
        for i, equation in enumerate(steps):
            if equation is None or equation.function is None:
                continue
            function = functions[equation.function]
            name = laid_function_name(equation.function, observation, i)
            copy = f"copy of function {equation.function!r} laid for step {i} of observation {observation!r}"
            taken = "an experiment function" if name in functions else f"the {copies[name]}" if name in copies else None
            if taken:
                raise ValueError(
                    f"The {copy} would be named {name!r}, as {taken} already is; rename the function or the observation."
                )
            copies[name] = copy
            rhs = _IDENTIFIER.sub(lambda m, texts=equation.texts: texts.get(m[0], m[0]), str(function.equation.rhs))
            written = function.equation.model_copy(update={"rhs": rhs})
            out.append((function.model_copy(update={"name": name, "equation": written}), equation.env))
    return out


def _signature(function: Any) -> tuple[list[str], dict[str, Any]]:
    """The arguments of an experiment *function* in the order its printed signature takes them, those without a value first, and the value each declares."""
    values = argument_values(get_attr(function, "arguments"))
    return sorted(values, key=lambda k: values[k] is not None), values


def _call_axes(functions: Mapping[str, Any]) -> dict[str, Callable]:
    """The axes a call to each of *functions*, the experiment's by name, leaves where it stays a call (:func:`_followed_calls`), given the axes of what it passes (:data:`tvbo.codegen.dims.Calls`): those its ``output_dims`` declares (:func:`tvbo.codegen.dims.declared_output_dims`) on its arguments bound as its printed signature binds them (:func:`_signature`), an argument it leaves out unknown, and unknown where it declares none or is passed more arguments than it takes."""

    def axes(function):
        declared, formals = get_attr(function, "output_dims"), _signature(function)[0]

        def called(passed):
            if declared is None or len(passed) > len(formals):
                return None
            return declared_output_dims(declared, {**dict.fromkeys(formals), **dict(zip(formals, passed, strict=False))})

        return called

    return {name: axes(function) for name, function in functions.items()}


def _followed_calls(expr, functions: Mapping[str, Any], seen: frozenset = frozenset()):
    """*expr* with each call to one of *functions* whose body prints from its equation (:func:`renders_equation`) replaced by that body on the call's arguments, so the call computes, and its axes are followed, by name on what it is passed.

    The call's arguments bind as the printed signature binds them (:func:`_signature`), each it does not pass taking the value it declares. A call to any other function stays a call, with the axes its function declares (:func:`_call_axes`), and so does one that passes more arguments than its function declares, one that leaves out an argument whose declared value is not a number, and one met again inside its own body.
    """
    from sympy import Symbol
    from sympy.core.function import AppliedUndef

    from tvbo.parse.expression import parse_eq

    def inlined(call):
        name = call.func.__name__
        formals, values = _signature(functions[name])
        unpassed = formals[len(call.args) :]
        if len(call.args) > len(formals) or not all(_bound_axes(values[k], {}, {}) == () for k in unpassed):
            return call
        rhs = get_attr(get_attr(functions[name], "equation"), "rhs")
        body = parse_eq(str(rhs), parameters=formals, functions=list(functions))
        given = zip(formals, [*call.args, *(sympify(values[k]) for k in unpassed)], strict=True)
        return _followed_calls(body.xreplace({Symbol(k): v for k, v in given}), functions, seen | {name})

    def followed(node) -> bool:
        name = getattr(node.func, "__name__", None) if isinstance(node, AppliedUndef) else None
        return name in functions and name not in seen and renders_equation(functions[name])

    return expr.replace(followed, inlined)


def laid_equation(
    rhs,
    src_dims: tuple | None,
    sources: Iterable[str] = (),
    bound: Mapping | None = None,
    texts: Mapping | None = None,
    functions: Mapping[str, Any] | None = None,
) -> tuple[Any, dict, bool, dict[str, str]]:
    """An ``equation`` as tvbo follows and renders it: ``(expression, axes, laid, texts)``, the parsed expression with each call to an experiment function it makes followed into that function's body (:func:`_followed_calls`) and the operands of each elementwise combination laid on one set of axes by name (:func:`tvbo.codegen.dims.broadcast_by_name`), the axes each symbol it reads carries, whether laying changed it, and the text each of *texts* binds where it stands in an axis or a name position.

    *functions* are the experiment's functions by name, which the equation calls as functions; a call to one whose body is an equation computes that body on what it is passed, laid by name like the rest of the expression, and a call that stays a call has the axes its function declares (:func:`_call_axes`), unknown where it declares none.

    The input carries *src_dims* under a generic source name (:data:`SOURCE_ARG_NAMES`) and under each of its *sources*' own names, and *bound* gives other names their own axes, ``None`` where unknown. Each of *texts*, an argument whose value is text, stands as that text where it is in an axis or a name position (:func:`tvbo.codegen.dims.text_arguments`) and reads as unknown anywhere else. Every other free symbol is a scalar constant, and a name standing in an axis position is an axis, not a variable. An expression that combines an operand whose axes cannot be followed with one whose axes are known is left as written, numpy pairing the two by position, since no name says how they meet; one that combines an operand carrying an axis name more than once with others it would be laid beside raises.

    The axes come keyed by symbol in the order the equation's text first names each, the symbols it does not name after them, so a combination's operands are laid on their axes in the order the equation first names an operand that carries each, whatever the order of *sources* or of *bound*: ``freqs - level`` over a ``(frequency,)`` and a ``(node,)`` operand lies on ``(frequency, node)`` whichever of the two is sourced first.
    """
    from tvbo.parse.expression import parse_eq

    carriers = {str(s): src_dims for s in [*SOURCE_ARG_NAMES, *sources]}
    carriers.update({str(k): v for k, v in (bound or {}).items()})
    texts = {str(k): v for k, v in (texts or {}).items() if str(k) not in carriers}
    functions = functions or {}
    calls = _call_axes(functions)
    expr = _followed_calls(parse_eq(str(rhs), parameters=[*carriers, *texts], functions=list(functions)), functions)
    named, elsewhere = text_arguments(expr, texts)
    expr = expr.xreplace({s: named[str(s)] for s in expr.free_symbols if str(s) in named})
    env = {**{k: None if v is None else tuple(v) for k, v in carriers.items()}, **dict.fromkeys(elsewhere)}
    axes = axis_symbols(expr, env, calls)
    env.update({str(s): () for s in expr.free_symbols if str(s) not in axes and str(s) not in env})
    named_at = {name: i for i, name in enumerate(dict.fromkeys(_IDENTIFIER.findall(str(rhs))))}
    env = dict(sorted(env.items(), key=lambda item: named_at.get(item[0], len(named_at))))
    written = {k: str(v) for k, v in named.items()}
    try:
        laid = broadcast_by_name(expr, env, calls)
    except PositionalPairing:
        return expr, env, False, written
    return laid, env, laid is not expr, written


def equation_dims(
    rhs,
    src_dims: tuple | None,
    sources: Iterable[str] = (),
    bound: Mapping | None = None,
    texts: Mapping | None = None,
    functions: Mapping[str, Any] | None = None,
) -> tuple | None:
    """The axes an ``equation`` leaves, followed by name (:func:`tvbo.codegen.dims.expression_dims`) through the expression :func:`laid_equation` lays on the same arguments, a call that stays a call on the axes its function declares (:func:`_call_axes`); ``None`` where it reads an operand whose axes are unknown, or leaves them unknowable."""
    return expression_dims(*laid_equation(rhs, src_dims, sources, bound, texts, functions)[:2], _call_axes(functions or {}))


def _step_holder(step: Any, functions: Mapping[str, Any]) -> Any:
    """What a pipeline *step* computes by: the step itself where it carries an ``equation``, a ``callable`` or ``output_dims`` (an ``iri:`` step carries its curated function's, merged into it), else the experiment function its ``function:`` names, else None."""
    if any(get_attr(step, slot) is not None for slot in ("equation", "callable", "output_dims")):
        return step
    ref = get_attr(step, "function")
    return functions.get(str(get_attr(ref, "name", ref))) if ref else None


_TEXT = object()
"""What :func:`_bound_axes` returns for text that names nothing followed, which reads as a literal in an axis or a name position."""


def _bound_axes(value: Any, env: Mapping[str, Any], obs_by_name: Mapping[str, Any]) -> Any:
    """The axes of what a pipeline argument's *value* binds, ``None`` where unknown and :data:`_TEXT` for text that names nothing followed.

    A number, or text spelling one, is a scalar, and any other value that is not text (a list, a mapping) is unknown. A name, with ``observations.<name>`` read as ``<name>``, is looked up in *env*, which holds every recorded model variable on its own column of the window, the step's input as ``data``, every earlier step's output by each name it goes by, every followed observation and each observation's named outputs as ``<observation>.<output>``. Any other reference is read as :func:`parse_reference` reads it: ``integration.<x>`` is the model trajectory, text that refers to nothing is text, and a reference to anything else (an observation, a pipeline local, the network, a ``data_source`` array) is unknown.
    """
    if not isinstance(value, str):
        return () if isinstance(value, (bool, int, float)) else None
    if spells_literal(value):
        return ()
    value = canonical_observation_ref(value, obs_by_name)
    if value in env:
        return env[value]
    kind = parse_reference(value, obs_by_name)[0]
    if kind == "integration":
        return TRAJECTORY_DIMS
    return _TEXT if kind == "literal" else None


def _step_axes(
    step: Any,
    holder: Any,
    inputs: list,
    env: Mapping[str, Any],
    obs_by_name: Mapping[str, Any],
    read_as_input: Iterable[str],
    carriers: Mapping[str, Any],
    functions: Mapping[str, Any],
) -> tuple[tuple | None, LaidEquation | None]:
    """The axes pipeline *step* leaves, computed by *holder* (:func:`_step_holder`), with *inputs* the axes of what it is handed: its one input, or each source in order at the first step of an observation over several; and its equation where :func:`laid_equation` lays its operands by name and the code prints it from that equation (:func:`renders_equation`), else ``None``.

    A step whose reduction kind :func:`step_kind` finds has that kind's axes. Otherwise each argument carries the axes of what its value binds (:func:`_bound_axes`) in *env*, the step's own value over its function's default and a ``used:`` array unknown, and each argument with no value takes the next of *inputs*. An equation is followed by name (:func:`laid_equation`) on the input *env* holds as ``data``, also read under each of *read_as_input*, with *carriers* giving other names their own axes and each parameter its equation declares, unless an argument goes by its name, a scalar under that name, as the rendered code reads it, not the SymPy constant of the name (``I``, ``E``), each call it makes to one of *functions*, the experiment's by name, followed through that function's body; a callable has the axes its ``output_dims`` declares (:func:`tvbo.codegen.dims.declared_output_dims`), an argument with no value left over being unknown there. A kernel (``time_range``), a callable that declares no ``output_dims`` and a step with no definition are unknown.
    """
    kind = step_kind(step)
    if kind:
        return reduction_dims({"kind": kind}) or None, None
    if holder is None or get_attr(holder, "time_range") is not None:
        return None, None
    values = {} if holder is step else argument_values(get_attr(holder, "arguments"))
    used = set()
    for k, a in keyed_items(get_attr(step, "arguments"), "arguments"):
        if get_attr(a, "used") is not None:
            used.add(str(k))
        elif get_attr(a, "value") is not None or str(k) not in values:
            values[str(k)] = get_attr(a, "value")
    bound, texts, leftover = dict.fromkeys(used), {}, []
    pending = list(inputs)
    for k, v in values.items():
        if k in used:
            continue
        if v is None:
            if pending:
                bound[k] = pending.pop(0)
            else:
                leftover.append(k)
        elif (axes := _bound_axes(v, env, obs_by_name)) is _TEXT:
            texts[k] = v
        else:
            bound[k] = axes
    equation = get_attr(holder, "equation")
    if equation is not None:
        parameters = (str(k) for k, _ in keyed_items(get_attr(equation, "parameters"), "parameters"))
        constants = {k: () for k in parameters if k not in texts}
        rhs = get_attr(equation, "rhs")
        expr, axes, laid, named = laid_equation(
            rhs, env["data"], read_as_input, {**carriers, **constants, **bound}, texts, functions
        )
        function = None if holder is step else _step_reducer_name(step)
        printed = LaidEquation(axes, named, function) if laid and renders_equation(holder) else None
        return expression_dims(expr, axes, _call_axes(functions)), printed
    declared = get_attr(holder, "output_dims")
    return None if declared is None else declared_output_dims(declared, {**dict.fromkeys(leftover), **bound}, texts), None


def pipeline_axes(
    obs: Any,
    first_inputs: list,
    env: Mapping[str, Any],
    obs_by_name: Mapping[str, Any],
    functions: Mapping[str, Any],
    read_as_input: Iterable[str],
    carriers: Mapping[str, Any],
) -> tuple[tuple | None, dict[str, Any], list, list]:
    """The axes *obs*'s pipeline leaves, each step's output by every name it goes by, the axes each step reads as its input (:func:`_input_axes`), and each step's equation where its operands are laid by name (:class:`LaidEquation`), ``None`` for any other step.

    Steps are followed in order (:func:`_step_axes`), each reading the output :func:`step_input` resolves, as the generated code does, else the pipeline's own input: *first_inputs* at the first step, their common axes at a later one. A step declares its ``input`` and ``output`` as the code generator reads them: those of the experiment function its ``function:`` names, the step's own ``output`` overriding, else its own. A step with several outputs leaves each unknown. *env* maps every recorded model variable, every observation followed so far and each of their named outputs to its axes; *read_as_input* and *carriers* are as :func:`_step_axes` reads them.
    """
    outputs: dict[str, Any] = {}
    reads: list = []
    laid: list = []
    names: list[str] = []
    written: list[list[str]] = []
    axes = x = _input_axes(first_inputs)
    for i, step in enumerate(as_list(get_attr(obs, "pipeline"))):
        name = pipeline_step_name(step, i)
        definition = (functions.get(name) if get_attr(step, "function") else None) or step
        read = step_input(canonical_observation_ref(get_attr(definition, "input"), obs_by_name), names, written)
        inputs = [outputs.get(read)] if read is not None else first_inputs if i == 0 else [x]
        reads.append(_input_axes(inputs))
        try:
            axes, equation = _step_axes(
                step,
                _step_holder(step, functions),
                inputs,
                ChainMap({"data": reads[-1]}, outputs, env),
                obs_by_name,
                read_as_input,
                carriers,
                functions,
            )
        except ValueError as error:
            raise ValueError(
                f"Observation {get_attr(obs, 'name', '?')!r} step {_step_reducer_name(step)!r}: {error}"
            ) from None
        laid.append(equation)
        names.append(name)
        written.append(step_output_names(get_attr(step, "output") or get_attr(definition, "output"), name))
        axes = None if len(written[-1]) > 1 else axes
        outputs.update(dict.fromkeys({name, *written[-1]}, axes))
    return axes, outputs, reads, laid


def _followed_axes(
    name: str,
    obs: Any,
    obs_by_name: Mapping[str, Any],
    env: dict[str, Any],
    functions: Mapping[str, Any],
    reads: dict[str, list],
    laid: dict[str, list],
) -> tuple | None:
    """The axes observation *name* leaves, followed through its pipeline (:func:`pipeline_axes`) or its own equation (:func:`equation_dims`) from what it sources, its named outputs added to *env* as ``<name>.<output>``, the axes each of its steps reads to *reads* and each step's equation its operands are laid by name in to *laid*; ``None`` where unknown.

    One over model variables (:func:`_reads_model`) is handed :data:`TRAJECTORY_DIMS`, which its sources' names also read; a derived one is handed its source observations' axes as *env* holds them, each source's name reading its own, its one source's or several equal ones' standing for the input. One that sources nothing is followed from what its steps or its equation compute alone. A bare monitor is the trajectory window and a derived observation without a pipeline its sources' common axes. An observation that sources anything but model variables or observations is unknown, and so is the value of one that something beyond its pipeline transforms (:func:`_transformed_after_pipeline`), whose steps are still followed.
    """
    sources = _source_names(obs)
    if _reads_model(obs, obs_by_name):
        inputs, read_as_input, carriers = [TRAJECTORY_DIMS], sources, {}
    elif all(s.split(".", 1)[0] in obs_by_name for s in sources):
        inputs = [env.get(s) for s in sources]
        read_as_input, carriers = (), dict(zip(sources, inputs, strict=True))
    else:
        return None
    rhs = get_attr(get_attr(obs, "equation"), "rhs")
    if as_list(get_attr(obs, "pipeline")):
        axes, outputs, reads[name], laid[name] = pipeline_axes(
            obs, inputs, env, obs_by_name, functions, read_as_input, carriers
        )
        env.update({f"{name}.{k}": v for k, v in outputs.items()})
    elif rhs:
        try:
            axes = equation_dims(rhs, _input_axes(inputs), read_as_input, carriers, functions=functions)
        except ValueError as error:
            raise ValueError(f"Observation {name!r}: {error}") from None
    else:
        axes = _input_axes(inputs) if sources else None
    return None if _transformed_after_pipeline(obs) else axes


def _observations_read(obs: Any, obs_by_name: Mapping[str, Any], functions: Mapping[str, Any]) -> set[str]:
    """The observations *obs* reads: those it sources and those an argument of one of its steps names, by itself or by one of its outputs."""
    values = _source_names(obs)
    for step in as_list(get_attr(obs, "pipeline")):
        for holder in (step, _step_holder(step, functions)):
            values += argument_values(get_attr(holder, "arguments")).values()
    refs = (str(canonical_observation_ref(v, obs_by_name)) for v in values if isinstance(v, str))
    return {r.split(".", 1)[0] for r in refs} & set(obs_by_name)


def _network_dims(obs: Any) -> tuple:
    """The axes of an observation bound from the network without a pipeline (:func:`is_network_observation`), a BEP017 relational matrix or an edge layer: the network's edge axes, :data:`tvbo.codegen.dims.EDGE_DIMS`."""
    sources = _source_names(obs)
    network = is_network_observation(obs) and not as_list(get_attr(obs, "pipeline"))
    return EDGE_DIMS if network and all(s.startswith("network.") for s in sources) else ()


def _analysis_dims(name: str, obs: Any, experiment: Any) -> dict[str, tuple]:
    """The outputs analysis observation *name* writes, with their axes: those :data:`_ANALYSIS_OUTPUTS` gives its type, and for a ``gradient`` of a scalar with respect to one parameter that parameter's layout (:func:`tvbo.classes.optimization.fitted_dims`)."""
    from types import SimpleNamespace

    analysis = get_attr(obs, "analysis")
    kind = str(get_attr(analysis, "type", "") or "")
    if kind in _ANALYSIS_OUTPUTS:
        return {f"{name}{suffix}": d for suffix, d in _ANALYSIS_OUTPUTS[kind].items()}
    wrt = [str(w) for w in as_list(get_attr(analysis, "wrt"))]
    if kind != "gradient" or len(wrt) != 1:
        return {}
    from tvbo.classes.optimization import fitted_dims, fitted_parameters

    entries = fitted_parameters(SimpleNamespace(name=name, free_parameters=wrt), experiment)
    return {name: fitted_dims(entries[0])} if entries else {}


_COLLAPSING_AGGREGATIONS = frozenset({"mean", "variance", "std", "first_passage", "last", "first"})


def _aggregation_dims(obs: Any, obs_by_name: dict[str, Any]) -> tuple:
    """The axes a post-scan aggregation over a model variable leaves: a length-one variable axis, one column per node.

    The materialised path reads the trajectory as ``data[:, voi:voi + 1, :]``, the source's own column kept as an axis, and collapses time, so the value is ``(variable, node)``; its ``reduce: streaming`` twin drops the variable axis and is named by :func:`reduction_dims` instead. A pipeline, an observer, an external ``class_reference`` monitor (which returns its own series and ignores ``aggregation``), a streamed observation and a source that is itself an observation or a network constant each have a shape of their own and are not named here.
    """
    agg = get_attr(obs, "aggregation", None)
    agg = str(getattr(agg, "value", agg) or "").lower()
    if (
        agg not in _COLLAPSING_AGGREGATIONS
        or is_streaming(obs)
        or as_list(get_attr(obs, "pipeline"))
        or get_attr(obs, "dynamics") is not None
        or get_attr(obs, "class_reference") is not None
    ):
        return ()
    if not _reads_model(obs, obs_by_name):
        return ()
    return ("variable", "node")


class ObservationAxes(NamedTuple):
    """What :func:`observation_axes` follows: each observation's axis names, the axes each pipeline step reads as its input, and each step's :class:`LaidEquation`."""

    dims: dict[str, tuple]
    reads: dict[str, list]
    laid: dict[str, list]


def observation_axes(experiment: Any, reductions: dict[str, Any] | None = None) -> ObservationAxes:
    """Every observation's axis names, keyed by observation name, for each whose axes are known and are not a scalar's; for each observation with a pipeline the axes each of its steps reads as its input, ``None`` where unknown; and for each such observation each step's equation where its operands are laid by name (:class:`LaidEquation`), ``None`` for any other step.

    An observation's own ``dims:`` wins wherever it is declared. Otherwise :func:`reduction_dims` names the axes of its reduction, :func:`_aggregation_dims` those of a post-scan aggregation, :func:`_network_dims` those of a matrix bound from the network, and :func:`_analysis_dims` those of each output an analysis writes. Every other observation is followed through the functions it computes (:func:`_followed_axes`): from :data:`TRAJECTORY_DIMS` over the model trajectory, from its sources' axes when it derives from other observations, each argument carrying the axes of what it binds, a recorded model variable its own column of the window, ``(time, node)``. A step nothing here can follow leaves the observation absent, for its author to declare.

    Every pipeline and equation is followed once, after every observation it reads (:func:`_observations_read`), so another observation can read its named outputs and the code renders each equation step on the axes of what it reads, its operands combined by name as they are followed here (:func:`laid_equation`); one met again along a cycle reads as unknown. Where a declared observation's axes are followed, their rank must be the declaration's: a declaration names the axes, it cannot add or drop one, and one that does is refused here, naming the observation and both, rather than when its value is labelled after the run. A step or an equation the follower refuses raises, naming its observation, whether or not the observation's axes are declared.

    *reductions* is :func:`resolve_reductions` of the same experiment, for a caller that already holds it; without it each undeclared observation's reduction is resolved here.
    """
    obs_by_name = {str(n): o for n, o in keyed_items(get_attr(experiment, "observations"), "observations")}
    functions = functions_by_name(experiment)
    declared = {n: tuple(str(x) for x in d) for n, o in obs_by_name.items() if (d := as_list(get_attr(o, "dims")))}
    known: dict[str, Any] = dict(declared)
    for n, o in obs_by_name.items():
        known.update({k: v for k, v in _analysis_dims(n, o, experiment).items() if k not in declared})
        if n in declared:
            continue
        d = (
            reduction_dims(reductions.get(n) if reductions is not None else resolve_reduction(o, experiment))
            or _aggregation_dims(o, obs_by_name)
            or _network_dims(o)
        )
        if d:
            known[n] = d
    followed = [
        n
        for n, o in obs_by_name.items()
        if n not in known or as_list(get_attr(o, "pipeline")) or get_attr(o, "equation") is not None
    ]
    variables = get_recorded_variable_names(get_attr(experiment, "dynamics"), experiment)[2]
    env: dict[str, Any] = {**dict.fromkeys(variables, ("time", "node")), **known}
    leaves: dict[str, Any] = {}
    reads: dict[str, list] = {}
    laid: dict[str, list] = {}

    def follow(n: str) -> None:
        """Follow observation *n* after every followed observation it reads."""
        if n in leaves:
            return
        leaves[n] = None
        refs = _observations_read(obs_by_name[n], obs_by_name, functions)
        for ref in (r for r in followed if r in refs):
            follow(ref)
        leaves[n] = _followed_axes(n, obs_by_name[n], obs_by_name, env, functions, reads, laid)
        if n not in known:
            env[n] = leaves[n]

    for n in followed:
        follow(n)
    for n, d in leaves.items():
        if n in declared and d is not None and len(d) != len(declared[n]):
            raise ValueError(
                f"Observation {n!r} declares dims {declared[n]}, {len(declared[n])} axis/axes, but what it computes is followed to {d}, {len(d)}; correct its `dims:` to name the axes it returns."
            )
    return ObservationAxes({n: tuple(d) for n in [*known, *followed] if (d := env.get(n))}, reads, laid)


def observation_dims(experiment: Any, reductions: dict[str, Any] | None = None) -> dict[str, tuple]:
    """Every observation's axis names, keyed by observation name, for each whose axes are known and are not a scalar's (:func:`observation_axes`)."""
    return observation_axes(experiment, reductions).dims


def _partition_group_count(pdef: dict[str, Any], gather: str) -> int:
    """Group count for a `partition` = the leading axis of its (n_groups, n) gather table.

    Fixed at codegen: from the declared shape's literal leading dim, the literal value's outer length, or the leading dim of the materialised (produced/sourced) gather artifact, read from its header so the table itself is never loaded.
    """
    shape = pdef.get("shape")
    if shape is not None:
        head = shape[0] if isinstance(shape, (list, tuple)) else str(shape).strip().lstrip("(").split(",")[0].strip()
        try:
            return int(head)
        except (TypeError, ValueError):
            pass
    val = pdef.get("value")
    if val is not None:
        try:
            return len(val)
        except TypeError:
            pass
    lazy = pdef.get("lazy")
    if lazy:
        from tvbo.data.matrix_io import LazyArrayStore

        path, key = lazy
        return int(LazyArrayStore(Path(path), {}).info(key).shape[0])
    raise ValueError(
        f"partition gather {gather!r}: cannot determine the group count from its shape ({shape!r}), "
        "value, or materialised artifact; declare a literal (n_groups, n) leading dimension."
    )


def _is_text(pdef: dict[str, Any]) -> bool:
    """Whether the materialised constant *pdef* holds text, such as a bundle's group labels, read from its file's header; a literal or a constant not yet materialised is not."""
    lazy = pdef.get("lazy")
    if not lazy:
        return False
    from tvbo.data.matrix_io import LazyArrayStore

    path, key = lazy
    return LazyArrayStore(Path(path), {}).info(key).dtype.kind in "OSU"


def _toposort_derived(derived: list[dict[str, Any]], dv_names: set) -> list[dict[str, Any]]:
    """Order observer derived variables so each follows the DVs its expression reads — a STABLE topological sort of the DV dependency DAG. The observer's derived variables form a DAG (each RHS reads earlier DVs, states, parameters, or the source), but the keyed collection does not preserve authoring order, so a chain like ``U = f(pgn)`` declared before ``pgn = g(pg)`` would otherwise emit ``U`` above its input and reference an unbound name. Independent variables keep their incoming order (an already-valid or single-DV chain is unchanged, so existing observers emit byte-identically); raises on a dependency cycle."""

    def _deps(entry: dict[str, Any]) -> set:
        if "surrogate" in entry:
            s = entry["surrogate"]
            d = {n for n in (str(x) for x in s["expr"].free_symbols) if n in dv_names}
            d.add(s["statistic"])  # the observed value reuses the statistic DV
            return d & dv_names
        return {n for n in (str(x) for x in entry["expr"].free_symbols) if n in dv_names}

    idx = {d["name"]: i for i, d in enumerate(derived)}
    deps = {d["name"]: _deps(d) for d in derived}
    placed: set = set()
    ordered: list[dict[str, Any]] = []
    remaining = list(derived)
    while remaining:
        ready = [d for d in remaining if deps[d["name"]] <= placed]
        if not ready:
            raise ValueError(
                f"Observation reduction has a cyclic derived-variable dependency among {sorted(d['name'] for d in remaining)}."
            )
        nxt = min(ready, key=lambda d: idx[d["name"]])
        ordered.append(nxt)
        placed.add(nxt["name"])
        remaining.remove(nxt)
    return ordered


def _resolve_propagation_gate(
    partition: Any, parameters: dict[str, Any], derived: list[dict[str, Any]], name: Any
) -> dict[str, Any] | None:
    """A partition's declared ``propagation`` gate as the wave reducer emits it, or ``None`` when the partition declares none.

    Returns the ``direction`` derived-variable names in declared order, the ``mask`` parameter and the ``min_dispersion`` threshold. Each name must be one the observer defines: a direction component that is not a derived variable, or a mask that is not an observer parameter, raises here rather than emitting a reducer that reads an unbound name.
    """
    gate = get_attr(partition, "propagation", None)
    if gate is None:
        return None
    direction = [str(d) for d in as_list(get_attr(gate, "direction"))]
    mask = str(get_attr(gate, "mask"))
    dv_names = {d["name"] for d in derived}
    missing = [d for d in direction if d not in dv_names]
    if missing:
        raise ValueError(
            f"Observation {name!r}: its `partition.propagation` direction components {missing} are not "
            f"observer derived variables ({sorted(dv_names)}); name the per-element unit direction components."
        )
    if mask not in parameters:
        raise ValueError(
            f"Observation {name!r}: its `partition.propagation` mask {mask!r} is not an observer parameter "
            f"({sorted(parameters)}); it must be the (n_groups, n_elements) element weights."
        )
    return {"direction": direction, "mask": mask, "min_dispersion": float(to_numeric(get_attr(gate, "min_dispersion")))}


def _refuse_bundle_collisions(name: Any, bundles: dict[str, list[str]], declared: dict[str, list[str]]) -> None:
    """Refuse a bundle output named like another symbol of observation *name*.

    *bundles* maps each bundle parameter to the outputs it binds (:func:`tvbo.data.param_io.bundle_outputs`), and *declared* each kind of symbol the observer declares, a ``state variable`` or a ``parameter``, to its names. An output that one of those, or another output, also names would leave the rendered update reading whichever binding came last, so it is refused, naming the bundle and the symbol.
    """
    owners = {symbol: f"{kind} {symbol!r}" for kind, names in declared.items() for symbol in names}
    for bundle, outputs in bundles.items():
        for output in outputs:
            if output in owners:
                raise ValueError(
                    f"Observation {name!r}: parameter {bundle!r} binds its producer's output {output!r}, the name of the observer's {owners[output]}; one name binds one symbol."
                )
            owners[output] = f"output {output!r} of parameter {bundle!r}"


def resolve_reduction(obs: Any, experiment: Any = None) -> dict[str, Any] | None:
    """Lift an observation's auxiliary ``dynamics`` into a backend-agnostic reduction.

    An observation may declare a co-integrated auxiliary ``Dynamics`` (the observer) that computes it online as a time recurrence, instead of a post-scan ``pipeline``.
    An observation may instead opt a post-scan ``pipeline`` into streaming via ``reduce: streaming`` (currently the HRF-Volterra BOLD pipeline), in which case the reducer is lifted by :func:`_resolve_bold_stream` (tagged ``kind: 'convolution'``).
    This resolves that Dynamics into clean context for the reduction partial: the source state variable read, and for each observer state its ``init`` value, its discrete update RHS (``equation.rhs`` with ``equation_type: recurrence``), and whether it is an *accumulator* — its update references its own symbol, so its commit is gated on the first step while its memory input is still unset (a memory state, which does not reference itself, updates every step). The readout is the observer ``output`` (a derived variable's RHS, or a bare final state), and any user ``functions`` (e.g. ``wrap``) are surfaced for the printer. Returns ``None`` when the observation declares no ``dynamics`` (the post-scan path runs).

    Every RHS is parsed to a **sympy** expression against the observer's symbolic vocabulary (its states, its ``parameters``, the source, and the framework scalars ``dt``/``count``; user functions become undefined ``Function``s). An observer parameter is a named constant exactly as a model Dynamics' parameters are, scalar or array-valued (a mesh operator, a template matrix), and binds by name in the rendered update. A parameter whose producer is a bundle (:func:`tvbo.data.param_io.bundle_outputs`) binds each of its outputs as a constant of that name instead, and a ``partition.over`` naming it stands for all of them. That makes the analysis symbolic, not string-based: accumulator classification is ``state_symbol in expr.free_symbols``, and an unknown symbol (a typo) is caught here rather than surfacing as a codegen error. The context carries sympy ``Expr`` objects; the partial renders them per backend via ``render_expression`` (which accepts sympy directly). Returns ``None`` when the observation declares no ``dynamics`` (the post-scan path runs).

    Backend array primitives (``take``, ``sum_axis``, ``clip``, ``matmul``, …) join that vocabulary as undefined ``Function``s the printer lowers later, exactly as ``parse_eq`` registers them — without it a name colliding with a SymPy builtin (``take`` is ``sympy.utilities.iterables.take``) is evaluated at parse time and blows up.

    A derived variable's ``surrogate`` reuses the already-computed statistic DV as its observed value, so the statistic has to be declared BEFORE it; the reverse order would reference a name assigned further down the emitted function, a runtime ``NameError`` with nothing failing at codegen. The family-wise (Westfall–Young) extremum follows the test sidedness — max-T for a ``>=`` test, min-T for ``<=`` — and is derived here rather than author-set, so an incoherent extremum/direction pairing cannot be expressed. Each surrogate's p-value DV is interleaved back into the chain at its declaration position so a DV consuming it is emitted after it; a surrogate entry carries no ``expr``, because the renderer emits the vmap-fold over the permutation table instead.

    A ``partition`` lifts the observer into a GROUPED reduction (``kind: 'wave'``): the per-step chain is written once for a single group, vmapped over the partition axis, and folded to per-group scalar metrics.
    """
    # Opt-in streaming of a post-scan observation: lifted to a block reducer instead of the dynamics-observer recurrence path below. A cumulative mean/std/variance over a source (no HRF/BOLD pipeline) synthesizes a running-moment accumulator; an HRF-Volterra BOLD pipeline lifts the convolution reducer. An observation that declares its own `dynamics` is already a reducer; `reduce: streaming` on it opts that reducer into the post-tuning carry (streaming_post_eval_plan) rather than selecting a pipeline-lifted one, so the observer path below owns it.
    if is_streaming(obs) and get_attr(obs, "dynamics") is None:
        _agg = get_attr(obs, "aggregation", None)
        _agg = str(getattr(_agg, "value", _agg) or "").lower()
        _pipe = as_list(get_attr(obs, "pipeline"))
        if not _pipe and _agg in {"mean", "std", "variance", "last", "first_passage"}:
            return _resolve_stat_stream(obs)
        # A step whose callable a recipe replaces streams through it (a `window` recipe as a cumulative co-moment FC, a `run` recipe as a fold over the run), a subsampling step as a stride, and any other pipeline as the HRF/BOLD convolution reducer.
        if _pipe:
            _fc = _resolve_fc_stream(obs)
            if _fc is not None:
                return _fc
            _run = _resolve_run_stream(obs)
            if _run is not None:
                return _run
            _sub = _resolve_subsample_stream(obs, experiment)
            if _sub is not None:
                return _sub
        return _resolve_bold_stream(obs, experiment)

    import sympy as sp

    dyn = get_attr(obs, "dynamics")
    if dyn is None:
        return None
    source = obs_source(obs)

    svs = get_attr(dyn, "state_variables")
    sv_pairs = list(svs.items()) if hasattr(svs, "items") else []
    sv_names = [str(n) for n, _ in sv_pairs]

    # Derived variables (per-step intermediates). Their names join the symbolic vocabulary so a richer observer's DV can reference an earlier DV (a detector chain, e.g. ``pgn = pg / nrm``); a simple observer has none and this is inert.
    dvs = get_attr(dyn, "derived_variables")
    dv_map = dict(dvs.items()) if hasattr(dvs, "items") else {}
    dv_names = [str(n) for n in dv_map]

    # Derived PARAMETERS are constants (see below); their names bind in every expression exactly as a parameter's does.
    dps = get_attr(dyn, "derived_parameters")
    dp_map = dict(dps.items()) if hasattr(dps, "items") else {}
    dp_names = [str(n) for n in dp_map]

    # Named constants the observer's expressions bind by name — resolved exactly as a model Dynamics' parameters are (same helper), so a scalar and an array-valued constant (e.g. a mesh operator) declare identically and need no observer-specific provenance path.
    from tvbo.data import param_io

    param_map = get_attr(dyn, "parameters") or {}
    param_objs = dict(param_map.items()) if hasattr(param_map, "items") else {str(get_attr(p, "name")): p for p in param_map}
    param_names, param_values, param_shapes = get_param_info(param_map)
    bundles = {n: outputs for n in param_names if (outputs := param_io.bundle_outputs(param_objs[n]))}
    _refuse_bundle_collisions(
        get_attr(obs, "name", None),
        bundles,
        {
            "state variable": sv_names,
            "derived variable": dv_names,
            "derived parameter": dp_names,
            "parameter": [n for n in param_names if n not in bundles],
        },
    )

    # Resolve each constant to what the template emits: a literal binds inline; a sourced/produced one is materialised (codegen-time) to a content-addressed artifact and emitted as a lazy (file, key) the backend reads at run time, so a large operator never enters the generated source; a bundle binds each output its producer declares as a constant of that name, all read from the producer's one artifact. The spec dir grounds a relative source path exactly as bids_dir is grounded. Materialisation runs the producer and writes to disk, so it happens ONLY when an experiment is supplied — i.e. at genuine emission. resolve_reduction is also called bare (no experiment) as a cheap "is this a streaming reducer?" predicate; that path must stay side-effect-free, so a lazy constant is left deferred (never materialised just to answer a boolean, and never triggering an igl precompute as a side effect).
    src_file = get_attr(experiment, "_source_file", None) if experiment is not None else None
    src_dir = Path(src_file).parent if src_file else None
    parameters: dict[str, Any] = {}
    for n in param_names:
        if n in bundles:
            bound = param_io.materialise_bundle(param_objs[n], context=experiment) if experiment is not None else {}
            for output in bundles[n]:
                parameters[output] = {"lazy": (str(bound[output][0]), output) if bound else None, "shape": None}
        elif n in param_values:
            parameters[n] = {"value": param_values[n], "shape": param_shapes.get(n)}
        elif experiment is None:
            parameters[n] = {"lazy": None, "shape": param_shapes.get(n)}  # deferred
        else:
            path, key = param_io.materialise(param_objs[n], source_dir=src_dir, context=experiment)
            parameters[n] = {"lazy": (str(path), key), "shape": param_shapes.get(n)}
    param_names = list(parameters)  # the names the observer binds, a bundle's outputs in place of the bundle
    # One symbol cannot denote both a per-step state and a fixed constant: the update would read whichever the renderer bound last, silently.
    shadowed = sorted(set(param_names) & set(sv_names))
    if shadowed:
        raise ValueError(
            f"Observation reduction observer declares {shadowed} as both a state "
            f"variable and a parameter; a symbol must denote one or the other."
        )

    # A curated observer cannot know which model state a study will point it at, so it writes its input as the canonical OBSERVER_INPUT — the device a curated Coupling already uses for its presynaptic state (`x_j`) and summed input (`gx`). It is bound here to whatever `source` names, so every rendered expression carries the real symbol and no backend template needs to know about the alias. An observer that declares its own symbol of that name means that symbol, and no alias applies.
    own = set(sv_names) | set(param_names) | set(dv_names) | set(dp_names)
    alias = OBSERVER_INPUT if source and OBSERVER_INPUT not in own else None

    # Symbolic vocabulary: observer states + parameters + source + framework scalars are Symbols; the observer's user functions are undefined Functions. Parse every RHS against it.
    allowed = own | ({source} if source else set()) | {"dt", "count"} | ({alias} if alias else set())
    loc: dict[str, Any] = {n: sp.Symbol(n) for n in allowed}
    loc["pi"] = sp.pi
    # setdefault, so a declared symbol of the same name still wins over the primitive.
    from tvbo.parse.expression import ARRAY_FUNCTIONS, array_syntax

    for _afn in ARRAY_FUNCTIONS:
        loc.setdefault(str(_afn), sp.Function(str(_afn)))
    funcs = get_attr(dyn, "functions")
    functions: dict[str, Any] = {}
    for fname, fn in funcs.items() if hasattr(funcs, "items") else []:
        feq = get_attr(fn, "equation")
        fargs = [str(get_attr(a, "name", a)) for a in as_list(get_attr(fn, "arguments"))]
        frhs = get_attr(feq, "rhs") if feq is not None else None
        loc[str(fname)] = sp.Function(str(fname))
        fexpr = (
            sympify(array_syntax(str(frhs)), locals={**{a: sp.Symbol(a) for a in fargs}, "pi": sp.pi})
            if frhs is not None
            else None
        )
        functions[str(fname)] = {"args": fargs, "expr": fexpr}

    def _parse(rhs_str: str, where: str):
        expr = sympify(array_syntax(rhs_str), locals=loc)
        unknown = {str(s) for s in expr.free_symbols} - allowed
        if unknown:
            raise ValueError(
                f"Observation reduction {where}: unknown symbol(s) {sorted(unknown)}; "
                f"available are the observer states {sv_names}, its parameters "
                f"{param_names}, the source {source!r}"
                f"{f' (also as {alias!r})' if alias else ''}, and dt/count."
            )
        return expr.subs(sp.Symbol(alias), sp.Symbol(source)) if alias else expr

    from tvbo.codegen.code import bind_names

    def _text(rhs_str):
        """*rhs_str* as written, the observer input bound to the source, for the printer that keeps the authored operation order; None when it is not plain Python arithmetic."""
        bound = bind_names(str(rhs_str), {alias: source} if alias else {})
        return bound[0] if bound is not None else None

    states: list[dict[str, Any]] = []
    windowed = False
    for name, sv in sv_pairs:
        name = str(name)
        eq = get_attr(sv, "equation")
        rhs = get_attr(eq, "rhs") if eq is not None else None
        if rhs is None:
            continue
        expr = _parse(str(rhs), f"state {name!r}")
        # Optional reverse recurrence: the per-step downdate removing the sample leaving a sliding window (the inverse of ``update``, which folds an arriving one in). Parsed against the same vocabulary — ``source`` denotes the sample being folded/removed. Its presence marks the observer a *windowed* reduction (add + evict + resync) rather than a cumulative accumulator; absent -> cumulative, unchanged.
        eeq = get_attr(sv, "evict_equation")
        erhs = get_attr(eeq, "rhs") if eeq is not None else None
        evict = _parse(str(erhs), f"evict of state {name!r}") if erhs is not None else None
        windowed = windowed or evict is not None
        states.append(
            {
                "name": name,
                "init": _reduction_init_value(sv),
                "update": expr,  # sympy Expr — the printer renders it
                "text": _text(rhs),  # the update as written, printed in its authored order where it can be
                "evict": evict,  # sympy Expr (sliding-window downdate) or None
                "is_accumulator": sp.Symbol(name) in expr.free_symbols,
            }
        )

    # The derived-variable chain, resolved as sympy exprs in declaration order (a DV may reference earlier DVs, the source, states, and parameters). A simple observer has an empty chain and reads its value straight from ``output`` below; a detector observer computes this chain per step and the renderer emits it as sequential assignments.
    derived = []
    for dname, dvobj in dv_map.items():
        deq = get_attr(dvobj, "equation")
        drhs = get_attr(deq, "rhs") if deq is not None else None
        if drhs is None:
            continue
        derived.append({"name": str(dname), "expr": _parse(str(drhs), f"derived variable {dname!r}"), "text": _text(drhs)})

    # `derived_parameters` are constants of the observer — functions of its parameters and `dt`, never of a state or the observed signal — so they are bound ONCE in the reducer's preamble rather than recomputed per step. This is the slot every other backend already uses for exactly this (model Dynamics do the same), and it is what lets a readout built only from states and constants be evaluated per emitted sample instead of per step.
    derived_constants = []
    for pname, pobj in dp_map.items() if hasattr(dp_map, "items") else []:
        peq = get_attr(pobj, "equation")
        prhs = get_attr(peq, "rhs") if peq is not None else None
        if prhs is None:
            continue
        expr = _parse(str(prhs), f"derived parameter {pname!r}")
        bad = {str(s) for s in expr.free_symbols} & (set(sv_names) | set(dv_names) | ({source} if source else set()))
        if bad:
            raise ValueError(
                f"Observation reduction derived parameter {str(pname)!r} references {sorted(bad)}, "
                "which vary per step; a derived parameter is a constant. Declare it as a "
                "derived variable instead."
            )
        derived_constants.append({"name": str(pname), "expr": expr, "text": _text(prhs)})

    # Permutation-significance surrogates: a derived variable may declare a `surrogate` (re-evaluate a named statistic DV under permutations of a field, report the exceedance p-value). Resolve each to the statistic EXPANDED for its permute symbol — DVs that depend on the permuted symbol are inlined so the statistic becomes a self-contained function of it, while DVs that don't (a captured observed value, e.g. U w.r.t. an in-strength permutation) stay as symbols the renderer binds in-step. General; the wave detector is one consumer.
    dv_expr = {d["name"]: d["expr"] for d in derived}

    def _dv_deps(expr, target, seen=frozenset()):
        for s in (str(x) for x in expr.free_symbols):
            if s == target:
                return True
            if s in dv_expr and s not in seen and _dv_deps(dv_expr[s], target, seen | {s}):
                return True
        return False

    def _expand_stat(stat_name, permute):
        expr = dv_expr[stat_name]
        for _ in range(100):
            pend = {n for n in ({str(s) for s in expr.free_symbols} & set(dv_expr)) if _dv_deps(dv_expr[n], permute)}
            if not pend:
                return expr
            expr = expr.subs({sp.Symbol(n): dv_expr[n] for n in pend})
        raise ValueError(f"surrogate statistic {stat_name!r} expansion did not converge (cyclic derived variables?)")

    surrogates = []
    _dv_order = [str(k) for k in dv_map]  # declaration order = the emitted per-step chain order
    for dname, dvobj in dv_map.items():
        surr = get_attr(dvobj, "surrogate")
        if surr is None:
            continue
        stat_name = str(get_attr(surr, "statistic"))
        if stat_name not in dv_expr:
            raise ValueError(
                f"surrogate on derived variable {str(dname)!r} names statistic {stat_name!r}, "
                f"which is not a derived variable with an equation ({sorted(dv_expr)})."
            )
        if _dv_order.index(stat_name) >= _dv_order.index(str(dname)):
            raise ValueError(
                f"surrogate on derived variable {str(dname)!r} names statistic {stat_name!r} that is "
                "declared at or after it; the statistic must be computed before its surrogate — "
                "declare it earlier in the observer's derived variables."
            )
        permute = str(get_attr(surr, "permute"))
        if permute not in allowed:
            raise ValueError(
                f"surrogate on derived variable {str(dname)!r} permutes {permute!r}, which is "
                f"not an observer symbol (states {sv_names}, parameters {param_names}, source "
                f"{source!r})."
            )
        perms = str(get_attr(surr, "permutations"))
        if perms not in param_names:
            raise ValueError(
                f"surrogate on derived variable {str(dname)!r} names permutation table {perms!r}, "
                f"which is not an observer parameter ({param_names}); declare the fixed "
                "(n_perm, n) index array as a produced/sourced constant."
            )
        direction = str(get_attr(surr, "direction") or "greater_equal")
        if direction not in ("greater_equal", "less_equal"):
            raise ValueError(
                f"surrogate on derived variable {str(dname)!r} sets direction {direction!r}; "
                "expected 'greater_equal' (positive/max-T) or 'less_equal' (negative/min-T). A "
                "silent fallthrough would flip the test sidedness and the family-wise extremum."
            )
        family_reduce = (
            ("nanmax" if direction == "greater_equal" else "nanmin") if bool(get_attr(surr, "family_wise")) else None
        )
        surrogates.append(
            {
                "name": str(dname),
                "expr": _expand_stat(stat_name, permute),  # statistic as a function of `permute`
                "statistic": stat_name,  # observed value reuses the already-computed statistic DV
                "permute": permute,
                "perms": perms,
                "compare": ">=" if direction == "greater_equal" else "<=",
                "family_reduce": family_reduce,  # nan-aware FWE extremum, or None → per-element
            }
        )

    if surrogates:
        _surr_by_name = {s["name"]: s for s in surrogates}
        _eqn_by_name = {d["name"]: d for d in derived}
        derived = [
            {"name": str(n), "surrogate": _surr_by_name[str(n)]} if str(n) in _surr_by_name else _eqn_by_name[str(n)]
            for n in dv_map
            if str(n) in _surr_by_name or str(n) in _eqn_by_name
        ]

    # Emit each derived variable AFTER the DVs its expression reads. The keyed collection does not preserve authoring order, so without this a valid DAG can emit an assignment above its input (an unbound-name crash); the stable sort leaves an already-ordered chain as is.
    derived = _toposort_derived(derived, {d["name"] for d in derived})

    # The readout: the (deprecated) `output` list, else the derived variable marked `record: true` — the current way a Dynamics names what it reports. Exactly one recorded variable can be the observation's value; several is ambiguous, not a default.
    outs = as_list(get_attr(dyn, "output"))
    if not outs:
        outs = [str(n) for n, d in dv_map.items() if get_attr(d, "record")]
        if len(outs) > 1:
            raise ValueError(
                f"Observation reduction observer marks {sorted(outs)} as `record: true`; "
                "an observation has one value, so exactly one derived variable may be recorded."
            )
    output = None
    output_text = None
    output_name = str(outs[0]) if outs else None
    if outs:
        out_name = str(outs[0])
        dv = dv_map.get(out_name)
        oeq = get_attr(dv, "equation") if dv is not None else None
        output = _parse(str(get_attr(oeq, "rhs")), f"output {out_name!r}") if oeq is not None else sp.Symbol(out_name)
        output_text = _text(get_attr(oeq, "rhs")) if oeq is not None else None

    # Time-reduction statistic (Observation.aggregation). Default (anything but 'median') folds a running sum (the accumulator state above) and divides by count. 'median' folds a per-node HISTOGRAM of the per-step output (bins from Observation.histogram) into the carry (O(bins) memory, no trajectory) and reads the 0.5 quantile at finalize — the streaming-safe way to get the robust median instantaneous frequency Koller uses, which a running sum cannot compute.
    statistic = "median" if str(get_attr(obs, "aggregation", None) or "mean").lower() == "median" else "mean"
    hist = get_attr(obs, "histogram", None)
    histogram = None
    if hist is not None:
        _bins = get_attr(hist, "n", None)
        histogram = {
            "lo": float(get_attr(hist, "lo", -5.0)),
            "hi": float(get_attr(hist, "hi", 55.0)),
            "bins": int(_bins) if _bins is not None else 512,
        }
    # A streaming median needs explicit bins spanning the reduced quantity's range; silently assuming a default window would clip out-of-range samples and pin the result to an edge. Require the histogram slot rather than guess.
    if statistic == "median" and histogram is None:
        raise ValueError(
            f"Observation {get_attr(obs, 'name', None)!r} sets aggregation: median but declares no "
            "`histogram` slot; a streaming median needs explicit bins (lo/hi/n) spanning the "
            "reduced quantity's range."
        )

    # `period` makes the observer a MONITOR: its output is emitted every period into a time series, instead of collapsing time into one value per node at the final step. That is the declared contract of Observation.dynamics ("read at the final step for a reduction ... or, when `period` is set, sub-sampled over time for a monitor"). The period is resolved against the integration grid, so it needs the experiment; the bare predicate call ("is this a reduction?") only asks whether the observer exists.
    _period = get_attr(obs, "period")
    _period = float(to_numeric(_period)) if _period is not None else None
    _aggregation = get_attr(obs, "aggregation", None)
    if _period is not None and _aggregation is not None:
        raise ValueError(
            f"Observation {get_attr(obs, 'name', None)!r} declares both `period` and `aggregation: {getattr(_aggregation, 'value', _aggregation)}`. "
            "An observer with a period emits its output as a time series and reduces nothing, and a median observer reduces every step and ignores the period, "
            "so the pair has no defined meaning: declare `period` for a monitor, or `aggregation` for one value per node over the whole run."
        )
    partition = get_attr(obs, "partition", None)
    if not states and output is None and partition is None:
        raise ValueError(
            f"Observation {get_attr(obs, 'name', None)!r}: its observer declares neither a state variable nor an output, so it has no value to report. "
            "Mark one derived variable `record: true`, or declare a recurrence state."
        )
    # An observer that declares only its per-step output still has a time mean: the running sum of that output, which a declared accumulator would spell by hand.
    output_only = not states and _period is None and statistic == "mean" and output is not None
    if output_only:
        if str(getattr(_aggregation, "value", _aggregation) or "").lower() != "mean":
            raise ValueError(
                f"Observation {get_attr(obs, 'name', None)!r}: its observer declares no state_variables, so nothing carries a value from step to step. "
                "Declare `aggregation: mean` for the time mean of its output, `period` for a monitor of it, or a recurrence state of its own."
            )
        states, output = _mean_accumulator(output)
        output_text = None  # the readout is the mean, no longer the output as written
    _dt = _integration_dt(experiment)
    period_steps = None
    if _period and experiment is not None:
        if not _dt:
            raise ValueError(
                f"Observation {get_attr(obs, 'name', None)!r} declares an observer `dynamics` "
                f"and period {_period} ms, but the experiment has no integration step_size to "
                "resolve it against; the observer cannot know how often to emit."
            )
        period_steps = int(round(_period / _dt))
        if period_steps < 1:
            raise ValueError(
                f"Observation {get_attr(obs, 'name', None)!r}: period {_period} ms is shorter "
                f"than the integration step {_dt} ms; an observer cannot emit faster than it advances."
            )

    # An observer that declares its own `step_size` advances on it: each integration step's input is repeated once per observer step inside it, or the last of every stride inputs is taken, as tvboptim's BalloonWindkesselBold resamples onto its `dt_bw`; it emits every `period` of its own steps.
    observer_step, substeps, stride, observer_period = None, 1, 1, None
    if get_attr(obs, "step_size") is not None and experiment is not None:
        from tvbo.adapters.observation_sampling import whole_ratio

        if not period_steps:
            raise ValueError(
                f"Observation {get_attr(obs, 'name', None)!r} declares an observer `step_size` but no `period`; "
                "an observer advances on its own step only as a monitor, which emits every period."
            )
        observer_step = float(to_numeric(get_attr(obs, "step_size")))
        _name = get_attr(obs, "name", None)
        if _dt >= observer_step:
            substeps = whole_ratio(
                _dt, observer_step, f"Observation {_name!r}: the integration step over the observer `step_size`"
            )
        else:
            stride = whole_ratio(
                observer_step, _dt, f"Observation {_name!r}: the observer `step_size` over the integration step"
            )
        observer_period = whole_ratio(_period, observer_step, f"Observation {_name!r}: `period` over the observer `step_size`")
        period_steps = whole_ratio(_period, _dt, f"Observation {_name!r}: `period` over the integration step")

    # A readout built only from states and constants is the same value whether it is evaluated every step or once per emitted sample, so a monitor evaluates it per sample. One that reads the observed signal or a per-step derived variable cannot be deferred.
    _step_ctx = ({source} if source else set()) | {d["name"] for d in derived if d["name"] != output_name}
    output_per_step = bool(output is not None and (not states or {str(s) for s in output.free_symbols} & _step_ctx))

    red = {
        # 'monitor' emits every period_steps into a time series; 'recurrence' folds the whole run into one value per node. Both render from the same observer context.
        "kind": "monitor" if period_steps else "recurrence",
        "period_steps": period_steps,
        # A monitor that stamps its samples reports a solution, its readout the one variable of [time, variable, node].
        "variable_axis": bool(period_steps and get_attr(get_attr(obs, "time_stamps"), "rhs")),
        "observer_step": observer_step,  # the step the observer advances on and reads as `dt`, or None for the integration step
        "substeps": substeps,  # observer steps inside each integration step (its input repeated)
        "stride": stride,  # integration steps per observer step (every stride-th input taken)
        "observer_period": observer_period,  # observer steps per emitted sample, or None for period_steps
        "derived_constants": derived_constants,  # bound once in the reducer preamble
        "output_per_step": output_per_step,
        "output_only": output_only,  # the time mean of the output alone: its sum takes the output's shape
        "skip_inclusive": output_only,  # a pure accumulator folds the sample AT skip
        "source": source,
        "states": states,
        "derived": derived,  # per-step DV chain (sympy Exprs, declaration order); [] for a simple observer
        "surrogates": surrogates,  # permutation-significance tests {name, expr(function of permute), permute, perms, compare}; [] if none
        "output_name": output_name,  # the output DV's name (stays inlined at finalize; excluded from the per-step chain)
        "parameters": parameters,  # {name: {value (scalar|nested list), shape}} — named constants
        "output": output,
        "output_text": output_text,  # the readout as written, or None
        "functions": functions,
        "statistic": statistic,  # 'mean' | 'median'
        "histogram": histogram,
        "windowed": windowed,  # True if any state declares an evict_equation (sliding window)
    }

    if partition is not None:
        if _period is None:
            raise ValueError(
                f"Observation {get_attr(obs, 'name', None)!r} declares a `partition` (grouped wave "
                "reduction) but no `period`; a wave detector samples the phase on a downsample "
                "period, so `period` is required."
            )
        _roles = {r: get_attr(partition, r, None) for r in ("waves", "directed", "correlation")}
        _unset = [r for r, v in _roles.items() if v is None]
        if _unset:
            raise ValueError(
                f"Observation {get_attr(obs, 'name', None)!r}: its `partition` names no derived "
                f"variable for {_unset}. The wave reduction emits proportion-of-waves, "
                "proportion-directed and rho together, so all three roles must be named."
            )
        gather = str(get_attr(partition, "gather"))
        if gather not in parameters:
            raise ValueError(
                f"Observation {get_attr(obs, 'name', None)!r} partition gathers on {gather!r}, which "
                f"is not an observer parameter ({sorted(parameters)}); it must be the produced "
                "(n_groups, n) node-index table."
            )
        over = [
            name
            for x in as_list(get_attr(partition, "over"))
            for name in bundles.get(str(x), [str(x)])
            if name not in parameters or not _is_text(parameters[name])
        ]
        _missing = [p for p in over if p not in parameters]
        if _missing:
            raise ValueError(
                f"Observation {get_attr(obs, 'name', None)!r} partition lists group-indexed operator(s) "
                f"{_missing} in `over` that are not observer parameters ({sorted(parameters)})."
            )
        red.update(
            {
                "kind": "wave",
                # n_groups reads the produced gather table, so it needs the materialised artifact (experiment supplied). The bare predicate call (experiment=None) only asks IS this a streaming reducer, so leave it deferred there rather than force an igl precompute.
                "n_groups": _partition_group_count(parameters[gather], gather) if experiment is not None else None,
                "group_vmap": {"gather": gather, "over": over},
                "wave_present": str(get_attr(partition, "waves")),
                "sig_corr": str(get_attr(partition, "directed")),
                "corr": str(get_attr(partition, "correlation")),
                "propagation": _resolve_propagation_gate(partition, parameters, derived, get_attr(obs, "name", None)),
            }
        )
    # Deferred to here rather than to where `period_steps` is resolved, so the message names the consumer that will actually emit: a partitioned observer is a `wave` reducer, and both it and a plain monitor decimate on scan boundaries.
    _assert_transient_on_sample_grid(
        experiment, str(get_attr(obs, "name", "observation")), period_steps or 0, str(red.get("kind"))
    )
    return red


def reduction_has_memory(red: dict[str, Any] | None) -> bool:
    """Whether a resolved reduction carries memory from one window to the next: a convolution's ring of past samples, or the states of an observer that emits every period. A statistic folds only the window it is handed, by design."""
    if red is None:
        return False
    return red.get("kind") == "convolution" or (red.get("kind") == "monitor" and red.get("statistic", "mean") != "median")


def resolve_reductions(experiment: Any) -> dict[str, dict[str, Any] | None]:
    """Every observation's :func:`resolve_reduction`, keyed by observation name.

    Resolving parses each observer symbolically and materialises its sourced constants, so a template resolves the set once and hands the result to :func:`streaming_post_eval_plan`, :func:`observation_dims` and the observation partials rather than letting each resolve it again.
    """
    observations = keyed_items(get_attr(experiment, "observations"), "observations")
    return {str(n): resolve_reduction(o, experiment) for n, o in observations}


def streaming_post_eval_plan(experiment: Any, reductions: dict[str, Any] | None = None) -> dict[str, Any]:
    """Plan a streaming post-tuning evaluation for a fitting experiment.

    A ``reduce: streaming`` observation (currently HRF-Volterra BOLD) is folded into the integrator carry via ``prepare(reduce=...)`` in the algorithm post-tuning evaluation, so the full-length fit trajectory is never materialised (the memory bomb an FC group fit hits at the paper's real per-stage duration). This resolves, once for the whole experiment:

    - ``names``: the streaming observations to fold (empty => no streaming post-eval; the materialise path is unchanged, so every non-opted-in experiment is untouched);
    - ``deliverables``: the derived observations computable from the streamed values, the static network observations and the analyses ALONE — i.e. WITHOUT the raw trajectory (the FC family: ``fc`` from streamed ``bold``, then ``fc_corr``/``fc_rmse`` from ``fc`` and the empirical target). Observations that need the raw trajectory (e.g. a post-scan ``mean`` over a state variable) are intentionally absent — at fit scale they cannot be materialised anyway;
    - ``period_in_steps``: the block-size unit — a multiple of every reducer's ``ds_steps * tr_stride`` — so BOLD TR boundaries align to integrator block boundaries (a partial-TR block would misalign the reducer's slot writing).

    Observation AXIS NAMES are not part of this plan: they describe every observation an experiment declares, streamed or materialised, so :func:`observation_dims` answers that independently and the caller asks it directly.

    Both the experiment template (which builds the streaming ``post_model_fn``) and the algorithm template (which consumes it) read this one plan, so the two sides cannot drift. *reductions* is :func:`resolve_reductions` of the same experiment, for a caller that already holds it.
    """
    obs_by_name = {str(n): o for n, o in keyed_items(get_attr(experiment, "observations"), "observations")}
    if reductions is None:
        reductions = resolve_reductions(experiment)

    streaming = {}
    for n, o in obs_by_name.items():
        r = reductions.get(n)
        # Fold in-carry reducers: a reduce: streaming observation (BOLD / stat stream) OR a `partition` grouped reduction (kind 'wave'), which writes per-group metrics into a sample-indexed carry the same way — so the base/post-eval run never materialises the trajectory to vmap every frame at once. A plain dynamics observer stays materialised. An observation whose every source is another observation or a static network/dataset reference is never a fold, whatever it declares: only the raw trajectory has reducers, so such an observation is served by the deliverables closure below, computed from the streamed values it sources.
        if r is None or r.get("windowed") or not (is_streaming(o) or r.get("kind") == "wave"):
            continue
        srcs = _source_names(o)
        if srcs and all(s in obs_by_name or s.startswith("network.") or s.startswith("dataset.") for s in srcs):
            continue
        streaming[str(n)] = r
    if not streaming:
        return {"names": [], "deliverables": [], "period_in_steps": None}

    def _is_static_source(o):
        s = as_list(get_attr(o, "source"))
        s0 = str(get_attr(s[0], "name", s[0])) if s else ""
        return s0.startswith("network.observations.") or s0.startswith("dataset.subject")

    # Transitive closure of derived observations reachable from the streamed values, the static (trajectory-free) network observations and the analyses, which run their own solves: a derived obs is computable iff every observation it sources is already available.
    available = set(streaming) | {str(n) for n, o in obs_by_name.items() if _is_static_source(o) or get_attr(o, "analysis")}
    deliverables: list[str] = []
    changed = True
    while changed:
        changed = False
        for n, o in obs_by_name.items():
            n = str(n)
            if n in available:
                continue
            srcs = _source_names(o)
            obs_srcs = [s for s in srcs if s in obs_by_name]
            # Trajectory-free only when EVERY source is an available observation or a static network/dataset ref; a bare state/column source needs the trajectory.
            if obs_srcs and all(s in available or s.startswith("network.") or s.startswith("dataset.") for s in srcs):
                available.add(n)
                deliverables.append(n)
                changed = True

    return {
        "names": sorted(streaming),
        "deliverables": deliverables,
        "period_in_steps": streaming_block_size(streaming.values()),
    }


def _literal_code(value: Any) -> str:
    """Render a literal constructor value as generated Python code."""
    return repr(value)


def _set_literal_arg(class_info: dict[str, Any], name: str, value: Any) -> None:
    class_info["constructor_args"][name] = value
    class_info["constructor_arg_codes"][name] = _literal_code(value)


def _set_code_arg(class_info: dict[str, Any], name: str, code: str) -> None:
    class_info["constructor_arg_codes"][name] = code


def _base_class_info(module: str, name: str, source_info: dict[str, Any]) -> dict[str, Any]:
    return {
        "name": name,
        "module": module,
        "constructor_args": {},
        "constructor_arg_codes": {},
        "call_args": source_info.get("call_args", {}),
        "accepts_voi": False,
        "extra_imports": [],
        # Carried, not re-derived: `warmup` is DECLARED on the reference because an external class is a black box, and swapping a TVB monitor for its tvboptim equivalent changes which class runs, never how much signal it eats before its first output means anything. Dropping it here silently demoted a kernel-bearing monitor to the memoryless convention, which cuts the settle off the OUTPUT and opens the kernel on zeros.
        "warmup_steps": source_info.get("warmup_steps", 0),
    }


def adapt_class_reference_for_tvboptim(class_info: dict[str, Any], obs: Any, dt: float) -> dict[str, Any] | None:
    """Translate schema class references to native tvboptim monitor classes.

    Database observation metadata may point at TVB monitor classes because the same schema object is used by the TVB backend. The tvboptim backend should consume the equivalent tvboptim monitor API when one exists.
    """
    class_info.setdefault(
        "constructor_arg_codes",
        {name: _literal_code(value) for name, value in class_info.get("constructor_args", {}).items() if value is not None},
    )
    class_info.setdefault("accepts_voi", False)
    class_info.setdefault("extra_imports", [])

    module = str(class_info.get("module") or "")
    class_name = str(class_info.get("name") or "")
    if module != "tvb.simulator.monitors":
        return class_info

    if class_name == "Bold":
        return _adapt_tvb_bold_reference(class_info, obs, dt)
    if class_name in _TVBOPTIM_PERIOD_MONITORS:
        return _adapt_tvb_period_reference(class_info, obs, *_TVBOPTIM_PERIOD_MONITORS[class_name])
    if getattr(obs, "pipeline", None):
        return None
    raise NotImplementedError(
        f"the tvboptim backend has no equivalent of tvb.simulator.monitors.{class_name}, which the observation "
        f"'{getattr(obs, 'name', None) or class_name}' names, and that observation declares no pipeline to compute instead. "
        "A TVB monitor is a stateful NumPy object driven step by step by TVB's own loop, so it cannot be called on a "
        "tvboptim trajectory; curate a pipeline for the observation or run it on the tvb backend."
    )


_TVBOPTIM_PERIOD_MONITORS = {
    "TemporalAverage": ("tvbo.templates.tvboptim.observations", "TVBTemporalAverage"),
}
"""TVB monitors that a tvboptim class reproduces, keyed by TVB class name and valued by the ``(module, name)`` that replaces it. Each takes ``voi`` and a sampling ``period`` and nothing else."""


def _adapt_tvb_period_reference(class_info: dict[str, Any], obs: Any, module: str, tvboptim_class_name: str) -> dict[str, Any]:
    adapted = _base_class_info(
        module,
        tvboptim_class_name,
        class_info,
    )
    period = class_info.get("constructor_args", {}).get("period", getattr(obs, "period", None))
    if period is not None:
        _set_literal_arg(adapted, "period", to_numeric(period))
    adapted["accepts_voi"] = True
    return adapted


def _adapt_tvb_bold_reference(class_info: dict[str, Any], obs: Any, dt: float) -> dict[str, Any] | None:
    constructor_args = class_info.get("constructor_args", {})
    hrf_kernel = constructor_args.get("hrf_kernel", "FirstOrderVolterra")
    if str(hrf_kernel) != "FirstOrderVolterra":
        return None

    adapted = _base_class_info(
        "tvbo.templates.tvboptim.observations",
        "TVBBold",
        class_info,
    )
    adapted["accepts_voi"] = True
    # TVBBold convolves with a kernel of `hrf_length`, so it reads history from before its window whether or not the reference declares the warm-up that lets the wrapper carry it.
    adapted["reads_history"] = True

    equation_parameters = pipeline_equation_parameters(getattr(obs, "pipeline", None))
    period = constructor_args.get("period", getattr(obs, "period", None))
    if period is None:
        period = parameter_value(getattr(obs, "parameters", None), "TR")
    if period is not None:
        _set_literal_arg(adapted, "period", to_numeric(period))
    stock_dt = pipeline_argument(getattr(obs, "pipeline", None), "stock_dt")
    _set_literal_arg(adapted, "downsample_period", time_argument_ms(stock_dt, 4.0))

    for argument_name in ("k_1", "V_0"):
        if argument_name in equation_parameters:
            _set_literal_arg(adapted, argument_name, equation_parameters[argument_name])

    _set_literal_arg(adapted, "hrf_length", to_numeric(constructor_args.get("hrf_length", 20000.0)))
    for argument_name in ("tau_s", "tau_f", "scaling"):
        if argument_name in equation_parameters:
            _set_literal_arg(adapted, argument_name, equation_parameters[argument_name])
    return adapted


# Solver / differentiation kwargs


def resolve_solver_kwargs(integration: Any, dt: float) -> str:
    """Map the backend-neutral ``integration.differentiation`` strategy onto native-solver kwargs, returned as a ready-to-emit string (e.g. ``"grad_horizon=100, block_size=50"``).

    ``truncation_window`` / ``checkpoint_interval`` are in ms of simulated time; the native JAX solver counts integration steps, so they are converted with ``dt``. Shared by the experiment and solver templates so the mapping lives in one place rather than being duplicated in both mako blocks.
    """
    if integration is None:
        return ""
    kwargs = []
    # Coupling evaluation across integrator stages (backend-neutral -> native flag): per_stage recomputes the coupling every solver stage (accurate); per_step (the native default) holds it constant across stages. Only emit the non-default.
    ce = getattr(integration, "coupling_evaluation", None)
    if ce is not None and str(ce) == "per_stage":
        kwargs.append("recompute_coupling_per_stage=True")
    diff = getattr(integration, "differentiation", None)
    if diff is not None:
        tw = getattr(diff, "truncation_window", None)
        if tw is not None:
            kwargs.append(f"grad_horizon={int(round(float(tw) / dt))}")
        ci = getattr(diff, "checkpoint_interval", None)
        if ci is not None:
            kwargs.append(f"block_size={int(round(float(ci) / dt))}")
    return ", ".join(kwargs)


def _analysis_solver_kwargs(solver_kwargs: str, keep_checkpoints: bool = False) -> str:
    """Drop the differentiation-truncation kwargs from a solver-kwargs string.

    ``grad_horizon`` / ``block_size`` are truncated-BPTT knobs for the optimization forward/backward pass; they are not part of an analysis diagnostic and break a tangent-space (JVP) Lyapunov spectrum — the truncation ``stop_gradient``s the early segment, so the initial-state perturbation never reaches the segment end and the leading exponent collapses to ``log(0) = -inf``. The reference analysis solves build a plain solver for the same reason. Coupling-evaluation config (``recompute_coupling_per_stage``) is kept so the diagnostic characterises the same trajectory as the main sim. ``keep_checkpoints`` keeps ``block_size`` for a reverse-mode gradient: on its own it only rematerialises each block's tape on the backward pass, so the gradient is unchanged and its memory stays bounded on a long rollout.
    """
    dropped = ("grad_horizon=",) if keep_checkpoints else ("grad_horizon=", "block_size=")
    kept = [tok for tok in (t.strip() for t in solver_kwargs.split(",")) if tok and not tok.startswith(dropped)]
    return ", ".join(kept)


def resolve_optimizer_mode(integration: Any) -> str:
    """Map the backend-neutral ``integration.differentiation.mode`` onto the native optimizer differentiation mode.

    ``reverse`` -> ``"rev"`` (reverse-mode BPTT; pairs with a ``grad_horizon`` window for truncated BPTT); ``forward`` -> ``"fwd"`` (forward-mode AD, the exact untruncated gradient for a scalar parameter). Defaults to ``"rev"`` when no differentiation strategy is declared.
    """
    diff = getattr(integration, "differentiation", None) if integration else None
    mode = getattr(diff, "mode", None) if diff is not None else None
    if mode is None:
        return "rev"
    return {"forward": "fwd", "reverse": "rev"}.get(str(mode), str(mode))


def resolve_config_access(dotted: str, coupling_keys: set[str], external_keys: set[str] = frozenset()) -> str | None:
    """State-config path for a `<scope>.<param>` reference, or None for an empty one.

    The addressing grammar shared by analysis ``wrt`` and inference ``priors``; :func:`parameter_keypath` owns the grammar itself, so a reference means the same thing whether it is fitted, swept, ramped or given a prior. ``external_keys`` are stimulus/external-input event names (the keys of the network's ``external_input`` dict, e.g. ``stimulus``).
    """
    if not dotted:
        return None
    return parameter_keypath(dotted, couplings=coupling_keys, external=external_keys)


_REQUIRED = object()

RUN_NOISE_KEY = "run"
"""The ``seeds`` value of a finite-difference analysis that is taken once, under the noise key the run it analyses holds, where a number draws that many keys from ``seed_base``."""


def _fd_seeds(value: Any) -> int | str:
    """A finite-difference analysis's ``seeds``: the number of noise keys it draws, or :data:`RUN_NOISE_KEY`."""
    return RUN_NOISE_KEY if value == RUN_NOISE_KEY else int(value)


_ANALYSIS_SETTINGS: dict[str, dict[str, tuple[Any, Any, str | None]]] = {
    "lyapunov": {"segment_time": (float, _REQUIRED, None), "n_steps": (int, 10, "n"), "n_exponents": (int, 1, "k")},
    "finite_difference": {
        "delta": (float, 0.3, None),
        "seeds": (_fd_seeds, 8, None),
        "seed_base": (int, 0, None),
        "stat": (str, "mean", None),
    },
    "gradient": {"mode": (str, "reverse", None)},
}
"""Each analysis type's settings as ``name: (cast, default, short alias)``; ``_REQUIRED`` marks a setting that has no meaningful default and must be declared."""

GRADIENT_TRANSFORMS = {"reverse": "jax.grad", "forward": "jax.jacfwd"}
"""The JAX transform each gradient analysis ``mode`` differentiates its observation by: reverse mode, one backward pass for every parameter, or forward mode, one pass per parameter entry."""


def analysis_settings(analysis: Any, name: str) -> dict[str, Any]:
    """An analysis's declared ``parameters`` resolved to the settings its type reads, for every renderer that emits it.

    For a type in :data:`_ANALYSIS_SETTINGS` the result holds exactly that type's settings, each read under its name or its short alias (a Lyapunov ``n``/``k`` for ``n_steps``/``n_exponents``), cast, and defaulted where the setting has a default. A Lyapunov ``segment_time`` has none: it fixes the Benettin segment in the model's time unit, so an analysis that omits it raises here, naming the observation *name*, rather than measuring on a length nobody chose. Any other type (the linear-response family) gets its declared parameters as read, and its own resolver reads the keys it needs from them.
    """
    params = {
        str(k): (v.value if hasattr(v, "value") else v) for k, v in (getattr(analysis, "parameters", None) or {}).items()
    }
    atype = str(getattr(analysis, "type", "") or "")
    spec = _ANALYSIS_SETTINGS.get(atype)
    if spec is None:
        return params
    settings: dict[str, Any] = {}
    for key, (cast, default, alias) in spec.items():
        value = params.get(key, params.get(alias, default) if alias else default)
        if value is _REQUIRED:
            raise ValueError(
                f"{atype} analysis {name!r} declares no `{key}` parameter; it has no default, so declare it under "
                f"analysis.parameters (e.g. `{key}: {{value: ...}}`)."
            )
        settings[key] = cast(value)
    return settings


def _analysis_wrt_access(wrt: list[str], coupling_keys: set[str], external_keys: set[str] = frozenset()) -> str | None:
    """Resolve an analysis ``wrt`` reference to a config path: a coupling's, an external input's, or the dynamics'."""
    return resolve_config_access(wrt[0], coupling_keys, external_keys) if wrt else None


LINEAR_RESPONSE_TYPES = frozenset({"covariance", "psd", "fisher", "stability"})
"""The analysis types evaluated on the model linearised at its operating point."""


def linear_responses(observations: Mapping, names: Iterable[str]) -> list[str]:
    """The linear-response analyses that *names* read, sorted."""
    return sorted(
        name
        for name in observation_closure(observations, names)
        if str(getattr(getattr(observations.get(name), "analysis", None), "type", None)) in LINEAR_RESPONSE_TYPES
    )


def refuse_unread_by_linear_response(subject: str, varied: list[str], analyses: list[str]) -> None:
    """Refuse *subject* where it varies quantities the linear response behind *analyses* does not read, so that a value constant along them is never taken for a result.

    Raises:
        ValueError: Naming what is varied and the analyses that would not follow it.
    """
    if varied and analyses:
        raise ValueError(
            f"{subject} varies {varied}, which the linear response behind {analyses} does not follow: it reads the parameters of the model and the connection weights only. Vary a parameter of the model instead, such as a gain on its coupling input."
        )


def _one_of(name: str, setting: str, value: Any, choices: tuple[str, ...]) -> str:
    """*value* as text, refused where the analysis *name* cannot take it for its *setting*."""
    if str(value) not in choices:
        raise ValueError(f"analysis {name!r} declares `{setting}: {value}`, which is none of {', '.join(choices)}")
    return str(value)


def _lr_analysis_spec(lr_obs, model, events, op_constraint, time_si_factor, dt):
    """Resolve the linear-response analysis observations (covariance / psd / fisher) into the spec the ``lr_analysis_block`` Mako orchestrator emits — resolution only, no code strings. Provides the operating-point symbol layout (:func:`linear_response_context`), each observable's parameters, the Fisher stimulus (event → per-node target ``nodes`` + a heterogeneous-variable linearisation context), and — for a constraint-defined (Deco FIC) operating point — the unfolded constraint expression. The template owns the structure and orchestration.

    The operating-point settle steps at ``settle_dt``, capped by the experiment's own integration step: a settle step is in MODEL time units, so a fixed one is right for only one time unit — 0.1 is a tenth of a millisecond for a millisecond model and a hundred milliseconds for a second-based one, well past the stability boundary of a 10 ms inhibitory time constant. The recipe already states a step that integrates this model stably, so never exceeding it is the metadata-driven bound.
    """
    from tvbo.analysis.linear_response import (
        constraint_expr,
        linear_response_context,
        observable_terms,
    )

    cexpr = constraint_expr(model, str(op_constraint["constraint_variable"])) if op_constraint else None
    ctx = linear_response_context(model, cexpr)
    settle_dt = min(0.1, float(dt)) if dt else 0.1

    def _observed(settings):
        """The observation row of the declared `observable` of an analysis, None where it reads the first state variable."""
        return None if settings.get("observable") is None else observable_terms(model, str(settings["observable"]))

    obs_specs: list[dict[str, Any]] = []
    for name, aobs in lr_obs.items():
        an = aobs.analysis
        atype = str(an.type)
        p = analysis_settings(an, name)
        if atype == "covariance":
            # `sigma` states a UNIFORM noise amplitude; omitting it takes the per-state amplitudes the model declares (ctx['noise']). `observable` names the declared quantity whose covariance is wanted — a state variable or any derived variable, so the response can be read out through a declared cascade (BOLD) rather than off the state vector. Omitting it keeps the first state block.
            obs_specs.append(
                {
                    "type": "covariance",
                    "name": name,
                    "sigma": None if p.get("sigma") is None else float(p["sigma"]),
                    "observable": p.get("observable"),
                    "observable_terms": _observed(p),
                    "return": str(p.get("return", "covariance")),
                }
            )
        elif atype == "psd":
            obs_specs.append(
                {
                    "type": "psd",
                    "name": name,
                    "sigma": float(p.get("sigma", 0.01)),
                    "f_lo": float(p.get("f_lo", 0.1)),
                    "f_hi": float(p.get("f_hi", 50.0)),
                    "n_freq": int(p.get("n_freq", 128)),
                    "spacing": _one_of(name, "spacing", p.get("spacing", "log"), ("log", "linear")),
                }
            )
        elif atype == "stability":
            # `mode` is the real part of the mode, `amplitude` its magnitude, which also shows the nodes that follow with a lag.
            returned = _one_of(
                name, "return", p.get("return", "growth_rate"), ("growth_rate", "frequency", "mode", "amplitude")
            )
            obs_specs.append({"type": "stability", "name": name, "return": returned, "observable_terms": _observed(p)})
        elif atype == "fisher":
            _target = str(getattr(an, "target", "") or "")
            ev = (events or {}).get(_target)
            if ev is None:
                raise ValueError(
                    f"fisher analysis observation '{name}' targets stimulus event '{_target}', "
                    f"which is not defined on this experiment (available: {sorted((events or {}).keys())}). "
                    f"Declare a stimulus event with that key (event_type: stimulus, target_variable, "
                    f"target_regions)."
                )
            stim_var = str(getattr(ev, "name", None) or getattr(ev, "target_variable", None))
            # Optional `profile: <variable>` parameter: the settled value of that variable per node at each ΔI (the evoked-response profile) is returned alongside the FI curve.
            _prof = str(p.get("profile", "") or "")
            _prof_expr = None
            if _prof:
                import sympy as _sp

                _prof_expr = _sp.Symbol(_prof) if _prof in (ctx.get("svs") or []) else constraint_expr(model, _prof)
            obs_specs.append(
                {
                    "type": "fisher",
                    "name": name,
                    "fisher_ctx": {**ctx, "pernode": set(ctx["pernode"]) | {stim_var}},
                    "stim_var": stim_var,
                    "nodes": [int(x) for x in (getattr(ev, "nodes", None) or [])],
                    "sigma": float(p.get("sigma", 0.01)),
                    "dI_lo": float(p.get("dI_lo", 0.02)),
                    "dI_hi": float(p.get("dI_hi", 0.1)),
                    "dI_step": float(p.get("dI_step", 0.006)),
                    "profile": _prof,
                    "profile_expr": _prof_expr,
                }
            )
    return {
        "ctx": ctx,
        "op_constraint": op_constraint,
        "constraint_expr": cexpr,
        "time_scale": time_si_factor,
        "settle_dt": settle_dt,
        "obs": obs_specs,
    }


def _refuse_unhonoured_run_key(name: str, analysis: Any, settings: dict[str, Any], has_noise: bool) -> None:
    """Refuse a finite-difference analysis that declares ``seeds: run`` beside something one difference on the run's own noise key cannot honour.

    Such an analysis draws no keys, so a ``seed_base`` would seed nothing; it takes one difference, so ``stat: sem`` has no spread to report; and a run without noise holds no key to take it on.

    Raises:
        ValueError: Naming the analysis and the declaration that cannot be honoured.
    """
    declares = (
        f"finite_difference analysis {name!r} declares `seeds: {RUN_NOISE_KEY}`, one difference under the run's own noise key,"
    )
    if "seed_base" in (getattr(analysis, "parameters", None) or {}):
        raise ValueError(f"{declares} and `seed_base`, which seeds keys it does not draw; drop `seed_base`.")
    if settings["stat"] == "sem":
        raise ValueError(
            f"{declares} and `stat: sem`, the spread over keys, which one key does not have; declare a number of `seeds` or drop `stat`."
        )
    if not has_noise:
        raise ValueError(
            f"{declares} on an experiment with no noise, whose run holds no noise key; declare a number of `seeds`."
        )


_ANALYSIS_OUTPUTS = {"lyapunov": {"": ("exponent",), "_xi": ("node",)}}
"""The outputs each analysis type writes (:func:`render_analysis_observations`), by the suffix each adds to the analysis's name, with their axes: a Lyapunov analysis writes its leading exponents and the per-node profile of its leading Lyapunov vector."""


def render_analysis_observations(
    analysis_obs: dict[str, Any],
    coupling_keys: set[str],
    t1_default: float,
    dt: float,
    solver_kwargs: str = "",
    model: Any = None,
    time_si_factor: float = 1.0e-3,
    events: dict[str, Any] | None = None,
    op_constraint: dict[str, Any] | None = None,
    external_keys: set[str] = frozenset(),
    has_noise: bool = True,
    asks_for: Callable[[list[str]], str] = lambda names: "",
) -> str:
    """Render the body of the generated ``compute_analysis_observations()`` function.

    Analysis observations ANALYZE the solve/loss (Lyapunov spectrum, autodiff and finite-difference gradients) rather than transforming ``result.data``. Each is emitted from its declarative ``analysis`` metadata (type + target + wrt + parameters). This lives in the adapter/Python layer — NOT the mako template — so the per-type branching can be deduped/harmonized and reused across backends; the template only interpolates the returned block. Analysis solves take the experiment's ``get_solver``, so a declared clamp or noise covariance holds in them as in the run, on integrator settings that drop the differentiation-truncation window (an optimization knob, not part of these diagnostics — see :func:`_analysis_solver_kwargs`) while keeping the coupling-evaluation config. ``time_si_factor`` is seconds per model time unit (ms -> 1e-3); the linear-response operating point rescales the Jacobian A to per-second with it, so every downstream quantity (covariance, PSD in Hz, Fisher) is physical. Returns a string whose lines are indented for a function body (4 spaces), empty string if there are no analysis observations.
    """
    # The same window the run measures. The settle is its own scan and reaches this network through `update_history`, so an analysis opens at t=0 on a settled network — and a gradient diagnostic differentiates the measured window alone, which is what the fit it diagnoses does.
    window = f"t0=0.0, t1={t1_default}, dt={dt}"
    gradient_kwargs = _analysis_solver_kwargs(solver_kwargs, keep_checkpoints=True)
    solver_kwargs = _analysis_solver_kwargs(solver_kwargs)
    # A pipeline observation arrives wrapped with its time axis; what a gradient differentiates is its value, as a scalar.
    lines: list[str] = ["_observed_value = lambda _v: jnp.squeeze(getattr(_v, 'data', _v))"]

    # Linear-response analysis (covariance / psd / fisher): all share ONE deterministic operating point, so the whole block — vector field, Jacobian, operating point (a noise-off settle, or a constraint solve for a Deco-FIC-style tuned parameter), and each observable's linear algebra — is emitted by ONE Mako orchestrator (``lr_analysis_block``): the template owns the structure AND its orchestration (partial choice, ordering, per-observable loop). Python only RESOLVES the spec (``_lr_analysis_spec``) — no Python string-emit of code bodies.
    _lr_obs = {n: a for n, a in analysis_obs.items() if str(getattr(a.analysis, "type", "") or "") in LINEAR_RESPONSE_TYPES}
    if _lr_obs and model is None:
        lines += [f"# {n}: {str(a.analysis.type)} analysis needs the model threaded — skipped." for n, a in _lr_obs.items()]
    elif _lr_obs:
        from tvbo import templates as _templates

        _lr_tpl = _templates.lookup.get_template("_linear_response.py.mako")
        _spec = _lr_analysis_spec(_lr_obs, model, events, op_constraint, time_si_factor, dt)
        lines += _lr_tpl.get_def("lr_analysis_block").render(spec=_spec).strip("\n").split("\n")

    # Finite-difference observations that share the exact same per-seed computation (same target, wrt, delta, seeds, seed_base) reuse ONE ``jax.lax.map`` — matching the reference, which derives fd_mean and fd_sem from a single map — rather than recomputing the seeds once per reduction. Assign a shared group id per signature.
    def _fd_signature(name, aobs):
        an = aobs.analysis
        p = analysis_settings(an, name)
        wrt = [str(w) for w in (getattr(an, "wrt", None) or [])]
        return (
            str(getattr(an, "target", None) or "loss"),
            _analysis_wrt_access(wrt, coupling_keys, external_keys),
            p["delta"],
            p["seeds"],
            p["seed_base"],
        )

    fd_group = {}  # signature -> group id
    for name, aobs in analysis_obs.items():
        if str(getattr(aobs.analysis, "type", "") or "") == "finite_difference":
            fd_group.setdefault(_fd_signature(name, aobs), f"fdgrp{len(fd_group)}")
    fd_emitted: set[tuple] = set()

    for name, aobs in analysis_obs.items():
        an = aobs.analysis
        atype = str(getattr(an, "type", "") or "")
        if atype in LINEAR_RESPONSE_TYPES:
            continue  # linear-response types are emitted together by lr_analysis_block (above)
        params = analysis_settings(an, name)
        target = str(getattr(an, "target", None) or "loss")
        wrt = [str(w) for w in (getattr(an, "wrt", None) or [])]
        access = _analysis_wrt_access(wrt, coupling_keys, external_keys)
        if atype == "lyapunov":
            seg, n, k = params["segment_time"], params["n_steps"], params["n_exponents"]
            lines += [
                f"# {name}: Benettin QR spectrum + leading Lyapunov vector on a segment solve.",
                "# Same integrator config as the main sim (coupling_evaluation) so lambda_1",
                "# matches the trajectory it characterises. Emits the exponents and the",
                f"# per-node leading-vector profile ({name}_xi, paper's xi_i).",
                f"_le_solve, _le_cfg = prepare(network, get_solver(solver_kwargs=dict({solver_kwargs})), t0=0.0, t1={seg}, dt={dt})",
            ]
            # Evaluate at the current operating point: sync `wrt` (e.g. the swept coupling) into the segment config so a K-sweep reports lambda_1(K), not at the network's fixed parameters. Optional — omit `wrt` for a static Lyapunov.
            if access:
                lines.append(f"_le_cfg = eqx.tree_at(lambda _c: _c.{access}, _le_cfg, state.{access})")
            lines.append(
                f"{', '.join(f'obs.{name}{suffix}' for suffix in _ANALYSIS_OUTPUTS['lyapunov'])} = benettin_spectrum_and_vectors(_le_solve, _le_cfg, t={seg}, n={n}, k={k})"
            )
        elif atype == "gradient":
            mode = params["mode"]
            if mode not in GRADIENT_TRANSFORMS:
                raise ValueError(
                    f"gradient analysis {name!r} declares mode {mode!r}; the modes are {', '.join(map(repr, GRADIENT_TRANSFORMS))}."
                )
            lines += [
                f"# {name}: full (untruncated) {mode}-mode gradient of '{target}' wrt {wrt[0]}",
                f"_asolve_{name}, _ = prepare(network, get_solver(solver_kwargs=dict({gradient_kwargs})), {window})",
                f"def _grad_of_{name}(_p):",
                f"    _gs = eqx.tree_at(lambda _s: _s.{access}, state, _p)",
                f"    return _observed_value(compute_all_observations(_asolve_{name}(_gs), _gs, settle=settle{asks_for([target])}).{target})",
                f"obs.{name} = {GRADIENT_TRANSFORMS[mode]}(_grad_of_{name})(state.{access})",
            ]
        elif atype == "finite_difference":
            delta, seeds, seed_base = params["delta"], params["seeds"], params["seed_base"]
            on_run_key = seeds == RUN_NOISE_KEY
            if on_run_key:
                _refuse_unhonoured_run_key(name, an, params, has_noise)
            # `stat` selects the reduction over the per-seed central differences: 'mean' (default) = the seed-averaged gradient estimate; 'sem' = its standard error (std / sqrt(seeds)). A mean/sem pair on the same settings shares the single per-seed map below, so the seeds are computed once (as in the reference).
            stat = params["stat"]
            sig = _fd_signature(name, aobs)
            gid = fd_group[sig]
            arr = f"_fds_{gid}"
            if sig not in fd_emitted:
                lines += [
                    f"# per-seed central differences of '{target}' wrt {wrt[0]} (shared across its reductions)",
                    f"_asolve_{gid}, _ = prepare(network, get_solver(solver_kwargs=dict({solver_kwargs})), {window})",
                    f"_delta_{gid} = {delta}",
                    f"_keys_{gid} = "
                    + ("state.noise.key[None]" if on_run_key else f"jax.random.split(jax.random.key({seed_base}), {seeds})"),
                    f"_g0_{gid} = state.{access}",
                    f"def _fd_{gid}(_key):",
                    "    _cs = eqx.tree_at(lambda _s: _s.noise.key, state, _key)",
                    f"    _loss_at = lambda _g: _observed_value(compute_all_observations(_asolve_{gid}(eqx.tree_at(lambda _s: _s.{access}, _cs, _g)), _cs, settle=settle{asks_for([target])}).{target})",
                    f"    return (_loss_at(_g0_{gid} + _delta_{gid}) - _loss_at(_g0_{gid} - _delta_{gid})) / (2.0 * _delta_{gid})",
                    f"{arr} = jax.lax.map(_fd_{gid}, _keys_{gid})",
                ]
                fd_emitted.add(sig)
            reduce = f"jnp.std({arr}) / jnp.sqrt({seeds})" if stat == "sem" else f"jnp.mean({arr})"
            over = "on the run's noise key, " if on_run_key else "seed-averaged "
            lines += [
                f"# {name}: {over}central finite-difference {stat} of '{target}' wrt {wrt[0]}",
                f"obs.{name} = {reduce}",
            ]
        else:
            lines.append(f"# {name}: analysis type '{atype}' not yet lowered for this backend — skipped.")
    return "\n".join(f"    {ln}" for ln in lines)


def render_adiabatic_signal(signal_expr: str, var_names: list[str]) -> str:
    """Render an envelope-signal expression over recorded variables as an ``observe`` body.

    Each recorded-variable name in ``signal_expr`` (e.g. ``"y1 - y2"``) is replaced by its slice ``_r.ys[:, <index>, :]`` (a ``[n_time, n_nodes]`` view). ``<index>`` is the variable's position in the solver's recorded ordering (:func:`get_recorded_variable_names`).
    The replacement is a single alternation pass (longest names first, so a name is not matched where it is a prefix of another like ``y1`` in ``y12``); a single pass — not iterated ``re.sub`` per name — also guarantees the emitted slice text (which itself contains ``ys``/``r``) is never re-scanned and re-substituted. Lets the adiabatic-scan exploration observe an arbitrary state/derived signal declaratively, without a driver.
    """
    import re

    if not var_names:
        return str(signal_expr)
    index = {nm: i for i, nm in enumerate(var_names)}
    alt = "|".join(re.escape(nm) for nm in sorted(var_names, key=len, reverse=True))
    pattern = re.compile(rf"\b({alt})\b")
    return pattern.sub(lambda m: f"_r.ys[:, {index[m.group(0)]}, :]", str(signal_expr))


def set_literal(names: Any) -> str:
    """Python source for the set of *names*, its members sorted so the emitted bytes do not depend on ``PYTHONHASHSEED``.

    An empty collection is ``set()``, since ``{}`` is an empty dict and would change what a consumer's membership test means.
    """
    members = sorted({str(n) for n in names})
    return "{" + ", ".join(repr(n) for n in members) + "}" if members else "set()"


def render_recorded_observable(
    record_names: list[str],
    derived_names: list[str],
    network_obs_names: list[str],
    analysis_names: list[str],
    only_obs: list[str] | None = None,
    recorded_var_names: list[str] | None = None,
    hands_opening: bool = False,
) -> str:
    """Render the body of an exploration ``observable_fn`` that records a `record:` list.

    Each recorded name resolves to one of three sources: an ``analysis`` diagnostic (Lyapunov, gradients) from ``compute_analysis_observations``; a raw model channel — a state variable or a recorded auxiliary/derived variable in ``recorded_var_names`` — read from ``result.data`` at its channel index; or a declared observation from ``compute_all_observations``. The observable returns a ``Bunch`` of the named values, which the exploration stacks over the grid into one array per name. Kept in the adapter (not the template) so the same routing serves any backend. Returns the function-body string (8-space indented for ``def observable_fn(s):`` inside the exploration function). With ``hands_opening`` the cell runs its own settle and returns the settled state its window opened from as a third value; the analysis diagnostics are then taken on that state with the cell's settle, as the main run takes them on its own. Without it the cell runs no settle, so the state it is given is the one its window opens from.
    """
    analysis_set = set(analysis_names)
    channel = {n: i for i, n in enumerate(recorded_var_names or [])}
    # A declared observation is a recorded name that is neither an analysis diagnostic nor a raw model channel; only those need compute_all_observations.
    obs_names = [n for n in record_names if n not in analysis_set and n not in channel]
    lines = ["result, settle, _opened = _expl_cell(s)" if hands_opening else "result, settle = _expl_cell(s)"]
    sourced = analysis_set & set(only_obs or ())
    if sourced or analysis_set & set(record_names):
        lines.append(
            "_an_obs = compute_analysis_observations(_opened, _network, settle=settle)"
            if hands_opening
            else "_an_obs = compute_analysis_observations(s, _network)"
        )
    if obs_names:
        # Restrict the per-cell computation to the recorded observations and their closure (passed by the caller), so non-recorded — possibly non-jittable — observations never execute inside this jitted observable.
        if only_obs is not None:
            _only = [n for n in only_obs if n not in channel]
            _handed = ", precomputed=_an_obs" if sourced else ""
            lines.append(f"_all_obs = compute_all_observations(result, s, only={set_literal(_only)}, settle=settle{_handed})")
        else:
            lines.append("_all_obs = compute_all_observations(result, s, settle=settle)")
    entries = []
    for n in record_names:
        if n in analysis_set:
            entries.append(f"{n}=_an_obs.{n}")
        elif n in channel:
            entries.append(f"{n}=result.data[:, {channel[n]}, ...]")
        else:
            entries.append(
                f"{n}=getattr(_all_obs, '{n}').data if hasattr(getattr(_all_obs, '{n}', None), 'data') else getattr(_all_obs, '{n}')"
            )
    lines.append(f"return Bunch({', '.join(entries)})")
    return "\n".join(f"        {ln}" for ln in lines)


def _dist_params(dist_obj: Any) -> dict[str, float]:
    """Numeric parameters of a Distribution, tolerant of the value/label gotcha.

    A bare scalar in a keyed ``Parameter`` collection lands in ``.label`` (str), not ``.value``; accept either so YAML can write ``std: 2.0`` or ``std: {value: 2.0}``.
    """
    out: dict[str, float] = {}
    for k, p in (getattr(dist_obj, "parameters", None) or {}).items():
        v = getattr(p, "value", None)
        if v is None:
            v = getattr(p, "label", None)
        if v is not None:
            out[str(k)] = float(v)
    return out


def dist_expr(dist_obj: Any) -> str:
    """Render a Distribution as a numpyro ``dist.*`` constructor string.

    ``Normal`` -> ``dist.Normal(mean, std)``; ``Uniform`` -> ``dist.Uniform(lo, hi)`` (from ``parameters`` or ``domain``). Reuses the standard Distribution vocabulary (name + parameters/domain) as both prior and likelihood-noise family.
    """
    name = str(getattr(dist_obj, "name", None) or "Normal")
    p = _dist_params(dist_obj)
    dom = getattr(dist_obj, "domain", None)
    if name in ("Normal", "Gaussian"):
        return f"dist.Normal({p.get('mean', 0.0)}, {p.get('std', p.get('sigma', 1.0))})"
    if name == "Uniform":
        lo = p.get("lo", float(getattr(dom, "lo", 0.0)) if dom else 0.0)
        hi = p.get("hi", float(getattr(dom, "hi", 1.0)) if dom else 1.0)
        return f"dist.Uniform({lo}, {hi})"
    if name in ("LogNormal", "HalfNormal"):
        args = ", ".join(str(v) for v in p.values())
        return f"dist.{name}({args})"
    # Fallback: pass parameters positionally.
    return f"dist.{name}({', '.join(str(v) for v in p.values())})"


_POPULATION_MONTE_CARLO_SETTINGS = {
    "threshold_quantile": float,
    "kernel_scale": float,
    "max_generations": int,
    "min_acceptance_rate": float,
}
"""The numeric settings `Inference.parameters` gives a population Monte Carlo sampler, each with its type; `initial_threshold` stands apart because it may name an observation."""


def sampler_name(inf: Any) -> str:
    """The sampler inference *inf* declares, `nuts` where it names none."""
    return str(getattr(inf, "sampler", None) or "nuts").lower()


def resolve_population_monte_carlo(
    inf: Any, observations: Mapping, coupling_keys: set[str], external_keys: set[str]
) -> dict[str, Any]:
    """One `sampler: population_monte_carlo` inference resolved for `population_monte_carlo_body`.

    Raises:
        ValueError: Naming the inference and the declaration it lacks or cannot use: no prior, no `distance`, a `likelihood`, an observation that is not declared, or a setting the sampler does not read.
    """
    name = str(getattr(inf, "name", "inference"))
    refuse = f"inference {name!r} declares sampler: population_monte_carlo"
    priors = getattr(inf, "priors", None) or {}
    distance = getattr(inf, "distance", None)
    if not priors:
        raise ValueError(f"{refuse} and no `priors`, so it has no parameter to infer.")
    if distance is None:
        raise ValueError(
            f"{refuse} and no `distance`; name the scalar observation that measures how far the model lies from the data."
        )
    if getattr(inf, "likelihood", None) is not None:
        raise ValueError(
            f"{refuse} and a `likelihood`, which a likelihood-free sampler does not read; drop it, or declare `sampler: nuts`."
        )

    def needs(observation: str) -> str:
        if observation not in observations:
            raise ValueError(
                f"{refuse} and reads the observation {observation!r}, which the experiment does not declare (declared: {sorted(observations)})."
            )
        return set_literal(sorted(observation_closure(observations, [observation])))

    accesses = {str(key): resolve_config_access(str(key), coupling_keys, external_keys) for key in priors}
    refuse_unread_by_linear_response(
        f"inference {name!r}",
        [key for key, access in accesses.items() if not access.startswith(("dynamics.", "graph.weights", "initial_state."))],
        linear_responses(observations, [str(distance)]),
    )
    declared = dict(iter_parameter_values(getattr(inf, "parameters", None)))
    threshold = declared.pop("initial_threshold", None)
    threshold_observation = None
    unknown = sorted(set(declared) - set(_POPULATION_MONTE_CARLO_SETTINGS))
    if unknown:
        raise ValueError(
            f"{refuse} and the parameters {unknown}, which it does not read; it reads {['initial_threshold', *_POPULATION_MONTE_CARLO_SETTINGS]}."
        )
    settings = {setting: _POPULATION_MONTE_CARLO_SETTINGS[setting](value) for setting, value in declared.items()}
    if threshold is not None:
        try:
            settings["initial_threshold"] = float(threshold)
        except ValueError:
            threshold_observation = str(threshold)
    return {
        "name": name,
        "priors": [(key, access, dist_expr(getattr(priors[key], "distribution", None))) for key, access in accesses.items()],
        "distance": str(distance),
        "distance_needs": needs(str(distance)),
        "threshold_observation": threshold_observation,
        "threshold_needs": needs(threshold_observation) if threshold_observation else None,
        "settings": {setting: literal_code(value) for setting, value in settings.items()},
        "num_samples": int(inf.num_samples),
        "seed": int(inf.seed),
        "n_parallel": getattr(getattr(inf, "execution", None), "batch_size", None) or "auto",
    }


def render_inference(
    inf: Any,
    coupling_keys: set[str],
    external_keys: set[str],
    derived_names: set[str],
    network_obs_names: set[str],
    asks_for: Callable[[list[str]], str] = lambda names: "",
) -> str:
    """Render the body of one Bayesian inference (numpyro NUTS/MCMC), 8-space indented.

    Mirrors the tvboptim workflow's ``make_model`` + ``MCMC(NUTS(...)).run``: sample each prior, inject it into the forward config at its resolved path, run the SAME differentiable ``model_fn``, score the observed observable under the likelihood.
    Config injection uses ``eqx.tree_at`` (functionally identical to the reference's in-place mutation). The observed data comes from the ``likelihood.source`` observation — a runtime binding or a loaded network measure — so synthetic ground-truth generation stays out of the schema.

    The two sides of the residual are emitted from different observables when the likelihood names them apart: ``source`` is evaluated once at the declared configuration and is the data, ``predicted`` is recomputed inside the model at each proposed theta. They coincide by default, which is what a recipe wants when the data enters from outside. A recipe that declares its own recording — a measurement-noise step in the forward pipeline — must separate them, because the noise is a deterministic draw and applying it to both sides subtracts it away.
    """
    name = str(getattr(inf, "name", "inference"))
    lik = getattr(inf, "likelihood", None)
    source = str((getattr(lik, "source", None) or ["recorded_ts"])[0])
    predicted = str((getattr(lik, "predicted", None) or [source])[0])
    sigma = getattr(lik, "sigma", None)
    noise_family = str(getattr(lik, "name", None) or "Normal")
    sampler = sampler_name(inf)
    if sampler != "nuts":
        raise ValueError(
            f"inference {name!r} declares sampler={sampler!r}; the tvboptim backend "
            f"draws posteriors with `nuts` and `population_monte_carlo`. Declare one of them, or add the mapping."
        )
    if lik is None:
        raise ValueError(f"inference {name!r} declares sampler: nuts and no `likelihood`, which it scores every draw with.")
    if getattr(inf, "distance", None) is not None or getattr(inf, "parameters", None):
        raise ValueError(
            f"inference {name!r} declares sampler: nuts and a `distance` or `parameters`, which it does not read; `population_monte_carlo` does."
        )
    n_warmup = int(getattr(inf, "num_warmup", None) or 1000)
    n_samples = int(getattr(inf, "num_samples", None) or 1000)
    n_chains = int(getattr(inf, "num_chains", None) or 1)
    seed = int(getattr(inf, "seed", None) or 0)

    def _var(dotted: str) -> str:
        return "_p_" + "".join(c if c.isalnum() else "_" for c in dotted)

    def _obs_stmts(obs: str, cfg: str, target: str, indent: str) -> list[str]:
        """Statements computing observable ``obs`` at config ``cfg`` into ``target``, hoisting the compute_all_observations call to a single temp."""
        if obs in network_obs_names:
            return [f"{indent}{target} = {obs}"]
        tmp = f"_oa{target}"
        acc = f"compute_all_observations(model_fn({cfg}), {cfg}, settle=result_transient{asks_for([obs])}).{obs}"
        if obs in derived_names:
            return [f"{indent}{target} = {acc}"]
        return [f"{indent}{tmp} = {acc}", f"{indent}{target} = {tmp}.data if hasattr({tmp}, 'data') else {tmp}"]

    model = [f"def _bayes_model_{name}(v_obs):", "    _cfg = state"]
    for key, prior in (getattr(inf, "priors", None) or {}).items():
        access = resolve_config_access(str(key), coupling_keys, external_keys)
        model += [
            f'    {_var(str(key))} = numpyro.sample("{key}", {dist_expr(getattr(prior, "distribution", None))})',
            f"    _cfg = eqx.tree_at(lambda _s: _s.{access}, _cfg, {_var(str(key))})",
        ]
    model += _obs_stmts(predicted, "_cfg", "_pred", "    ")
    model += [f'    numpyro.sample("obs", dist.{noise_family}(_pred, {sigma}), obs=v_obs)']

    runner = [
        f"# Observed data for '{name}': the likelihood.source observation at the declared config (runtime-bindable).",
        *_obs_stmts(source, "state", f"_v_obs_{name}", ""),
        f"_v_obs_{name} = kwargs.get('{source}', _v_obs_{name})",
        f"_nuts_{name} = numpyro.infer.NUTS(_bayes_model_{name}, dense_mass=True)",
        f"_mcmc_{name} = numpyro.infer.MCMC(_nuts_{name}, num_warmup={n_warmup}, num_samples={n_samples}, num_chains={n_chains}, progress_bar=False)",
        f"_mcmc_{name}.run(jax.random.key({seed}), _v_obs_{name})",
        f"_post_{name} = _mcmc_{name}.get_samples()",
        f"results.setdefault('inferences', Bunch())['{name}'] = InferenceResult("
        f"name='{name}', posterior=_post_{name}, "
        f"diagnostics=numpyro.diagnostics.summary(_mcmc_{name}.get_samples(group_by_chain=True)))",
    ]
    return "\n".join(f"        {ln}" for ln in (model + [""] + runner))


# State Variable Bounds


def materialise_lazy_params(parameters: Any, experiment: Any = None) -> dict[str, tuple]:
    """Resolve every sourced/produced parameter to a content-addressed artifact.

    A `Parameter` carrying `producer:`, `source:` or `used:` has no literal `value`, so the emission sites would otherwise fall back to a scalar default and silently drop the array — a per-node operator would become ``jnp.full(shape, 1.0)`` and the model would run with the geometry erased. Materialising here writes the array once at codegen time and lets the generated module read it back, so an operator of any size costs nothing in the generated source.

    Returns ``{param_name: (path, key)}`` for the lazy parameters only; literals and free parameters are absent. Empty when *experiment* is None, because materialising runs the producer and this must stay side-effect-free when called as a predicate.
    """
    from pathlib import Path

    from tvbo.data import param_io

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


def get_noise_covariance(model: Any, experiment: Any = None) -> dict[str, Any] | None:
    """The noise covariance a model declares, ready for the solver template to emit.

    Mirrors the provenance rule every other array-valued quantity follows: a literal binds inline, while a sourced or produced matrix (the usual case — a projection operator, a connectome-derived structure) is materialised codegen-time to a content-addressed artifact and emitted as a lazy ``(file, key)`` the generated module reads at run time, so a large operator never enters the generated source.

    Every noisy state variable must agree: one Wiener increment is drawn per step for all of them, so two different covariances cannot both be imposed on it.

    Args:
        model: Dynamics instance with ``.state_variables``.
        experiment: The declaring experiment, used to ground a relative source path and to resolve a producer's arguments. Without it a lazy covariance stays deferred, so calling this as a cheap predicate has no side effects.

    Returns:
        ``{"axis": str, "value": [[...]] | None, "lazy": (path, key) | None}``, or None when no covariance is declared.
    """
    from pathlib import Path

    import numpy as np

    from tvbo.data import param_io

    svs = getattr(model, "state_variables", None) if model else None
    if not svs:
        return None

    src_file = getattr(experiment, "_source_file", None) if experiment is not None else None
    src_dir = Path(src_file).parent if src_file else None

    found = None
    for sv_name, sv in svs.items():
        noise = getattr(sv, "noise", None)
        cov = getattr(noise, "covariance", None) if noise is not None else None
        if cov is None:
            continue
        axis = getattr(noise, "correlated_over", None)
        if axis is None:
            raise ValueError(
                f"state variable {sv_name!r}: `noise.covariance` is set but "
                f"`noise.correlated_over` is not. A covariance without a named axis "
                f"does not identify a process; set it to `node` (or `state`)."
            )
        entry = {"axis": str(axis), "value": None, "lazy": None}
        if param_io.is_lazy(cov):
            if experiment is not None:
                path, key = param_io.materialise(cov, source_dir=src_dir, context=experiment)
                entry["lazy"] = (str(path), key)
        else:
            entry["value"] = np.asarray(param_io.resolve(cov, source_dir=src_dir, context=experiment), dtype=float).tolist()
        if found is None:
            found = (entry, sv_name)
        elif found[0] != entry:
            raise ValueError(
                f"state variables {found[1]!r} and {sv_name!r} declare different "
                f"correlated noise; one Wiener increment is shared across all noisy "
                f"states, so they must declare the same covariance and axis."
            )
    return found[0] if found else None


def get_state_bounds(model: Any) -> tuple[list, list, bool]:
    """Extract state variable bounds as SymPy expressions.

    Uses ``sympy.oo`` for unbounded dimensions so that code printers automatically render the correct backend literal (``jnp.inf``, ``np.inf``, ``Inf``, etc.).

    Args:
        model: Dynamics instance with ``.state_variables``

    Returns:
        tuple: (bounds_lo, bounds_hi, has_finite_bounds)
            - bounds_lo: list of sympy expressions (Float or -oo)
            - bounds_hi: list of sympy expressions (Float or oo)
            - has_finite_bounds: True if any bound is finite
    """
    from sympy import Float, oo

    bounds_lo: list = []
    bounds_hi: list = []

    if not model or not getattr(model, "state_variables", None):
        return bounds_lo, bounds_hi, False

    import math

    from tvbo.utils import domain_enforcement

    def _finite(b):
        """Whether a clamp bound is a finite real number (not None / ±inf).

        Range.lo/hi may also be an argument-name string or a sympy symbol (the schema permits both); those are treated as unbounded.
        """
        try:
            return b is not None and math.isfinite(float(b))
        except (TypeError, ValueError):
            return False

    # A ``domain`` only constrains integration when its ``enforce`` attribute opts in. ``enforce: clamp`` hard-clips to [lo, hi]; ``none`` (default) treats the domain as descriptive metadata (expected/plot range, optimisation hints, IC-sampling support) and never alters the dynamics — so e.g. a phase θ with domain [0, 2π] and no enforcement is left unclamped. The legacy ``boundaries`` slot is folded into ``domain`` with ``enforce: clamp`` by the Dynamics loader.
    for _sv_name, sv in model.state_variables.items():
        lo, hi = None, None
        dom = getattr(sv, "domain", None)
        enforce = domain_enforcement(dom)
        if enforce == "wrap":
            raise NotImplementedError(
                f"State variable '{_sv_name}' uses domain enforce='wrap', which the "
                f"tvboptim backend does not yet support. Use 'clamp' or 'none'."
            )
        if dom is not None and enforce == "clamp":
            lo = getattr(dom, "lo", None)
            hi = getattr(dom, "hi", None)
        bounds_lo.append(Float(lo) if _finite(lo) else -oo)
        bounds_hi.append(Float(hi) if _finite(hi) else oo)

    has_finite = any(v != -oo for v in bounds_lo) or any(v != oo for v in bounds_hi)
    return bounds_lo, bounds_hi, has_finite


def format_bounds_array(bounds: list, format: str = "jax") -> str:
    """Render a list of SymPy bound values as a code-level list literal.

    Uses the appropriate TVBO code printer so infinity is rendered correctly for any backend (``jnp.inf``, ``np.inf``, ``Inf``, …).

    Args:
        bounds: list of sympy expressions (Float / oo / -oo)
        format: target backend (``'jax'``, ``'numpy'``, ``'julia'``, …)

    Returns:
        String like ``[-10.0, -jnp.inf]`` ready for code generation.
    """
    from tvbo.codegen.code import get_printer

    printer = get_printer(format)
    parts = [printer.doprint(v) for v in bounds]
    return "[" + ", ".join(parts) + "]"


# Observation Helpers


def resolve_tail_samples(obs: Any, step_size: float, *, per_step: bool = False) -> int | None:
    """Trailing-window length of ``obs`` in samples, from ``tail_samples`` or ``tail_duration``.

    ``tail_duration`` states the window as a length of simulated time and is divided here by the spacing of the samples it is cut from, so the window covers the same duration at any step. That spacing is the observation's own sample period (its ``period``/``downsample_period``, else the integration ``step_size``) for a recorded trajectory, and ``step_size`` with *per_step*, for a reducer that folds every integration step whatever period the observation records at. ``tail_samples`` states the count directly and is returned unchanged; with *per_step* and a recording period other than the step it counts samples the reducer never sees, so it is refused.

    Raises:
        ValueError: if both slots are set (the two would disagree the moment the step changes), if ``tail_duration`` is shorter than one sample, or if *per_step* meets a ``tail_samples`` of a recording period other than the step.
    """
    count = get_attr(obs, "tail_samples", None)
    duration = get_attr(obs, "tail_duration", None)
    recorded = get_attr(obs, "period", None) or get_attr(obs, "downsample_period", None)
    if duration is None:
        if per_step and count is not None and recorded and float(recorded) != float(step_size):
            raise ValueError(
                f"Observation '{get_attr(obs, 'name', '?')}' sets tail_samples {count} of its {recorded} period, but its trailing window is folded every {step_size} step; state the window as a tail_duration."
            )
        return count
    if count is not None:
        raise ValueError(
            f"Observation '{get_attr(obs, 'name', '?')}' sets both tail_samples ({count}) and tail_duration ({duration}); declare one."
        )
    period = step_size if per_step else (recorded or step_size)
    samples = int(round(float(duration) / float(period)))
    if samples < 1:
        raise ValueError(
            f"Observation '{get_attr(obs, 'name', '?')}' has tail_duration {duration} shorter than its {period} sample period, so the window holds no samples."
        )
    return samples


def derived_equation_sample_period(dobs: Any, all_observations: Any, step_size: float) -> float | None:
    """Sample period to bind as ``dt`` inside a derived observation's ``equation``.

    A sample-indexed aggregation (``first_passage``) returns an index, so any equation turning it into a time has to multiply by the spacing of those samples. Binding that spacing here is what keeps the step size out of the recipe: ``Min(t_A, t_B) * dt`` stays correct when the experiment's ``step_size`` changes, where a literal silently rescales the result.

    The spacing is the integration ``step_size`` when no source declares a recording ``period``, or that period when every source declares the same one. Sources that disagree return None, leaving ``dt`` unbound so the render fails on the unknown symbol rather than picking one source's clock for all of them.

    Substituted as a render-time constant, which is what the emitted module does with the step everywhere else (the solver call carries a literal ``dt=``, not a runtime argument), so the equation cannot drift from the step the rest of the module integrates at.
    """
    periods = set()
    for so in getattr(dobs, "source", None) or []:
        name = str(getattr(so, "name", so))
        src = (all_observations or {}).get(name)
        if src is None:
            continue
        period = get_attr(src, "period", None) or get_attr(src, "downsample_period", None)
        try:
            periods.add(float(period) if period is not None else float(step_size))
        except (TypeError, ValueError):
            return None
    if len(periods) > 1:
        return None
    return periods.pop() if periods else float(step_size)


def derived_equation_arguments(obs_name: str, expr: Any, values: Mapping, params: dict, sources: list, canonical: Any) -> dict:
    """The names a derived observation's ``equation`` stage, parsed as *expr* (:func:`stage_expression`), reads beyond its sources' own names, each mapped to the source observation that holds it; *values* are the stage's arguments by name (:func:`argument_values`).

    A curated function named by ``iri`` merges its equation and its argument declarations into the stage, so the equation speaks of its own parameters (``x``, ``psd``, ``beta``, ``skip``) and the stage gives them as argument values. A literal argument value is added to *params* as a constant, an equation parameter of the same name taking precedence, and so is a text value whose argument stands only in an axis or a name position of the equation, as that literal (:func:`tvbo.codegen.dims.text_arguments`: ``scaling: spectrum`` in ``welch(x, w, fs, o, n, 1, scaling)``); any other text names a source observation, through *canonical*, and maps to that source, whatever the text says; and the conventional input names of :data:`SOURCE_ARG_NAMES` the equation uses map to the sole source. An argument naming anything else, and an input name over several sources, is refused by name, since either would otherwise reach the generated monitor undefined.
    """
    from tvbo.codegen.dims import text_arguments

    where = f"Observation {obs_name!r}"
    names = {}
    texts, _ = text_arguments(expr, values)
    literals = {**literal_arguments(values), **texts}
    for arg_name, value in literals.items():
        params.setdefault(arg_name, value)
    for arg_name, value in values.items():
        if value is None or arg_name in literals:
            continue
        ref = canonical(value)
        if ref not in sources:
            raise ValueError(
                f"{where}: argument {str(arg_name)!r} names {str(value)!r}, which is neither a number nor one of the observation's sources {list(sources)}. List the observation it reads under `source:`."
            )
        if str(arg_name) != ref:
            names[str(arg_name)] = ref
    used = {str(s) for s in expr.free_symbols}
    for alias in SOURCE_ARG_NAMES:
        if alias not in used or alias in params or alias in names or alias in sources:
            continue
        if len(sources) != 1:
            raise ValueError(
                f"{where}: the equation reads its input as {alias!r}, but the observation has {len(sources)} sources {list(sources)}. Name the source it means, or give {alias!r} as an argument naming one."
            )
        names[alias] = sources[0]
    return names


def stage_expression(rhs: Any, names: Iterable[str], user_functions: Iterable[str] = ()) -> Any:
    """*rhs* parsed as its renderer reads it (`tvbo.codegen.code.render_expression`): each of *names* a symbol, even one SymPy knows as a function, and a call to one of the experiment's *user_functions* or to a JAX array function a call, not the product of an unbound name such as ``cumsum``."""
    from tvbo.codegen.code import ARRAY_FUNCTION_MAPPINGS
    from tvbo.parse.expression import parse_eq

    functions = [*user_functions, *ARRAY_FUNCTION_MAPPINGS["jax"]]
    return parse_eq(str(rhs), parameters=sorted(map(str, names)), functions=functions, evaluate=False)


def equation_stage_bindings(
    obs_name: str,
    stage: Any,
    sources: list,
    canonical: Any,
    defaults: Mapping | None = None,
    user_functions: Iterable[str] = (),
    node_arrays: Iterable[str] = (),
) -> tuple[Any, Any, dict, dict]:
    """A derived observation's ``equation`` stage as it is rendered: its ``rhs``, that parsed once (:func:`stage_expression`, with the experiment's *user_functions*, every name the stage may bind a symbol), the constants it is rendered with and the names it reads beyond its sources' own, each bound to the source holding it.

    The constants are the equation's own parameters, then each of *defaults* the equation does not set, such as the sampling period ``dt``, then the stage's literal arguments (:func:`derived_equation_arguments`, which also binds the names, *canonical* resolving an argument value to an observation). *node_arrays* are the per-node network arrays the stage reads by name beside its *sources*.
    """
    equation = get_attr(stage, "equation")
    rhs = get_attr(equation, "rhs")
    params = dict(iter_parameter_values(get_attr(equation, "parameters")))
    for name, value in (defaults or {}).items():
        params.setdefault(name, value)
    values = argument_values(get_attr(stage, "arguments"))
    expr = stage_expression(rhs, {*values, *params, *sources, *node_arrays, *SOURCE_ARG_NAMES}, user_functions)
    return rhs, expr, params, derived_equation_arguments(obs_name, expr, values, params, sources, canonical)


def per_node_equation_stage(obs_name: str, stage: Any, node_arrays: Any, call: str | None = None) -> bool:
    """Whether a derived observation's stage is evaluated once per node, as its ``apply_on_dimension: node`` declares.

    A curated function such as ``SoftPeakFrequency`` takes one spectrum, and a monitor's spectrum carries its variable and node axes behind the frequency axis, so an ``equation`` stage maps over both and leaves them last. A stage that calls *call*, a callable or a declared Function, is called once on the whole array and cannot map, so ``apply_on_dimension`` on it is refused by name, as are any other axis and a per-node network array beside the mapping, rather than evaluated over the whole array.
    """
    axis = getattr(stage, "apply_on_dimension", None)
    if axis is None:
        return False
    axis = str(axis).split(".")[-1]
    if call is not None:
        raise ValueError(
            f"Observation {obs_name!r}: the stage calling {call!r} declares `apply_on_dimension: {axis}`, and only an equation stage of a derived observation maps per node; a callable or function stage is called once on the whole array. Drop `apply_on_dimension` from the stage and map inside the function it calls, or write the stage as an equation."
        )
    if axis != "node":
        raise ValueError(f"Observation {obs_name!r}: an equation stage maps over `node` only, not {axis!r}.")
    if node_arrays:
        raise ValueError(
            f"Observation {obs_name!r}: an equation stage applied per node cannot also read the per-node network arrays {sorted(node_arrays)}, whose node axis the mapping would not follow."
        )
    return True


def refuse_unbound_equation_names(expr: Any, bound: Any, dims: Any = None) -> None:
    """Refuse an equation that reads a name nothing binds, naming it, rather than emitting a monitor that raises ``NameError`` on its first call.

    *expr* is the equation as its renderer reads it (:func:`stage_expression`), so a call such as ``cumsum(x)`` is a call and not the product of an unbound ``cumsum``. A name in an axis or a name position is no variable (:func:`tvbo.codegen.dims.axis_symbols`), in a module reduction's only where it names one of the operand's axes, as *dims* tells them: the axes of each name as the renderer sees it, ``()`` for a scalar, a name it lacks having axes not known.
    """
    from tvbo.codegen.dims import axis_symbols

    free = {str(s) for s in expr.free_symbols} - {str(b) for b in bound} - axis_symbols(expr, dims)
    if free:
        raise ValueError(
            f"{sorted(free)} left unresolved in {str(expr)!r}. Give each a `value` among the stage's arguments or as an equation parameter, or name a source observation."
        )


def refuse_argument_expression(where: str, arg_name: str, value: str, bound: Any) -> None:
    """Refuse a pipeline argument value written as an expression over names the pipeline binds, such as ``fcd[upper]``, naming it.

    An argument value is a literal or names one observation or earlier stage output, with an optional ``.<key>`` (``Argument.value``), so an expression would otherwise reach the callable as a string. Only a value that subscripts or calls is taken for an expression: a path (``results/fc.csv``) and a hyphenated label (``bold-fc``) also parse as Python and read bound names, and they are string literals. A value that does not parse, or reads none of the *bound* names, passes as well.
    """
    try:
        nodes = list(ast.walk(ast.parse(value, mode="eval")))
    except SyntaxError:
        return
    read = sorted({node.id for node in nodes if isinstance(node, ast.Name)} & {str(b) for b in bound})
    if read and any(isinstance(node, (ast.Subscript, ast.Call)) for node in nodes):
        raise ValueError(
            f"{where}: argument {arg_name!r} is the expression {value!r} over {read}, but an argument value is a literal or names one observation or earlier stage output. Compute the expression in a stage of its own and give that stage's `output:` name here."
        )


def is_network_observation(obs: Any) -> bool:
    """Check if observation is bound from data rather than the simulation state.

    True when the source starts with ``network.observations`` or ``dataset.subject`` (data targets), or when a PIPELINE-LESS observation sources a connectome matrix (``network.weight`` / ``network.edges.<label>``, resolved through ``edge_label`` — matching the observation template's network-edge branch). These are materialized into a module-level constant and bound at ``run_experiment`` time, not recorded from the solver. A matrix source WITH a pipeline stays a simulation-side monitor class whose callable receives the matrix as an argument, so it is NOT classified here. The slot is multivalued; accept both scalar and list forms.
    """
    if not obs:
        return False
    source = getattr(obs, "source", None)
    if not source:
        return False
    if isinstance(source, (list, tuple)):
        items = source
    else:
        items = [source]
    has_pipeline = bool(getattr(obs, "pipeline", None))
    for item in items:
        name = item.name if hasattr(item, "name") else item
        s = str(name)
        if s.startswith("network.observations") or s.startswith("dataset.subject"):
            return True
        if not has_pipeline and s.startswith("network.") and edge_label(s) is not None:
            return True
    return False


def is_external_observation(obs: Any) -> bool:
    """Check if observation is external (has data_source or network.observations source)."""
    if not obs:
        return False
    # Explicit data_source
    if getattr(obs, "data_source", None):
        return True
    # Source pointing to network.observations.*
    return is_network_observation(obs)


def monitor_class_name(name: Any) -> str:
    """The class an observation's monitor is emitted as: its snake_case name in CamelCase, one word per underscore-separated part."""
    return "".join(word.capitalize() for word in str(name).split("_"))


SOURCE_ARG_NAMES = ("data", "X", "x", "input", "timeseries", "a")
"""Names by which a pipeline step's first argument refers to the series it is handed rather than to a constant."""


def argument_values(arguments: Any) -> dict[str, Any]:
    """Each of a pipeline stage's *arguments* by name, to its ``value``, ``None`` where it declares none."""
    return {str(name): get_attr(argument, "value") for name, argument in keyed_items(arguments, "arguments")}


def settled_rollout_call(
    where: str, called: str, arguments: Any, source: str, variables: list[str], observations: Iterable[str] = ()
) -> str:
    """The call of *called* a carried-on sweep records at each value, with the *arguments* its pipeline step declares bound as the run's monitor binds them.

    The settled rollout is ``_a``, of shape (time, variable, node). An argument that names one of *variables* is that variable's (time, node) column; ``data`` or an ``integration.`` reference is the window of *source*, (time, 1, node); an argument without a value is left out; anything else is itself. Where none reads the rollout, the column of *source* is the first argument.

    Raises:
        ValueError: An argument reads something the sweep does not hold: one of the experiment's *observations*, a dotted reference such as ``network.weight``, or an array read through ``used:``.
    """
    column = "_a[:, {}, :]".format
    at = variables.index(source)
    parts, reads_rollout = [], False
    for name, argument in keyed_items(arguments, "arguments"):
        value, used = to_numeric(get_attr(argument, "value")), get_attr(argument, "used")
        text = value if isinstance(value, str) else ""
        if used is not None or text in observations or ("." in text and not text.startswith("integration.")):
            raise ValueError(
                f"{where}: argument {name!r} reads {text or 'another result through `used:`'}, and a carried-on sweep holds the settled rollout alone; record that observation in a sweep whose points are runs of their own."
            )
        if value is None:
            continue
        if text in variables:
            parts.append(f"{name}={column(variables.index(text))}")
        elif text == "data" or text.startswith("integration."):
            parts.append(f"{name}={column(f'{at}:{at + 1}')}")
        else:
            parts.append(f"{name}={value!r}")
            continue
        reads_rollout = True
    return f"{called}({', '.join(parts if reads_rollout else [column(at), *parts])})"


def literal_arguments(values: Mapping) -> dict[str, Any]:
    """The entries of *values*, an argument name to its value, whose value is a number, a boolean or an array bound with ``used:`` (:class:`tvbo.data.matrix_io.StagedArray`, which spells itself as the module constant it is read into): the constants a pipeline stage's literal arguments give its equation by name."""
    from tvbo.data.matrix_io import StagedArray

    return {str(name): value for name, value in values.items() if isinstance(value, (int, float, StagedArray))}


def equation_constants(equation: Any) -> tuple[dict[str, Any], dict[str, str]]:
    """The constants an equation binds by name, as ``(literals, derived)``.

    A parameter declared with a ``value`` is that number; one declared with an ``equation`` is derived from the experiment's own scalars (its ``rhs``), which is how a stride stays right on an integration grid it was not written for. A parameter with neither binds nothing here.
    """
    literals, derived = {}, {}
    for name, parameter in (get_attr(equation, "parameters") or {}).items():
        rhs = get_attr(get_attr(parameter, "equation"), "rhs")
        if rhs is not None:
            derived[str(name)] = str(rhs)
        elif get_attr(parameter, "value") is not None:
            literals[str(name)] = to_numeric(parameter.value)
    return literals, derived


def resolve_step_expression(
    rhs,
    input_var,
    literals=None,
    derived=None,
    scope=None,
    where="a pipeline step",
    bound=None,
    preserve_order=False,
    dims=None,
    laid_axes=None,
    functions=None,
):
    """A pipeline step's declared equation, bound to the locals the monitor emits around it.

    A monitor states what it computes as an equation over its input, and this is what makes that statement generatable instead of decorative. The source binds to whichever local holds the previous step's output; the experiment's own scalars bind to their values; a constant declared with a ``value`` binds to it; and a constant declared as an EXPRESSION -- ``window_size = period / dt`` -- is evaluated here against the experiment's own scalars. That last case is the one that matters: without it the relationship can only be written as a number, correct for one integration grid and silently wrong on every other, or as a ``description`` no code reads, which is how these monitors came to need a Python class to stand in for their own declaration.

    ``bound`` maps further symbols to the locals the monitor emits for them, as a time equation's ``t`` binds to the measured window's time stamps. An *input_var* of None binds no generic input name, for an equation over several sources each named on its own. *dims* are the input's axes, which tell a module reduction's axis name (``mean(x, node)``) from a variable there (:func:`tvbo.codegen.dims.axis_symbols`). *laid_axes* gives the axes each symbol of an equation whose operands are laid by name carries (:class:`LaidEquation`), and its operands are laid on them (:func:`tvbo.codegen.dims.broadcast_by_name`) once its names are bound. *functions* are the experiment's functions by name, which the equation calls as functions: a call to one whose body is an equation computes that body on what it is passed (:func:`_followed_calls`), as :func:`laid_equation` follows it, so an axis named around the call is one of the axes the call leaves, and a call that stays a call has the axes its function declares (:func:`_call_axes`).

    Returns a backend-independent sympy expression. How ``window_mean`` is spelled is the printer's decision, not this one, which is what lets the same declaration emit for tvboptim, TVB or anything else. With ``preserve_order`` it is instead the equation's own Python-syntax text with every binding in place, for :func:`~tvbo.codegen.code.render_verbatim` to print in the authored operation order; the derived constants are still folded to numbers. An equation that is not plain Python arithmetic falls back to the sympy expression, parsed and bound unevaluated, as does one that names an axis (``sum_axis(X, node)``), since only the sympy expression carries an axis name to the printer.
    """
    import sympy as sp

    from tvbo.adapters.observation_sampling import tvb_iround
    from tvbo.codegen.dims import axis_symbols
    from tvbo.parse.expression import parse_eq

    class _IRound(sp.Function):
        """TVB's step-count rounding, foldable at codegen.

        A monitor's stride is ``iround(period / dt)`` in TVB and in tvboptim alike, and a declaration that says `period / dt` instead is a different monitor at every ratio that is not already whole. Declared with the same helper the backends share (:func:`~tvbo.adapters.observation_sampling.tvb_iround`, which is TVB's own body), and folded to an integer here, so the expression a printer sees carries no rounding at all.
        """

        nargs = 1

        @classmethod
        def eval(cls, arg):
            if arg.is_number:
                return sp.Integer(tvb_iround(float(arg)))

    scope = mathematical_values({str(k): v for k, v in (scope or {}).items() if v is not None})
    literals, derived = mathematical_values(dict(literals or {})), dict(derived or {})

    subs = {}
    for pname, pexpr in derived.items():
        expr = parse_eq(str(pexpr), parameters=sorted(scope), functions={"iround": _IRound})
        unknown = {str(s) for s in expr.free_symbols} - set(scope)
        if unknown:
            raise ValueError(
                f"{where}: derived constant {str(pname)!r} references {sorted(unknown)}, which the "
                f"experiment does not define here. Available: {sorted(scope)}."
            )
        subs[sp.Symbol(str(pname))] = expr.subs({sp.Symbol(k): v for k, v in scope.items()})
    for pname, value in literals.items():
        subs[sp.Symbol(str(pname))] = value
    for pname, value in scope.items():
        subs.setdefault(sp.Symbol(pname), value)

    bound = {str(k): str(v) for k, v in (bound or {}).items()}
    generic = () if input_var is None else SOURCE_ARG_NAMES
    resolved = {*bound.values(), *([] if input_var is None else [str(input_var)])}

    def unresolved_error(unresolved):
        return ValueError(
            f"{where}: {sorted(unresolved)} left unresolved in {str(rhs)!r}. Give each a `value`, or an "
            "`equation` deriving it from the experiment (e.g. `window_size: {equation: {rhs: period / dt}}`)."
        )

    known = sorted({*scope, *literals, *derived, *SOURCE_ARG_NAMES, *bound})
    renames = {**dict.fromkeys(generic, str(input_var)), **bound}
    functions = functions or {}
    called = {"iround": _IRound, **{name: sp.Function(name) for name in functions}}
    expr = parse_eq(str(rhs), parameters=known, functions=called, evaluate=not preserve_order)
    with sp.evaluate(not preserve_order):
        expr = _followed_calls(expr, functions)
    calls = _call_axes(functions)
    scalars = dict.fromkeys(map(str, (*scope, *literals, *derived)), ())
    axes = axis_symbols(
        expr, {**scalars, **dict.fromkeys(generic, tuple(dims))} if dims else scalars, calls
    )  # a named axis is the printer's to resolve, which only the sympy path carries
    if preserve_order and not axes and laid_axes is None:
        from tvbo.codegen.code import bind_names

        values = {str(k): (int(v) if v.is_Integer else float(v)) if isinstance(v, sp.Basic) else v for k, v in subs.items()}
        bound_source = bind_names(str(rhs), {**dict.fromkeys(generic, str(input_var)), **values, **bound})
        if bound_source is not None:
            text, free = bound_source
            if free - resolved:
                raise unresolved_error(free - resolved)
            return text

    with sp.evaluate(not preserve_order):
        expr = expr.subs(subs)
        expr = expr.subs({sp.Symbol(n): sp.Symbol(v) for n, v in renames.items()})

    unresolved = {str(s) for s in expr.free_symbols} - resolved - axes
    if unresolved:
        raise unresolved_error(unresolved)
    if laid_axes is not None:
        expr = broadcast_by_name(expr, {renames.get(k, k): v for k, v in laid_axes.items()}, calls)
    return expr


def observation_scalars(dt: Any, period: Any = None, downsample_period: Any = None) -> dict[str, Any]:
    """The scalars an observation's equations and kernels bind by name: the integration step *dt*, the reporting *period* (*dt* when it declares none), and the intermediate *downsample_period* when it declares one."""
    scalars = {"dt": dt, "period": to_numeric(period) if period is not None else dt}
    if downsample_period is not None:
        scalars["downsample_period"] = to_numeric(downsample_period)
    return scalars


def equation_step_code(
    rhs, input_var, constants, derived, scalars, where, functions=None, dims=None, bound=None, laid_axes=None
) -> str:
    """The code an ``equation`` pipeline step emits over *input_var*: the equation in its authored operation order over the observation's *scalars* and *constants* (its declared parameters, the step's own taking precedence), via :func:`resolve_step_expression`.

    The one rendering of such a step, which the materialised monitor and a streaming reducer that folds the same step both emit, so the two compute the same bits. *functions* are the experiment's functions by name, which the equation calls by name, *dims* are the input's axes, for an equation that names one, *bound* maps a symbol to the local that holds it, as an argument naming an earlier step's output does, and *laid_axes* the axes each symbol carries where the step's operands are laid by name (:class:`LaidEquation`).
    """
    from tvbo.codegen import render_expression
    from tvbo.codegen.code import render_verbatim

    functions = functions or {}
    expr = resolve_step_expression(
        rhs,
        input_var,
        constants,
        derived,
        scalars,
        where,
        bound=bound,
        preserve_order=True,
        dims=dims,
        laid_axes=laid_axes,
        functions=functions,
    )
    printed = {name: name for name in functions}
    try:
        return (isinstance(expr, str) and render_verbatim(expr, format="jax", user_functions=printed)) or render_expression(
            expr,
            format="jax",
            user_functions=printed,
            preserve_order=True,
            dims={input_var: dims} if dims else None,
            calls=_call_axes(functions),
        )
    except ValueError as error:
        raise ValueError(f"{where}: {error}") from None


def _unvalued_arguments(step: Any) -> list[str]:
    """The arguments of a pipeline *step* that declare no value: no ``value``, no ``used:``, and no binding on the step's own equation, whose parameter of the same name gives it a literal ``value`` or an ``equation`` over the experiment's scalars."""
    args = getattr(step, "arguments", None) or {}
    items = args.items() if hasattr(args, "items") else [(getattr(a, "name", None), a) for a in args]
    on_equation = getattr(getattr(step, "equation", None), "parameters", None) or {}
    unvalued = []
    for name, arg in items:
        if not name or getattr(arg, "value", None) is not None or getattr(arg, "used", None) is not None:
            continue
        named = on_equation.get(name) if hasattr(on_equation, "get") else None
        if named is None or (getattr(named, "equation", None) is None and getattr(named, "value", None) is None):
            unvalued.append(str(name))
    return unvalued


def _handed_series(obs: Any, index: int) -> bool:
    """Whether step *index* of the observation *obs*'s pipeline is handed a series: a later step the output of the step before, the first step the observation's source where it has one."""
    return index > 0 or bool(getattr(obs, "source", None) or getattr(obs, "source_observation", None))


def obs_has_all_args(obs: Any) -> bool:
    """Whether every argument of the observation's pipeline steps has a value, reads data through ``used:``, which the generated code embeds (:func:`collect_used_argument_arrays`), or is the series the step is handed: a data-named argument (:data:`SOURCE_ARG_NAMES`) of the first step when the observation has a source, and of a later step, each of which :func:`refuse_unbound_stage_arguments` holds to its one input."""
    if getattr(obs, "class_reference", None):
        return True
    return all(
        name in SOURCE_ARG_NAMES and _handed_series(obs, index)
        for index, step in enumerate(getattr(obs, "pipeline", None) or [])
        for name in _unvalued_arguments(step)
    )


def refuse_unbound_stage_arguments(name: str, obs: Any) -> None:
    """Refuse an ``equation`` step of the observation *name*'s pipeline that leaves an argument without a value besides its input.

    A step is handed one series, the observation's source for the first step and the output of the step before for a later one, and its input names it: a data-named symbol (:data:`SOURCE_ARG_NAMES`) its equation reads without declaring it as an argument, else its one data-named argument without a value. The equation would bind any other data-named argument without a value to the same series and leave any other unresolved, so each is refused by name. The refusal names a step before the one before it to bind, where one is named, since the step before is the series the input already takes. A first step without a source is handed nothing, a step that calls a function binds an argument without a value to the function's default, and an observation a class realises (``class_reference``) binds its own.
    """
    if getattr(obs, "class_reference", None):
        return
    pipeline = list(getattr(obs, "pipeline", None) or [])
    for index, step in enumerate(pipeline):
        if get_attr(step, "equation") is None or not _handed_series(obs, index):
            continue
        unvalued = _unvalued_arguments(step)
        args = getattr(step, "arguments", None) or {}
        declared = {str(key) for key in args} if hasattr(args, "items") else {str(getattr(a, "name", None)) for a in args}
        read = set(re.findall(r"[A-Za-z_][A-Za-z_0-9]*", str(get_attr(get_attr(step, "equation"), "rhs") or "")))
        implicit = read & set(SOURCE_ARG_NAMES) - declared
        inputs = [arg for arg in unvalued if arg in SOURCE_ARG_NAMES]
        refused = unvalued if implicit or len(inputs) != 1 else [arg for arg in unvalued if arg != inputs[0]]
        if not refused:
            continue
        handed = (
            "a step after the first is handed one series, the output of the step before"
            if index
            else "the first step is handed one series, the observation's source"
        )
        earlier = [n for before in pipeline[: max(index - 1, 0)] if (n := getattr(before, "name", None))]
        hint = (
            f"; an earlier step's output is bound by naming it, as in `{refused[-1]}: {{value: {earlier[-1]}}}`"
            if earlier
            else ""
        )
        raise ValueError(
            f"Observation {name!r}, step {getattr(step, 'name', None) or index!r}: {refused} declare no value, but {handed}, which its one input takes, and every other argument needs a value of its own{hint}. Give each of them a value."
        )


def get_observation_refs(observations_dict: dict[str, Any]) -> tuple[set[str], list[str]]:
    """Categorize observations into network vs simulation-derived, after refusing a pipeline step that leaves an argument unbound (:func:`refuse_unbound_stage_arguments`).

    Returns:
        (network_observation_names, observation_names_with_all_args)
    """
    network_obs = set()
    valid_obs = []

    for name, obs in observations_dict.items():
        refuse_unbound_stage_arguments(name, obs)
        if is_network_observation(obs):
            network_obs.add(name)
        if obs_has_all_args(obs):
            valid_obs.append(name)

    return network_obs, valid_obs


def get_observation_dependencies(obs_name: str, derived_obs_dict: dict[str, Any], all_observations: Any) -> list[str]:
    """Observations that ``obs_name`` derives from — its ``source`` entries that are themselves observations (edges in the observation dependency graph), each once in declared order.

    ``all_observations`` is the full observation collection (its membership test filters sources down to observation references, ignoring result/state sources).
    """
    deps: list[str] = []
    dobs_def = derived_obs_dict.get(obs_name)
    if dobs_def:
        for src in dobs_def.source or []:
            key = getattr(src, "name", None) or src
            if key in all_observations:
                deps.append(str(src.name) if hasattr(src, "name") else str(src))
    return list(dict.fromkeys(deps))


def toposort_observations(obs_names: list[str], derived_obs_dict: dict[str, Any], all_observations: Any) -> list[str]:
    """Dependency-order observations so any that lists another as a ``source`` is emitted AFTER that source — the same dependency-graph principle used for derived variables/parameters (see ``tvbo.classes.equation``). Independent observations keep their input order (stable / deterministic). Lives in the tvboptim adapter so the mako templates only call it rather than redefining the sort inline."""
    sorted_obs: list[str] = []
    visited: set[str] = set()
    obs_set = set(obs_names)

    def visit(name):
        """Depth-first visit `name`, emitting its in-scope dependencies first.

        Recurses into each dependency that is itself part of `obs_names`, then appends `name` to `sorted_obs`, so every source lands before the observation that derives from it.

        Args:
            name: Observation to place after every observation it derives from.
        """
        if name in visited:
            return
        visited.add(name)
        for dep in get_observation_dependencies(name, derived_obs_dict, all_observations):
            if dep in obs_set:
                visit(dep)
        sorted_obs.append(name)

    for name in obs_names:
        visit(name)
    return sorted_obs


# Loss Function Parsing


def parse_loss_arguments(loss_call: Any) -> tuple[list[dict], set[str]]:
    """Parse loss function call arguments.

    Returns:
        (parsed_args, obs_refs) where:
        - parsed_args: list of dicts with 'name', 'type', and type-specific keys
        - obs_refs: set of observation names referenced
    """
    loss_args = getattr(loss_call, "arguments", None) or {}  # keyed by name
    parsed_args = []
    obs_refs = set()

    for arg_name, arg in loss_args.items():
        arg_value = getattr(arg, "value", None)

        if not arg_name:
            continue

        if arg_value is not None:
            if spells_literal(arg_value):
                parsed_args.append({"name": arg_name, "type": "constant", "value": arg_value})
                continue
            val_str = str(arg_value)

            # Parse observation references
            if val_str.startswith("observations."):
                parts = val_str.split(".", 2)
                obs_name = parts[1] if len(parts) > 1 else None
                output_key = parts[2] if len(parts) > 2 else None
                if obs_name:
                    obs_refs.add(obs_name)
                    parsed_args.append(
                        {
                            "name": arg_name,
                            "type": "observation",
                            "obs_name": obs_name,
                            "output_key": output_key,
                        }
                    )
            elif "." in val_str:
                # Old-style obs_name.key
                obs_name, output_key = val_str.split(".", 1)
                obs_refs.add(obs_name)
                parsed_args.append(
                    {
                        "name": arg_name,
                        "type": "observation",
                        "obs_name": obs_name,
                        "output_key": output_key,
                    }
                )
            else:
                # Just observation name
                obs_refs.add(val_str)
                parsed_args.append(
                    {
                        "name": arg_name,
                        "type": "observation",
                        "obs_name": val_str,
                        "output_key": None,
                    }
                )
        else:
            # No value = runtime input
            parsed_args.append(
                {
                    "name": arg_name,
                    "type": "runtime",
                    "kwarg_name": arg_name,
                }
            )

    return parsed_args, obs_refs


def parse_loss_function(opt: Any) -> dict | None:
    """Parse optimization loss function specification.

    Returns dict with: opt_name, func_name, module (the module ``func_name`` is imported from, ``None`` for a declared function), args, obs_refs, agg_over, agg_type or None if no loss defined.
    """
    from tvbo.classes.optimization import loss_callee

    loss_call = getattr(opt, "loss", None)
    if not loss_call:
        return None

    func_name, module = loss_callee(loss_call)

    # Parse aggregate specification
    aggregate = getattr(loss_call, "aggregate", None)
    agg_over = None
    agg_type = None
    if aggregate:
        agg_over = str(getattr(aggregate, "over", "")).split(".")[-1] or None
        agg_type = str(getattr(aggregate, "type", "mean")).split(".")[-1]

    # Parse arguments
    parsed_args, obs_refs = parse_loss_arguments(loss_call)

    return {
        "opt_name": getattr(opt, "name", None) or "loss",
        "func_name": func_name,
        "module": module,
        "args": parsed_args,
        "obs_refs": obs_refs,
        "agg_over": agg_over,
        "agg_type": agg_type,
    }


def is_simple_callable(function: Any) -> bool:
    """Whether *function* only names a callable, which the generated script then imports under the function's name: no ``apply_on_dimension``, equation or source code asks for a definition around it. Argument defaults in the recipe are documentation there, not code to generate."""
    return bool(function.callable) and not (function.apply_on_dimension or function.equation or function.source_code)


def positional_parameters(callee: str, module: str | None, functions: Mapping[str, Any]) -> list[str] | None:
    """The parameters the generated script's *callee* takes by position, in order, or None where they cannot be read while the code is rendered.

    A Function the experiment declares (*functions*, by name) is defined in the script with the signature ``function-def.mako`` writes from its arguments, those without a value first, so the helpers that write it answer here. One that only names a callable (`is_simple_callable`) is imported instead, like a call's own ``callable`` from *module*, and answers with the signature of what is imported. None for a callable that does not import here or has no readable signature, for one taking ``*args``, which binds by position on purpose, and for a kernel generator, whose signature its ``time_range`` shapes.
    """
    import importlib

    from tvbo.templates import lookup

    function = functions.get(callee)
    if function is not None and not is_simple_callable(function):
        if function.time_range:
            return None
        signature = lookup.get_template("base/function-def.mako").module
        return signature.get_func_args(function) + [name for name, _ in signature.get_func_params_with_defaults(function)]
    if function is not None:
        module, callee = function.callable.module, function.callable.name or function.callable.qualname
    try:
        parameters = inspect.signature(getattr(importlib.import_module(module), callee)).parameters.values()
    except Exception:
        return None
    if any(parameter.kind is inspect.Parameter.VAR_POSITIONAL for parameter in parameters):
        return None
    positional = (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    return [parameter.name for parameter in parameters if parameter.kind in positional]


def refuse_misbound_arguments(experiment: Any) -> None:
    """Raise where a call the generated script makes by position would hand an argument to another parameter than the one its key names.

    An optimization's loss and an exploration's scoring function are called with their ``arguments`` in the order the mapping declares them, and an ``iri`` overlay merges a curated call's arguments with the recipe's own, in an order neither function has. So in a call that names a positional parameter of its function (`positional_parameters`), every argument has to name one and be declared at that parameter's position; the leading parameters may be declared and the rest left to their defaults. A call none of whose keys is a parameter labels its arguments, as ``rmse(x, y)`` called with ``simulated_fc`` and ``empirical_fc``: the order is all that binds them, so there is nothing to hold it to. A function whose parameters cannot be read is not checked either.

    Raises:
        ValueError: Naming the optimization or exploration, the function with its parameters, and the first argument that is no positional parameter or is declared at another position than its parameter's.
    """
    from tvbo.classes.optimization import loss_callee

    functions = functions_by_name(experiment)
    calls = [
        (f"optimization {name!r}: its loss", fit.loss, parse_loss_arguments(fit.loss)[0])
        for name, fit in keyed_items(get_attr(experiment, "optimizations"), "optimizations")
        if get_attr(fit, "loss")
    ] + [
        (f"exploration {name!r}: its observable", sweep.observable, parse_observable_args(sweep.observable.arguments))
        for name, sweep in keyed_items(get_attr(experiment, "explorations"), "explorations")
        if get_attr(get_attr(sweep, "observable"), "arguments")
    ]
    for owner, call, passed in calls:
        callee, module = loss_callee(call)
        parameters = positional_parameters(callee, module, functions)
        names = [argument["name"] for argument in passed]
        if parameters is None or not set(names) & set(parameters):
            continue
        signature = f"{callee}({', '.join(parameters)})"
        for position, name in enumerate(names):
            if name not in parameters:
                raise ValueError(
                    f"{owner} passes {name!r} to {signature}, which takes no parameter of that name by position, beside arguments that name its parameters; the arguments are passed in the order they are declared, so declare only the function's parameters, in its order, and drop one inherited through `iri` with `{name}: null`."
                )
            if parameters.index(name) != position:
                raise ValueError(
                    f"{owner} declares {name!r} as argument {position + 1}, and it is parameter {parameters.index(name) + 1} of {signature}; the arguments are passed in the order they are declared, so its value would reach {parameters[position]!r}. Declare them in the function's order, leaving out none before the last one declared."
                )


# Parameter Parsing


def get_domain_bounds(param_name: str, model: Any, all_couplings: dict) -> tuple[float | None, float | None]:
    """Lookup domain bounds from model.parameters or coupling.parameters.

    Returns (lo, hi) tuple, where None means unbounded.
    """

    def extract_bounds(param):
        """Read `(lo, hi)` domain bounds from a parameter as floats.

        Args:
            param: A schema parameter whose optional `domain` carries `lo`/`hi`.

        Returns:
            A `(lo, hi)` tuple of floats; either is `None` when unset or when the bound is not numeric.
        """
        domain = getattr(param, "domain", None)
        if not domain:
            return (None, None)
        bounds = []
        for attr in ("lo", "hi"):
            value = getattr(domain, attr, None)
            try:
                bounds.append(float(value) if value is not None else None)
            except (TypeError, ValueError):
                bounds.append(None)
        return (bounds[0], bounds[1])

    # Check dynamics parameters
    if model and hasattr(model, "parameters") and param_name in model.parameters:
        lo, hi = extract_bounds(model.parameters[param_name])
        if lo is not None or hi is not None:
            return (lo, hi)

    # Check coupling parameters
    for cobj in all_couplings.values():
        if hasattr(cobj, "parameters") and cobj.parameters and param_name in cobj.parameters:
            return extract_bounds(cobj.parameters[param_name])

    return (None, None)


def parse_free_param(fp: Any, coupling_keys: set[str], model: Any = None, all_couplings: dict = None) -> dict | None:
    """Parse a free_parameter entry.

    Handles: str, dotted notation, stringified dict, dict, and Parameter objects.

    Returns dict with: name, heterogeneous (None where the entry writes none), shape, coupling_key, dynamics_key, lower_bound, upper_bound
    """
    all_couplings = all_couplings or {}
    result = None
    source_key = None
    is_coupling = False

    # FreeParameter wrapper object: has .parameter (dotted ref), .heterogeneous, .shape, .domain
    if hasattr(fp, "parameter") and getattr(fp, "parameter", None):
        ref = str(fp.parameter)
        if "." in ref:
            prefix, param_name = ref.rsplit(".", 1)
            is_coupling = prefix in coupling_keys
            source_key = prefix
        else:
            param_name = ref
        result = {
            "name": param_name,
            "heterogeneous": getattr(fp, "heterogeneous", None),
            "shape": str(fp.shape) if getattr(fp, "shape", None) else None,
            "coupling_key": source_key if is_coupling else None,
            "dynamics_key": source_key if not is_coupling and source_key else None,
        }
        domain = getattr(fp, "domain", None)
        if domain:
            lo = getattr(domain, "lo", None)
            hi = getattr(domain, "hi", None)
            if lo is not None:
                try:
                    result["lower_bound"] = float(lo)
                except (TypeError, ValueError):
                    pass
            if hi is not None:
                try:
                    result["upper_bound"] = float(hi)
                except (TypeError, ValueError):
                    pass
        # Optional optimizer start value (overrides the referenced Parameter's value), so the descent can begin from a declared point without mutating the base config.
        iv = getattr(fp, "initial_value", None)
        if iv is not None:
            iv = getattr(iv, "value", iv)
            try:
                result["initial_value"] = float(iv)
            except (TypeError, ValueError):
                pass

    elif isinstance(fp, str):
        stripped = fp.strip()

        # Check for stringified dict
        if stripped.startswith("{") and stripped.endswith("}"):
            try:
                parsed = ast.literal_eval(stripped)
                if isinstance(parsed, dict) and "name" in parsed:
                    param_name = str(parsed["name"])
                    if "." in param_name:
                        prefix, param_name = param_name.rsplit(".", 1)
                        is_coupling = prefix in coupling_keys
                        source_key = prefix
                    result = {
                        "name": param_name,
                        "heterogeneous": parsed.get("heterogeneous"),
                        "shape": parsed.get("shape"),
                        "coupling_key": source_key if is_coupling else None,
                        "dynamics_key": source_key if not is_coupling and source_key else None,
                    }
            except (ValueError, SyntaxError):
                pass

        if result is None:
            # Check for dotted notation
            if "." in stripped:
                prefix, param_name = stripped.rsplit(".", 1)
                is_coupling = prefix in coupling_keys
                source_key = prefix
                result = {
                    "name": param_name,
                    "heterogeneous": None,
                    "shape": None,
                    "coupling_key": source_key if is_coupling else None,
                    "dynamics_key": source_key if not is_coupling else None,
                }
            else:
                result = {
                    "name": fp,
                    "heterogeneous": None,
                    "shape": None,
                    "coupling_key": None,
                    "dynamics_key": None,
                }

    elif isinstance(fp, dict) and "name" in fp:
        param_name = str(fp["name"])
        if "." in param_name:
            prefix, param_name = param_name.rsplit(".", 1)
            is_coupling = prefix in coupling_keys
            source_key = prefix
        result = {
            "name": param_name,
            "heterogeneous": fp.get("heterogeneous"),
            "shape": str(fp["shape"]) if fp.get("shape") else None,
            "coupling_key": source_key if is_coupling else None,
            "dynamics_key": source_key if not is_coupling and source_key else None,
        }
        # Check for domain in dict
        domain = fp.get("domain", {})
        if isinstance(domain, dict):
            if "lo" in domain:
                try:
                    result["lower_bound"] = float(domain["lo"])
                except (TypeError, ValueError):
                    pass
            if "hi" in domain:
                try:
                    result["upper_bound"] = float(domain["hi"])
                except (TypeError, ValueError):
                    pass

    elif not isinstance(fp, (str, dict)):
        # Parameter object
        param_name = str(getattr(fp, "name", ""))
        if "." in param_name:
            prefix, param_name = param_name.rsplit(".", 1)
            is_coupling = prefix in coupling_keys
            source_key = prefix
        result = {
            "name": param_name,
            "heterogeneous": bool(getattr(fp, "heterogeneous", False)),
            "shape": str(fp.shape) if getattr(fp, "shape", None) else None,
            "coupling_key": source_key if is_coupling else None,
            "dynamics_key": source_key if not is_coupling and source_key else None,
        }
        # Check domain on Parameter object
        domain = getattr(fp, "domain", None)
        if domain:
            lo = getattr(domain, "lo", None)
            hi = getattr(domain, "hi", None)
            if lo is not None:
                try:
                    result["lower_bound"] = float(lo)
                except (TypeError, ValueError):
                    pass
            if hi is not None:
                try:
                    result["upper_bound"] = float(hi)
                except (TypeError, ValueError):
                    pass

    if result is None:
        return None

    # Set defaults
    result.setdefault("coupling_key", None)
    result.setdefault("dynamics_key", None)

    # Lookup bounds from model if not specified
    if "lower_bound" not in result or "upper_bound" not in result:
        if model or all_couplings:
            model_lo, model_hi = get_domain_bounds(result["name"], model, all_couplings)
            if "lower_bound" not in result and model_lo is not None:
                result["lower_bound"] = model_lo
            if "upper_bound" not in result and model_hi is not None:
                result["upper_bound"] = model_hi

    result.setdefault("lower_bound", None)
    result.setdefault("upper_bound", None)
    result.setdefault("shape", None)

    # Auto-detect coupling parameters
    if result.get("coupling_key") is None and model and all_couplings:
        param_name = result["name"]
        is_dynamics = hasattr(model, "parameters") and param_name in model.parameters
        if not is_dynamics:
            for ck, cobj in all_couplings.items():
                if hasattr(cobj, "parameters") and cobj.parameters and param_name in cobj.parameters:
                    result["coupling_key"] = ck
                    break

    return result


# Exploration Parsing


def normalize_n_parallel(expl: Any):
    """Normalise an ``n_parallel`` (an ``Exploration``'s or ``OptimizationStarts``') to an int chunk size or ``"auto"``.

    ``"auto"`` (the schema default) defers the vmap chunk width to runtime, where the grid size is known — the generated script resolves it via :func:`tvbo.templates.tvboptim.callbacks.resolve_n_vmap`. An explicit integer is passed through unchanged (``1`` = fully sequential).

    Raises:
        ValueError: if ``n_parallel`` is a non-numeric string other than ``"auto"`` (the schema allows any string, so a typo like ``"sequential"`` reaches here — fail with a clear message rather than a bare ``int()`` error).
    """
    v = getattr(expl, "n_parallel", None)
    if v is None:
        return "auto"
    if isinstance(v, str):
        s = v.strip()
        if s.lower() == "auto":
            return "auto"
        try:
            return int(s)  # numeric string (e.g. schema.py coerces an explicit int → "4")
        except ValueError:
            raise ValueError(f"{type(expl).__name__}.n_parallel must be a positive integer or 'auto', got {v!r}.") from None
    return int(v)


def refuse_untimed_parts(explorations: list[dict[str, Any]], forward_run: bool) -> None:
    """Raise where a declared timing record (``execution.timing``) has a part the generated script cannot time, or no part at all.

    *explorations* are the experiment's resolved explorations and *forward_run* whether its run integrates the base simulation, which a run with algorithms does not. An exploration is timed at its one mapped execution. A search (``strategy: nsga2``), a warm-started sweep (``sweep_seeding: from_previous``, which an adiabatic scan is) and a branch restart have none: each is a host loop over many compiled calls, compiled anew when repeated. The forward run is recorded as the part ``integration``, a name no exploration can take, since it names a slot of the experiment (`tvbo.behaviour.experiment.SimulationExperiment.settle`).
    """
    untimed = [
        x["name"]
        for x in explorations
        if x["strategy"] == "nsga2" or x.get("branch_seed") or x["sweep_seeding"] == "from_previous"
    ]
    if untimed:
        raise NotImplementedError(
            f"`execution.timing` times an exploration at its one mapped execution, and {', '.join(map(repr, untimed))} has none: a search, a warm-started sweep and a branch restart are host loops over many compiled calls. "
            "Time such an exploration in an experiment that declares it as a grid, or remove `execution.timing`."
        )
    if not forward_run and not explorations:
        raise NotImplementedError(
            "`execution.timing` times the forward run and the explorations, and this experiment has neither: its algorithms tune in place of the forward run and it declares no exploration, so there would be nothing to evaluate. "
            "Time the forward run in an experiment without algorithms, or remove `execution.timing`."
        )


def jax_platform(accelerator: Any) -> str | None:
    """Map an ``ExecutionConfig.accelerator`` to the ``JAX_PLATFORMS`` value it pins.

    ``'auto'`` (the schema default) means "let JAX detect the machine", which is expressed by leaving ``JAX_PLATFORMS`` unset — hence ``None`` rather than a string. ``'cpu'`` pins the CPU. Any other tier pins its platform followed by the CPU, ``'gpu'`` being JAX's ``'cuda'`` and any other passing through lowercased, so a platform JAX gains needs no change here: JAX computes on the platform listed first, and a host callback, such as the ``jax.debug.callback`` through which tvboptim reports a batched exploration's progress, places its inputs on a CPU device, which a pin of the accelerator alone leaves JAX without.
    """
    accel = str(accelerator or "auto").strip().lower()
    if accel == "auto":
        return None
    platform = "cuda" if accel == "gpu" else accel
    return platform if platform == "cpu" else f"{platform},cpu"


def parse_observable_args(arguments: Any) -> list[dict[str, Any]]:
    """A scoring function call's arguments, each as ``{name, literal}`` or ``{name, obs, key}``.

    A number, boolean or list, or a string spelling a number, is a literal passed to the function as written. Any other string names an observation, ``obs.key`` selecting one of its outputs and a bare name its ``data``. An argument without a value is a runtime input the caller passes by name (``obs`` and ``key`` None).
    """
    parsed = []
    for name, arg in keyed_items(arguments, "arguments"):
        name = str(name or get_attr(arg, "name"))
        value = get_attr(arg, "value", None)
        if value is None or str(value) == "":
            parsed.append({"name": name, "obs": None, "key": None})
            continue
        if spells_literal(value):
            parsed.append({"name": name, "literal": float(value) if isinstance(value, str) else value})
        else:
            obs, _, key = value.partition(".")
            parsed.append({"name": name, "obs": obs, "key": key or "data"})
    return parsed


def parse_exploration(expl: Any, all_couplings: dict, get_pipeline_output_key_fn=None) -> dict:
    """Parse exploration specification from YAML.

    Returns dict with: name, label, mode, n_parallel, axes, observable_*
    """
    exp_info = {
        "name": getattr(expl, "name", ""),
        "label": getattr(expl, "label", "") or "",
        "mode": getattr(expl, "mode", None) or "product",
        "n_parallel": normalize_n_parallel(expl),
        "axes": [],
        # Named observations to compute + stack per grid point (e.g. `loss`, or the `analysis` diagnostics). Declarative alternative to a single scalar observable.
        "record": [str(r) for r in (getattr(expl, "record", None) or [])],
    }

    # Parse exploration axes (schema: `space` is keyed by parameter)
    axes_list = as_list(getattr(expl, "space", None))

    for axis in axes_list:
        domain = getattr(axis, "domain", None)
        if not domain:
            continue

        pname = str(getattr(axis, "parameter", ""))
        source_key = None
        is_coupling_param = False

        if "." in pname:
            prefix, pname = pname.rsplit(".", 1)
            is_coupling_param = prefix in all_couplings
            source_key = prefix

        # ExplorationAxis.reduce: collapse this axis by a statistic in the result container instead of keeping it as a grid dim (statistic defaults to mean).
        _reduce = getattr(axis, "reduce", None)
        _reduce_stat = str(getattr(_reduce, "statistic", None) or "mean") if _reduce is not None else None

        exp_info["axes"].append(
            {
                "name": pname,
                "lo": float(getattr(domain, "lo", 0)),
                "hi": float(getattr(domain, "hi", 1)),
                "n": int(getattr(domain, "n", 10)),
                "is_coupling": is_coupling_param,
                "coupling_key": source_key if is_coupling_param else None,
                "dynamics_key": source_key if not is_coupling_param and source_key else None,
                "reduce": _reduce_stat,
            }
        )

    # Parse observable
    observable = getattr(expl, "observable", None)
    if observable:
        func = getattr(observable, "function", None)
        func_name = getattr(func, "name", None) if hasattr(func, "name") else str(func) if func else None
        args = getattr(observable, "arguments", None) or {}

        if args:
            exp_info["observable_type"] = "function_call"
            exp_info["observable_func"] = func_name
            exp_info["observable_args"] = parse_observable_args(args)
        else:
            exp_info["observable_type"] = "observation"
            exp_info["observable"] = func_name
            if get_pipeline_output_key_fn and func_name:
                exp_info["output_key"] = get_pipeline_output_key_fn(func_name)
            else:
                exp_info["output_key"] = None

    return exp_info


# Algorithm Helpers


def get_include_info(inc: Any) -> tuple[str, dict]:
    """Extract algorithm name and argument overrides from AlgorithmInclude.

    Returns (algo_name, {param_name: value}) tuple.
    """
    if hasattr(inc, "algorithm"):
        algo = getattr(inc, "algorithm", None)
        algo_name = getattr(algo, "name", None) if hasattr(algo, "name") else str(algo)
        args = {}
        for arg in as_list(getattr(inc, "arguments", None)):
            name = getattr(arg, "name", None)
            if name:
                args[str(name)] = getattr(arg, "value", None)
        return algo_name, args
    return str(inc), {}


def selection_settings(algo: Any) -> dict | None:
    """``Algorithm.selection`` resolved for codegen, or None when the algorithm keeps its final iterate.

    Returns the ``criterion`` name, the comparison ``cmp`` (``'<'`` keeps the smallest value, ``'>'`` the largest), the first eligible iteration ``from_iteration``, and ``per_stage``, true when every stage ranks and restores its own best iterate. Shared by the algorithm and experiment templates so the two cannot disagree on a default.
    """
    sel = getattr(algo, "selection", None)
    if sel is None or not getattr(sel, "criterion", None):
        return None
    return {
        "criterion": str(sel.criterion),
        "cmp": ">" if str(getattr(sel, "mode", None) or "min") == "max" else "<",
        "from_iteration": int(getattr(sel, "from_iteration", None) or 0),
        "per_stage": str(getattr(sel, "scope", None) or "run") == "stage",
    }


def periods_ending_before(time: float, period: float) -> int:
    """How many simulation periods end before ``time``, which is also the index, counted from zero, of the first period that ends at or after it.

    Period ``i`` ends at ``(i + 1) * period``. ``Algorithm.update_start`` and ``Algorithm.window_start`` are both read through this, so a time that falls on the end of a period includes that period for both.
    """
    return max(0, int(math.ceil(float(time) / float(period) - 1e-9)) - 1)


def stage_definitions(algo: Any, hyperparams: dict) -> list[dict]:
    """``Algorithm.stages`` resolved for codegen, one mapping per declared stage, empty for an algorithm that declares none.

    Each mapping holds the stage's ``n_iterations``, its ``reset_state`` as a bool, and every hyperparameter of ``hyperparams`` at the value the stage runs with: the stage's own ``arguments`` entry where it has one, the algorithm's value otherwise.
    """
    definitions = []
    for stage in getattr(algo, "stages", None) or []:
        own = {str(arg.name): arg.value for arg in (getattr(stage, "arguments", None) or [])}
        definition = {
            "n_iterations": int(stage.n_iterations),
            "reset_state": bool(getattr(stage, "reset_state", False) or False),
        }
        for name, value in hyperparams.items():
            definition[name] = own.get(name, value)
        definitions.append(definition)
    return definitions


def stage_clock_settings(algo: Any, period: float, has_window: bool, rule_sources: Iterable[Any] = ()) -> dict | None:
    """``Algorithm.window_fill`` and ``Algorithm.window_start`` resolved for codegen, or None when the window is filled ahead of the stage.

    Returns ``excluded``, the number of simulation periods that end before ``window_start`` and whose samples therefore enter no window, and ``drops_handed_in``, true when ``window_start`` is declared, so samples handed in from before the clock started are left out with them. ``period`` is the algorithm's ``simulation_period`` and ``has_window`` says whether it slides an observation window at all. ``rule_sources`` are the algorithms whose update rules run in this one's loop. Refuses a clock declared on an included one of them, ``in_stage`` on an algorithm without a sliding window, and a ``window_start`` declared without ``in_stage``; a negative ``window_start`` is the schema's to refuse and counts here as zero. Shared by the algorithm and experiment templates so the two cannot disagree on whether a stage is on the clock.
    """
    fill = getattr(algo, "window_fill", None)
    fill = "before_stage" if fill is None else str(fill)
    start = getattr(algo, "window_start", None)
    name = getattr(algo, "name", "?")
    for source in rule_sources:
        if source is not algo and (
            getattr(source, "window_fill", None) is not None or getattr(source, "window_start", None) is not None
        ):
            raise ValueError(
                f"Algorithm '{name}' includes '{getattr(source, 'name', '?')}', which declares `window_fill` or `window_start`; an included rule runs on the clock of the algorithm that includes it, so the declaration belongs on '{name}'."
            )
    if fill != "in_stage":
        if start is not None:
            raise ValueError(
                f"Algorithm '{name}' declares window_start {start} without `window_fill: in_stage`; the time is read on the stage clock, which only `in_stage` starts."
            )
        return None
    if not has_window:
        raise ValueError(
            f"Algorithm '{name}' declares `window_fill: in_stage` but slides no observation window (it needs a `window_size` hyperparameter and an observation derived from another observation), so there is no fill to put on the stage clock."
        )
    excluded = 0 if start is None else periods_ending_before(start, period)
    return {"excluded": excluded, "drops_handed_in": start is not None}


def first_full_window(clock: int, valid: int, window: int, excluded: int) -> int:
    """The period of a stage, counted from zero, whose sample completes the first full window.

    The stage starts with the clock at ``clock`` periods and ``valid`` countable samples in a window of ``window``; a sample counts when its period is not among the first ``excluded`` of the trajectory.
    """
    if clock < excluded:
        return (excluded - clock) + window - 1
    return max(window - valid - 1, 0)


def _include_is_nested(inc: Any) -> bool:
    """True if an AlgorithmInclude uses nested (inner-loop) composition.

    Nested includes run the included algorithm's own run_<inner>() as a converging inner loop per outer iteration, so their rules/observations/ hyperparameters belong to the inner call, NOT the flattened outer loop.
    """
    return str(getattr(inc, "mode", "combined") or "combined") == "nested"


def get_all_observations_from_algo(algo: Any, algorithms_dict: dict) -> list[str]:
    """Get all observation names including from COMBINED included algorithms.

    Nested includes are skipped — their observations are computed inside the inner algorithm's own loop, not the outer one.
    """
    obs = []
    seen = set()

    # From included algorithms (combined-mode only)
    for inc in as_list(getattr(algo, "includes", None)):
        if _include_is_nested(inc):
            continue
        inc_name, _ = get_include_info(inc)
        inc_algo = algorithms_dict.get(inc_name)
        if inc_algo:
            for o in as_list(getattr(inc_algo, "observations", None)):
                o_str = str(o)
                if o_str not in seen:
                    obs.append(o_str)
                    seen.add(o_str)

    # This algorithm's observations
    for o in as_list(getattr(algo, "observations", None)):
        o_str = str(o)
        if o_str not in seen:
            obs.append(o_str)
            seen.add(o_str)

    return obs


def get_transitive_observations_from_algo(algo: Any, algorithms_dict: dict) -> list[str]:
    """Every observation name an algorithm's outer loop computes, through combined includes at any depth.

    Ordered as :func:`get_all_observations_from_algo` orders one level: each combined include's names (recursively, in include order) before the algorithm's own, each name once at its first appearance. The order is fixed by the declarations alone, so the generated code that lists these names is the same bytes under every ``PYTHONHASHSEED``. Nested includes are skipped, since their observations are computed in the inner algorithm's own loop and their inputs are passed there.
    """
    names: list[str] = []
    for inc in as_list(getattr(algo, "includes", None)):
        if _include_is_nested(inc):
            continue
        inc_algo = algorithms_dict.get(str(get_include_info(inc)[0]))
        if inc_algo:
            names += get_transitive_observations_from_algo(inc_algo, algorithms_dict)
    names += [str(o) for o in as_list(getattr(algo, "observations", None))]
    return list(dict.fromkeys(names))


def get_all_hyperparams(algo: Any, algorithms_dict: dict) -> dict:
    """Get all hyperparameters including from COMBINED included algorithms.

    Nested includes are skipped — their hyperparameters are passed directly to the inner algorithm's run_<inner>() call, not exposed on the outer signature.
    """
    all_hp = {}

    for inc in as_list(getattr(algo, "includes", None)):
        if _include_is_nested(inc):
            continue
        inc_name, arg_overrides = get_include_info(inc)
        inc_algo = algorithms_dict.get(inc_name)
        if inc_algo:
            for hp in as_list(getattr(inc_algo, "hyperparameters", None)):
                hp_name = str(getattr(hp, "name", ""))
                if hp_name in arg_overrides:
                    all_hp[hp_name] = arg_overrides[hp_name]
                else:
                    all_hp[hp_name] = getattr(hp, "value", None)

    for hp in as_list(getattr(algo, "hyperparameters", None)):
        all_hp[str(getattr(hp, "name", ""))] = getattr(hp, "value", None)

    return all_hp


def classify_network_obs_inputs(obs_names: Any, observations: dict) -> tuple[list[str], list[str]]:
    """Split an algorithm's observations into the two kinds it is handed from outside the simulation.

    Returns ``(input_names, network_obs_inputs)`` in the order of *obs_names*: an observation declaring a ``data_source`` is a run-time input, and one whose first ``source`` is a ``network.observations.*`` or ``dataset.subject.*`` reference is a module-level constant that ``_bind_network_observations`` binds, which the algorithm is passed as well. Names absent from *observations* are skipped.
    """
    input_names: list[str] = []
    network_obs_inputs: list[str] = []
    for name in obs_names:
        obs = observations.get(name)
        if not obs:
            continue
        if getattr(obs, "data_source", None) is not None:
            input_names.append(name)
            continue
        src = getattr(obs, "source", None)
        if isinstance(src, (list, tuple)):
            src = src[0] if src else None
        if src is not None and hasattr(src, "name"):
            src = src.name
        if src and (str(src).startswith("network.observations.") or str(src).startswith("dataset.subject")):
            network_obs_inputs.append(name)
    return input_names, network_obs_inputs


def coupling_param_keys(couplings: Any, key_fn: Any = None) -> dict[str, Any]:
    """Each coupling parameter's name mapped to the key of the coupling that declares it.

    *key_fn* turns a coupling's key into the one the caller addresses it by (the coupling-input name tvboptim's state is keyed on, say); without it the coupling's own key is kept. A name two couplings declare maps to the later one.
    """
    keys: dict[str, Any] = {}
    for coupling_key, coupling in keyed_items(couplings, "couplings"):
        for name, _param in keyed_items(get_attr(coupling, "parameters"), "parameters"):
            if name:
                keys[str(name)] = key_fn(coupling_key) if key_fn else coupling_key
    return keys


def edge_const(label: str) -> str:
    """Module-constant identifier holding the embedded matrix for ``label``."""
    return "_network_edge_" + re.sub(r"\W", "_", label)


# `network.`-scoped exploration axes sweep a live leaf of the backend graph, so every cell sees its own value without a Network or graph rebuild. Each entry below names the graph leaf carrying an attribute; adding a sweepable edge attribute is one entry here plus a graph leaf that holds it.
_NETWORK_EDGE_GRAPH_LEAVES = {"weight": "weights", "length": "lengths", "delay": "delays"}
_NETWORK_SCALAR_GRAPH_LEAVES = {"conduction_speed": "speed"}
_NETWORK_SCOPE = "network."
_RANDOM_SEED_SCOPE = "execution.random_seed"
# Leaves holding one value per edge. tvboptim rejects a graph shape change after prepare(), so a scalar swept onto one of these is written across the existing edges rather than replacing the matrix.
_NETWORK_MATRIX_GRAPH_LEAVES = frozenset({"weights", "lengths", "delays"})


def network_leaf_is_matrix(leaf: Any) -> bool:
    """Whether a ``network.``-scoped graph leaf holds a per-edge matrix rather than a scalar.

    A scalar leaf (``speed``) takes the swept value as it stands. A matrix leaf (``weights``, ``lengths``, ``delays``) must keep the graph's topology: the swept value is broadcast onto every edge that exists and the rest of the matrix stays zero, so the sweep varies the attribute without moving an edge.
    """
    return leaf in _NETWORK_MATRIX_GRAPH_LEAVES


def network_axis_leaf(ref: Any) -> str | None:
    """Graph leaf swept by a ``network.``-scoped exploration axis, else None.

    Accepts the canonical ``network.edges.<label>`` form and the ``network.weight`` and ``network.length(s)`` shortcuts (both via ``edge_label``, so axes and observations resolve a matrix identically), plus the network's own scalars (``network.conduction_speed``). Returns None for a reference outside the ``network.`` scope, which callers route through the dynamics/coupling path.

    Raises:
        ValueError: the reference is ``network.``-scoped but names an attribute with no live graph leaf to sweep — failing at codegen rather than silently writing the axis into the wrong scope.
    """
    if not isinstance(ref, str) or not ref.startswith(_NETWORK_SCOPE):
        return None
    attr = ref[len(_NETWORK_SCOPE) :]
    label = edge_label(ref)
    if label is not None:
        leaf = _NETWORK_EDGE_GRAPH_LEAVES.get(label)
        if leaf is None:
            raise ValueError(
                f"exploration axis '{ref}': edge attribute '{label}' has no graph "
                f"leaf to sweep (sweepable: "
                f"{', '.join('network.edges.' + k for k in sorted(_NETWORK_EDGE_GRAPH_LEAVES))}). "
                f"An edge attribute without a leaf can be referenced by an "
                f"observation, but cannot be swept."
            )
        return leaf
    leaf = _NETWORK_SCALAR_GRAPH_LEAVES.get(attr)
    if leaf is None:
        raise ValueError(
            f"exploration axis '{ref}': unknown network attribute '{attr}' "
            f"(sweepable: "
            f"{', '.join('network.' + k for k in sorted(_NETWORK_SCALAR_GRAPH_LEAVES))}, "
            f"{', '.join('network.edges.' + k for k in sorted(_NETWORK_EDGE_GRAPH_LEAVES))})."
        )
    return leaf


_NOISE_PARAM_LEAVES = ("sigma",)


def noise_axis_param(ref: Any) -> str | None:
    """Noise parameter swept by a ``noise.``-scoped exploration axis, else None.

    ``noise.sigma`` sweeps the noise AMPLITUDE across grid cells. The amplitude is declared per state variable (``state_variables.<sv>.noise.parameters.sigma``) or once for the integration, and a backend holds it as an ordinary parameter leaf beside the dynamics parameters — so it is swept like any other parameter once the axis can name it. The scope is the experiment's noise as a whole, matching how an amplitude is applied: one diffusion coefficient, scaled per targeted state.

    Returns the bare parameter name; None for a reference outside the ``noise.`` scope, which callers route through the dynamics/coupling path.

    Raises:
        ValueError: the reference is ``noise.``-scoped but names no sweepable noise parameter — failing at codegen rather than silently writing the axis into the dynamics scope, where it would sweep nothing.
    """
    if not isinstance(ref, str) or not ref.startswith(NOISE_SCOPE):
        return None
    attr = ref[len(NOISE_SCOPE) :]
    if attr not in _NOISE_PARAM_LEAVES:
        raise ValueError(
            f"exploration axis '{ref}': unknown noise parameter '{attr}' "
            f"(sweepable: {', '.join(NOISE_SCOPE + p for p in _NOISE_PARAM_LEAVES)})."
        )
    return attr


def axis_keypath(ax: Any) -> str:
    """Grid keypath an exploration axis binds on — ``<sub-object>.<leaf>``.

    ONE definition of WHERE an axis writes, so the grid binding, the warm-start / adiabatic sweep and the branch-analysis restart cannot disagree. A coupling axis lands on its coupling instance, a ``network.`` axis on the delay graph, a ``noise.`` axis on the noise parameters, an ``initial_conditions.`` or seed axis on the dummy dynamics slot its wrapper reads per cell, an ``<event>.`` axis on that external input, and everything else on the dynamics. Disagreement here is silent rather than loud: routing ``noise.sigma`` to ``dynamics.sigma`` sweeps a same-named model parameter, or nothing at all, and the run still completes.

    Reads the scope FLAGS the axis classifier already resolved, never the declared text — :func:`parameter_keypath` is the counterpart that classifies a reference still held as a raw dotted string. The two must answer alike for the same axis.
    """
    name = str(ax.get("name"))
    if ax.get("is_coupling"):
        return f"coupling.{ax.get('coupling_key')}.{name}"
    if ax.get("is_network"):
        return f"graph.{ax.get('graph_leaf')}"
    if ax.get("is_noise"):
        return f"noise.{name}"
    if ax.get("is_ic"):
        return f"dynamics._ic_{name}"
    if ax.get("is_seed"):
        return "dynamics._noise_seed"
    if ax.get("is_external"):
        return f"external.{ax.get('external_key')}.{name}"
    return f"dynamics.{name}"


_INITIAL_CONDITIONS_SCOPE = "initial_conditions."


def initial_conditions_axis_sv(ref: Any) -> str | None:
    """State variable swept by an ``initial_conditions.``-scoped axis, else None.

    ``initial_conditions.<state_var>`` sweeps the *initial value* of one state variable across grid cells — a deterministic initial-condition ensemble (one trajectory per swept value), as opposed to the stochastic ``n_trials`` + ``StateVariable.distribution`` ensemble. Returns the bare ``<state_var>`` name; None for a reference outside the ``initial_conditions.`` scope, which callers route through the dynamics/coupling path. The name is validated against the model's state variables at codegen, where they are known.

    Raises:
        ValueError: the reference is ``initial_conditions.``-scoped but does not name a single state variable (empty, or a further-dotted path) — failing at codegen rather than sweeping nothing.
    """
    if not isinstance(ref, str) or not ref.startswith(_INITIAL_CONDITIONS_SCOPE):
        return None
    sv = ref[len(_INITIAL_CONDITIONS_SCOPE) :]
    if not sv or "." in sv:
        raise ValueError(
            f"exploration axis '{ref}': the initial_conditions scope takes a single "
            f"state-variable name (e.g. 'initial_conditions.E')."
        )
    return sv


_NOISE_SCOPE_ALIASES = ("noise", "AdditiveNoise", "Noise")
"""Prefixes naming the experiment's noise. ``noise`` is the declared spelling; the class-named ones are accepted because curated free-parameter lists were written with them."""


def parameter_keypath(ref: Any, *, couplings: Any = (), coupling_key: Any = None, external: Any = ()) -> str:
    """State keypath a raw dotted parameter reference binds on — ``<sub-object>.<leaf>``.

    ONE resolution of WHERE a declared parameter lives, for every consumer holding the reference as a STRING rather than as a classified axis: the NSGA-II search axes, the fitted free parameters, the marked optimizer parameters, the ``initial_state`` working-point ramp, an analysis ``wrt`` and an inference prior. Each grew its own prefix ladder and they disagreed — the ramp knew no scope at all and hard-prefixed ``dynamics.``, two knew ``noise.`` but not ``network.``, and the ``wrt``/prior grammar knew ``external.`` that none of the others did. Every disagreement is silent: the reference resolves to a same-named model parameter, or to nothing, and the run still completes with a plausible answer. Write paths are where this family hides — the state is a permissive container, so assigning to a mis-resolved keypath INVENTS the leaf instead of raising, and the optimiser then fits a slot no dfun reads; a read path at least fails with an AttributeError unless the wrong scope happens to declare the same name. The ``initial_conditions.`` and ``execution.random_seed`` scopes resolve to the dummy ``dynamics`` slots a wrapper reads per cell, which is where codegen binds them. :func:`axis_keypath` is the counterpart for an exploration axis, whose reference the classifier has already split into scope flags; it must answer alike for the same reference, and a test pins that.

    Args:
        ref: Dotted reference as declared, e.g. ``noise.sigma``, ``network.conduction_speed``, ``ReducedWongWang.w``, or a bare parameter name.
        couplings: Coupling keys this experiment declares; a matching prefix routes to that coupling instance.
        coupling_key: Optional callable mapping a coupling name to its state key (the coupling-input spelling). Identity when omitted.
        external: External-input event names (the keys of the network's ``external_input``); a matching prefix routes to that event's parameters.

    Returns:
        The keypath, e.g. ``noise.sigma``, ``graph.speed``, ``coupling.<key>.a``, ``dynamics.w``.

    Raises:
        ValueError: the reference is in a reserved scope but names nothing bindable there, raised by that scope's own resolver.
    """
    text = str(ref)
    if "." not in text:
        return f"dynamics.{text}"
    prefix, leaf = text.rsplit(".", 1)
    if prefix in (couplings or ()):
        return f"coupling.{(coupling_key or str)(prefix)}.{leaf}"
    if prefix in (external or ()):
        return f"external.{prefix}.{leaf}"
    if prefix in _NOISE_SCOPE_ALIASES:
        return f"noise.{noise_axis_param(f'{NOISE_SCOPE}{leaf}')}"
    if text.startswith(_NETWORK_SCOPE):
        return f"graph.{network_axis_leaf(text)}"
    if text.startswith(_INITIAL_CONDITIONS_SCOPE):
        return f"dynamics._ic_{initial_conditions_axis_sv(text)}"
    if text == _RANDOM_SEED_SCOPE:
        return "dynamics._noise_seed"
    return f"dynamics.{leaf}"


def axis_scope(ref: Any, *, couplings: Any = (), external: Any = (), model: Any = None) -> tuple[str | None, str | None, str]:
    """The scope an exploration axis's dotted *ref* binds in, as ``(scope, key, leaf)``: the one reading of an axis's path that the axis classifier of a rendered sweep and a pin of the axis (:func:`tvbo.run.cells.pin_scope`) share, so a kit pins every axis a swept grid sweeps.

    The reserved prefixes ``noise.``, ``network.`` and ``initial_conditions.`` are the scopes of that name, *leaf* the rest of the path; ``<prefix>.<leaf>`` is a ``coupling`` where *prefix* is one of *couplings*, an ``external`` input where it is one of the event names *external*, ``execution`` where it is ``execution``, and the ``dynamics`` where *model* answers to it (:func:`tvbo.codegen.templater.model_names`), *key* the prefix; a bare name is a parameter of the ``dynamics``, *key* ``None``. A prefix that names none of them has the scope ``None``.
    """
    text = str(ref)
    for scope, prefix in (
        ("noise", NOISE_SCOPE),
        ("network", _NETWORK_SCOPE),
        ("initial_conditions", _INITIAL_CONDITIONS_SCOPE),
    ):
        if text.startswith(prefix):
            return scope, None, text[len(prefix) :]
    if "." not in text:
        return "dynamics", None, text
    prefix, leaf = text.rsplit(".", 1)
    if prefix in (couplings or ()):
        return "coupling", prefix, leaf
    if prefix in (external or ()):
        return "external", prefix, leaf
    if prefix == "execution":
        return "execution", prefix, leaf
    if model is not None and prefix.lower() in model_names(model):
        return "dynamics", prefix, leaf
    return None, prefix, leaf


def _network_const_refs(experiment: Any, observer_params: bool = False) -> list:
    """Every value by which an observation may reference a network array, in declaration order.

    That is each observation's ``source`` entries and its pipeline-step argument values and, with ``observer_params``, the ``source`` of each of its observer (``dynamics``) parameters. The edge and node collectors both scan this one walk and keep the references they recognise.
    """
    refs: list = []
    for _name, obs in keyed_items(get_attr(experiment, "observations", None), "observations"):
        refs += as_list(get_attr(obs, "source", None))
        for stage in as_list(get_attr(obs, "pipeline", None)):
            refs += [get_attr(arg, "value", None) for _k, arg in keyed_items(get_attr(stage, "arguments", None), "arguments")]
        if observer_params:
            params = get_attr(get_attr(obs, "dynamics", None), "parameters", None)
            refs += [get_attr(p, "source", None) for _k, p in keyed_items(params, "parameters")]
    return refs


def collect_network_edge_arrays(experiment: Any) -> dict[str, list]:
    """Embed connectome matrices referenced by observations as ``{label: nested list}``.

    Scans every observation's ``source`` and every pipeline-step argument for a fully-qualified ``network.weight(s)``/``length(s)`` shortcut or explicit ``network.edges.<label>`` reference, resolving each to a dense matrix via ``Network.matrix()``. Covers derived and non-derived observations alike so the emitted constant serves both the observation-module source path and the experiment-module derived resolver. Raises if a referenced matrix is absent.
    """
    import numpy as np

    net = get_attr(experiment, "network", None)
    arrays: dict[str, list] = {}

    def add(val: Any) -> None:
        name = val if isinstance(val, str) else get_attr(val, "name", None)
        # Only fully-qualified `network.*` references embed a matrix; a bare `weight` would be a state variable, not the connectome.
        if not isinstance(name, str) or not name.startswith("network."):
            return
        lab = edge_label(name)
        if not lab or lab in arrays:
            return
        mat = net.matrix(lab, format="dense") if net is not None else None
        if mat is None:
            raise ValueError(
                f"An observation references {name} but the network has no {lab!r} "
                f"matrix to embed (Network.matrix({lab!r}) is None)."
            )
        arrays[lab] = np.asarray(mat, dtype=float).tolist()

    for ref in _network_const_refs(experiment):
        add(ref)
    return arrays


# Network node references (network.positions/instrength/labels → per-node vectors) Node-level analogue of the edge-matrix refs above: a callable argument or an observer (Observation.dynamics) parameter may reference a per-node vector derived from the network — its region centroids (for mesh building), its in-strength (weighted in-degree), or its region labels. Each embeds once as a module constant, exactly like a connectome matrix, so any backend consumes them without a live Network object.
_NETWORK_NODE_MEASURES = ("positions", "instrength", "labels")


def node_label(ref: Any) -> str | None:
    """Canonical per-node vector name for a ``network.<measure>`` reference, else None.

    Recognises ``network.positions`` (region centroids, ``(n_nodes, 3)``) and ``network.instrength`` (weighted in-degree, ``(n_nodes,)``). Accepts BOTH the fully-qualified ``network.positions`` form (observation source / collect scan) and the bare ``positions`` key :func:`parse_reference` yields (it splits ``network.X`` into ``('network', 'X')``) — mirroring ``edge_label``, so the emitted constant name and the resolved reference cannot disagree.
    Also accepts the explicit ``nodes.<attr>`` form for any attribute name — the node-side twin of ``edges.<label>`` — which resolves to a named per-node array carried by the network (node ``parameters``, or a ``nodes/<attr>`` dataset in the companion store).

    Returns None for everything else (edge matrices, state variables, ``network.observations.*``), which callers route through their normal path.
    """
    if not isinstance(ref, str):
        return None
    measure = ref[len("network.") :] if ref.startswith("network.") else ref
    if measure == "nodes.position":
        return "positions"  # legacy spelling, as in param_io._resolve_ref
    if measure.startswith("nodes."):
        return measure.split("nodes.", 1)[1] or None
    return measure if measure in _NETWORK_NODE_MEASURES else None


def node_const(label: str) -> str:
    """Module-constant identifier holding the embedded per-node vector for ``label``."""
    return "_network_node_" + re.sub(r"\W", "_", label)


def collect_network_node_arrays(experiment: Any) -> dict[str, list]:
    """Embed per-node vectors referenced by observations as ``{measure: nested list}``.

    Scans every observation's ``source``, its pipeline-step arguments, AND its observer (``dynamics``) parameters for a ``network.positions`` / ``network.instrength`` reference, resolving each once against the network:
    ``positions`` → ``Network.node_positions()``; ``instrength`` → the weighted in-degree ``matrix('weight').sum(axis=1)`` (row sum = incoming, the TVB/Koller convention, ``koller2024_networks.instrength_normalize``). Raises if a referenced vector cannot be built, or if it differs from trial to trial on a network realised per trial (:func:`tvbo.data.param_io.refuse_per_trial_read`), where one embedded vector would hold trial 0's in every trial.
    """
    from tvbo.data import param_io

    net = get_attr(experiment, "network", None)
    arrays: dict[str, list] = {}

    def _resolve(measure: str):
        return None if net is None else param_io.resolve_network_node(net, measure)

    def add(val: Any) -> None:
        name = val if isinstance(val, str) else get_attr(val, "name", None)
        lab = node_label(name)
        if not lab or lab in arrays:
            return
        param_io.refuse_per_trial_read(net, lab, "An observation")
        vec = _resolve(lab)
        if vec is None:
            raise ValueError(
                f"An observation references network.{lab} but it cannot be built from the network: "
                f"'positions' needs node positions, 'instrength' needs Network.matrix('weight'), and a "
                f"named per-node attribute needs either that node parameter or a nodes/{lab} dataset in the companion file."
            )
        arrays[lab] = vec.tolist()

    for ref in _network_const_refs(experiment, observer_params=True):
        add(ref)
    return arrays


def used_const(ref: Any) -> str:
    """Module-constant identifier holding the array a pipeline argument's ``used:`` reference *ref* reads: its ``output`` and a digest of the whole reference, so arguments that read one array share a constant and arguments that read two never do."""
    import json
    import zlib

    output = re.sub(r"\W", "_", str(get_attr(ref, "output")))
    digest = zlib.crc32(json.dumps(ref.model_dump(mode="json", exclude_none=True), sort_keys=True).encode())
    return f"_used_{output}_{digest:08x}"


def collect_used_argument_arrays(experiment: Any) -> dict[str, list]:
    """Embed the arrays pipeline-step arguments read through ``used:`` as ``{constant: nested list}``, keyed by :func:`used_const`.

    Each reference is resolved when the code is generated, through :func:`tvbo.data.dataref.resolve_dataref` with what the experiment's references resolve against, and the script carries the array as a module constant, as it carries a connectome matrix, so neither a run nor a kit's frozen script reads the network file or the database. A reference to another run's or an analysis's output, a cohort or a file has been read into the argument's ``value`` before the code is generated (:meth:`SimulationExperiment.arguments_bound`), so what reaches here names a network's array: its ``iri`` names a network, or it names no WHERE and its ``output`` is ``network.<name>``, this experiment's own network (:func:`tvbo.data.dataref.network_reference_array`). Any other local reference names an output of this run and raises, naming the observation, the step and the argument.
    """
    import numpy as np

    from tvbo.data import dataref

    context = experiment._reference_context() if hasattr(experiment, "_reference_context") else {}
    arrays: dict[str, list] = {}
    for obs_name, obs in keyed_items(get_attr(experiment, "observations", None), "observations"):
        for index, step in enumerate(as_list(get_attr(obs, "pipeline", None))):
            for arg_name, arg in keyed_items(get_attr(step, "arguments", None), "arguments"):
                ref = get_attr(arg, "used")
                if ref is None or used_const(ref) in arrays:
                    continue
                where = f"Observation {obs_name!r}, pipeline step {pipeline_step_name(step, index)!r}: argument {arg_name!r}"
                values = dataref.network_reference_array(ref, get_attr(experiment, "network", None), where, **context)
                if values is None:
                    raise ValueError(
                        f"{where} reads data with `used:` that is not a network's array. A reference that names no experiment, analysis, cohort or `iri` is an output of this run, which a pipeline argument binds with `value: <observation>`, unless its `output` is `network.<name>`, an array of this experiment's own network."
                    )
                arrays[used_const(ref)] = np.asarray(values.values).tolist()
    return arrays
