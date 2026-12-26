"""What a declared value, range or state means to whatever computes with it."""

import math
from typing import Any

import numpy as np

from tvbo.specify.records import as_list, keyed_items, normalize_params, slot_of, value_of


def to_numeric(value):
    """*value*, a string that spells a number as the int or the float it spells."""
    if not isinstance(value, str):
        return value
    try:
        return float(value) if "." in value else int(value)
    except ValueError:
        return value


def iter_parameter_values(parameters):
    """``(name, value)`` for each of *parameters*, a keyed collection in either spelling, that has a value, numbers written as text as numbers."""
    for key, parameter in keyed_items(parameters, "parameters"):
        name, value = slot_of(parameter, "name", key), value_of(parameter)
        if name is not None and value is not None:
            yield str(name), to_numeric(value)


def parameter_value(parameters, name: str, default=None):
    """The value of the parameter *name* of *parameters*, *default* where they hold none."""
    return next((value for held, value in iter_parameter_values(parameters) if held == name), default)


def domain_enforcement(domain) -> str:
    """Normalise a state-variable domain's enforcement mode to a plain string.

    Returns one of ``'none'`` (default — descriptive metadata only), ``'clamp'`` (hard-clip to [lo, hi]) or ``'wrap'`` (periodic). Accepts a Range/domain object (reads its ``enforce`` slot), a bare ``DomainEnforcement`` value, or ``None``. Normalises across both generated representations of the enum — the pydantic ``(str, Enum)`` (compare via ``.value``) and the gen-python permissible value (compare via ``str()``) — so callers can simply test ``domain_enforcement(sv.domain) == 'clamp'``.
    """
    enf = getattr(domain, "enforce", domain)
    if enf is None:
        return "none"
    val = getattr(enf, "value", None)
    if isinstance(val, str):
        return val
    return str(enf).rsplit(".", 1)[-1]


def range_point_count(domain) -> int:
    """How many points a swept `Range` spans: its declared `n`, else the points `step` lays from `lo` to `hi` inclusive, else 50.

    The one count every reader of an exploration axis uses, so the generated grid and the run options that count its cells (`--limit`, `--shard`, a workflow kit's fan-out) never disagree on a domain that declares neither `n` nor `step`.
    """
    if getattr(domain, "n", None):
        return int(domain.n)
    step, lo, hi = getattr(domain, "step", None), getattr(domain, "lo", None), getattr(domain, "hi", None)
    if step and lo is not None and hi is not None:
        return int(round((float(hi) - float(lo)) / float(step))) + 1
    return 50


def initial_value(sv, default=0.1) -> float:
    """The initial value a state variable declares, else *default*.

    ``StateVariable.initial_value`` has no schema default: undeclared is ``None`` and means "the spec did not say", which is what makes the fallback the caller's to name.
    A model state starts at the generic 0.1; an observation reduction's accumulator starts at its reduction identity ``0.0``, which is a different question and so is passed explicitly.

    The slot used to carry ``ifabsent: float(0.1)``, which materialised 0.1 for every state variable. That made "undeclared" unrepresentable — every consumer's own ``is None`` fallback was unreachable, and a reduction observer could not distinguish a declared 0.1 from a spec that said nothing.
    """
    v = getattr(sv, "initial_value", None)
    return float(v) if v is not None else float(default)


def parameter_number(value):
    """A parameter's declared value as plain numbers, uniform sequences collapsed.

    ``Parameter.value`` is scalar for most models, one entry per mode for a multi-mode one, and a matrix for a mode-coupled one (``ReducedSetHindmarshRose``'s ``A_ik``), so it nests to arbitrary depth. A sequence whose entries are all equal collapses to the scalar it means; anything else keeps its shape, because reducing a genuinely heterogeneous value to its first entry would silently change the model.

    Backends that can only emit scalars use this to decide, rather than each deciding differently — or, as the PyRates emitter did, calling ``float()`` and raising.
    """
    if isinstance(value, (list, tuple)):
        items = [parameter_number(v) for v in value]
        return items[0] if items and all(i == items[0] for i in items) else items
    return float(value)


def parameters_acted_on(experiment, dynamics) -> dict[str, str]:
    """What in *experiment* acts on each parameter of *dynamics*, as ``{name: "fitted by …; tuned by …; continued by …; held by …; swept by …"}`` in the dynamics' order.

    The optimizations whose stages fit a parameter, the algorithms whose update rules tune it, the continuations that vary it (`free_parameters`) or hold it (`held_parameters`) and the explorations whose ``space`` sweeps it are named by their keys, each kind only when one acts. A reference reaches *dynamics* when it is bare or its owner is the dynamics' name or ``dynamics``.
    """
    references = []
    for key, optimization in keyed_items(getattr(experiment, "optimizations", None), "optimizations"):
        for stage in [optimization, *as_list(getattr(optimization, "stages", None))]:
            references += [
                ("fitted", key, getattr(entry, "parameter", None) or entry)
                for entry in as_list(getattr(stage, "free_parameters", None))
            ]
    for key, algorithm in keyed_items(getattr(experiment, "algorithms", None), "algorithms"):
        references += [("tuned", key, rule.target_parameter) for rule in as_list(getattr(algorithm, "update_rules", None))]
    for key, continuation in keyed_items(getattr(experiment, "continuations", None), "continuations"):
        references += [
            ("continued", key, parameter)
            for _, parameter in keyed_items(getattr(continuation, "free_parameters", None), "free_parameters")
        ]
        references += [("held", key, held.parameter) for held in as_list(getattr(continuation, "held_parameters", None))]
    for key, exploration in keyed_items(getattr(experiment, "explorations", None), "explorations"):
        references += [
            ("swept", key, getattr(axis, "parameter", None) or axis_key)
            for axis_key, axis in keyed_items(getattr(exploration, "space", None), "space")
        ]
    parameters = normalize_params(getattr(dynamics, "parameters", None))
    owners = {"", "dynamics", str(getattr(dynamics, "name", None))}
    acts = {name: {"fitted": [], "tuned": [], "continued": [], "held": [], "swept": []} for name in parameters}
    for kind, key, reference in references:
        owner, _, name = str(reference if isinstance(reference, str) else getattr(reference, "name", "")).rpartition(".")
        if name in acts and owner.rpartition(".")[2] in owners and str(key) not in acts[name][kind]:
            acts[name][kind].append(str(key))
    return {
        name: "; ".join(f"{kind} by {', '.join(keys)}" for kind, keys in kinds.items() if keys)
        for name, kinds in acts.items()
        if any(kinds.values())
    }


def is_array_valued(value) -> bool:
    """Return True if a parameter value is an array constant rather than a scalar.

    Array-valued parameters (e.g. mode-coupling matrices, Gaussian-quadrature vectors) are stored as nested lists/tuples in YAML or as ``np.ndarray`` when set programmatically. Scalar-only call sites (``float(p.value)`` substitution, sympy ``subs``) must skip them. Single source of truth so list/tuple *and* ndarray are treated consistently everywhere.
    """
    return isinstance(value, (list, tuple, np.ndarray))


def run_seed(experiment) -> int:
    """The seed *experiment* runs on: its `execution.random_seed`, 0 where it declares none. A distribution with its own `seed` overrides it (`resolve_distribution`)."""
    return int(stated_seed(experiment) or 0)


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

    from tvbo.specify.elaboration.values import domain_enforcement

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


def stated_seed(experiment) -> int | None:
    """The ``random_seed`` the ``execution`` of *experiment* states, each written as a mapping or built as a record; ``None`` when it states none."""
    return slot_of(slot_of(experiment, "execution"), "random_seed")
