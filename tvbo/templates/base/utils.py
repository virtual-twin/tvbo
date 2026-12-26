"""Utilities for base templates.

Extracts Python logic from Mako templates for cleaner, testable code.
"""

import keyword
import math
import re
from typing import Any

from tvbo.utils import as_list, keyed_items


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


def docstring_text(text) -> str:
    r"""``text`` written so that, between the triple double quotes of a generated Python string, the string's value is ``text`` itself.

    Recipe prose carries LaTeX, and Python reads its backslashes as escape sequences: ``\sin`` is an invalid one that warns on every parse, while ``\tau``, ``\rho``, ``\nabla``, ``\bar`` and ``\frac`` are valid ones that silently become a tab, a carriage return, a newline, a backspace and a form feed. Doubling each backslash keeps the text as written, and escaping each double quote keeps one inside the text, or at its end, from closing the string.
    """
    return str(text).replace("\\", "\\\\").replace('"', '\\"')


def julia_string_text(text) -> str:
    r"""``text`` written so that, between the double quotes of a generated Julia string, the string's value is ``text`` itself: a backslash doubled, a double quote escaped so it cannot end the string, and a dollar sign escaped so Julia does not interpolate what follows it, as it would in ``$mV/ms$``."""
    return str(text or "").replace("\\", "\\\\").replace('"', '\\"').replace("$", "\\$")


def is_local_coupling(name, coupling_input=None):
    """Whether a coupling input is driven by the node's own neighbourhood.

    Local by declaration (``local: true``) or by the one reserved name, ``local_coupling``. Both clauses carry weight: not every curated model that names ``local_coupling`` also flags it, and a flagged input may be named anything.

    The one definition, because the coupling function returns a row per *global* input only. A backend that counts a local term among them indexes past the end of that array, and JAX clamps an out-of-range index rather than raising — so the local term would silently take a global term's value instead of failing.
    """
    return getattr(coupling_input, "local", False) or name == "local_coupling"


def get_coupling_terms(model):
    """*model*'s coupling inputs, split by where each one is driven from.

    The local names are returned rather than a flag, because the emitters bind them: a backend that asked only *whether* there is a local term could bind nothing but the reserved spelling, leaving an input flagged ``local: true`` under any other name unbound in the generated dfun. An empty list is falsy, so a caller that only needs the question still reads it as one.

    Returns:
        tuple: (all_terms, global_terms, local_terms)
    """
    inputs = getattr(model, "coupling_inputs", None) or {}
    all_terms = list(inputs)
    local_terms = [t for t in all_terms if is_local_coupling(t, inputs[t])]
    return all_terms, [t for t in all_terms if t not in local_terms], local_terms


def gathered_states(model, coupling=None):
    """Names of the state variables transmitted to connected nodes, in gather order.

    The coupling's ``incoming_states`` is the authority: the schema defines ``coupling_variable`` as the model's default, "used when omitted", and says the coupling "may override this via its incoming_states attribute". JansenRit1995 is the case that needs the override — it marks only ``y4`` a coupling variable, yet the inter-column coupling transmits the PSP difference ``y1 - y2``.

    The delay history, the ``x_j`` gather and the history write-back must all agree on this one order, so all three read it from here. Disagreeing would not raise: a delayed source would silently be read from another state's row.

    Args:
        model: The :class:`~tvbo.classes.dynamics.Dynamics` declaring the states, or ``None`` for a coupling rendered on its own, whose ``incoming_states`` are then taken as declared.
        coupling: The coupling whose ``incoming_states`` overrides the default, or ``None`` to use the model's ``coupling_variable`` states.

    Returns:
        list[str]: State-variable names, ordered as the gathered rows are.
    """
    declared = as_list(getattr(coupling, "incoming_states", None))
    declared = list(dict.fromkeys(s if isinstance(s, str) else getattr(s, "name", str(s)) for s in declared))
    if model is None:
        return declared
    names = list(model.state_variables.keys())
    declared = [s for s in declared if s in names]
    if declared:
        return declared
    return [n for n, sv in model.state_variables.items() if sv.coupling_variable]


def transmitted_states(model, coupling) -> list[str]:
    """The states a node of *model* sends over a connection of *coupling*, in the order ``x_j[k]`` counts them: its `gathered_states`, and all its states where it marks none."""
    return gathered_states(model, coupling) or list(model.state_variables or {})


def gathered_state_indices(model, coupling=None):
    """Positions in ``model.state_variables`` of :func:`gathered_states`, same order."""
    order = list(model.state_variables.keys())
    return [order.index(name) for name in gathered_states(model, coupling)]


def referenced(names, *expressions):
    """The subset of *names* that any of *expressions* refers to, order preserved.

    Used to unpack only what a generated function body reads. A coupling's ``post()`` and ``pre()`` share one parameter list but each uses part of it, so unpacking the whole list leaves the rest dead — ``post()`` returning ``G * gx`` was still binding ``cmax``, ``cmin``, ``midpoint`` and ``r``.

    Matching is on word boundaries, so ``r`` is not found inside ``r_max``.

    Args:
        names: Candidate names, in the order they should be emitted.
        *expressions: Expression sources to search; ``None`` entries are skipped.
    """
    import re

    text = "\n".join(str(e) for e in expressions if e is not None)
    return [n for n in names if re.search(rf"\b{re.escape(str(n))}\b", text)]


def time_series_inputs(candidates, body, where="a pipeline step"):
    """Which of *candidates* the function *body* reads as its incoming samples.

    A pipeline function names the samples either ``X`` (the generator's own convention) or by an argument the spec declared without a default — ``data`` in a body written as ``jnp.mean(data[...])``. Both must resolve to ``ts.data``; binding only ``X`` left the spec's name pointing at an unfilled positional parameter, so calling the function raised :class:`TypeError`.

    One name stands for the samples. A body that reads two of the candidates reads an argument nothing supplies, ``spatial_mean`` in ``spatial_mean @ X``, and binding that to the samples as well would compute ``X @ X``, so it is refused by name under *where*.
    """
    inputs = referenced(list(dict.fromkeys(candidates)), body)
    if len(inputs) > 1:
        raise ValueError(
            f"{where}: {inputs} would all be bound to the incoming samples. One name stands for them, `X` or the one "
            "argument declared without a value; give each of the others a `value`."
        )
    return inputs


def retime(body, inputs):
    r"""Rewrite *body* to read the time axis, substituting ``t_<name>`` for each input.

    ``apply_on_dimension: time`` applies the same expression to the time vector, so the sample symbols swap for their time counterparts.

    An attribute of the same name is left alone. ``\\b`` matches immediately after a dot, so a plain word-boundary substitution rewrote ``ts.data`` into ``ts.t_data`` and the generated function raised ``AttributeError`` on the TimeSeries. The lookbehind requires the name to start a reference, not continue one.
    """
    import re

    out = body
    for name in inputs:
        out = re.sub(rf"(?<![\w.]){re.escape(name)}\b", f"t_{name}", out)
    return out


def get_source_code(func):
    """Backend-ready source text a function supplies directly, or ``None``.

    A ``Function`` states its body either as an ``equation`` (symbolic, printed per backend) or as ``source_code`` (already written in the target language). A generator that reads only the first emits nothing for the second — which is how the JAX observation for ``kuramoto_order`` came out as ``data = 0.0``.
    """
    if getattr(func, "source_code", None):
        return func.source_code
    equation = getattr(func, "equation", None)
    if equation is not None and getattr(equation, "pycode", None):
        return equation.pycode
    return None


def array_literal(value, module: str) -> str | None:
    """The source of *value* as an array of *module* (``jnp``, ``np``) where it is a list or tuple of numbers, nested or not, since code that computes on it as an array needs one; ``None`` for anything else, a list of labels, which no numeric array holds, included, and for a format with no array module."""

    def numeric(items):
        return all(numeric(item) if isinstance(item, (list, tuple)) else isinstance(item, (int, float)) for item in items)

    if not module or not isinstance(value, (list, tuple)) or not numeric(value):
        return None
    return f"{module}.array({list(value)!r})"


def renders_equation(func) -> bool:
    """Whether *func*'s body is printed from its ``equation``, which computes on its arguments as arrays: it has one, and no code of its own (:func:`get_source_code`), time range or callable."""
    equation = getattr(func, "equation", None)
    return (
        bool(getattr(equation, "rhs", equation))
        and get_source_code(func) is None
        and not getattr(func, "time_range", None)
        and getattr(func, "callable", None) is None
    )


def model_reads(model, within=None):
    """Every symbol a generated dfun body will read, by name.

    Taken from the free symbols of the model's symbolic form, which is what makes it an answer rather than a guess: whether an expression refers to a quantity is a property of the expression, and only the expression can be asked. Searching printed source for the name instead finds it in a substring, in a comment, in a function's name — the compare-by-spelling mistake the symbolic layer exists to remove.

    All four groups come in one pass, which the caller needs: a parameter can reach the derivatives through a derived parameter (``C1 = C``), a derived variable, or a function body — ``Sigm`` reads ``e0``, ``r`` and ``v0`` and nothing else does — and a conditional equation holds its branches in ``conditionals`` with an empty ``rhs``, so a scan of the stored right-hand sides sees nothing at all.

    *within* narrows the scan to the named quantities' own equations and the model functions they call — what a backend asks when it emits one collection on its own, as the derived-parameter unpack does.
    """
    equations = model.get_equations() or {}
    if within is not None:
        scanned = {*within, *(function.name for function in called_functions(model, within))}
        equations = {name: equation for name, equation in equations.items() if name in scanned}
    return {str(symbol) for equation in equations.values() for symbol in equation.rhs.free_symbols}


def called_functions(model, within):
    """The model functions the named quantities call, directly or through another function, in declared order.

    A backend that computes one collection in a scope of its own, as TVB and JAX compute the derived parameters, defines these functions there ahead of the collection. A function the symbolic form holds no equation for, one without arguments or with code of its own, is called but followed no further.
    """
    from sympy.core.function import AppliedUndef

    equations = model.get_equations() or {}
    functions = model.functions or {}
    pending, called = [name for name in within if name in equations], set()
    while pending:
        for call in equations[pending.pop()].rhs.atoms(AppliedUndef):
            name = call.func.__name__
            if name in functions and name not in called:
                called.add(name)
                if name in equations:
                    pending.append(name)
    return [function for name, function in functions.items() if name in called]


def referenced_parameters(model, names=None, within=None):
    """Which of *names* the model's equations read, in the order given.

    Emitting an unpack for the rest leaves dead bindings; emitting one for too few leaves the body naming something nothing binds. `TentMap` reads `mu` twice from inside a conditional branch, so it is exactly the case a scan of the stored ``rhs`` gets wrong.

    *names* defaults to the model's own parameters. A caller that has already put them in the order it emits — the tvboptim dfun sorts trained parameters ahead of the rest — passes that order in and gets the same order back, minus what nothing reads.

    *within* scopes the question to one collection: a backend emitting only the derived-parameter block unpacks what those expressions read and nothing more — ``ReducedSetHindmarshRose`` derives twelve of them from ``a``, ``b``, ``sigma`` and friends, so dropping the unpack breaks the model and widening it leaves dead bindings.
    """
    reading = model_reads(model, within)
    return [name for name in (model.parameters if names is None else names) if str(name) in reading]


def parse_list_elements(rhs_str: str) -> list[str]:
    """Split a ``[a, b, c]`` list-literal string into top-level element strings, respecting nested brackets/parens (so ``[f(x, y), g(z)]`` yields two elements)."""
    inner = rhs_str[1:-1]  # strip [ ]
    elements: list[str] = []
    depth = 0
    current: list[str] = []
    for c in inner:
        if c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
        elif c == "," and depth == 0:
            elements.append("".join(current).strip())
            current = []
            continue
        current.append(c)
    if current:
        elements.append("".join(current).strip())
    return elements


def coupling_bindings(model, coupling):
    r"""Resolve which names a coupling's ``pre``/``post`` bodies must bind, and to what.

    A coupling expression may name a source state three ways, and they are distinct references, not spellings of one:

    ``u``
        the bare name — the gathered source row, ``x_j[k]``;
    ``u_j``
        the same row written explicitly, used when the target's value also appears;
    ``u_i``
        the *target* node's own current value, ``current_state[i]``.

    A difference coupling (``u_j - u_i``) needs the last two together, which is why the bare name cannot stand in for either. Word-boundary matching keeps the three apart: ``\\bu\\b`` does not match the ``u`` inside ``u_j``, so a pre-expression written only in subscripts binds no unread bare name. This mirrors ``state_aliases_j`` / ``state_aliases_i`` in :func:`tvbo.templates.tvboptim.utils.resolve_coupling_spec`.

    Args:
        model: The dynamics declaring the state variables, or ``None`` for a coupling rendered on its own, whose declared incoming and local states stand for them.
        coupling: The coupling whose expressions are being emitted; its ``incoming_states`` and ``local_states`` declare the source and target-local state names.

    Returns:
        dict: ``cvar_names`` (gather order, which is the order ``x_j`` holds its rows in, not ``vec_states`` order), ``cvar_index``, ``sv_index``, ``vec_states`` (the declared incoming then local names, as ``resolve_coupling_spec`` resolves them), ``bare`` (states read by bare name), ``pre_j``/``pre_i``/``post_i`` (alias, index) pairs, ``pre_rhs``, ``needs_x_i``/``needs_x_j`` (whether ``pre`` reads the target's own rows or the gathered ones), ``is_list_expr`` (whether ``pre`` is a list of components) and ``gx_indices`` (one per component of a multi-component ``pre``, which reduces to one ``gx_k`` each for ``post`` to address; empty for a single one).

    Raises:
        ValueError: a local state the model does not declare, or a source state that is read but never transmitted — both of which would emit an unbound name.
    """
    incoming = as_list(getattr(coupling, "incoming_states", None))
    local = as_list(getattr(coupling, "local_states", None))
    states = list(model.state_variables.keys()) if model is not None else list(dict.fromkeys(incoming + local))
    sv_index = {name: i for i, name in enumerate(states)}
    cvar_names = gathered_states(model, coupling)
    cvar_index = {name: i for i, name in enumerate(cvar_names)}
    vec_states = list(dict.fromkeys(incoming + local))

    unknown = [s for s in local if s not in sv_index]
    if unknown:
        raise ValueError(
            f"coupling `local_states` names {unknown}, which the model does not declare as "
            f"state variables ({states}); a local state is the target node's own state, so "
            "it must be one of them."
        )

    pre_rhs = str(coupling.pre_expression.rhs) if coupling.pre_expression else ""
    post_rhs = str(coupling.post_expression.rhs) if coupling.post_expression else ""
    read_bare = referenced(vec_states, pre_rhs)

    ungathered = [s for s in read_bare if s not in cvar_index and s not in local]
    if ungathered:
        raise ValueError(
            f"coupling `pre_expression` reads {ungathered} as a source state, but only "
            f"{cvar_names} are transmitted, so there is no gathered row for them. List them "
            "in the coupling's `incoming_states` (or mark them `coupling_variable: true` on "
            f"the model), or read the target's own value as {[s + '_i' for s in ungathered]}."
        )

    is_list_expr = pre_rhs.strip().startswith("[") and pre_rhs.strip().endswith("]")
    n_pre = len(parse_list_elements(pre_rhs.strip())) if is_list_expr else 1
    return {
        "cvar_names": cvar_names,
        "cvar_index": cvar_index,
        "sv_index": sv_index,
        "vec_states": vec_states,
        "bare": [s for s in read_bare if s in cvar_index],
        "pre_j": [(f"{s}_j", cvar_index[s]) for s in vec_states if f"{s}_j" in pre_rhs and s in cvar_index],
        "pre_i": [(f"{s}_i", sv_index[s]) for s in vec_states if f"{s}_i" in pre_rhs and s in sv_index],
        "post_i": [(f"{s}_i", sv_index[s]) for s in vec_states if f"{s}_i" in post_rhs and s in sv_index],
        "pre_rhs": pre_rhs,
        "needs_x_i": "x_i" in pre_rhs,
        "needs_x_j": "x_j" in pre_rhs or any(str(name) in pre_rhs for name in vec_states),
        "is_list_expr": is_list_expr,
        "gx_indices": list(range(n_pre)) if n_pre > 1 else [],
    }


def get_func_name(model, override=None, fallback="dfun"):
    """The identifier generated code binds *model* to.

    A function for the dfun backends and a class for TVB and tvboptim, but one name either way, so the name a template emits and the name [`Dynamics.execute`](#tvbo.behaviour.dynamics_runtime.DynamicsRuntime.execute) looks up in the executed namespace cannot drift apart.

    Sanitizing is [`safe_name`](#tvbo.templates.base.utils.safe_name)'s per-character rule rather than deletion of the two separators that happen to be common: a model named after a paper carries whatever its author wrote, and deleting separators collides (``AB-C`` and ``A-BC`` both become ``ABC``) where substituting them does not.
    """
    return override or safe_name(getattr(model, "name", None), fallback)


def get_func_args(f):
    """Extract argument names from a function object.

    Handles both dict-like (f.arguments.values()) and list-like arguments.
    """
    args = f.arguments
    if hasattr(args, "values"):
        return [arg.name if hasattr(arg, "name") else str(arg) for arg in args.values()]
    return [arg.name if hasattr(arg, "name") else str(arg) for arg in args]


def np_module(fmt):
    """Get numpy module name for format."""
    return "jnp" if fmt == "jax" else "np"


# Special functions that require scipy.special (numpy) or jax.scipy.special (jax)
SCIPY_SPECIAL_FUNCTIONS = {"erfc", "erf", "gamma", "gammaln", "bessel", "beta"}


def needs_scipy_special(model, fmt):
    """Whether the emitted body will contain a ``scipy.special`` / ``jsp.special`` call.

    Unlike :func:`model_reads`, this is a question about the *printer's* output rather than about the expression: which sympy function lands on ``scipy.special.erfc`` is the printer's dispatch to decide, so the only honest answer comes from rendering.

    Every group the body will contain is searched. Checking the state and derived equations alone missed `ZerlautAdaptationSecondOrder`, which calls `erfc` only from inside a model function, and emitted a module that used `scipy` without importing it.
    """
    token = "scipy.special" if fmt in ("numpy", "scipy") else "jsp.special"
    return any(
        token in model.render_equation(element, format=fmt)
        for group in ("state_variables", "derived_variables", "derived_parameters", "functions")
        for element in (getattr(model, group, None) or {}).values()
    )


# ── Distribution utilities, reusable across every backend ──
def samples_over_time(dist) -> bool:
    """True when *dist* is resampled at every integration step (``axis: time``), which makes its parameter a stochastic input; every other declared distribution is sampled over space, once per run or once per trial (`samples_per_trial`)."""
    return "time" in str(getattr(dist, "axis", None) or "space")


def samples_per_trial(dist) -> bool:
    """True when *dist* is sampled over space once for each trial of an ``n_trials`` ensemble (``axis: trial``) rather than once per run."""
    return "trial" in str(getattr(dist, "axis", None) or "space")


_DISTRIBUTION_FAMILIES = {
    "uniform": "uniform",
    "gaussian": "normal",
    "normal": "normal",
    "truncated_normal": "truncated_normal",
    "truncatednormal": "truncated_normal",
}


def distribution_family(name: Any) -> str | None:
    """The family a declared distribution name draws from (``uniform``, ``normal`` or ``truncated_normal``), or None for a name no emitted draw implements."""
    return _DISTRIBUTION_FAMILIES.get(str(name).lower())


def resolve_distribution(
    dist: Any, random_seed: int, *, fallback_domain: Any = None, bounds: tuple[float | None, float | None] = (0.0, 1.0)
) -> dict[str, Any]:
    """What a declared `Distribution` says to draw, with the seed that keys the draw.

    The one reading of a distribution every emitted draw shares: ``dist`` is the declared name in lower case, ``lo`` and ``hi`` the bounds of its domain (*fallback_domain* where it declares none, then *bounds*), ``mean`` and ``std`` its explicit ``mean``/``mu`` and ``std``/``sigma``/``sd`` parameters or None, ``own_seed`` whether it declares a seed, and ``seed`` that seed, which overrides *random_seed*, the run's.
    """
    domain = getattr(dist, "domain", None) or fallback_domain
    moments: dict[str, float | None] = {"mean": None, "std": None}
    for key, parameter in keyed_items(getattr(dist, "parameters", None), "parameters"):
        value = getattr(parameter, "value", None)
        name = str(getattr(parameter, "name", None) or key)
        if value is not None and name in ("mean", "mu"):
            moments["mean"] = float(value)
        elif value is not None and name in ("std", "sigma", "sd"):
            moments["std"] = float(value)
    own_seed = getattr(dist, "seed", None)
    return {
        "dist": str(getattr(dist, "name", "Uniform")).lower(),
        "lo": float(domain.lo) if domain is not None and domain.lo is not None else bounds[0],
        "hi": float(domain.hi) if domain is not None and domain.hi is not None else bounds[1],
        **moments,
        "own_seed": own_seed is not None,
        "seed": int(own_seed) if own_seed is not None else random_seed,
    }


_NUMBER = re.compile(r"[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?")


def argument_literal(value: Any) -> Any:
    """The declared *value* of a function's argument as it is written into Python: text that states a number as it stands, any other text quoted, and what is no text unchanged."""
    if not isinstance(value, str) or _NUMBER.fullmatch(value):
        return value
    return repr(value)


def initial_state_distribution(sv: Any, random_seed: int) -> dict[str, Any]:
    """How a state variable's declared `distribution` draws its initial state, the one definition read by every backend that draws an initial state.

    The bounds are the distribution's own `domain`, else the state variable's, else (-1, 1) (`resolve_distribution`). A normal (`distribution_family`) is centred between them with a spread of a quarter of their width, ``{"family": "normal", "loc", "scale"}``; a uniform draws between them, ``{"family": "uniform", "lo", "hi"}``. ``seed`` is the seed `resolve_distribution` keys the draw with, the distribution's own or *random_seed*, the run's, and ``own_seed`` says which of the two it is.

    Raises:
        ValueError: Naming the variable, where the declaration says something this draw would not do: a family other than uniform or normal, a `mean` or `std` the bounds stand in for, or bounds that are not finite or not in order, from which a draw would be infinite or empty.
    """
    spec = resolve_distribution(sv.distribution, random_seed, fallback_domain=getattr(sv, "domain", None), bounds=(-1.0, 1.0))
    family = distribution_family(spec["dist"])
    if family not in ("uniform", "normal"):
        raise ValueError(
            f"{sv.name}: an initial-state distribution draws uniform or normal; `{sv.distribution.name}` is not drawn here."
        )
    if spec["mean"] is not None or spec["std"] is not None:
        raise ValueError(
            f"{sv.name}: an initial-state distribution draws from its bounds; `mean`/`std` are not read here; declare `domain`."
        )
    lo, hi = spec["lo"], spec["hi"]
    if not (math.isfinite(lo) and math.isfinite(hi) and lo <= hi):
        raise ValueError(
            f"{sv.name}: its distribution draws the initial state between {lo} and {hi}, from "
            f"{'its own domain' if getattr(sv.distribution, 'domain', None) else 'the state variable domain'}, which is not a finite interval in order. "
            "Declare `distribution.domain` with finite bounds, lo not above hi."
        )
    seeds = {"seed": spec["seed"], "own_seed": spec["own_seed"]}
    if family == "normal":
        return {"family": "normal", "loc": (lo + hi) / 2, "scale": (hi - lo) / 4.0, **seeds}
    return {"family": "uniform", "lo": lo, "hi": hi, **seeds}


def collect_sv_distributions(model):
    """Every state variable that declares a distribution, from which `initial_state_distribution` draws its initial state, whether or not the distribution has a `domain` of its own.

    Returns list of (index, StateVariable, Distribution).
    """
    result = []
    for i, sv in enumerate(model.state_variables.values()):
        d = getattr(sv, "distribution", None)
        if d:
            result.append((i, sv, d))
    return result


def collect_param_distributions(model):
    """Collect parameters that have a distribution for heterogeneous sampling.

    Returns list of (param_name, Parameter, Distribution).
    """
    result = []
    for p_name, p in (model.parameters or {}).items():
        d = getattr(p, "distribution", None)
        if d and getattr(d, "domain", None):
            result.append((p_name, p, d))
    return result


def has_distributions(model):
    """Check if model has any distributions (SV or parameter)."""
    return bool(collect_sv_distributions(model) or collect_param_distributions(model))


def get_distribution_seed(model, default=0):
    """Find the first explicit distribution `seed`, or *default* (the experiment-global seed).

    Mirrors the seed-resolution rule: a distribution's own `seed` wins; absent one, the caller passes ``execution.random_seed`` (default 0) so the draw inherits the experiment-global seed.
    """
    for _, _, d in collect_sv_distributions(model) + collect_param_distributions(model):
        s = getattr(d, "seed", None)
        if s is not None:
            return int(s)
    return default


def sample_expression(dist):
    """Julia drawing one value of a per-node parameter uniform on its *dist*'s `domain` from the NetworkDynamics.jl module's `rng`, the one parameter draw that backend makes: another family is refused (`refuse_undrawn_starts`), and so is a draw over time (`refuse_draws_over_time`)."""
    lo, hi = dist.domain.lo, dist.domain.hi
    return f"{lo} .+ ({hi} - {lo}) .* rand(rng)"
