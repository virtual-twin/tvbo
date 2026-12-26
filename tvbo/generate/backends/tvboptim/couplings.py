"""The couplings of a network as tvboptim takes them, and the inputs of the model each fills."""

import re
from typing import Any

from tvbo.generate.backends.tvboptim.literals import _shape_ndim, get_param_info
from tvbo.specify.elaboration.coupling import bind, is_list_expression, parse_list_elements, wiring
from tvbo.specify.elaboration.outputs import get_mode_layout
from tvbo.specify.equations.expression import referenced


def resolve_coupling_spec(coupling, coupling_key, model, n_modes=1, rows_read=1) -> dict[str, Any]:
    """Resolve every derived field a tvboptim coupling class needs from a Coupling.

    Keeps the cfun mako template emission-only (resolution lives here, per the resolve-in-Python-not-mako convention). *rows_read* is how many rows of the coupling's output the model's inputs read (`coupling_rows_read`); where they read more than one, ``pre()`` returns its every row, one per gathered state. Covers: output dimension, incoming/local states (explicit, else `tvbo.specify.elaboration.coupling.transmitted_states`), the mode fold (a multi-mode cvar → its per-node mode slots, one output per mode), pre-expression term parsing (list decomposition + n_pre), vectorized-vs-per-edge selection, class/base names, the differentiable- delay kwarg, state-subscript aliases (``{state}_j``/``_i``) and post-recombination symbols, plus the symbol list for the JAX expression printer. Expression rendering (``jaxcode``) stays in the template.
    """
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

    binding = bind(model, coupling)
    n_output = len(binding.outputs) or 1
    declared_incoming = incoming_states
    incoming_states = list(binding.gathered) or incoming_states
    reads_target = binding.reads_x_i or binding.target or binding.post_reads_x_i or binding.post_target
    if reads_target and not local_states:
        local_states = list(binding.x_i_states)

    # Mode fold (number_of_modes>1): a coupling reading multi-mode states emits one coupled output per mode of each state the inputs read; resolve each to its n_modes per-node slots.
    mode_coupling = bool(n_modes > 1 and incoming_states and not local_states)
    per_row = bool(rows_read > 1 and n_output == 1 and not mode_coupling)
    if mode_coupling:
        incoming_states = [f"{state}__mode{m}" for state in incoming_states[:rows_read] for m in range(n_modes)]
        n_output = len(incoming_states)

    _pre_rhs0 = str(pre_expr.rhs).strip() if pre_expr else ""
    pre_is_list = binding.is_list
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
        and (vec_identity_sentinel or (local_states and not declared_incoming))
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

    # Target-state aliases (theta_i) referenced in post_expression, and the rows of local_states the placeholder x_i stands for there.
    post_aliases_i = []
    post_x_i_rows = []
    post_is_list = False
    if post_expr:
        _post_rhs_str = str(post_expr.rhs).strip()
        post_is_list = is_list_expression(_post_rhs_str)
        _post_state_list = vec_states if vectorized else local_states
        post_aliases_i = [(f"{s}_i", _post_state_list.index(s)) for s in binding.post_target if s in _post_state_list]
        if binding.post_reads_x_i:
            post_x_i_rows = [_post_state_list.index(s) for s in binding.x_i_states]

    # Source/target subscript aliases ({state}_j / {state}_i) in the pre-expression, as `bind` reads them.
    state_aliases_j = [(f"{s}_j", incoming_states.index(s)) for s in binding.source if s in incoming_states]
    state_aliases_i = [(f"{s}_i", local_states.index(s)) for s in binding.target if s in local_states]
    # States the per-edge pre() reads by bare name, each as (name, the argument it is read from, row): the source's, `bind`'s where the coupling gathers states.
    if binding.gathered:
        pre_bare = [(s, "incoming_states", k) for k, s in enumerate(incoming_states) if s in binding.bare]
    else:
        pre_bare = [
            (s, "incoming_states", k)
            for k, s in enumerate(incoming_states)
            if s not in local_states and referenced([s], _pre_rhs0)
        ]
        pre_bare += [
            (s, "local_states", k)
            for k, s in enumerate(local_states)
            if s not in incoming_states and referenced([s], _pre_rhs0)
        ]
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
        # The class's N_OUTPUT_STATES: pre()'s leading axis, one row per gathered state where pre() applies x_j to each, n_pre where post() recombines a factored pre.
        "n_output_states": binding.rows if per_row else n_pre if (n_pre > 1 and n_output == 1) else n_output,
        "per_row": per_row,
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
        "post_x_i_rows": post_x_i_rows,
        "post_is_list": post_is_list,
        "state_aliases_j": state_aliases_j,
        "state_aliases_i": state_aliases_i,
        "pre_bare": pre_bare,
        "uses_local": uses_local,
        "gx_symbols": gx_symbols,
        "all_symbols": all_symbols,
        "description": description,
    }


def coupling_input_wiring(model: Any, couplings: Any) -> tuple[dict, Any]:
    """What feeds each of *model*'s coupling inputs, and the key tvboptim's state holds each coupling under: the one pairing the network dict, the dynamics and the coupling classes read.

    Returns ``(feeds, state_key)``: what `tvbo.specify.elaboration.coupling.wiring` wires to each input, and a function from a coupling's key to the key ``state.coupling`` holds it, and so its parameters, under: the one input it feeds, or its own key where it feeds several inputs or none.
    """
    feeds = wiring(model, couplings or {})
    fed: dict[str, list[str]] = {}
    for name, feed in feeds.items():
        fed.setdefault(feed.coupling, []).append(name)
    state_keys = {key: names[0] for key, names in fed.items() if len(names) == 1}
    return feeds, lambda key: state_keys.get(key, key)


def coupling_input_reads(model, all_couplings) -> dict[str, tuple[str, int]]:
    """For each coupling input of *model* a coupling feeds: the key the network state holds that coupling under, and the row of its output the input reads (`coupling_input_wiring`)."""
    feeds, state_key = coupling_input_wiring(model, all_couplings)
    return {name: (state_key(feed.coupling), feed.index) for name, feed in feeds.items()}


def coupling_rows_read(model, all_couplings) -> dict[str, int]:
    """How many rows of each coupling's output, by key, the coupling inputs of *model* read (`tvbo.specify.elaboration.coupling.wiring`)."""
    read: dict[str, int] = {}
    for feed in wiring(model, all_couplings or {}).values():
        read[feed.coupling] = max(read.get(feed.coupling, 1), feed.index + 1)
    return read


def coupling_input_channels(model, all_couplings) -> dict[str, int]:
    """The channels the generated dynamics declares under each key of ``state.coupling`` (its ``COUPLING_INPUTS``).

    A coupling is held once, under its state key (`coupling_input_wiring`), with its ``N_OUTPUT_STATES`` channels, one per mode under the mode fold, which tvboptim checks against the declaration when it builds the network; an input no coupling feeds declares one channel of zeros under its own name.
    """
    n_modes = get_mode_layout(model)[0]
    rows_read = coupling_rows_read(model, all_couplings)
    feeds, state_key = coupling_input_wiring(model, all_couplings)
    channels: dict[str, int] = {}
    for name in getattr(model, "coupling_inputs", None) or {}:
        if name not in feeds:
            channels[name] = 1
            continue
        key = feeds[name].coupling
        if state_key(key) not in channels:
            spec = resolve_coupling_spec(all_couplings[key], key, model, n_modes, rows_read[key])
            channels[state_key(key)] = spec["n_output_states"]
    return channels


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
