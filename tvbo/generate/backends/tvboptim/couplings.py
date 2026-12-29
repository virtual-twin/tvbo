"""The couplings of a network as tvboptim takes them, and the inputs of the model each fills."""

import re
from types import SimpleNamespace
from typing import Any

from tvbo.generate.backends.tvboptim.literals import get_param_info, shape_ndim
from tvbo.generate.printing.code import render_expression
from tvbo.specify.elaboration.coupling import bind, is_list_expression, parse_list_elements, wiring
from tvbo.specify.elaboration.outputs import get_mode_layout
from tvbo.specify.equations.inlining import referenced


def coupling_class(coupling, coupling_key, model=None, n_modes=1, rows_read=1) -> SimpleNamespace:
    """The class of a coupling as a tvboptim program defines it: its base, its defaults, the arguments of ``super().__init__`` (``init``), and its ``pre`` and ``post``, each the names it binds, in order, and the value it returns (``pre`` is None where the base's own is kept).

    A coupling reads the states `tvbo.specify.elaboration.coupling.bind` gathers where it declares none. *rows_read* is how many rows of its output the inputs of *model* read (`coupling_rows_read`); where they read more than one, ``pre()`` returns every row, one per gathered state. A model of several modes folds them into the state axis, so a coupling that reads such a state returns one row per mode, each reduced with the connectome on its own.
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
    edge_params = tuple(sorted(n for n in param_names if shape_ndim(param_shapes.get(n)) == 2))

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

    def code(expr) -> str:
        return render_expression(expr, format="jax", parameters=all_symbols)

    def unpacked(reads) -> list[tuple[str, str]]:
        return [(name, f"params.{name}") for name in referenced(param_names, reads)]

    def stacked(terms) -> str:
        return f"jnp.stack([{', '.join(map(code, terms))}], axis=0)"

    pre = None
    if vec_identity:
        # The base class reduces the source states themselves, `pre @ weights`.
        pre = ([], "incoming_states")
    elif vectorized:
        reads = " ".join(map(str, pre_terms))
        rows = [(name, f"incoming_states[{k}]") for k, state in enumerate(vec_states) for name in (state, f"{state}_j")]
        pre = (unpacked(reads) + [(name, row) for name, row in rows if referenced([name], reads)], stacked(pre_terms))
    elif pre_expr:
        reads = _pre_rhs0
        binds = unpacked(reads) + [(name, f"{states}[{k}]") for name, states, k in pre_bare]
        binds += [(name, f"incoming_states[{k}]") for name, k in state_aliases_j]
        binds += [(name, f"local_states[{k}]") for name, k in state_aliases_i]
        # x_j and x_i keep every state where pre() indexes them (`x_j[0] - x_j[1]`), applies to each, or reduces each mode on its own.
        if referenced(["x_j"], reads):
            every = mode_coupling or per_row or "x_j[" in reads
            binds.append(("x_j", "incoming_states" if every else "incoming_states[0]"))
        if local_states and "x_i" not in local_states and referenced(["x_i"], reads):
            binds.append(("x_i", "local_states" if per_row or "x_i[" in reads else "local_states[0]"))
        if local_states and "local_states" in reads:
            binds.append(("local_states", "local_states[0]"))
        if incoming_states and "incoming_states" in reads:
            binds.append(("incoming_states", "incoming_states[0]"))
        binds.append(("coupling_term", stacked(pre_terms) if pre_is_list else code(pre_expr.rhs)))
        # A list, a row per state and a row per mode carry the leading output axis already.
        has_rows = pre_is_list or per_row or mode_coupling
        pre = (binds, "coupling_term" if has_rows else "jnp.expand_dims(coupling_term, axis=0)")

    reads = str(post_expr.rhs)
    binds = unpacked(reads) + [("gx", "summed_inputs")] * bool(referenced(["gx"], reads))
    binds += [(name, f"summed_inputs[{name.removeprefix('gx_')}]") for name in referenced(gx_symbols, reads)]
    binds += [(name, f"local_states[{k}]") for name, k in post_aliases_i]
    if post_x_i_rows:
        rows = post_x_i_rows[0] if len(post_x_i_rows) == 1 else f"jnp.array({post_x_i_rows})"
        binds.append(("x_i", f"local_states[{rows}]"))
    recombined = n_pre > 1 and n_output == 1
    if post_is_list:
        post = (binds, stacked(parse_list_elements(reads.strip())))
    else:
        post = (binds, f"({code(post_expr.rhs)})[jnp.newaxis, :]" if recombined else code(post_expr.rhs))

    # tvboptim keeps the source and the target states apart and post() reads only the target's, so a vectorized coupling whose post() reads them registers both.
    gathered = vec_states if vectorized else incoming_states
    target = (vec_states if post_aliases_i or post_x_i_rows else []) if vectorized else local_states
    interpolated = has_delay and getattr(coupling, "interpolate_delays", False)
    strategy = getattr(coupling, "buffer_strategy", None)
    if strategy and not has_delay:
        raise ValueError(
            f"coupling {coupling_key!r} declares buffer_strategy: {strategy} and is not delayed, so it keeps no history to store; drop buffer_strategy or declare `delayed: true`."
        )
    init = ["history_interpolation='linear'"] * bool(interpolated) + [f"buffer_strategy='{strategy}'"] * bool(strategy)
    init += [f"incoming_states={gathered}"] * bool(gathered) + [f"local_states={target}"] * bool(target)
    return SimpleNamespace(
        name=coupling_class_name(coupling_key),
        base="CompactDelayedCoupling" if has_delay else "InstantaneousCoupling",
        # The leading axis of what pre() returns: a row per gathered state where it applies x_j to each, a term of a list where post() recombines them.
        n_output_states=binding.rows if per_row else n_pre if recombined else n_output,
        uses_local=uses_local and not vectorized,
        edge_params=edge_params,
        defaults={name: param_defaults.get(name, 1.0) for name in param_names} or {"G": 1.0},
        init=init,
        pre=pre,
        post=post,
    )


def coupling_class_name(coupling_key: str) -> str:
    """The name of the class of the coupling held under *coupling_key*."""
    return coupling_key.replace(" ", "").replace("-", "")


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
            channels[state_key(key)] = coupling_class(all_couplings[key], key, model, n_modes, rows_read[key]).n_output_states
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
