"""The names a run's outputs are stored under, one list for every reader and writer."""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from typing import Any

from tvbo.specify.elaboration.distributions import samples_over_time
from tvbo.specify.elaboration.optimization import loss_observations
from tvbo.specify.elaboration.pipeline import TVB_MONITORS, functions_by_name, names_read, source_names
from tvbo.specify.records import as_list, keyed_items, slot_of

RESULT_SECTIONS = {
    "integration": "integration",
    "exploration": "explorations",
    "algorithm": "algorithms",
    "optimization": "optimizations",
    "continuation": "continuations",
    "inference": "inferences",
}
"""Each section of a run's result, from its singular spelling to its plural one.

The singular is how :meth:`ExperimentResult.save` names a section in a variable's path (``optimization__…``) and an alias :class:`ExperimentResult` answers to; the plural is the :class:`SimulationExperiment` slot a recipe declares the section under (``optimizations:``) and the attribute :class:`ExperimentResult` holds it in.
"""


SEGMENT_SLOTS = {**RESULT_SECTIONS, "observation": "observations"}
"""Every structural path segment under the recipe slot it restores to: the result sections, and ``observation``, which is structure without being a section of its own (observations hang off the run and off each fit)."""


PART_NAMES = frozenset({*SEGMENT_SLOTS, "estimate", "timing", "spikes", "synapse", "event", "population", "axis_points"})
"""The first segment of each name :meth:`ExperimentResult.save` writes a part's outputs under: the result sections and ``observation``, and ``estimate``, ``timing``, ``spikes``, ``synapse``, ``event``, ``population`` and an exploration's ``axis_points``. An exploration's name is the first segment of its outputs (``<exploration>__results``), so it may take none of these (`tvbo.specify.datamodel.SimulationExperiment.settle`)."""


AXIS_NAMES = frozenset(
    {
        *("time", "variable", "node", "node_i", "node_j", "mode", "point", "trial", "spike", "syntime"),
        *("evaluation", "part", "device", "step", "iteration", "stage", "start", "repetition", "draw", "chain", "generation"),
    }
)
"""Every axis :meth:`ExperimentResult.save` lays an output on. An exploration may take none of them as its name, since the container's tree (`tvbo.run.results.io.result_tree`) reads an exploration's outputs as a group of that name, which a coordinate of the same name would meet."""


WRITTEN_NAMES = (
    PART_NAMES
    | AXIS_NAMES
    | {
        *("results", "hypervolume", "trajectory"),
        *("history", "last_window", "selected_iteration", "selected_value", "stopped_at"),
    }
)
"""Every name :meth:`ExperimentResult.save` writes on its own account where an observation's key also lands: the first segments (:data:`PART_NAMES`) and the bare variables (an exploration's ``results`` and a search's ``hypervolume``) at the top of the container, where a sweep stores each observation under its bare key; ``trajectory`` beside the observations under ``integration``; ``results`` and ``axis_points`` beside them under an exploration; ``history``, ``last_window``, ``selected_iteration``, ``selected_value`` and ``stopped_at`` beside an algorithm's post-tuning observations; and every axis the outputs lie on (:data:`AXIS_NAMES`). An observation may not be keyed by one of them (`tvbo.specify.datamodel.SimulationExperiment.settle`)."""


def container_name(name) -> str:
    """*name* as :meth:`ExperimentResult.save` spells it in a container: every character other than a letter, a digit or ``._-`` becomes ``_``, and runs of ``_`` collapse, so a name cannot hold the separator (:data:`SEPARATOR`), which would read back as a group nothing declared (``peak freq (Hz)`` becomes ``peak_freq_Hz_``)."""
    return re.sub(r"_+", "_", "".join(c if (c.isalnum() or c in "._-") else "_" for c in str(name)))


def placeholder_dims(name: str, n: int) -> tuple[str, ...]:
    """The placeholder axis names of *n* axes of *name* that no declaration names, ``<name>_d<i>``, as :data:`_PLACEHOLDER_AXIS` recognises them."""
    return tuple(f"{name}_d{i}" for i in range(n))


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


def get_recorded_variable_names(model: Any, experiment: Any = None) -> tuple[list[str], list[str], list[str]]:
    """Compute the variable layout recorded by tvboptim's solver.

    The generated dynamics class declares ``VARIABLES_OF_INTEREST = state_names + recorded_aux`` where ``recorded_aux`` is the union of:
      * derived variables with ``record: true``,
      * model.output entries that are derived (auxiliary) variables, and
      * derived variables referenced as the ``source`` of any experiment observation (so observations of auxiliaries work without requiring users to also list them in ``model.output``).

    Those the loss of a fit reads (:func:`loss_derived_variables`) stand first, so the solve inside the loss records the head of this layout alone and every observation finds its variables at the same positions in both.

    Returns ``(state_names, recorded_aux, all_var_names)`` where ``all_var_names`` is the runtime ordering on axis 1 of ``solution.ys`` / ``result.data`` and matches ``solution.variable_names`` produced by tvboptim >= 0.2.7.

    Args:
        model: Dynamics object (with state_variables and derived_variables), or None; a field it lacks contributes no names.
        experiment: Optional SimulationExperiment; observations are scanned when present.
    """
    # Recorded state channels follow the solver's (possibly mode-folded) layout: for number_of_modes>1 each variable contributes n_modes scalar slots.
    _, state_names, _ = get_mode_layout(model) if slot_of(model, "state_variables") else (1, [], {})
    aux_names = list(model.derived_variables.keys()) if model and getattr(model, "derived_variables", None) else []

    output_vars = slot_of(model, "output") or []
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
        read_by_loss = loss_derived_variables(experiment, requested_aux)
        requested_aux.sort(key=lambda name: name not in read_by_loss)

    all_var_names = state_names + requested_aux
    return state_names, requested_aux, all_var_names


def reads_by_position(obs: Any) -> bool:
    """Whether *obs* addresses the recorded variables by their positions: it declares no source and so reads the whole trajectory, it hands its external monitor a ``voi``, or its monitor is a class of another library than TVB, which receives every recorded variable. A monitor of TVB is handed the positions of its observation's sources, or the observation's pipeline computes in its place."""
    reference = slot_of(obs, "class_reference")
    arguments = as_list(slot_of(reference, "constructor_args"))
    if not source_names(obs) or any(str(slot_of(argument, "name")) == "voi" for argument in arguments):
        return True
    return reference is not None and str(slot_of(reference, "module")) != TVB_MONITORS


def loss_derived_variables(experiment: Any, recorded: Sequence[str]) -> list[str]:
    """Those of the *recorded* derived variables an observation the loss of *experiment*'s fit reads (:func:`tvbo.specify.elaboration.optimization.loss_observations`) names, which the solve inside the loss records beside the states.

    An observation that reads by position (:func:`reads_by_position`) needs the layout as it stands, so all of *recorded* is returned where the loss reads one, or where leaving variables out would move any that one reads.
    """
    if not recorded:
        return []
    functions = functions_by_name(experiment)
    observations = dict(keyed_items(getattr(experiment, "observations", None), "observations"))
    in_loss = loss_observations(experiment)
    named = {name for observation in in_loss for name in names_read(observations[observation], functions)}
    read = [name for name in recorded if name in named]
    positional = {name for name, obs in observations.items() if slot_of(obs, "analysis") is None and reads_by_position(obs)}
    keep_layout = bool(positional) and (bool(positional & in_loss) or read != list(recorded[: len(read)]))
    return list(recorded) if keep_layout else read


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
