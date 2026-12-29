"""What a coupling reads of the nodes it connects, decided once for every backend.

`transmitted_states` names the states a coupling gathers from the source node, `local_states` those it reads at the target beside them, `bind` binds every name its expressions read, and `wiring` says which coupling, and which row of it, feeds each coupling input of a model: the coupling contract every backend translates (CS1).
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from tvbo.specify.elaboration.integration import SINGLE_STAGE_METHODS, canonical_integration_method, declared_integration
from tvbo.specify.records import as_list

PLACEHOLDERS = ("x_j", "x_i")
"""The names that stand for a coupling's gathered states at the source (``x_j``) and its local states at the target (``x_i``), never for a state that happens to be called ``x``."""


def transmitted_states(model, coupling=None) -> list[str]:
    """The states a node of *model* transmits through *coupling*, in the order the gathered rows hold them.

    The coupling's declared ``incoming_states`` that *model* declares; else the states *model* flags ``coupling_variable``; else the states the pre-expression names at the source (`states_at_source`), in the model's order, which also take precedence over the flags where they are not among the flagged ones (`overridden_flags`); else the one state of a one-state model; empty where none of these says. Without a *model*, the declared states as written. `x_j` in a coupling expression is the placeholder for these states, never a state named ``x``, so an expression that reads it names no state of its own.
    """
    declared = _names(getattr(coupling, "incoming_states", None))
    if model is None:
        return declared
    names = list(model.state_variables.keys())
    declared = [s for s in declared if s in names]
    if declared:
        return declared
    named = [] if _reads(coupling, ["x_j"], "pre_expression") else states_at_source(names, coupling)
    flagged = _flagged_states(model)
    if flagged and set(named) <= set(flagged):
        return flagged
    return named or (names if len(names) == 1 else [])


def refuse_undeclared_states(coupling, key: str, models) -> None:
    """Refuse the coupling *key* where its ``incoming_states`` name a state that none of *models* declares, since it would transmit the others alone, or nothing.

    Raises:
        ValueError: A declared incoming state is no state of any of the models.
    """
    known = dict.fromkeys(str(name) for model in models for name in model.state_variables or ())
    if unknown := [s for s in _names(getattr(coupling, "incoming_states", None)) if s not in known]:
        raise ValueError(
            f"the coupling {key!r} declares the `incoming_states` {unknown}, which no model of the experiment declares as a state variable ({', '.join(known)}). Name the states a node transmits."
        )


def overridden_flags(model, coupling) -> list[str]:
    """The states *model* flags ``coupling_variable`` where *coupling* transmits others, those its pre-expression names, without declaring them in ``incoming_states``: the equation and the model then disagree on what is transmitted, and one of them may be wrong. Empty where they agree."""
    declared = _names(getattr(coupling, "incoming_states", None))
    flagged = _flagged_states(model)
    return [] if declared or set(transmitted_states(model, coupling)) <= set(flagged) else flagged


def states_at_source(states, coupling) -> list[str]:
    """Those of *states* the pre-expression of *coupling* reads at the source, by the bare name or as ``<state>_j``; a name the coupling declares as a parameter is that parameter."""
    return _read_states(states, coupling, ("", "_j"), "pre_expression")


def _flagged_states(model) -> list[str]:
    """The states *model* flags ``coupling_variable``."""
    return [name for name, sv in model.state_variables.items() if getattr(sv, "coupling_variable", False)]


def local_states(states, gathered, coupling) -> list[str]:
    """The target states *coupling* reads beside the *gathered* ones: its declared ``local_states``, else, where one of *states* that is not gathered is named as ``<state>_i`` in an expression, every state so named. An expression that also reads ``x_i``, the placeholder for the rows of these states, says nothing of them, so they have to be declared."""
    declared = _names(getattr(coupling, "local_states", None))
    slots = ("pre_expression", "post_expression")
    if declared or _reads(coupling, ["x_i"], *slots):
        return declared
    named = _read_states(states, coupling, ("_i",), *slots)
    return named if set(named) - set(gathered) else []


def _read_states(states, coupling, suffixes, *slots) -> list[str]:
    """Those of *states* that the expressions *slots* of *coupling* read with one of *suffixes*, placeholders and the coupling's own parameters aside."""
    taken = {*PLACEHOLDERS, *map(str, getattr(coupling, "parameters", None) or ())}
    return [s for s in states if _reads(coupling, [n for x in suffixes if (n := f"{s}{x}") not in taken], *slots)]


def _reads(coupling, names, *slots) -> bool:
    """Whether one of the expressions *slots* of *coupling* reads one of *names*."""
    from tvbo.specify.equations.inlining import referenced

    return bool(referenced(names, *(getattr(getattr(coupling, slot, None), "rhs", None) for slot in slots)))


def sent_states(model, coupling=None) -> list[str]:
    """The states a node of *model* sends over a connection of *coupling* on a backend whose connections always carry one: its `transmitted_states`, and all its states where none is stated."""
    return transmitted_states(model, coupling) or list(model.state_variables or {})


@dataclass(frozen=True)
class CouplingBinding:
    """One coupling bound to the model it couples, by the contract every backend translates (CS1).

    ``x_j`` stands for the ``gathered`` states of the source node, row by row, and ``x_i`` for the ``local`` states of the target node, the gathered ones where the coupling declares no local states (`x_i_states`); and ``states`` the states it declares, incoming then local. The pre-expression reads a gathered state at the source by its bare name (``bare``) or as ``<state>_j`` (``source``), and a declared state at the target as ``<state>_i`` (``target``); the post-expression reads a declared state at the target as ``<state>_i`` (``post_target``), and ``x_i`` where ``post_reads_x_i``; ``reads_x_i`` and ``reads_x_j`` say whether the pre-expression reads the target's rows and the source's. ``x_j`` and ``x_i`` are always the placeholders, so a state called ``x`` is reached as ``x_j[k]``. ``outputs`` are the names the coupling declares for the values it sends (``outsym``). ``pre`` and ``post`` are the two expressions as written; a pre-expression of several ``components`` is a list, summed component by component into ``gx_0``, ``gx_1`` and so on. ``parameters`` are the coupling's parameter values, and ``delayed`` whether it reads delayed states.
    """

    gathered: tuple[str, ...]
    local: tuple[str, ...]
    states: tuple[str, ...]
    bare: tuple[str, ...]
    source: tuple[str, ...]
    target: tuple[str, ...]
    post_target: tuple[str, ...]
    outputs: tuple[str, ...]
    pre: str
    post: str
    components: int
    reads_x_i: bool
    reads_x_j: bool
    post_reads_x_i: bool
    parameters: Mapping[str, Any]
    delayed: bool

    @property
    def x_i_states(self) -> tuple[str, ...]:
        """The target states the rows of ``x_i`` hold: the local states, else the gathered ones."""
        return self.local or self.gathered

    @property
    def is_list(self) -> bool:
        """Whether the pre-expression is a list of components."""
        return is_list_expression(self.pre)

    @property
    def per_state(self) -> bool:
        """Whether the pre-expression reads ``x_j`` unindexed and is no list, so the coupling applies to every gathered state, as TVB applies a coupling to every coupling variable."""
        return _applies_per_state(self.pre)

    @property
    def row_names(self) -> tuple[str, ...]:
        """The name of each row of the coupling's output, by which a coupling input reads it (`wiring`): the declared outputs, else the gathered states of a coupling that applies to each (`per_state`); none for any other coupling, whose one row needs no name."""
        return self.outputs or (self.gathered if self.per_state else ())

    @property
    def rows(self) -> int:
        """The rows of the coupling's output: one per name where its rows are named (`row_names`), one otherwise, and none for a coupling that applies to each gathered state and gathers none."""
        return len(self.row_names) if self.outputs or self.per_state else 1

    @property
    def names(self) -> tuple[str, ...]:
        """Every name the expressions may read, as a parser binds them: the placeholders, ``gx`` and its components, the states by bare name and as ``<state>_j`` and ``<state>_i``, and the parameters."""
        gx = [f"gx_{k}" for k in range(self.components)] if self.components > 1 else []
        aliases = [*(f"{s}_j" for s in self.gathered), *(f"{s}_i" for s in self.states)]
        return tuple(
            dict.fromkeys(
                [*PLACEHOLDERS, "gx", *gx, *self.gathered, *(a for a in aliases if a not in PLACEHOLDERS), *self.parameters]
            )
        )


def bind(model, coupling) -> CouplingBinding:
    """*coupling* bound to *model* (`CouplingBinding`); *model* is ``None`` for a coupling read on its own, whose declared states stand for the model's. A name the coupling declares as a parameter is that parameter, also where a state of *model* has the same name; the state is then read as ``<state>_j``, ``<state>_i`` or through the placeholders.

    Raises:
        ValueError: A local state *model* does not declare, an incoming state the pre-expression reads and *model* does not declare, or a state the pre-expression reads at the source, by its bare name or as ``<state>_j``, that the coupling does not transmit, a local state included, or a state an expression reads at the target as ``<state>_i`` that is neither transmitted nor local, or a state the post-expression reads by its bare name, or a row of ``x_j`` or ``x_i`` past the states it stands for: every backend would bind it differently or not at all.
    """
    from tvbo.specify.equations.inlining import referenced

    incoming = _names(getattr(coupling, "incoming_states", None))
    states = list(
        model.state_variables
        if model is not None
        else dict.fromkeys(incoming + _names(getattr(coupling, "local_states", None)))
    )
    gathered = transmitted_states(model, coupling)
    at_source = states_at_source(states, coupling)
    incoming = incoming or [s for s in gathered if s in at_source]
    local = local_states(states, gathered, coupling)
    declared = list(dict.fromkeys(incoming + local))

    unknown = [s for s in local if s not in states]
    if unknown:
        raise ValueError(
            f"coupling `local_states` names {unknown}, which the model does not declare as state variables ({states}); a local state is the target node's own state, so it must be one of them."
        )

    pre = str(coupling.pre_expression.rhs) if coupling.pre_expression else ""
    post = str(coupling.post_expression.rhs) if coupling.post_expression else ""
    parameters = {str(name): p.value for name, p in (coupling.parameters or {}).items()}
    foreign = [s for s in incoming if s not in states and s not in parameters and referenced([s, f"{s}_j"], pre)]
    if foreign:
        raise ValueError(
            f"coupling `pre_expression` reads {foreign}, which the model does not declare as state variables ({states}); name the model's states in the coupling's `incoming_states`, one for each of {incoming} in that order."
        )
    taken = {*PLACEHOLDERS, "gx", *parameters}
    if bare_target := [s for s in referenced(states, post) if s not in taken]:
        raise ValueError(
            f"coupling `post_expression` reads {bare_target} by bare name, which names a state at the source, where the sum over the connections is already taken. Read the target's own value as {[s + '_i' for s in bare_target]}."
        )
    for placeholder, rows in (("x_j", gathered), ("x_i", local or gathered)):
        beyond = [k for k in _indices(placeholder, pre, post) if k >= len(rows)] if rows else []
        if beyond:
            raise ValueError(
                f"coupling reads `{placeholder}[{beyond[0]}]`, but `{placeholder}` has one row for each of {rows}, numbered from 0. Declare the states it stands for in the coupling's `{'incoming_states' if placeholder == 'x_j' else 'local_states'}`."
            )
    read_bare = [s for s in referenced(states, pre) if s not in PLACEHOLDERS and s not in parameters]
    ungathered = [s for s in at_source if s not in gathered]
    if ungathered:
        raise ValueError(
            f"coupling `pre_expression` reads {ungathered} at the source, by bare name or as `<state>_j`, but only {gathered} are transmitted, so there is no gathered row for them. List them in the coupling's `incoming_states` (or mark them `coupling_variable: true` on the model), or read the target's own value as {[s + '_i' for s in ungathered]}."
        )

    unread = [
        s for s in _read_states(states, coupling, ("_i",), "pre_expression", "post_expression") if s not in {*gathered, *local}
    ]
    if unread:
        raise ValueError(
            f"coupling reads {[s + '_i' for s in unread]} at the target beside `x_i`, which stands for the rows of its local states, so which states those are is not stated; list them in the coupling's `local_states`."
            if not _names(getattr(coupling, "local_states", None))
            else f"coupling reads {[s + '_i' for s in unread]} at the target, but its `local_states` names only {local}; list every target state the expressions read."
        )

    def aliased(suffix, expression, among):
        return tuple(
            s
            for s in declared
            if f"{s}{suffix}" not in PLACEHOLDERS and s in among and referenced([f"{s}{suffix}"], expression)
        )

    bare = tuple(read_bare)
    source = aliased("_j", pre, gathered)
    return CouplingBinding(
        gathered=tuple(gathered),
        local=tuple(local),
        states=tuple(declared),
        bare=bare,
        source=source,
        target=aliased("_i", pre, states),
        post_target=aliased("_i", post, states),
        outputs=tuple(_names(getattr(coupling, "outsym", None))),
        pre=pre,
        post=post,
        components=len(parse_list_elements(pre.strip())) if is_list_expression(pre) else 1,
        reads_x_i=bool(referenced(["x_i"], pre)),
        reads_x_j=bool(referenced(["x_j"], pre) or bare or source),
        post_reads_x_i=bool(referenced(["x_i"], post)),
        parameters=MappingProxyType(parameters),
        delayed=bool(getattr(coupling, "delayed", False)),
    )


def coupling_function(model, coupling) -> tuple:
    """The function by which *coupling* connects two nodes of *model*, as SymPy expressions that compare equal for the same function: its pre-expression over the states the source node transmits, each as ``<state>_j`` however the record writes it, and its post-expression, or ``None`` where that only scales or shifts the sum. Parameters stand as symbols, so two couplings that differ only in the values of their parameters have the same function."""
    from sympy import Indexed, Symbol

    from tvbo.specify.equations.expression import parse_eq

    gx = Symbol("gx")
    symbols = [*model.state_variables, *PLACEHOLDERS, "gx"]

    def parsed(equation) -> tuple:
        if not equation:
            return ()
        value = parse_eq(equation, symbols=symbols, parameters=list(coupling.parameters))
        return tuple(value) if isinstance(value, (list, tuple)) else (value,)

    gathered = [Symbol(f"{state}_j") for state in transmitted_states(model, coupling)]
    by_name = {Symbol(s): Symbol(f"{s}_j") for s in model.state_variables if s not in coupling.parameters}

    def at_source(part) -> list:
        """*part* over the gathered states: one expression per state where it reads ``x_j`` unindexed, one otherwise."""
        rows = {
            row: gathered[int(row.indices[0])]
            for row in part.atoms(Indexed)
            if str(row.base) == "x_j" and row.indices[0].is_Integer and row.indices[0] < len(gathered)
        }
        part = part.xreplace(by_name | rows)
        x_j = Symbol("x_j")
        return [part.xreplace({x_j: state}) for state in gathered] if x_j in part.free_symbols and gathered else [part]

    post = parsed(coupling.post_expression)
    own = {gx, *map(Symbol, coupling.parameters)}
    scales = all(part.free_symbols <= own and part.diff(gx, 2) == 0 for part in post)
    return tuple(row for part in parsed(coupling.pre_expression) for row in at_source(part)), None if scales else post


def _indices(placeholder: str, *expressions) -> list[int]:
    """The rows of *placeholder* that *expressions* read by number, as in ``x_j[1]``."""
    return [int(k) for text in expressions for k in re.findall(rf"\b{placeholder}\s*\[\s*(\d+)", text)]


def _names(states) -> list[str]:
    """Declared coupling states as names, each once, in order."""
    return list(dict.fromkeys(s if isinstance(s, str) else getattr(s, "name", str(s)) for s in as_list(states)))


def _applies_per_state(pre: str) -> bool:
    """Whether the pre-expression *pre* reads ``x_j`` unindexed and is no list (`CouplingBinding.per_state`)."""
    return not is_list_expression(pre) and bool(re.search(r"\bx_j\b(?!\s*\[)", pre))


def gathers_nothing(model, coupling) -> bool:
    """Whether *coupling* applies to each state a node of *model* transmits and none is transmitted (`transmitted_states`), so it sums nothing, computes no row (`CouplingBinding.rows`) and feeds no input (`wiring`)."""
    pre = str(coupling.pre_expression.rhs) if getattr(coupling, "pre_expression", None) else ""
    named = _names(getattr(coupling, "outsym", None))
    return model is not None and not named and _applies_per_state(pre) and not transmitted_states(model, coupling)


def is_list_expression(expression: str) -> bool:
    """Whether *expression* is a list literal of components."""
    text = expression.strip()
    return text.startswith("[") and text.endswith("]")


@dataclass(frozen=True)
class Feed:
    """What feeds one coupling input: the ``coupling``, by its key, and the ``row`` of its output the input reads, by its name (`CouplingBinding.row_names`), ``None`` for the one row of a coupling that names none. ``index`` is that row's place among the coupling's rows, for a backend that lowers them to an array."""

    coupling: str
    row: str | None
    index: int


def wiring(model, couplings: Mapping[str, Any]) -> dict[str, Feed]:
    """What feeds each coupling input of *model*: which of *couplings*, and which row of its output (`Feed`), every match made by name.

    An input names its coupling by ``source``, else shares a coupling's key, else takes the one coupling no input names. Of a coupling of several rows it reads the row its ``state`` names, else the row of its own name; a coupling of one row feeds that row to every input. A local input (`is_local_coupling`) is a node's own coupling, which no network coupling feeds, and an input left when every coupling is named reads none. Neither does the input of a coupling that applies to each gathered state and gathers none (`CouplingBinding.rows`): a sum over nothing is zero, which is what an unfed input reads.

    Raises:
        ValueError: Inputs name no coupling while several couplings are left for them, an input names no row of a coupling of several rows, or a coupling that gathers nothing has a post-expression that is not zero over an empty sum.
    """
    inputs = (
        {name: ci for name, ci in (getattr(model, "coupling_inputs", None) or {}).items() if not is_local_coupling(name, ci)}
        if model is not None
        else {}
    )
    if not inputs or not couplings:
        return {}
    named = {name: source for name, ci in inputs.items() if (source := getattr(ci, "source", None)) in couplings}
    named |= {name: name for name in inputs if name not in named and name in couplings}
    left = [name for name in inputs if name not in named]
    unused = [key for key in couplings if key not in set(named.values())]
    if left and len(unused) > 1:
        raise ValueError(
            f"the coupling inputs {left} of {model.name} name no coupling, and the network declares several they could read, {unused}. State each input's coupling as its `source`, or key the coupling by the input's name."
        )
    named |= dict.fromkeys(left, unused[0]) if unused else {}
    bindings = {key: bind(model, couplings[key]) for key in dict.fromkeys(named.values())}
    for key, binding in bindings.items():
        if not binding.rows:
            _refuse_offset(model, key, binding)
    return {name: _feed(model, name, inputs[name], key, bindings[key]) for name, key in named.items() if bindings[key].rows}


def _refuse_offset(model, key: str, binding: CouplingBinding) -> None:
    """Refuse the coupling *key* of *model*, which gathers nothing, where its post-expression is not zero over an empty sum: the inputs it leaves unfed read zero, which would drop that value.

    Raises:
        ValueError: The post-expression at ``gx = 0``, its parameters at their declared values, is not zero.
    """
    import sympy as sp

    from tvbo.specify.equations.expression import parse_eq

    if not binding.post:
        return
    declared = {name: value for name, value in binding.parameters.items() if isinstance(value, (int, float))}
    at_zero = parse_eq(binding.post, parameters={**{name: sp.Symbol(name) for name in binding.names}, **declared, "gx": 0})
    if at_zero != 0:
        raise ValueError(
            f"the coupling {key!r} transmits no state of {model.name}, so it sums nothing and the inputs it would feed read zero, but its post-expression `{binding.post}` is {at_zero} over an empty sum. Flag the states it transmits `coupling_variable: true`, or declare them as its `incoming_states`."
        )


def _feed(model, name: str, coupling_input, key: str, binding: CouplingBinding) -> Feed:
    """The `Feed` of the coupling input *name* of *model* from the coupling *key*, bound as *binding*.

    Raises:
        ValueError: The coupling has several rows and the input names none of them, by its ``state`` or by its own name.
    """
    rows = binding.row_names
    if binding.rows <= 1:
        return Feed(key, rows[0] if rows else None, 0)
    state = getattr(coupling_input, "state", None)
    row = state or name
    if row not in rows:
        asked = f"names the state {state!r}, which is not among them" if state else "names none of them"
        raise ValueError(
            f"coupling input {name!r} of {model.name} reads the coupling {key!r}, whose output has one row for each of {list(rows)}, and {asked}. State the one it receives, as in `{name}: {{state: {rows[0]}}}`, or declare the one state the coupling transmits as its `incoming_states`."
        )
    return Feed(key, row, rows.index(row))


def accumulated_states(model, couplings: Mapping[str, Any]) -> dict[str, str]:
    """The state each coupling input of *model* reads at the source, for a backend that lowers every coupling as the weighted sum of one transmitted state: the state its row names, else the transmitted state at the row's place, else the one state its coupling transmits. An input no coupling feeds, or one whose coupling transmits nothing, reads none.

    Raises:
        NotImplementedError: An input reads a row past the states its coupling transmits, a row the coupling's `outsym` names, while the coupling transmits several, so the row is the weighted sum of no one of them.
    """
    read = {}
    for name, feed in wiring(model, couplings).items():
        states = transmitted_states(model, couplings[feed.coupling])
        if feed.row in states:
            read[name] = feed.row
        elif feed.index < len(states):
            read[name] = states[feed.index]
        elif len(states) == 1:
            read[name] = states[0]
        elif states:
            raise NotImplementedError(
                f"coupling input {name!r} of {model.name} reads the row {feed.row!r} of the coupling {feed.coupling!r}, which transmits {states}, and this backend lowers a coupling as the weighted sum of one transmitted state. Run it on tvboptim, jax or python."
            )
    return read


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


def gathered_state_indices(model, coupling=None):
    """Positions in ``model.state_variables`` of the states a node transmits through *coupling* (`tvbo.specify.elaboration.coupling.transmitted_states`), same order: the one order the delay history, the ``x_j`` gather and the history write-back share."""
    order = list(model.state_variables.keys())
    return [order.index(name) for name in transmitted_states(model, coupling)]


def coupling_array_rows(model, couplings=None) -> dict[str, int]:
    """The row of the coupling array each network input of *model* reads, the array holding one row per row of the output of the one coupling in *couplings*, keyed as its network declares it (`tvbo.specify.elaboration.coupling.wiring`).

    A model rendered without its coupling reads the array a coupling of one row per transmitted state fills (`tvbo.specify.elaboration.coupling.transmitted_states`), as every coupling of TVB does: the row of the state the input names, and the first row where it names none. An input missing from the result reads no row: no coupling feeds it, or the model transmits no state, so the array has none.

    Raises:
        ValueError: The model is rendered without its coupling and an input names a row that is none of the model's gathered states, so only the coupling that declares that row can place it.
    """
    if couplings is not None:
        return {name: feed.index for name, feed in wiring(model, couplings).items()}
    states = transmitted_states(model)
    if not states:
        return {}
    rows = {}
    for name, ci in (model.coupling_inputs or {}).items():
        if is_local_coupling(name, ci):
            continue
        state = getattr(ci, "state", None)
        if state and state not in states:
            raise ValueError(
                f"coupling input {name!r} of {model.name} reads the row {state!r}, which is none of the states the model transmits ({states}), so a coupling's `outsym` names it. Render the model with the experiment whose coupling declares that row."
            )
        rows[name] = states.index(state) if state else 0
    return rows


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
    r"""The names a coupling's ``pre``/``post`` bodies bind, and to what: `tvbo.specify.elaboration.coupling.bind`'s binding as the index pairs the jax, tvb and python backends emit.

    A coupling expression may name a source state three ways, and they are distinct references, not spellings of one:

    ``u``
        the bare name — the gathered source row, ``x_j[k]``;
    ``u_j``
        the same row written explicitly, used when the target's value also appears;
    ``u_i``
        the *target* node's own current value, ``current_state[i]``.

    A difference coupling (``u_j - u_i``) needs the last two together, which is why the bare name cannot stand in for either. Word-boundary matching keeps the three apart: ``\\bu\\b`` does not match the ``u`` inside ``u_j``, so a pre-expression written only in subscripts binds no unread bare name. ``x_j`` and ``x_i`` are always the placeholders, never the aliases of a state called ``x``.

    Args:
        model: The dynamics declaring the state variables, or ``None`` for a coupling rendered on its own, whose declared incoming and local states stand for them.
        coupling: The coupling whose expressions are being emitted; its ``incoming_states`` and ``local_states`` declare the source and target-local state names.

    Returns:
        dict: ``cvar_names`` (gather order, which is the order ``x_j`` holds its rows in, not ``vec_states`` order), ``cvar_index``, ``sv_index``, ``vec_states`` (the declared incoming then local names, as ``resolve_coupling_spec`` resolves them), ``bare`` (states read by bare name), ``pre_j``/``pre_i``/``post_i`` (alias, index) pairs, ``pre_rhs``, ``needs_x_i``/``needs_x_j`` (whether ``pre`` reads the target's own rows or the gathered ones), ``x_i_rows`` (the state indices of the target's rows ``x_i`` holds, the local states or else the gathered ones), ``post_needs_x_i`` (whether ``post`` reads them), ``is_list_expr`` (whether ``pre`` is a list of components) and ``gx_indices`` (one per component of a multi-component ``pre``, which reduces to one ``gx_k`` each for ``post`` to address; empty for a single one).

    Raises:
        ValueError: a local state the model does not declare, or a source state that is read but never transmitted — both of which would emit an unbound name.
    """
    binding = bind(model, coupling)
    states = list(model.state_variables) if model is not None else list(binding.states)
    sv_index = {name: i for i, name in enumerate(states)}
    cvar_index = {name: i for i, name in enumerate(binding.gathered)}
    return {
        "cvar_names": list(binding.gathered),
        "cvar_index": cvar_index,
        "sv_index": sv_index,
        "vec_states": list(binding.states),
        "bare": list(binding.bare),
        "pre_j": [(f"{s}_j", cvar_index[s]) for s in binding.source],
        "pre_i": [(f"{s}_i", sv_index[s]) for s in binding.target],
        "post_i": [(f"{s}_i", sv_index[s]) for s in binding.post_target],
        "pre_rhs": binding.pre,
        "needs_x_i": binding.reads_x_i,
        "needs_x_j": binding.reads_x_j,
        "x_i_rows": [sv_index[s] for s in binding.x_i_states],
        "post_needs_x_i": binding.post_reads_x_i,
        "is_list_expr": binding.is_list,
        "gx_indices": list(range(binding.components)) if binding.components > 1 else [],
    }


def coupling_evaluation_in_effect(integration, n_nodes: int) -> str | None:
    """The ``coupling_evaluation`` *integration* declares where the two values integrate different systems, else ``None``.

    ``per_stage`` and ``per_step`` differ only for a method of several stages over a network of more than one node: a single-stage method (`SINGLE_STAGE_METHODS`) evaluates the coupling once per step either way, and a single node has no coupling to hold. A backend that integrates one way only refuses the other where this names it, and a backend that honours both switches on it.
    """
    method = canonical_integration_method(declared_integration(integration, "method"))
    if method in SINGLE_STAGE_METHODS or n_nodes < 2:
        return None
    return str(declared_integration(integration, "coupling_evaluation"))


def event_parameters(experiment) -> set[str]:
    """The parameter names the events on *experiment*'s edges read or set, each one's ``condition_parameters`` and ``affect_parameters``.

    An event is on the edges when it is declared in a listed edge's own ``events``, or declared on the experiment or in a node's own ``events`` with a ``target_component`` of ``all_edges``, ``edge_<n>`` for ``n`` from 1 to the number of listed edges, or the label of a listed edge, the components whose parameters are the coupling's. One targeting anything else, ``edge_0`` and an ``edge_<n>`` past the last listed edge included, names parameters of the dynamics or of the event itself, so it reads no coupling parameter. The grammar names the component and not the coupling, so on a network with several couplings an edge event's names count for each.
    """
    from tvbo.specify.elaboration.connections import edge_index
    from tvbo.specify.records import keyed_items

    network = getattr(experiment, "network", None)
    edges = getattr(network, "edges", None) or []
    nodes = getattr(network, "nodes", None) or []

    def on_edges(event) -> bool:
        target = event.target_component or ""
        k = edge_index(target, edges)
        return target == "all_edges" or (k is not None and 0 <= k < len(edges))

    targeting = [
        *keyed_items(getattr(experiment, "events", None), "events"),
        *(item for node in nodes for item in keyed_items(node.events, "events")),
    ]
    declared = [event for _, event in targeting if on_edges(event)]
    declared += [event for edge in edges for _, event in keyed_items(edge.events, "events")]
    return {
        str(name) for event in declared for name in [*(event.condition_parameters or []), *(event.affect_parameters or [])]
    }


def fill_network_couplings(experiment) -> dict:
    """*experiment*'s network couplings keyed by the role each plays, each with its default post-expression where it declares none and refused when a parameter is read by none of its expressions and no event on the network's edges (`Coupling.fill_post_expression`, `Coupling.refuse_unread`); the experiment's own couplings are left as they are."""
    from tvbo.specify.elaboration.connections import network_couplings

    read_by_events = event_parameters(experiment)
    couplings = network_couplings(getattr(experiment, "network", None))
    return {key: coupling.fill_post_expression().refuse_unread(read_by_events) for key, coupling in couplings.items()}
