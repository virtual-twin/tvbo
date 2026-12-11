"""What a coupling reads of the nodes it connects, decided once for every backend.

`transmitted_states` names the states a coupling gathers from the source node, `bind` binds every name its expressions read, and `wiring` says which coupling, and which row of it, feeds each coupling input of a model: the coupling contract every backend translates (CS1).
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from tvbo.utils import as_list

PLACEHOLDERS = ("x_j", "x_i")
"""The names that stand for a coupling's gathered states at the source (``x_j``) and its local states at the target (``x_i``), never for a state that happens to be called ``x``."""


def transmitted_states(model, coupling=None) -> list[str]:
    """The states a node of *model* transmits through *coupling*, in the order the gathered rows hold them.

    The coupling's declared ``incoming_states`` that *model* declares, else the states *model* flags ``coupling_variable``, else the one state of a one-state model; empty where none of these says. Without a *model*, the declared states as written. `x_j` in a coupling expression is the placeholder for these states, never a state named ``x``.
    """
    declared = _names(getattr(coupling, "incoming_states", None))
    if model is None:
        return declared
    names = list(model.state_variables.keys())
    declared = [s for s in declared if s in names]
    if declared:
        return declared
    flagged = [name for name, sv in model.state_variables.items() if getattr(sv, "coupling_variable", False)]
    if flagged:
        return flagged
    return names if len(names) == 1 else []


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
        return _is_list(self.pre)

    @property
    def rows(self) -> int:
        """The rows of the coupling's output: one per declared output where it names them, else one per gathered state where the pre-expression reads ``x_j`` unindexed, so it applies to every gathered state as TVB applies a coupling to every coupling variable; one otherwise."""
        if self.outputs:
            return len(self.outputs)
        if self.is_list or not re.search(r"\bx_j\b(?!\s*\[)", self.pre):
            return 1
        return len(self.gathered)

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
    """*coupling* bound to *model* (`CouplingBinding`); *model* is ``None`` for a coupling read on its own, whose declared states stand for the model's.

    Raises:
        ValueError: A local state *model* does not declare, or a state the pre-expression reads at the source, by its bare name or as ``<state>_j``, that the coupling does not transmit, a local state included: every backend would bind it differently or not at all.
    """
    from tvbo.templates.base.utils import parse_list_elements, referenced

    incoming = _names(getattr(coupling, "incoming_states", None))
    local = _names(getattr(coupling, "local_states", None))
    states = list(model.state_variables) if model is not None else list(dict.fromkeys(incoming + local))
    gathered = transmitted_states(model, coupling)
    declared = list(dict.fromkeys(incoming + local))

    unknown = [s for s in local if s not in states]
    if unknown:
        raise ValueError(
            f"coupling `local_states` names {unknown}, which the model does not declare as state variables ({states}); a local state is the target node's own state, so it must be one of them."
        )

    pre = str(coupling.pre_expression.rhs) if coupling.pre_expression else ""
    post = str(coupling.post_expression.rhs) if coupling.post_expression else ""
    read_bare = [s for s in referenced(states, pre) if s not in PLACEHOLDERS]
    read_source = [s for s in states if f"{s}_j" not in PLACEHOLDERS and referenced([f"{s}_j"], pre)]
    ungathered = [s for s in dict.fromkeys(read_bare + read_source) if s not in gathered]
    if ungathered:
        raise ValueError(
            f"coupling `pre_expression` reads {ungathered} at the source, by bare name or as `<state>_j`, but only {gathered} are transmitted, so there is no gathered row for them. List them in the coupling's `incoming_states` (or mark them `coupling_variable: true` on the model), or read the target's own value as {[s + '_i' for s in ungathered]}."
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
        components=len(parse_list_elements(pre.strip())) if _is_list(pre) else 1,
        reads_x_i=bool(referenced(["x_i"], pre)),
        reads_x_j=bool(referenced(["x_j"], pre) or bare or source),
        post_reads_x_i=bool(referenced(["x_i"], post)),
        parameters=MappingProxyType({str(name): p.value for name, p in (coupling.parameters or {}).items()}),
        delayed=bool(getattr(coupling, "delayed", False)),
    )


def _names(states) -> list[str]:
    """Declared coupling states as names, each once, in order."""
    return list(dict.fromkeys(s if isinstance(s, str) else getattr(s, "name", str(s)) for s in as_list(states)))


def _is_list(expression: str) -> bool:
    """Whether *expression* is a list literal of components."""
    text = expression.strip()
    return text.startswith("[") and text.endswith("]")


def wiring(model, couplings: Mapping[str, Any]) -> dict[str, tuple[str, int]]:
    """Which of *couplings*, by key, feeds each coupling input of *model*, and which row of its output (`CouplingBinding.rows`).

    An input names its coupling by ``source``, else shares a coupling's key. The inputs left are fed by the one coupling left, the k-th of them its k-th row where its output has several, as TVB hands a model the coupling of its k-th coupling variable, and its one row each otherwise; or, where as many couplings as inputs are left, one each in declaration order. A local input (`is_local_coupling`) is a node's own coupling, which no network coupling feeds.

    Raises:
        ValueError: The one coupling left has several rows, but fewer than the inputs it is left to feed.
    """
    from tvbo.templates.base.utils import is_local_coupling

    inputs = (
        {name: ci for name, ci in (getattr(model, "coupling_inputs", None) or {}).items() if not is_local_coupling(name, ci)}
        if model is not None
        else {}
    )
    fed: dict[str, tuple[str, int]] = {}
    if not inputs or not couplings:
        return fed
    for name, coupling_input in inputs.items():
        source = getattr(coupling_input, "source", None)
        if source in couplings:
            fed[name] = (source, 0)
    for name in inputs:
        if name not in fed and name in couplings:
            fed[name] = (name, 0)
    left = [name for name in inputs if name not in fed]
    unused = [key for key in couplings if key not in {key for key, _ in fed.values()}]
    if len(unused) == 1 and left:
        key = unused[0]
        binding = bind(model, couplings[key])
        if 1 < binding.rows < len(left):
            raise ValueError(
                f"coupling {key!r} applies its pre-expression to each of the states it gathers, {list(binding.gathered)}, one row each, and is left to feed the {len(left)} coupling inputs {left}, more than it has rows. Declare one incoming state per input, or a coupling of its own for each input past them, named by the input's `source`."
            )
        fed.update({name: (key, k if binding.rows > 1 else 0) for k, name in enumerate(left)})
    elif len(unused) == len(left):
        fed.update({name: (key, 0) for name, key in zip(left, unused, strict=True)})
    return fed


def accumulated_states(model, couplings: Mapping[str, Any]) -> dict[str, str]:
    """The state each coupling input of *model* reads at the source, for a backend that lowers every coupling as the weighted sum of one transmitted state: the k-th state its coupling transmits where `wiring` feeds the inputs row by row, the first otherwise. An input no coupling feeds, or one whose coupling transmits nothing, reads none."""
    gathered = {key: transmitted_states(model, coupling) for key, coupling in couplings.items()}
    return {name: gathered[key][row] for name, (key, row) in wiring(model, couplings).items() if gathered[key]}
