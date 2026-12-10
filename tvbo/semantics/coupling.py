"""What a coupling reads of the nodes it connects, decided once for every backend.

`transmitted_states` names the states a coupling gathers from the source node, and `bind` binds every name its expressions read: the coupling contract every backend translates (CS1).
"""

from __future__ import annotations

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

    ``x_j`` stands for the ``gathered`` states of the source node, row by row, and ``x_i`` for the ``local`` states of the target node, the gathered ones where the coupling declares no local states (`x_i_states`); and ``states`` the states it declares, incoming then local. The pre-expression reads a gathered state at the source by its bare name (``bare``) or as ``<state>_j`` (``source``), and a declared state at the target as ``<state>_i`` (``target``); the post-expression reads a declared state at the target as ``<state>_i`` (``post_target``), and ``x_i`` where ``post_reads_x_i``; ``reads_x_i`` and ``reads_x_j`` say whether the pre-expression reads the target's rows and the source's. ``x_j`` and ``x_i`` are always the placeholders, so a state called ``x`` is reached as ``x_j[k]``. ``pre`` and ``post`` are the two expressions as written; a pre-expression of several ``components`` is a list, summed component by component into ``gx_0``, ``gx_1`` and so on. ``parameters`` are the coupling's parameter values, and ``delayed`` whether it reads delayed states.
    """

    gathered: tuple[str, ...]
    local: tuple[str, ...]
    states: tuple[str, ...]
    bare: tuple[str, ...]
    source: tuple[str, ...]
    target: tuple[str, ...]
    post_target: tuple[str, ...]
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
        ValueError: A local state *model* does not declare, or a state the pre-expression reads by its bare name, which is the source's, that the coupling does not transmit, a local state included: every backend would bind it differently or not at all.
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
    ungathered = [s for s in read_bare if s not in gathered]
    if ungathered:
        raise ValueError(
            f"coupling `pre_expression` reads {ungathered} by bare name, which is a source state, but only {gathered} are transmitted, so there is no gathered row for them. List them in the coupling's `incoming_states` (or mark them `coupling_variable: true` on the model), or read the target's own value as {[s + '_i' for s in ungathered]}."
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
