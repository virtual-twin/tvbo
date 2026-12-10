"""What a coupling reads of the nodes it connects, decided once for every backend."""

from __future__ import annotations

from tvbo.utils import as_list


def transmitted_states(model, coupling=None) -> list[str]:
    """The states a node of *model* transmits through *coupling*, in the order the gathered rows hold them.

    The coupling's declared ``incoming_states`` that *model* declares, else the states *model* flags ``coupling_variable``, else the one state of a one-state model; empty where none of these says. Without a *model*, the declared states as written. `x_j` in a coupling expression is the placeholder for these states, never a state named ``x``.
    """
    declared = list(
        dict.fromkeys(
            s if isinstance(s, str) else getattr(s, "name", str(s))
            for s in as_list(getattr(coupling, "incoming_states", None))
        )
    )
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
