"""The elaborated form of an experiment: the same schema, with what the canonical record leaves implicit stated.

`elaborate` never changes the record it is given. It resolves a copy that holds the original's arrays, so an experiment over a large network or cohort is elaborated without copying its data.
"""

from __future__ import annotations

import copy

import numpy as np


def elaborate(experiment):
    """A new experiment with *experiment*'s couplings, events and delay flags resolved, as a run or a render resolves them; *experiment* is left as it was.

    Each coupling reads the states the model flags when it declares none, a model whose coupling inputs need a coupling gets the default one, a declared stimulus is lowered to the names and node indices code generation reads, and the delay flags are switched off where the network has no delays. Elaborating an elaborated experiment changes nothing.
    """
    elaborated = shared_copy(experiment)
    elaborated.configure()
    return elaborated


def shared_copy(record):
    """A deep copy of *record* that holds the same arrays as *record*: a NumPy array, a JAX array or an xarray object it reaches through records, mappings and sequences is the copy's as well, everything else is copied."""
    from pydantic import BaseModel

    memo: dict[int, object] = {}
    seen: set[int] = set()
    pending = [record]
    while pending:
        value = pending.pop()
        if id(value) in seen:
            continue
        seen.add(id(value))
        if _is_array(value):
            memo[id(value)] = value
        elif isinstance(value, dict):
            pending.extend(value.values())
        elif isinstance(value, (list, tuple, set, frozenset)):
            pending.extend(value)
        elif isinstance(value, BaseModel):
            pending.extend(vars(value).values())
            pending.extend((value.__pydantic_private__ or {}).values())
    return copy.deepcopy(record, memo)


def _is_array(value) -> bool:
    """Whether *value* is array data that a copy shares rather than duplicates."""
    if isinstance(value, np.ndarray):
        return True
    module = type(value).__module__
    return module.startswith(("jax", "jaxlib", "xarray"))
