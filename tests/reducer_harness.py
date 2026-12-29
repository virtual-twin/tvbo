"""The code of one streaming reducer and the module scope it runs in.

A reducer is emitted as one ``<%def>`` and exercised here on its own, so the module-level helpers it calls, the measurement-anchored output grid and the ring a kernel starts warm, are not in the namespace unless something puts them there. Both are rendered from the template the backend emits them from, so a harness never tests a stale copy.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from tvbo.common.templates import render_def
from tvbo.generate.backends.tvboptim.program.reducers import reducer

TEMPLATE = "tvbo-tvboptim-reducers.py.mako"


def reducer_source(red: dict, name: str = "obs", column: int = 0, dt: float = 1.0) -> str:
    """The code of the reducer the reduction *red* resolves to, for the observation *name* read from the recorded *column*."""
    return render_def(TEMPLATE, "reducer", r=reducer(red, name, column, dt))


def reducer_namespace(**extra) -> dict:
    """A namespace holding the reducer's module-level dependencies, and what the reducer under test needs beyond them, bound as the emitted module binds it: a kernel function, a loaded constant."""
    namespace = {"jnp": jnp, "jax": jax}
    exec(compile(render_def(TEMPLATE, "clock_helpers"), "<clock_helpers>", "exec"), namespace)
    namespace.update(extra)
    return namespace


def reducer_factory(red: dict, name: str = "obs", column: int = 0, dt: float = 1.0, **extra):
    """The factory the emitted reducer of *red* defines."""
    namespace = reducer_namespace(**extra)
    exec(compile(reducer_source(red, name, column, dt), f"<reducer {name}>", "exec"), namespace)
    return namespace[f"_reduction_{name}"]
