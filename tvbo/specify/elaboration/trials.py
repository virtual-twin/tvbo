"""A network drawn anew for every trial, and the seed each draw takes."""

from contextlib import contextmanager
from contextvars import ContextVar

import numpy as np

from tvbo.specify.elaboration.values import run_seed

_RANDOM_SEED: ContextVar[int | None] = ContextVar("tvbo_network_random_seed", default=None)
TRIAL: ContextVar[int | None] = ContextVar("tvbo_network_trial", default=None)


@contextmanager
def drawing_from(seed: int | None):
    """Within the block, a network that keeps a random subset of its source's nodes draws it from *seed*, the ``execution.random_seed`` of the experiment building it. ``None`` states nothing, so the block sees whatever an enclosing one stated."""
    if seed is None:
        yield
        return
    token = _RANDOM_SEED.set(int(seed))
    try:
        yield
    finally:
        _RANDOM_SEED.reset(token)


def random_seed() -> int:
    """The seed a network's random subset is drawn from: the one :func:`drawing_from` states, else the one an experiment that declares none runs on (`run_seed`)."""
    seed = _RANDOM_SEED.get()
    return run_seed(None) if seed is None else seed


def realised_per_trial(network) -> bool:
    """Whether *network* is built anew for each trial of an ``n_trials`` ensemble (``realisation: trial``)."""
    return "trial" in str(getattr(network, "realisation", None) or "")


def trial_seed(seed: int, trial: int) -> int:
    """The seed a seeded part of a network realised per trial is called with for trial *trial*: numpy's `SeedSequence` of the declared *seed* and the trial index, a 32-bit integer that depends on that pair alone, never on the other trials or the order they run in."""
    return int(np.random.SeedSequence([int(seed), int(trial)]).generate_state(1)[0])


@contextmanager
def realising(trial: int):
    """Within the block, a network realised per trial builds the realisation of trial *trial*."""
    token = TRIAL.set(int(trial))
    try:
        yield
    finally:
        TRIAL.reset(token)


def realised_trial(network) -> int | None:
    """The trial whose realisation *network* builds: the one :func:`realising` names, else trial 0, which the base run integrates and a result freezes beside it; None on a network built once per run."""
    return (TRIAL.get() or 0) if realised_per_trial(network) else None
