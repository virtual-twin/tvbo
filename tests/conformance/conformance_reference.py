"""What each conformance fixture must produce, computed here from its mathematics alone.

Nothing in this module reads a fixture or imports tvbo: every number a fixture declares is repeated as a literal, and every trajectory is a closed form or a plain numpy recursion of the declared scheme. A backend is held to these values, so they are the specification's meaning written a second time, by hand.

The conventions they encode, which `tvbo.generate.backends.base.BaseAdapter.get_integration_info` and the schema state:

- A run integrates `transient_time + duration` in one pass and hands back the last `duration`.
- Sample `k` of the measured window is the state after step `k`, stamped `k * dt`, for `k = 1 .. duration / dt`.
- An edge `source -> target` with weight `w` adds `w * pre(x_source, x_target)` to the target's sum, and the coupling keyed by an input's name feeds that input.
- A coupling that declares no incoming state transmits the states the model flags `coupling_variable`, else the one state of a one-state model.
- A delayed edge reads its source `length / conduction_speed` earlier, and before the run the source holds its initial state.
- An event's equation is evaluated at the time a step starts from.
- A noise amplitude `sigma` means `dx = f dt + sigma dW`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

DT = 0.125
X0 = np.array([1.0, 2.0, -1.0])
EDGES = ((0, 1, 0.5), (1, 0, 0.25), (1, 2, 0.75), (2, 0, 0.125))
DELAY_STEPS = (2, 3, 4, 2)
SIGMA = 0.5


@dataclass(frozen=True)
class Expected:
    """One fixture's measured window: each state variable as ``[time, node]``, the time stamps, and each observation as ``(values, time stamps)``."""

    states: dict[str, np.ndarray]
    time: np.ndarray
    observations: dict[str, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)


@dataclass(frozen=True)
class ExpectedMoments:
    """A stochastic fixture's stationary mean and variance of one state variable, pooled over nodes and samples."""

    state: str
    mean: float
    variance: float


def _weights() -> np.ndarray:
    """``w[target, source]`` of the three-node fixtures."""
    w = np.zeros((3, 3))
    for source, target, weight in EDGES:
        w[target, source] = weight
    return w


def _euler(rhs, x0, steps: int) -> np.ndarray:
    """``steps + 1`` states of ``x' = rhs(x, n)`` under the explicit Euler scheme, the initial state first."""
    xs = [np.asarray(x0, dtype=float)]
    for n in range(steps):
        xs.append(xs[-1] + DT * rhs(xs[-1], n))
    return np.stack(xs)


def _measured(trajectory: np.ndarray, transient_steps: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """The samples after the transient as ``[time, node]``, with their time stamps."""
    window = trajectory[transient_steps + 1 :]
    window = window.reshape(len(window), -1)
    return window, DT * np.arange(1, len(window) + 1)


def _decay(factor: float, steps: int) -> np.ndarray:
    return factor ** np.arange(steps + 1)


def window() -> Expected:
    x, t = _measured(_decay(1 - DT, 12), transient_steps=4)
    return Expected({"x": x}, t)


def solver_heun() -> Expected:
    x, t = _measured(_decay(1 - DT + DT**2 / 2, 8))
    return Expected({"x": x}, t)


def solver_rk4() -> Expected:
    x, t = _measured(_decay(1 - DT + DT**2 / 2 - DT**3 / 6 + DT**4 / 24, 8))
    return Expected({"x": x}, t)


def time_dependent() -> Expected:
    """``x' = t - x`` from ``x(-0.5) = 1``: the scheme is exact on the particular solution ``t - 1``, and the rest decays by its factor."""
    t = DT * np.arange(-4, 9)
    decay = _decay(1 - DT + DT**2 / 2 - DT**3 / 6 + DT**4 / 24, 12)
    x, measured = _measured(t - 1 + 2.5 * decay, transient_steps=4)
    return Expected({"x": x}, measured)


def coupling_linear() -> Expected:
    w = _weights()
    x, t = _measured(_euler(lambda x, n: -x + 0.5 * (w @ x), X0, 8))
    return Expected({"x": x}, t)


def coupling_local_state() -> Expected:
    w = _weights()

    def rhs(x, n):
        summed = (w * np.sin(x[None, :] - x[:, None])).sum(axis=1)
        return -x + 0.5 * summed + 0.25 * x

    x, t = _measured(_euler(rhs, X0, 8))
    return Expected({"x": x}, t)


def coupling_named_rows() -> Expected:
    w = _weights()

    def rhs(state, n):
        x, y = state
        return np.stack([-x + 0.5 * (w @ x), -y + 2.0 * 0.5 * (w @ y)])

    trajectory = _euler(rhs, np.stack([np.ones(3), np.full(3, 0.5)]), 8)
    x, t = _measured(trajectory[:, 0])
    y, _ = _measured(trajectory[:, 1])
    return Expected({"x": x, "y": y}, t)


def coupling_named_states() -> Expected:
    w = _weights()
    u, t = _measured(_euler(lambda u, n: -u + 0.5 * (w * (u[None, :] - 0.5 * u[:, None])).sum(axis=1), np.ones(3), 8))
    return Expected({"u": u}, t)


def coupling_nothing_gathered() -> Expected:
    """A model of two states flags no coupling variable, so on one node its default coupling gathers nothing and the input ``c`` reads zero."""
    states, t = _measured(_euler(lambda s, n: np.array([-s[0] + s[1], -s[1]]), [1.0, 0.5], 8))
    return Expected({"x": states[:, :1], "y": states[:, 1:]}, t)


def per_node() -> Expected:
    rates = np.array([0.5, 1.0, 2.0])
    x, t = _measured(_euler(lambda x, n: -rates * x, X0, 8))
    return Expected({"x": x}, t)


def delay() -> Expected:
    xs = [X0.copy()]
    for n in range(8):
        summed = np.zeros(3)
        for (source, target, weight), steps in zip(EDGES, DELAY_STEPS, strict=True):
            summed[target] += weight * xs[max(n - steps, 0)][source]
        xs.append(xs[-1] + DT * (-xs[-1] + 0.5 * summed))
    x, t = _measured(np.stack(xs))
    return Expected({"x": x}, t)


def stimulus() -> Expected:
    def pulse(n):
        return 2.0 if 0.25 <= n * DT < 0.25 + 0.375 else 0.0

    x, t = _measured(_euler(lambda x, n: -x + pulse(n), np.array([1.0]), 8))
    return Expected({"x": x}, t)


def observations() -> Expected:
    x, t = _measured(_decay(1 - DT, 12), transient_steps=4)
    pairs = x.reshape(4, 2, 1)
    return Expected(
        {"x": x},
        t,
        {"every_other": (pairs[:, 1], t[1::2]), "averaged": (pairs.mean(axis=1), DT * 1.5 + 0.25 * np.arange(4))},
    )


def two_inputs() -> Expected:
    w = _weights()

    def rhs(state, n):
        x, y = state
        return np.stack([-x + 2.0 * (w @ y), -y + 0.25 * (w @ x)])

    trajectory = _euler(rhs, np.stack([X0, np.full(3, 0.5)]), 8)
    x, t = _measured(trajectory[:, 0])
    y, _ = _measured(trajectory[:, 1])
    return Expected({"x": x, "y": y}, t)


def ornstein_uhlenbeck() -> ExpectedMoments:
    """The Euler-Maruyama recursion ``x' = (1 - dt) x + sigma sqrt(dt) xi`` has the stationary variance ``sigma^2 dt / (1 - (1 - dt)^2)``."""
    return ExpectedMoments("x", 0.0, SIGMA**2 * DT / (1 - (1 - DT) ** 2))


EXPECTED = {
    "window": window,
    "solver_heun": solver_heun,
    "solver_rk4": solver_rk4,
    "time_dependent": time_dependent,
    "coupling_linear": coupling_linear,
    "coupling_undeclared_states": coupling_linear,
    "coupling_local_state": coupling_local_state,
    "coupling_named_rows": coupling_named_rows,
    "coupling_named_states": coupling_named_states,
    "coupling_nothing_gathered": coupling_nothing_gathered,
    "per_node": per_node,
    "delay": delay,
    "stimulus": stimulus,
    "observations": observations,
    "two_inputs": two_inputs,
    "noise_per_variable": ornstein_uhlenbeck,
    "noise_integration": ornstein_uhlenbeck,
}
