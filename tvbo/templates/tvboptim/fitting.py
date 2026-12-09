# Copyright Berlin Institute of Health / Charité University Medicine Berlin Department of Neurology and Experimental Neurology Brain Simulation Section

"""Multi-start gradient fits for generated tvboptim scripts (`Optimization.starts`).

Many fits of one loss, each from its own start and with its own noise key, run as one loop over the optimizer's steps whose every step maps all fits ("lanes") at once, so a fit is the same whether it runs alone or beside others and every lane keeps its full history. tvboptim's ``OptaxOptimizer`` refuses callbacks under a trace and records no history there, so the lanes take its step in a loop of their own, written with tvboptim's public state partitioning, optax and equinox's pytree partition alone.
"""

from __future__ import annotations

import copy
import logging
import zlib
from operator import attrgetter
from typing import Any

import numpy as np

from tvbo.utils import Bunch

logger = logging.getLogger("tvbo.run")


def uniform_starts(seed: int, n: int, bounds: dict[str, tuple]) -> dict[str, np.ndarray]:
    """*n* starts of every free parameter, uniform between its bounds, keyed by its keypath.

    *bounds* maps a keypath to ``(lo, hi, shape)``; every element of a parameter of shape *shape* is drawn on its own, giving ``(n, *shape)``. Each parameter draws from its own stream, keyed by *seed* and the keypath, so its starts do not depend on which other parameters are fitted or on their order.
    """
    return {
        path: np.random.default_rng([int(seed), zlib.crc32(path.encode())]).uniform(
            float(lo), float(hi), size=(int(n), *tuple(shape))
        )
        for path, (lo, hi, shape) in bounds.items()
    }


def lane_state(state: Any, paths: list[str], starts: dict[str, Any], repetitions: int) -> Any:
    """A copy of the marked *state* whose free parameters at *paths* carry a leading lane axis of starts × *repetitions* lanes.

    Lane ``s * repetitions + r`` holds start ``s``. A parameter *starts* names takes its values from there, ``(n starts, ...)``, a value per start broadcast over the parameter's own shape (one scalar per grid cell for a per-node parameter); any other keeps the value it has in every lane. *starts* may be empty, for one start at the state's own values.
    """
    import jax.numpy as jnp

    lanes = copy.deepcopy(state)
    n_starts = len(next(iter(starts.values()))) if starts else 1
    for path in paths:
        parameter = attrgetter(path)(lanes)
        value = jnp.asarray(parameter.value)
        if path in starts:
            start = jnp.asarray(starts[path], dtype=value.dtype)
            start = start.reshape(start.shape + (1,) * (value.ndim + 1 - start.ndim))
            parameter.value = jnp.repeat(jnp.broadcast_to(start, (n_starts, *value.shape)), int(repetitions), axis=0)
        else:
            parameter.value = jnp.broadcast_to(value, (n_starts * int(repetitions), *value.shape))
    return lanes


def select_lane(lanes: Any, paths: list[str], lane: int, key: Any = None) -> Any:
    """A copy of the lane state *lanes* holding lane *lane* alone at every free parameter at *paths*: one fit, as a single fit's state, integrating with the lane's noise *key* when one is given."""
    chosen = copy.deepcopy(lanes)
    for path in paths:
        parameter = attrgetter(path)(chosen)
        parameter.value = parameter.value[int(lane)]
    if key is not None:
        chosen.noise.key = key
    return chosen


def _value_and_grad(fun, mode: str):
    """The loss and its gradient in the first argument, by reverse-mode (``rev``) or forward-mode (``fwd``) differentiation, as `OptaxOptimizer.run` computes them."""
    import jax

    if mode == "rev":
        return jax.value_and_grad(fun)
    if mode == "fwd":
        jacobian = jax.jacfwd(fun)
        return lambda *args: (fun(*args), jacobian(*args))
    raise ValueError(f"Unknown mode: {mode}")


def fit_lanes(
    loss_fn,
    state: Any,
    tx: Any,
    *,
    keys: Any = None,
    max_steps: int,
    save_every: int,
    n_parallel: Any = "auto",
    mode: str = "rev",
    wall_time_budget: float | None = None,
) -> tuple[Any, dict]:
    """Fit every lane of *state* at once, and record each lane's loss and parameters at the saved steps.

    *state* is a marked state whose free parameters carry a leading lane axis (`lane_state`); lane i fits from its values at index i. *keys*, when given, holds one noise key per lane, written to the lane's ``noise.key``. Each step is the one `OptaxOptimizer.run` takes, the loss and its gradient at the lane's parameters and then *tx*'s update, so a lane walks the path a single fit from its start walks, and lanes share nothing, a gradient clip's norm included. The lanes are mapped by ``jax.lax.map``, *n_parallel* of them vectorised at a time, resolved as `Exploration.n_parallel` is (``auto`` against the memory one lane's step needs, estimated only where there is more than one lane to vectorise). The arrays of the state's static part, the graph's weights, delays and history among them, are arguments of the compiled step and loss, as `OptaxOptimizer.run` hands them to its own, and not constants compiled into each.

    A step is saved when its index is a multiple of *save_every*, as tvboptim's saving callbacks save it: the loss before the step's update and the parameters after it, with the wall-clock seconds since the loop began. The steps are timed, and with *wall_time_budget* stopped, by `WallClock.timed_step`, the rule a single fit's `WallTimeCallback` follows. Once the loop ends, each lane's loss is evaluated once more at its fitted parameters under its own key, since the last saved loss is the one before the last saved update.

    Returns:
        The lane state at the fitted values, and a record of ``step`` (the saved step indices), ``loss`` (saved steps × lanes), ``parameters`` (the differentiable part of the state at each saved step, its leaves lanes first), ``wall_time`` (one per saved step), ``stopped_at`` (the step the budget stopped, None when the fit ran its steps) and ``final_loss`` (each lane's loss at its fitted parameters).
    """
    import equinox as eqx
    import jax
    import optax
    from tvboptim.types.stateutils import combine_state, partition_state

    from tvbo.templates.tvboptim.callbacks import WallClock, _is_auto, estimate_per_cell_bytes, resolve_n_vmap

    diff, static = partition_state(state)
    shared, fixed = eqx.partition(static, eqx.is_array)

    def lane_loss(lane_diff, key, shared):
        lane = combine_state(lane_diff, eqx.combine(shared, fixed))
        if key is not None:
            lane.noise.key = key
        return loss_fn(lane)

    value_and_grad = _value_and_grad(lane_loss, mode)

    def lane_step(lane, shared):
        lane_diff, opt_state, key = lane
        loss, grads = value_and_grad(lane_diff, key, shared)
        updates, opt_state = tx.update(
            grads, opt_state, lane_diff, value=loss, grad=grads, value_fn=lambda p: lane_loss(p, key, shared)
        )
        return optax.apply_updates(lane_diff, updates), opt_state, loss

    opt_state = jax.vmap(tx.init)(diff)
    n_lanes = len(jax.tree.leaves(diff)[0])
    per_lane = None
    if _is_auto(n_parallel) and n_lanes > 1:
        first = jax.tree.map(lambda leaf: leaf[0], (diff, opt_state, keys))
        per_lane = estimate_per_cell_bytes(lambda args: lane_step(*args), (first, shared))
    n_vmap = resolve_n_vmap(n_parallel, n_lanes, per_lane, n_pmap=1)  # the lanes run on one device
    step = jax.jit(lambda d, o, k, s: jax.lax.map(lambda lane: lane_step(lane, s), (d, o, k), batch_size=n_vmap))
    logger.info("  %d fits, %d vectorised at a time, %d steps each", n_lanes, n_vmap, max_steps)

    record = {"step": [], "loss": [], "parameters": [], "wall_time": [], "stopped_at": None}
    clock = WallClock()
    for i in range(int(max_steps)):
        diff, opt_state, loss = step(diff, opt_state, keys, shared)
        elapsed, saved, stop = clock.timed_step(i, save_every, wall_time_budget, diff)
        if saved or stop:
            record["step"].append(i)
            record["loss"].append(loss)
            record["parameters"].append(diff)
            record["wall_time"].append(elapsed)
            logger.info("  step %d/%d: lowest loss %.6g (%.3g s)", i, max_steps, float(np.nanmin(np.asarray(loss))), elapsed)
        if stop:
            record["stopped_at"] = i
            logger.info("  wall-time budget of %.6g s used up after step %d", wall_time_budget, i)
            break
    final_loss = jax.jit(lambda d, k, s: jax.lax.map(lambda lane: lane_loss(*lane, s), (d, k), batch_size=n_vmap))
    record["final_loss"] = final_loss(diff, keys, shared)
    return combine_state(diff, static), record


def lowest_loss(final: np.ndarray) -> int:
    """The flat index of the lowest finite loss in *final*, 0 where none is finite."""
    return int(np.nanargmin(final)) if np.isfinite(final).any() else 0


def starts_result(fitted: Any, record: dict, paths: list[str], starts: dict[str, Any], repetitions: int) -> Bunch:
    """Every fit of a multi-start run laid out on a start and a repetition axis.

    *fitted* and *record* are what `fit_lanes` returned for a lane state built by `lane_state` from *starts* and *repetitions*. Holds ``loss_trajectory`` (start, repetition, step), ``step`` (the optimizer step of each saved record), ``final_loss`` (start, repetition, the loss at the fitted parameters), ``fitted`` and ``history`` (keypath → (start, repetition, ...) and (start, repetition, step, ...), the values the fit used, bounds applied), ``start`` (keypath → (start, ...), the starts *starts* names), and ``selected`` and ``selected_lane``, the position and lane of the fit with the lowest final loss.
    """
    import jax.numpy as jnp

    losses = np.asarray(record["loss"], dtype=float)
    shape = (losses.shape[1] // int(repetitions), int(repetitions))

    def by_lane(values):
        return values.reshape(shape + values.shape[1:])

    loss = by_lane(losses.T)
    final = by_lane(np.asarray(record["final_loss"], dtype=float))
    best = lowest_loss(final)
    history = {
        path: by_lane(
            np.moveaxis(np.stack([np.asarray(jnp.asarray(attrgetter(path)(saved))) for saved in record["parameters"]]), 0, 1)
        )
        for path in paths
    }
    return Bunch(
        loss_trajectory=loss,
        step=np.asarray(record["step"], dtype=int),
        final_loss=final,
        fitted={path: by_lane(np.asarray(jnp.asarray(attrgetter(path)(fitted)))) for path in paths},
        history=history,
        start={path: np.asarray(values, dtype=float) for path, values in starts.items()},
        selected=np.unravel_index(best, shape),
        selected_lane=best,
    )


def seeded_fits_result(rows: list, fitted: dict[str, str], final: dict[str, str], starts: dict[str, Any]) -> Bunch:
    """The fits a refinement ran from the points of a front, laid out as `starts_result` lays out a multi-start run: one start per seed and one repetition.

    *rows* holds what each seed's fit returned, in the order of the front. *fitted* maps the keypath of each free parameter to the field of a row that holds its fitted value, *final* each observation to the field that holds its value at the fitted parameters, and *starts* the keypath of each seeded parameter to the values the fits started from. Beside what `starts_result` holds, the result holds ``final`` (observation → (start, repetition, ...)). Its ``loss_trajectory`` is None and its ``history`` empty, because a fit traced once per seed records no step.
    """

    def by_lane(field):
        return np.stack([np.asarray(getattr(row, field), dtype=float) for row in rows])[:, None]

    final_loss = by_lane("final_loss")
    best = lowest_loss(final_loss)
    return Bunch(
        loss_trajectory=None,
        final_loss=final_loss,
        fitted={path: by_lane(field) for path, field in fitted.items()},
        final={observation: by_lane(field) for observation, field in final.items()},
        history={},
        start={path: np.asarray(values, dtype=float) for path, values in starts.items()},
        selected=(best, 0),
        selected_lane=best,
    )
