# Copyright Berlin Institute of Health / Charité University Medicine Berlin Department of Neurology and Experimental Neurology Brain Simulation Section

"""Runtime callbacks for generated tvboptim scripts.

Imported by the generated experiment/optimization scripts (which always run with tvboptim available), so this module may depend on tvboptim. It routes optimizer progress through the central ``tvbo.run`` logger (see :mod:`tvbo.common.log`), so one switch — ``TVBO_LOG_LEVEL`` / ``tvbo.set_log_level`` / the CLI ``--quiet`` — governs it exactly as it governs the rest of a run.
"""

from __future__ import annotations

import logging
import os
import time
from collections.abc import Iterator
from contextlib import contextmanager

from tvboptim.optim.callbacks import AbstractCallback

from tvbo.common.machine import usable_cpu_count

logger = logging.getLogger("tvbo.run")


# n_parallel:auto bounds (see resolve_n_vmap / estimate_per_cell_bytes); explicit int bypasses.
AUTO_NVMAP_CAP = 64
AUTO_NVMAP_MEM_BUDGET_GB = 2.0


def _env_positive(name, cast, default):
    """Read env var ``name`` as ``cast`` if it is a positive value, else ``default``."""
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        val = cast(raw)
    except (ValueError, TypeError):
        val = 0
    if val > 0:
        return val
    logger.warning("Ignoring %s=%r (want a positive number); using default %s.", name, raw, default)
    return default


def auto_nvmap_cap() -> int:
    """Cell-count cap for ``n_parallel: auto``, overridable via ``TVBO_NVMAP_AUTO_CAP``.

    Read at call time so the environment variable takes effect per run. Falls back to :data:`AUTO_NVMAP_CAP` if the variable is unset or not a positive integer.
    """
    return int(_env_positive("TVBO_NVMAP_AUTO_CAP", int, AUTO_NVMAP_CAP))


def auto_nvmap_budget_bytes() -> int:
    """Batch working-memory budget for ``n_parallel: auto``, in bytes.

    Overridable via ``TVBO_NVMAP_MEM_BUDGET_GB`` (default :data:`AUTO_NVMAP_MEM_BUDGET_GB`).
    Bounds the live batch (``shared_ram_devices × n_vmap × per-cell-bytes``) so auto-vectorisation cannot blow up peak memory on a large-per-cell model.
    """
    return int(_env_positive("TVBO_NVMAP_MEM_BUDGET_GB", float, AUTO_NVMAP_MEM_BUDGET_GB) * (1024**3))


def nvmap_hard_cap() -> int | None:
    """Hard ceiling on the resolved vmap width, from ``TVBO_NVMAP_MAX`` (unset → no cap).

    Unlike the auto-mode budget this also caps an *explicit* ``n_parallel``, so a failed cell can be retried with a smaller on-device batch (the workflow escalation exports a shrinking value per attempt) or an operator can pin a smaller GPU — both without re-emitting the kit. Read at call time so the retry's value takes effect.
    ``0``/negative/unset all mean "no cap" (the escalation's attempt-1 sentinel), so a bare ``0`` is honoured silently rather than warned about.
    """
    raw = os.environ.get("TVBO_NVMAP_MAX")
    try:
        cap = int(raw) if raw and raw.strip() else 0
    except ValueError:
        cap = 0
    return cap if cap > 0 else None


def _devices():
    """JAX's device list, or ``()`` when JAX or the list is unavailable."""
    try:
        import jax

        return tuple(jax.devices())
    except Exception:
        return ()


def _all_cpu(devices) -> bool:
    """True when every device is a CPU device, i.e. logical slices of one host rather than independent hardware."""
    return bool(devices) and all(getattr(d, "platform", None) == "cpu" for d in devices)


def shared_ram_device_count() -> int:
    """Number of devices whose per-cell batches share one physical RAM pool.

    CPU host-replication (``xla_force_host_platform_device_count``) fans one host's RAM across N logical devices, so a pmapped batch holds ``N × n_vmap`` cells in the *same* RAM. Real GPU/TPU devices each have independent memory (only ``n_vmap`` cells apiece), so returns 1 there. Scales the ``n_parallel: auto`` memory budget (see :func:`resolve_exploration_n_vmap`). Returns 1 if JAX or the device list is unavailable.
    """
    devices = _devices()
    return len(devices) if _all_cpu(devices) else 1


def resolve_exploration_n_pmap(grid_n, n_vmap) -> int:
    """Number of pmap replicas to fan an exploration grid across.

    CPU replicas are bounded by the host's usable cores: ``xla_force_host_platform_device_count`` slices one machine into logical devices, so replicas beyond its cores contend for the same silicon instead of adding compute — eight replicas each running their own scan loop across two cores are far slower than two. Below that bound the slices do buy parallelism, since one cell's integration rarely saturates a large node. Real accelerators keep their full count, each having its own hardware — the mirror of :func:`shared_ram_device_count`, which reads the same slicing for memory.

    Bounded again by the work itself: at *n_vmap* cells per chunk a grid of *grid_n* needs ``ceil(grid_n / n_vmap)`` chunks, and replicas past that only pad the batch with cells nobody asked for.

    Clamping only ever lowers the replica count, so the ``n_parallel: auto`` memory budget (resolved against :func:`shared_ram_device_count`) stays an upper bound on the live batch.
    """
    devices = _devices()
    chunks = max(1, -(-int(grid_n) // max(1, int(n_vmap))))
    n_pmap = max(1, len(devices))
    if _all_cpu(devices):
        n_pmap = min(n_pmap, usable_cpu_count())
    n_pmap = max(1, min(n_pmap, chunks))
    logger.debug(
        "exploration n_pmap -> %d (devices=%d, cpu_host=%s, cores=%d, chunks=%d, n_vmap=%s)",
        n_pmap,
        len(devices),
        _all_cpu(devices),
        usable_cpu_count(),
        chunks,
        n_vmap,
    )
    return n_pmap


def device_split(n_parallel, n_items) -> tuple[int, int]:
    """``(n_pmap, n_vmap)`` that runs *n_parallel* lanes of a ``ParallelExecution`` on the devices this process has.

    The width is *n_parallel* capped at *n_items*; ``"auto"`` takes one lane per device present, which gives ``(min(devices, n_items), 1)`` and so vectorises nothing and needs no memory estimate. The pmap takes at most ``jax.local_device_count()`` replicas of the width and each replica vectorises ``ceil(width / n_pmap)`` lanes, so a declared width runs on one device as on eight and only the share each device holds changes. A width the device count does not divide is padded, not refused: ``ParallelExecution`` fills every replica's share up to ``ceil(n_items / n_pmap)`` items and its result drops the filler, so fewer than ``n_pmap`` lanes run on padding.
    """
    import jax

    devices = jax.local_device_count()
    width = max(1, min(devices if n_parallel == "auto" else int(n_parallel), int(n_items)))
    n_pmap = min(width, devices)
    return n_pmap, -(-width // n_pmap)


def resolve_lane_split(spec, n_lanes, per_lane_bytes=None) -> tuple[int, int]:
    """``(n_pmap, n_vmap)`` of a multi-start fit: the devices its *n_lanes* lanes are shared among and the lanes each vectorises at a time.

    *spec* counts the lanes held at once over all devices, so the memory of a declared width, and of one lowered by ``TVBO_NVMAP_MAX`` on a retry, does not grow with the device count. ``"auto"`` holds what the memory budget allows for lanes of *per_lane_bytes*, per device where each has its own memory, and at least one lane per device.

    Host devices beyond the usable cores add no compute and are left out. Without ``--xla_cpu_multi_thread_eigen=false`` in ``XLA_FLAGS`` the FFTs of lanes on several host devices can deadlock in the thread pool they share, so the lanes then stay on one device and a warning says so.
    """
    devices = _devices()
    on_host = _all_cpu(devices)
    n_devices = resolve_exploration_n_pmap(n_lanes, 1)
    if on_host and len(devices) > 1 and "--xla_cpu_multi_thread_eigen=false" not in os.environ.get("XLA_FLAGS", ""):
        logger.warning(
            "  the fits run on one of %d host devices: on several, their FFTs can deadlock unless XLA_FLAGS holds --xla_cpu_multi_thread_eigen=false",
            len(devices),
        )
        n_devices = 1
    width = resolve_n_vmap(spec, n_lanes, per_lane_bytes)
    if is_auto(spec):
        width = max(width, n_devices) if on_host else width * n_devices
        width = min(width, nvmap_hard_cap() or width)
    width = min(width, int(n_lanes))
    n_pmap = min(width, n_devices)
    return n_pmap, width // n_pmap


def estimate_per_cell_bytes(observable_fn, state) -> int | None:
    """Best-effort per-cell peak working-memory estimate for ``n_parallel: auto``.

    Compiles the single-cell observable ahead-of-time and reads XLA's memory analysis (``temp + output + argument``), so the estimate includes the transient buffers the observable allocates and then reduces away — e.g. a BOLD trajectory and its FFT convolution behind a scalar loss. Summing only the output (as ``eval_shape`` would) under-counts such reduction observables, so a vmapped batch of them silently OOMs.
    Falls back to an output+input shape sum, then ``None``, so the caller degrades to the count-only cap.
    """
    try:
        import jax
    except Exception:
        return None

    try:
        stats = jax.jit(observable_fn).lower(state).compile().memory_analysis()
        if stats is not None:
            total = sum(
                int(getattr(stats, attr, 0) or 0)
                for attr in ("temp_size_in_bytes", "output_size_in_bytes", "argument_size_in_bytes")
            )
            if total > 0:
                return total
    except Exception:  # AOT compile / memory_analysis unsupported — fall through
        pass

    def _nbytes(tree):
        total = 0
        for leaf in jax.tree.leaves(tree):
            size, dtype = getattr(leaf, "size", None), getattr(leaf, "dtype", None)
            if size is not None and dtype is not None:
                total += int(size) * dtype.itemsize
        return total

    try:
        return _nbytes(jax.eval_shape(observable_fn, state)) + _nbytes(state)
    except Exception:  # abstract eval can fail on exotic observables — degrade gracefully
        return None


def resolve_cohort_batch_size(spec, n_subjects, fit_fn=None, example_args=None):
    """Resolve ``dataset.batch_size`` to a subject count per on-device batch.

    An explicit integer passes straight through (clamped to ``[1, n_subjects]``) — the caller opted in, so no memory bound applies. ``None`` requests automatic sizing: the whole cohort in one batch unless one lane's estimated peak memory (:func:`estimate_per_cell_bytes`, compiling *fit_fn* on *example_args*) times the shared-RAM device count would exceed :func:`auto_nvmap_budget_bytes`, in which case the batch is narrowed to fit. Without an estimate it degrades to the whole cohort, i.e. the un-chunked vmap. Unlike :func:`resolve_n_vmap`, no fixed count cap applies: a cohort's batch is bounded by memory, not an exploration-grid cap.
    """
    n = max(1, int(n_subjects))
    if spec is not None:
        return max(1, min(int(spec), n))
    per_lane = (
        estimate_per_cell_bytes(lambda a: fit_fn(*a), example_args)
        if fit_fn is not None and example_args is not None
        else None
    )
    if not per_lane or per_lane <= 0:
        return n
    n_pmap = max(1, shared_ram_device_count())
    width = auto_nvmap_budget_bytes() // (int(per_lane) * n_pmap)
    width = max(1, min(n, int(width)))
    logger.debug(
        "dataset.batch_size=auto -> %d/%d subjects/batch (per_lane=%s B, n_pmap=%d)",
        width,
        n,
        per_lane,
        n_pmap,
    )
    return width


def stack_grid_cells(execution_result):
    """The grid's cells as ONE pytree of ``(N, ...)`` arrays, without a per-cell gather.

    ``ParallelExecution`` already returns its cells stacked on device as ``(n_pmap, per_device, ...)``, so the stacked form is a reshape of the leading two axes and a trim of the pmap padding -- one op per leaf. Iterating the result instead costs an XLA slice and a device-to-host round trip per cell, and then builds a ``stack`` whose operand count IS the grid size, which XLA has to trace and fuse. Both are linear in cells with a large constant, and on a grid of tens of thousands they stop being the tail of the run and become the run: on the 37500-cell Jansen & Rit parameter sweep the cells integrate in about a minute and the collection took eight. tvboptim took the same reshape into ``ParallelResult.to_dataframe`` for the same reason.

    The flat order is the one ``ParallelResult.__getitem__`` defines -- cell ``i`` is ``[i // per_device, i % per_device]`` -- which is exactly what reshaping ``(n_pmap, per_device)`` into one axis yields, so the cells stay in grid order.

    A sequential run has no such stacking: its cells arrive as a Python list and are stacked here, which is the only shape available and is cheap, because the path exists for grids small enough or observables host-bound enough not to vectorise.
    """
    import jax
    import jax.numpy as jnp

    results = getattr(execution_result, "results", None)
    n_pmap = getattr(execution_result, "n_pmap", None)
    total = getattr(execution_result, "N", None)
    if results is None or n_pmap is None or total is None:
        cells = list(execution_result)
        return jax.tree.map(lambda *xs: jnp.stack(xs), *cells)
    return jax.tree.map(lambda leaf: leaf.reshape((-1,) + leaf.shape[2:])[: int(total)], results)


def resolve_exploration_n_vmap(spec, grid_n, observable_fn, state):
    """Resolve ``Exploration.n_parallel`` to a vmap chunk width for a grid run.

    Composition both exploration templates call: for ``"auto"`` it estimates per-cell memory (:func:`estimate_per_cell_bytes`) and counts shared-RAM devices (:func:`shared_ram_device_count`) to bound the batch; an explicit integer skips the estimate (and its compile) and passes straight through :func:`resolve_n_vmap`.
    """
    per_cell = estimate_per_cell_bytes(observable_fn, state) if is_auto(spec) else None
    return resolve_n_vmap(spec, grid_n, per_cell, n_pmap=shared_ram_device_count())


def is_auto(spec) -> bool:
    """True when an ``n_parallel`` spec requests automatic vmap-width resolution."""
    return isinstance(spec, str) and spec.strip().lower() == "auto"


def resolve_n_vmap(spec, grid_n, per_cell_bytes=None, n_pmap=1):
    """Resolve an ``Exploration.n_parallel`` spec to a concrete vmap chunk width.

    Args:
        spec: An integer chunk size (``1`` = fully sequential), or the string ``"auto"`` to vectorise up to the count cap and memory budget.
        grid_n: Number of cells in the exploration grid.
        per_cell_bytes: Optional per-cell working-memory estimate (see :func:`estimate_per_cell_bytes`). When given, ``"auto"`` additionally caps ``n_vmap`` so the concurrently-held batch fits the budget.
        n_pmap: Number of devices whose batches share one RAM pool (see :func:`shared_ram_device_count`). The live batch is ``n_pmap × n_vmap`` cells in that shared RAM, so the budget bounds ``n_pmap × n_vmap × per_cell`` — not ``n_vmap`` alone (else forced host devices multiply the footprint past it).

    Returns:
        Positive integer vmap chunk width. An explicit integer bypasses the auto memory budget (the caller opted in), but a ``TVBO_NVMAP_MAX`` env cap, when set, still applies to it — the workflow retry lowers it to shrink a failed cell's batch.
    """
    _cap = nvmap_hard_cap()
    if not is_auto(spec):
        w = max(1, int(spec))
        return min(w, _cap) if _cap else w
    n_pmap = max(1, int(n_pmap))
    width = min(int(grid_n), auto_nvmap_cap())
    if per_cell_bytes and per_cell_bytes > 0:
        width = min(width, auto_nvmap_budget_bytes() // (int(per_cell_bytes) * n_pmap))
    if _cap:
        width = min(width, _cap)
    width = max(1, width)
    logger.debug(
        "n_parallel=auto -> n_vmap=%d (grid_n=%d, n_pmap=%d, per_cell_bytes=%s)",
        width,
        int(grid_n),
        n_pmap,
        per_cell_bytes,
    )
    return width


class LoggingProgressCallback(AbstractCallback):
    """Log optimization progress at INFO every ``every`` steps.

    A logging-native, drop-in replacement for tvboptim's print-based :class:`~tvboptim.optim.callbacks.DefaultPrintCallback`. When *total* is given the line reads ``step i/total``. Never signals a stop.

    Args:
        every: Emit one line every ``every`` steps (tvboptim gates the call).
        total: Total step count, shown as ``i/total`` when known.
    """

    def __init__(self, every: int = 1, total: int | None = None) -> None:
        super().__init__(every)
        self.total = total

    def do(self, i, diff_state, static_state, fitting_data, aux_data, loss_value, grads):
        """Log the step's loss and continue; returns the unchanged state so the optimiser is untouched."""
        if logger.isEnabledFor(logging.INFO):
            where = f"{i}/{self.total}" if self.total else str(i)
            logger.info("  step %s: loss=%.6g", where, float(loss_value))
        return False, diff_state, static_state


class WallTimeCallback(AbstractCallback):
    """Record a fit's wall-clock seconds at its saved steps, and stop the fit once a budget is used up.

    Called after every step, it times the step by `WallClock.timed_step`. A saved step's seconds are appended to ``fitting_data["wall_time"]``, in the step/save frame tvboptim's saving callbacks write beside it. The step a *budget* stops the fit at is recorded as ``fitting_data["stopped_at"]``, and where it falls between saved steps *savers*, the fit's saving callbacks, save it too, so the history ends with the step the fit stopped at. Its clock starts when it is built, so it is built immediately before the run, and it goes after the savers in a ``MultiCallback``, which stops at the first callback that asks.
    """

    def __init__(self, save_every: int = 1, budget: float | None = None, savers=()) -> None:
        super().__init__(1)
        self.save_every = int(save_every)
        self.budget = budget
        self.savers = tuple(savers)
        self.clock = WallClock()

    def do(self, i, diff_state, static_state, fitting_data, aux_data, loss_value, grads):
        """Record the step's seconds where it is saved or stops the fit; stop past the budget, saving the stopping step."""
        import pandas as pd

        elapsed, saved, stop = self.clock.timed_step(i, self.save_every, self.budget, diff_state)
        if stop and not saved:
            for saver in self.savers:
                saver.do(i, diff_state, static_state, fitting_data, aux_data, loss_value, grads)
        if saved or stop:
            frame = fitting_data.setdefault("wall_time", pd.DataFrame(columns=["step", "save"]))
            frame.loc[len(frame)] = [i, elapsed]
        if stop:
            fitting_data["stopped_at"] = i
            logger.info("  wall-time budget of %.6g s used up after step %d (%.6g s)", self.budget, i, elapsed)
        return stop, diff_state, static_state


class WallClock:
    """Seconds since it was built or last restarted (:meth:`start`), less those spent inside :meth:`paused`, read by a fit's loop after a step (:meth:`timed_step`) and by a compiled loop on the host, through an ordered ``io_callback`` once the iteration it depends on has been computed."""

    def __init__(self) -> None:
        self.start()

    def start(self) -> None:
        """Restart the count from now."""
        self.t0 = time.perf_counter()

    def elapsed(self) -> float:
        """Seconds since the last :meth:`start`, less those spent inside :meth:`paused`."""
        return time.perf_counter() - self.t0

    @contextmanager
    def paused(self) -> Iterator[None]:
        """Leave the seconds the block takes out of the count, as an algorithm's clock leaves out the diagnostic simulation each stage runs before it tunes."""
        stopped = time.perf_counter()
        try:
            yield
        finally:
            self.t0 += time.perf_counter() - stopped

    def timed_step(self, i: int, save_every: int, budget: float | None, result) -> tuple[float | None, bool, bool]:
        """The one rule for timing step *i* of a fit: its seconds, whether it is saved, and whether it stops the fit.

        A step is saved when its index is a multiple of *save_every*. It is timed when it is saved or a *budget* is set, once *result*, the arrays the step computed, are ready; any other step is not waited for and has no seconds (None). The fit stops after the first step that ends at or past *budget* seconds, and a step is recorded when it is saved or stops the fit.
        """
        saved = i % save_every == 0
        if not saved and budget is None:
            return None, False, False
        import jax

        jax.block_until_ready(result)
        elapsed = self.elapsed()
        return elapsed, saved, budget is not None and elapsed >= budget


def progress_ticker(total: int, *, every: int | None = None, label: str = "batch"):
    """Wrap a scanned/vmapped per-item function so it streams ``label i/total`` progress.

    The exploration / sweep grid runs as one JIT-compiled ``jax.lax.map``, so it prints ``STEP 2 > <exploration>`` and then nothing until it returns — the cluster "empty log" problem. This fires a JAX-native ``jax.debug.callback`` (no JIT break, vmap-safe) once per ``lax.map`` batch — a no-arg callback has no batched input to vectorise, so it runs once per scan step — ticking a host-side counter and logging through the central ``tvbo.run`` logger. The ``jax_tqdm`` pattern, reduced to the logging we already route.

    Args:
        total: Number of batches (``ceil(n_cells / n_vmap)``) for the ``i/total`` line.
        every: Log cadence in batches; defaults to ~25 evenly-spaced updates.
        label: Noun for the line, e.g. ``"grid batch"``.

    Returns:
        ``wrap(fn) -> fn`` — the identity when INFO is disabled, so there is zero runtime overhead under ``--quiet`` or a coarse ``TVBO_LOG_LEVEL``.
    """
    from itertools import count

    import jax

    total = max(1, int(total))
    every = every or max(1, total // 25)
    ticks = count(1)

    def _tick(*_):
        i = next(ticks)
        if i == total or i % every == 0:
            logger.info("  %s %d/%d (%d%%)", label, i, total, 100 * i // total)

    def wrap(fn):
        if not logger.isEnabledFor(logging.INFO):
            return fn

        def wrapped(*args, **kwargs):
            jax.debug.callback(_tick, ordered=False)
            return fn(*args, **kwargs)

        return wrapped

    return wrap


def sweep_slice(n_cells: int, shard=None, limit=None) -> slice:
    """The cells of an *n_cells* sweep one run takes, as one slice of the whole sweep.

    Under ``shard=(i, n)`` the cells ``j`` with ``j % n == i``; under ``limit`` an evenly strided sample of at most *limit* of those (or of the whole sweep), starting at its first cell. The generated script applies it to the sweep it has built, so the count is the grid's own: an axis expanded per element or sized by a builder at run time counts as what it runs.
    """
    start, step = (int(shard[0]), int(shard[1])) if shard is not None else (0, 1)
    if limit is not None:
        taken = len(range(start, int(n_cells), step))
        step *= max(1, -(-taken // max(1, int(limit))))
    return slice(start, None, step)


def numbered_cells(grid):
    """The cells of the ``Space`` *grid*, each carrying its number in the sweep as ``dynamics._cell``.

    Numbered over the whole sweep, so a shard or a sample sliced from it (:func:`sweep_slice`) keeps the numbers its cells have there.
    """
    import jax.numpy as jnp
    from tvboptim.types import DataAxis, Space

    cells = grid[:]
    cells.state.dynamics._cell = DataAxis(jnp.arange(len(grid), dtype=jnp.uint32))
    return Space(cells.state, mode=cells.mode, key=cells.key)


def refuse_unequal_zip(name: str, grid_state, label_by_id: dict, referenced=()) -> None:
    """Refuse the zipped exploration *name* when the axes bound in *grid_state* hold different numbers of points, which ``Space`` would cut to the shortest, naming each axis by its label in *label_by_id* with its count.

    The counts are the axes' own, so an axis expanded per element or read from a reference counts as what it runs. *referenced* lists the labels of the axes whose points a ``values`` reference holds; where there is one, the refusal says how a reference is cut down.
    """
    import jax
    from tvboptim.types import AbstractAxis

    axes = [
        leaf
        for leaf in jax.tree.leaves(grid_state, is_leaf=lambda x: isinstance(x, AbstractAxis))
        if isinstance(leaf, AbstractAxis)
    ]
    sizes = {label_by_id[id(axis)]: axis.size for axis in axes}
    if len(set(sizes.values())) < 2:
        return
    counts = ", ".join(f"{label} {size}" for label, size in sizes.items())
    hint = (
        " A referenced axis takes the leading axis of its array as its points; select it down to them with the reference's `sel`."
        if referenced
        else ""
    )
    raise ValueError(
        f"The zipped exploration {name!r} pairs its axes point by point, but they hold different numbers of points: {counts}. Give every axis as many points.{hint}"
    )


def cell_coordinates(grid_state, mode: str, cells: slice, label_by_id: dict) -> dict:
    """Each swept axis's value in every cell of *cells*, keyed by the label the recipe declared the axis as.

    Read off the sweep's own enumeration, so coordinates follow the order a ``Space`` visits its cells in, which is pytree-leaf order and differs from the declared axis order whenever the swept axes live on different state sub-objects.

    An axis whose points are whole arrays (a swept connectome, a per-node control vector) cannot carry those arrays as a coordinate: an xarray coordinate is a 1-D index of scalars, so codegen declares ``arange(n)`` and the axis's grid dimension is the point index. The same state with every array-valued axis swapped for the indices of its points is a ``Space`` that visits its cells in the same order, so a cell's index is the position of the point it was built from, whether or not another declared point holds the same array. No cell array is materialised or compared, so a shard pays for the whole sweep's coordinates in scalars only.

    Args:
        grid_state: The state the sweep's ``Space`` was built from, its swept leaves bound to axes.
        mode: The ``Space`` mode, ``"product"`` or ``"zip"``.
        cells: The cells this run takes of the whole sweep (:func:`sweep_slice`).
        label_by_id: The declared label of each axis in *grid_state*, keyed by the axis object's ``id``.

    Returns:
        Per label, one ``np.ndarray`` entry per taken cell: the swept value, or the point index for an array-valued axis.
    """
    import jax
    import jax.numpy as jnp
    import numpy as _np
    from tvboptim.types import AbstractAxis, DataAxis, Space

    def _is_axis(leaf):
        return isinstance(leaf, AbstractAxis)

    def _indexed(leaf):
        if isinstance(leaf, DataAxis) and leaf.values.ndim > 1:
            return DataAxis(jnp.arange(leaf.values.shape[0]), group=leaf.group)
        return leaf

    axes = [leaf for leaf in jax.tree.leaves(grid_state, is_leaf=_is_axis) if _is_axis(leaf)]
    frame = Space(jax.tree.map(_indexed, grid_state, is_leaf=_is_axis), mode=mode).to_dataframe()
    # Both sequences come from one flatten of one tree, so rank pairs each axis with its column and any mismatch raises.
    return {
        label_by_id[id(axis)]: _np.asarray(frame[column].to_numpy())[cells]
        for axis, column in zip(axes, frame.columns, strict=True)
    }
