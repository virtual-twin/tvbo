"""The timing record of a run, declared under ``execution.timing`` (`Timing`).

A backend that honours the declaration evaluates each timed part of the run through one `RunTiming`: the forward run and each exploration, ``warmup`` times off the clock and ``repeats`` times on it. The record it returns is stored in the result container as the ``timing__*`` variables, which a ``used:`` reference reads like any other output.
"""

from __future__ import annotations

import functools
import os
import sys
import time
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import xarray as xr

_TIMED_IN_PROCESS = False
"""Whether this process has recorded a timed run of its own, whose peak, which only grows, every later run's baseline would carry."""

NULL_PART = "null"
"""The part that times a do-nothing evaluation of the same process (``Command.null_argv``), kept out of the sums over the parts so its start-up cost is read beside them and never folded in."""


def usable_cpu_count() -> int:
    """Cores this process may actually run on, which is not always the machine's core count.

    A container or Slurm cpuset gives the process a subset of the host's CPUs, and sizing work by the host count there oversubscribes the allocation. Prefers the affinity-aware counts and degrades to :func:`os.cpu_count`, then 1.
    """
    for probe in (getattr(os, "process_cpu_count", None), lambda: len(os.sched_getaffinity(0)), os.cpu_count):
        try:
            n = probe() if probe is not None else None
        except (AttributeError, OSError, NotImplementedError):
            n = None
        if n:
            return int(n)
    return 1


SAMPLE_SECONDS = 0.02
"""How often :class:`ProcessPeak` reads the memory of the processes it follows."""


def maxrss_bytes(usage) -> int:
    """The peak resident set size a ``resource.struct_rusage`` states, in bytes, which the kernel reports in bytes on macOS and in kilobytes elsewhere."""
    return usage.ru_maxrss * (1 if sys.platform == "darwin" else 1024)


def high_water_bytes(pid: int | str = "self") -> int | None:
    """The high-water mark of the resident memory of process *pid* since it last called ``exec``, in bytes (``VmHWM`` of ``/proc/<pid>/status``), or ``None`` where there is no such file or line, as off Linux or once the process has exited."""
    try:
        with open(f"/proc/{pid}/status") as status:
            for line in status:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError):
        return None
    return None


def peak_memory() -> int:
    """Peak resident set size of this process in bytes: its own high-water mark on Linux (:func:`high_water_bytes`), where the kernel's ``ru_maxrss`` also counts what the process that started it held, else ``ru_maxrss``."""
    import resource  # absent on Windows, so imported where a run is timed and not where this module is

    own = high_water_bytes()
    return own if own is not None else maxrss_bytes(resource.getrusage(resource.RUSAGE_SELF))


class ProcessPeak:
    """The peak resident set size of the largest process of the tree rooted at *pid*, read while it runs.

    On Linux the ``ru_maxrss`` the kernel reports for a child starts from its parent's resident size at the fork and is kept across ``exec``, so a command started from a large process reports that size whatever it used. There the high-water mark of each process's own memory (:func:`high_water_bytes`) is read for the root and every descendant (``/proc/<pid>/task/<tid>/children``) every :data:`SAMPLE_SECONDS` until :meth:`stop`, which misses only what a process allocates within its last interval. Elsewhere the root's ``ru_maxrss`` is its own and is taken as given (:meth:`bytes`).
    """

    def __init__(self, pid: int):
        import threading

        self.pid, self.peak = pid, 0
        self._stopped = threading.Event()
        self._sampler = threading.Thread(target=self._sample, daemon=True) if sys.platform.startswith("linux") else None
        if self._sampler is not None:
            self._sampler.start()

    def _tree(self) -> list[int]:
        pids, at = [self.pid], 0
        while at < len(pids):
            try:
                tasks = os.listdir(f"/proc/{pids[at]}/task")
            except OSError:
                tasks = []
            for task in tasks:
                try:
                    with open(f"/proc/{pids[at]}/task/{task}/children") as children:
                        pids += [int(child) for child in children.read().split()]
                except (OSError, ValueError):
                    pass
            at += 1
        return pids

    def _sample(self) -> None:
        while True:
            self.peak = max([self.peak, *(m for m in map(high_water_bytes, self._tree()) if m is not None)])
            if self._stopped.wait(SAMPLE_SECONDS):
                return

    def stop(self) -> None:
        """Stop reading, once the root has exited."""
        self._stopped.set()
        if self._sampler is not None:
            self._sampler.join()

    def bytes(self, usage) -> int:
        """The peak in bytes: the largest high-water mark read on Linux, else the ``ru_maxrss`` of *usage*, the root's resource usage once reaped, which is also the bound given for a process that exited before its memory was first read."""
        return self.peak or maxrss_bytes(usage)


@functools.cache
def machine() -> dict[str, str]:
    """The machine this process runs on, as every timing record names it: its ``host`` name, its ``cpu_model``, and the ``gpu_model`` of each accelerator JAX sees, where it sees one."""
    import platform
    import socket
    import subprocess

    cpu = ""
    if sys.platform == "darwin":
        cpu = subprocess.run(
            ["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True
        ).stdout.strip()
    elif os.path.isfile("/proc/cpuinfo"):
        with open("/proc/cpuinfo") as info:
            cpu = next((line.split(":", 1)[1].strip() for line in info if line.startswith("model name")), "")
    found = {"host": socket.gethostname(), "cpu_model": cpu or platform.processor() or platform.machine()}
    gpus = sorted({device.device_kind for device in jax.local_devices() if device.platform != "cpu"})
    return found | ({"gpu_model": ", ".join(gpus)} if gpus else {})


def device_peak_memory() -> dict[str, int]:
    """Peak bytes in use on each JAX device that reports them, by device name; empty on a host whose devices report none, as CPU devices do."""
    stats = {str(device): device.memory_stats() for device in jax.local_devices()}
    return {name: int(stat["peak_bytes_in_use"]) for name, stat in stats.items() if stat and "peak_bytes_in_use" in stat}


def all_finite(tree: Any) -> bool:
    """Report whether every floating-point leaf of *tree* is finite, a device array checked on its device."""
    for leaf in jax.tree.leaves(tree):
        xp = jnp if isinstance(leaf, jax.Array) else np
        values = leaf if xp is jnp else np.asarray(leaf)
        if xp.issubdtype(values.dtype, xp.inexact) and not bool(xp.isfinite(values).all()):
            return False
    return True


class RunTiming:
    """The evaluations of one run and what they cost.

    Args:
        warmup: Evaluations of each part made before the timed ones, which lie along no dimension of the record.
        repeats: Timed evaluations of each part; sets the length of the record's ``evaluation`` dimension.

    Examples:
        >>> timing = RunTiming(warmup=1, repeats=3)
        >>> timing.run("integration", lambda: sum(range(1000)))
        499500
        >>> timing.record()["wall_time"].dims
        ('evaluation',)
    """

    def __init__(self, warmup: int, repeats: int):
        self.warmup = int(warmup)
        self.repeats = int(repeats)
        self.parts: dict[str, tuple[np.ndarray, bool]] = {}
        self.started = False
        self.baseline: int | None = None

    @classmethod
    def declared(cls, experiment: Any) -> RunTiming | None:
        """Build the record *experiment*, or a study analysis, declares under ``execution.timing``, None where it declares none."""
        timing = getattr(getattr(experiment, "execution", None), "timing", None)
        return None if timing is None else cls(timing.warmup, timing.repeats)

    def run(
        self,
        part: str,
        call: Callable[..., Any],
        setup: Callable[[], Any] | None = None,
        read: Callable[[Any], Any] = lambda result: result,
    ) -> Any:
        """Evaluate *call* ``warmup + repeats`` times and keep the seconds of each evaluation under *part*.

        The clock of an evaluation stops when every device array *call* returned is ready, and the result of an evaluation is released before the next is computed, so the evaluations do not add to the peak memory. The process's peak before the first evaluation of the first part run is kept as the record's ``baseline_memory``, unless an earlier timed run of this process was recorded (:func:`record`), whose peak it would carry.

        Args:
            part: Name of the timed part, a label of the record's ``part`` dimension.
            call: The evaluation to time. It takes what *setup* returned when one is given, and nothing otherwise.
            setup: Called before each evaluation, off the clock, to build what it evaluates.
            read: Maps what *call* returned to the arrays whose finiteness the record states, for a result that is not itself a tree of arrays.

        Returns:
            What the last evaluation returned.
        """
        seconds, result = [], None
        if not self.started:
            self.started, self.baseline = True, None if _TIMED_IN_PROCESS else peak_memory()
        for _ in range(self.warmup + self.repeats):
            result = None
            arguments = () if setup is None else (setup(),)
            start = time.perf_counter()
            result = jax.block_until_ready(call(*arguments))
            seconds.append(time.perf_counter() - start)
        self.add(part, seconds, all_finite(read(result)))
        return result

    def add(self, part: str, seconds, finite: bool) -> None:
        """Keep the seconds of each of the ``warmup + repeats`` evaluations of *part*, timed where it ran, under *part*, with whether what its last evaluation returned was finite."""
        self.parts[part] = (np.asarray(seconds, dtype=float), bool(finite))

    def record(
        self, child_peak_memory: int | None = None, child_baseline_memory: int | None = None
    ) -> dict[str, xr.DataArray]:
        """Assemble the record as the labelled arrays the result container stores under ``timing__<name>``, each carrying the :func:`machine` as attributes.

        ``wall_time`` (evaluation) and ``first_call``, summed over the parts but :data:`NULL_PART`, ``part_wall_time`` (part, evaluation) and ``finite`` are present when a part was timed. The ``repeats`` timed evaluations lie along ``evaluation``; the ``warmup`` evaluations before them lie along no dimension, and ``first_call`` is the first evaluation of all. ``peak_memory``, ``load_average`` and ``n_cpus`` describe the process and the machine at the moment of the call, and ``device_peak_memory`` (device) is present where a JAX device reports its memory. ``baseline_memory`` is the peak of the measured process before its first evaluation, so ``peak_memory`` less it is what the evaluations, and for this process what it did after them before this call, added. This process's own is stated only for its first recorded timed run: a later one's peak would carry the earlier run's, so it has none, and its ``peak_memory`` says why in the attribute ``no_baseline_memory``.

        Args:
            child_peak_memory: Bytes the evaluations held at their peak when each ran as a process of its own, which only their caller measures; the record then states it in place of this process's peak, and no device memory, which those processes never touched here.
            child_baseline_memory: Bytes such a process held once it had imported its code and read its inputs, before its first evaluation, stated beside *child_peak_memory* in place of this process's baseline; ``None`` where no such process was measured.
        """
        global _TIMED_IN_PROCESS
        record = {}
        if self.parts:
            seconds = np.stack([evaluations for evaluations, _ in self.parts.values()])
            timed = xr.DataArray(
                seconds[:, self.warmup :],
                dims=["part", "evaluation"],
                coords={"part": list(self.parts), "evaluation": np.arange(self.repeats)},
            )
            run = [part != NULL_PART for part in self.parts]
            record |= {
                "wall_time": timed[run].sum("part"),
                "part_wall_time": timed,
                "first_call": xr.DataArray(seconds[run, 0].sum()),
                "finite": xr.DataArray(float(all(finite for _, finite in self.parts.values()))),
            }
        child = child_peak_memory is not None
        baseline = child_baseline_memory if child else self.baseline
        peak = xr.DataArray(float(child_peak_memory if child else peak_memory()))
        if not child and self.started:
            if baseline is None:
                peak.attrs["no_baseline_memory"] = (
                    "an earlier timed run in this process raised its peak, which only grows, so the peak less any baseline would not be what these evaluations added"
                )
            _TIMED_IN_PROCESS = True
        record |= {
            "peak_memory": peak,
            "load_average": xr.DataArray(os.getloadavg()[0]),
            "n_cpus": xr.DataArray(float(usable_cpu_count())),
        }
        if baseline is not None:
            record["baseline_memory"] = xr.DataArray(float(baseline))
        devices = {} if child else device_peak_memory()
        if devices:
            record["device_peak_memory"] = xr.DataArray(
                np.array(list(devices.values()), dtype=float), dims=["device"], coords={"device": list(devices)}
            )
        for value in record.values():
            value.attrs.update(machine())
        return record
