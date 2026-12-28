"""The processors of the machine this process runs on, as the record of a run and a timing record name them."""

from __future__ import annotations

import functools
import os
import platform
import subprocess
import sys


@functools.cache
def cpu_model() -> str:
    """The CPU by its model name, or by its architecture where the system tells no name."""
    name = ""
    if sys.platform == "darwin":
        name = subprocess.run(
            ["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True
        ).stdout.strip()
    elif os.path.isfile("/proc/cpuinfo"):
        with open("/proc/cpuinfo") as info:
            name = next((line.split(":", 1)[1].strip() for line in info if line.startswith("model name")), "")
    return name or platform.processor() or platform.machine()


def gpu_model() -> str | None:
    """The model of each accelerator JAX sees, comma-separated; ``None`` where it sees none, in a process that never imported JAX, which used none through it, and where JAX cannot start the platform it is told to use, on which nothing ran."""
    jax = sys.modules.get("jax")
    try:
        devices = jax.local_devices() if jax is not None else ()
    except (RuntimeError, AssertionError):
        return None
    return ", ".join(sorted({device.device_kind for device in devices if device.platform != "cpu"})) or None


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
