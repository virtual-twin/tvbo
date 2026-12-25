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
