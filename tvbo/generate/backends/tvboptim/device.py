"""The device a program runs on."""

from typing import Any


def jax_platform(accelerator: Any) -> str | None:
    """Map an ``ExecutionConfig.accelerator`` to the ``JAX_PLATFORMS`` value it pins.

    ``'auto'`` (the schema default) means "let JAX detect the machine", which is expressed by leaving ``JAX_PLATFORMS`` unset — hence ``None`` rather than a string. ``'cpu'`` pins the CPU. Any other tier pins its platform followed by the CPU, ``'gpu'`` being JAX's ``'cuda'`` and any other passing through lowercased, so a platform JAX gains needs no change here: JAX computes on the platform listed first, and a host callback, such as the ``jax.debug.callback`` through which tvboptim reports a batched exploration's progress, places its inputs on a CPU device, which a pin of the accelerator alone leaves JAX without.
    """
    accel = str(accelerator or "auto").strip().lower()
    if accel == "auto":
        return None
    platform = "cuda" if accel == "gpu" else accel
    return platform if platform == "cpu" else f"{platform},cpu"
