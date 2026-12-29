"""JAX's 64-bit switch under the one spelling every supported JAX release accepts."""

import contextlib
import threading


def enable_x64(enabled: bool = True):
    """A context in which JAX computes in 64 bits when *enabled*, in 32 bits otherwise.

    JAX 0.5 moved the context manager from ``jax.experimental`` to the top level, and Intel Macs stay on 0.4.x, where only the experimental spelling exists.
    """
    try:
        from jax import enable_x64 as switch
    except ImportError:
        from jax.experimental import enable_x64 as switch
    return switch(enabled)


def _process_x64() -> bool:
    """JAX's process-wide 64-bit setting, which a context entered on this thread (:func:`enable_x64`) hides from ``jax.config.read`` here: read on a thread of its own, which enters none."""
    import jax

    found = []
    reader = threading.Thread(target=lambda: found.append(jax.config.read("jax_enable_x64")))
    reader.start()
    reader.join()
    return found[0]


@contextlib.contextmanager
def computing_at(x64: bool):
    """A context in which JAX computes in 64 bits when *x64*, in 32 bits otherwise, whatever 64-bit setting is in force where it is entered, and which leaves the process-wide setting and this thread's own as it found them: a run computes at the precision it declares (``execution.precision``) inside a caller's :func:`enable_x64` too, the process-wide setting a script it executes updates is put back, and what the process computes once it returns is computed as before."""
    import jax

    found = _process_x64()
    try:
        with enable_x64(x64):
            yield
    finally:
        jax.config.update("jax_enable_x64", found)
