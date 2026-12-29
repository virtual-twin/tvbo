"""Evaluate a procedure of library calls: tvbo's driver, run by path in another environment's interpreter (``python -I driver.py <spec.json>``), or imported by tvbo itself for the calls of a procedure it evaluates in its own process.

It imports nothing of tvbo, numpy only to load and write arrays, and the modules the calls name, so it runs in a bare environment that holds only the package a study compares itself against; looking modules up (``--locate``) imports no numpy. The spec it reads is written by :func:`tvbo.run.runtimes.environment.run_in_environment`: each call by ``module``, ``function`` and ``arguments`` (``{"name": n}`` reads the input or earlier result ``n``, ``{"value": v}`` passes ``v``), the inputs (``{"npy": file}`` or ``{"value": v}``), the names of the results to write, and how many times to evaluate the calls. Each time it evaluates every call in order from the inputs; a result that is no array, a parameter mapping say, passes from one call to the next and is never written. After the last time each result named an output is written to ``outputs/<name>.npy``, a mapping of arrays to ``outputs/<name>.npz``, and to ``timing.json`` the seconds each call took in each of its evaluations, from its start until what it returned is ready (:func:`ready`), the process's peak resident set size once its modules were imported and its inputs loaded, before the first evaluation, and its peak once the outputs are written.
"""

from __future__ import annotations

import importlib
import json
import sys
import time
from collections.abc import Mapping
from pathlib import Path


def call(step: Mapping, env: Mapping):
    """What the library call *step* returns, its arguments read from *env* by name or passed as their value."""
    function = getattr(importlib.import_module(step["module"]), step["function"])
    return function(**{key: env[a["name"]] if "name" in a else a["value"] for key, a in step["arguments"].items()})


def ready(value):
    """*value*, once every array in it that a library computes asynchronously, one with ``block_until_ready`` as JAX's have, is ready; nothing is imported to tell."""
    if hasattr(value, "block_until_ready"):
        value.block_until_ready()
    elif isinstance(value, Mapping):
        for entry in value.values():
            ready(entry)
    elif isinstance(value, (tuple, list)):
        for entry in value:
            ready(entry)
    return value


def output(name: str, value):
    """*value* as the result *name* is stored: an array, anything that converts to one (``__array__``), or for a mapping each of its entries as one; a tuple or list, and anything else, are refused."""
    import numpy as np

    if isinstance(value, Mapping):
        return {str(key): output(f"{name}[{key!r}]", entry) for key, entry in value.items()}
    if isinstance(value, (int, float, bool)) or (hasattr(value, "__array__") and not isinstance(value, (tuple, list))):
        return np.asarray(value)
    raise TypeError(
        f"the output {name!r} is a {type(value).__name__}, not an array or a mapping of arrays; a call that returns several arrays together is no output."
    )


def locate(modules) -> dict:
    """Where each of *modules* would be imported from in this interpreter, ``None`` for one it cannot find or that is built in; looking up a dotted module imports its parent packages."""
    from importlib.util import find_spec

    found = {}
    for module in modules:
        try:
            spec = find_spec(module)
        except (ImportError, ValueError):
            spec = None
        places = [spec.origin] if spec is not None and spec.origin not in (None, "built-in", "frozen") else []
        places += list(getattr(spec, "submodule_search_locations", None) or [])
        found[module] = places[0] if places else None
    return found


def peak_memory() -> int:
    """Peak resident set size of this process in bytes, as :func:`tvbo.run.timing.peak_memory` reads it, restated because the driver imports nothing of tvbo: on Linux its own high-water mark (``VmHWM`` of ``/proc/self/status``), since the kernel's ``ru_maxrss`` also counts what the process that started it held, else ``ru_maxrss``, which the kernel reports in bytes on macOS and in kilobytes elsewhere."""
    import resource

    try:
        with open("/proc/self/status") as status:
            for line in status:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError):
        pass
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)


def main(spec_file: str) -> None:
    """Evaluate the procedure *spec_file* states, writing its outputs and timing beside it."""
    import numpy as np

    root = Path(spec_file).parent
    spec = json.loads(Path(spec_file).read_text())
    for step in spec["steps"]:
        importlib.import_module(step["module"])
    inputs = {key: np.load(root / v["npy"]) if "npy" in v else v["value"] for key, v in spec["inputs"].items()}
    seconds, baseline = {step["name"]: [] for step in spec["steps"]}, peak_memory()
    for _ in range(spec["evaluations"]):
        env = dict(inputs)
        for step in spec["steps"]:
            start = time.perf_counter()
            env[step["name"]] = ready(call(step, env))
            seconds[step["name"]].append(time.perf_counter() - start)
    (root / "outputs").mkdir()
    for name in spec["outputs"]:
        value = output(name, env[name])
        if isinstance(value, dict):
            np.savez(root / "outputs" / f"{name}.npz", **value)
        else:
            np.save(root / "outputs" / f"{name}.npy", value)
    (root / "timing.json").write_text(
        json.dumps({"seconds": seconds, "baseline_memory": baseline, "peak_memory": peak_memory()})
    )


if __name__ == "__main__":
    if sys.argv[1] == "--locate":
        print(json.dumps(locate(sys.argv[2:])))
    else:
        main(sys.argv[1])
