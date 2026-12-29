"""Run a study analysis's library calls inside the environment it declares (``Analysis.environment``), the renderer :func:`tvbo.run.analysis.renderers.render_environment` hands it to.

A comparator is often a released package built for an interpreter of its own, a compiled extension say, which tvbo's process cannot import. The analysis states the calls, a ``procedure`` of ``call`` steps or one ``callable``, and the environment they run in, and tvbo's driver (:mod:`tvbo.run.runtimes.driver`) makes them there: the interpreter of a venv or conda environment, or ``python3`` inside a docker or singularity image through the container path a command takes (:func:`tvbo.run.runtimes.command.container_argv`). Arrays go in and out as ``.npy`` files in a working directory; what a call returns that is no array passes from call to call inside the driver and is never stored.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
from pathlib import Path

import numpy as np

from tvbo.run.runtimes.command import container_argv, run_command
from tvbo.specify.records import slot_of

DRIVER = Path(__file__).with_name("driver.py")
"""tvbo's driver, run by path in the environment's interpreter."""

INTERPRETERS = {"venv": "bin/python", "conda": "bin/python"}
"""Where the interpreter of an environment prefix (``dataLocation``) is, by ``environment_type``."""

CONTAINER_PYTHON = "python3"
"""The interpreter a docker or singularity image runs the driver with."""

LOCATE_SECONDS = 60
"""How long the native gate waits for an environment's interpreter to look its modules up."""


def interpreter_argv(where: str, environment, *argv: str, paths=()) -> list[str]:
    """The argument list that runs *argv* with the interpreter of *environment*, a located one (:func:`tvbo.run.analysis.digests.environment_location`): the prefix's own interpreter for a venv or conda environment, isolated from the caller's paths (``-I``), or ``python3`` inside its image, with *paths* mounted at their own path."""
    kind = environment["environment_type"]
    if kind in INTERPRETERS:
        return [str(Path(environment["dataLocation"]) / INTERPRETERS[kind]), "-I", *argv]
    return container_argv(where, environment["container_image"], [CONTAINER_PYTHON, "-I", *argv], list(paths))


def run_in_environment(where: str, environment, steps: list[dict], outputs: list[str], kwargs: dict, evaluations: int):
    """``(outputs, timing, peak)``: the results named in *outputs* after *evaluations* evaluations of *steps* in *environment* by the driver, keyed by name, what the driver timed (``{"seconds": {step: [seconds]}, "baseline_memory": bytes, "peak_memory": bytes}``, :func:`tvbo.run.runtimes.driver.main`), and the peak resident set size of the driver's process in bytes: the larger of the peak sampled from outside (:func:`tvbo.run.runtimes.command.run_command`), which misses what grows after its last sample, and the driver's own high-water mark at its end, so it is never below ``baseline_memory``.

    *steps* are the library calls in order (:func:`tvbo.run.runtimes.driver.call`) and *kwargs* the inputs they read, an array of one or more dims as a ``.npy`` file and anything else as its value. A driver that fails is refused as the environment call failing, with the end of what it printed.
    """
    with tempfile.TemporaryDirectory(prefix="tvbo-environment-") as scratch:
        workdir = Path(scratch)
        (workdir / "inputs").mkdir()
        inputs = {}
        for key, value in kwargs.items():
            if np.ndim(value):
                np.save(workdir / "inputs" / f"{key}.npy", np.asarray(value))
                inputs[key] = {"npy": f"inputs/{key}.npy"}
            else:
                inputs[key] = {"value": value.item() if hasattr(value, "item") else value}
        spec = workdir / "spec.json"
        spec.write_text(json.dumps({"steps": steps, "outputs": outputs, "inputs": inputs, "evaluations": evaluations}))
        argv = interpreter_argv(where, environment, str(DRIVER), str(spec), paths=[str(DRIVER), str(workdir)])
        place = environment.get("dataLocation") or environment["container_image"]
        failure = f"the environment call ({environment['environment_type']} {place})"
        peak = run_command(where, argv, workdir, workdir / "output.log", failure)
        produced = {}
        for name in outputs:
            path = workdir / "outputs" / f"{name}.npy"
            if path.is_file():
                produced[name] = np.load(path)
            else:
                with np.load(path.with_suffix(".npz")) as bundle:
                    produced[name] = {key: bundle[key] for key in bundle.files}
        timing = json.loads((workdir / "timing.json").read_text())
    return produced, timing, max(peak or 0, timing["peak_memory"])


def environment_code(analysis, root: Path) -> tuple[list[str], set[str]]:
    """``(findings, released)`` for an analysis whose ``environment`` names an interpreter (:func:`tvbo.run.analysis.digests.interpreter_environment`), both empty for any other: what of it is the study's own code or cannot be judged, one line each, and the modules its calls import that the environment has installed, whose calls are its comparator's rather than library callables of the study.

    A finding is: a string a call step passes that names a file inside the study but outside its ``sourcedata/`` (:func:`tvbo.run.runtimes.command.study_file`); an environment that is not on this machine, or an image, whose modules are not judged; a venv or conda prefix or an image file inside the study but outside ``sourcedata/``, which makes everything in it the study's; a module a call imports that the environment's interpreter finds there; a module lookup that fails or does not finish within :data:`LOCATE_SECONDS`; and a path file (``*.pth``) whose ``import`` line does more than import modules the environment has installed and call them without arguments, since what it runs is code no module lookup sees. A module is released when the environment's interpreter finds it in a folder the environment imports installed code from (:func:`tvbo.run.analysis.digests.environment_folders`), never the interpreter's own library; it is looked up by the driver in that interpreter (:func:`tvbo.run.runtimes.driver.locate`), which imports the parent packages of a dotted module.
    """
    import subprocess

    from tvbo.run.analysis.declared import procedure_steps
    from tvbo.run.analysis.digests import environment_folders, environment_location, interpreter_environment
    from tvbo.run.runtimes.command import named_study_file, study_file
    from tvbo.specify.elaboration.analyses import analysis_name, arg_items
    from tvbo.specify.sources.arguments import as_plain

    if interpreter_environment(analysis) is None:
        return [], set()
    root = Path(os.path.abspath(root))
    steps = [step for _, _, step in procedure_steps(analysis)]
    calls = [slot_of(step, "callable") for step in steps] if steps else [slot_of(analysis, "callable")]
    modules = sorted({str(slot_of(call, "module")) for call in calls if slot_of(call, "module")})
    found = []
    for text in (as_plain(slot_of(arg, "value")) for step in steps for _, arg in arg_items(slot_of(step, "arguments"))):
        own = named_study_file(text, root) if isinstance(text, str) and text else None
        if own is not None:
            found.append(f"passes the study file {own}")
    try:
        located = environment_location(analysis, root)
    except (OSError, ValueError) as error:
        return [*found, f"is not judged: {error}"], set()
    place = located.get("dataLocation") or located["container_image"]
    own = None if "://" in place else study_file(place, root)
    if own is not None:
        return [*found, f"runs in the study environment {own}"], set()
    if "dataLocation" not in located:
        return [*found, f"runs in the image {place}, whose modules are not judged"], set()
    hooks = _path_file_hooks(Path(place))
    argv = interpreter_argv(f"analysis {analysis_name(analysis)!r}", located, str(DRIVER), "--locate")
    argv += sorted({*modules, *(module for imported in hooks.values() for module in imported or ())})
    try:
        done = subprocess.run(argv, capture_output=True, text=True, timeout=LOCATE_SECONDS, check=False)
    except subprocess.TimeoutExpired:
        return [*found, f"looked its modules up in {place} for more than {LOCATE_SECONDS} s: not judged"], set()
    if done.returncode:
        tail = " ".join(done.stderr.strip().splitlines()[-3:])
        return [*found, f"failed to look its modules up in {place}: {tail}"], set()
    places, folders = json.loads(done.stdout), environment_folders(place)

    def installed(module: str) -> bool:
        origin = places.get(module)
        return bool(origin) and study_file(origin, root) is None and any(Path(origin).is_relative_to(f) for f in folders)

    for module in modules:
        own = study_file(places[module], root) if places.get(module) else None
        if own is not None:
            found.append(f"calls the study module {module} ({own})")
    for name, imported in sorted(hooks.items()):
        if imported is None or not all(map(installed, imported)):
            found.append(f"has the path file {name}, whose `import` line runs code no module lookup sees")
    return found, {module for module in modules if installed(module)}


def _path_file_hooks(prefix: Path) -> dict:
    """The path files (``*.pth``) of the environment at *prefix* that carry an ``import`` line, by file name: the modules those lines import, or ``None`` for a line that does anything but import modules and call one without arguments (``import x; x.install()``)."""
    hooks = {}
    for path in prefix.glob("lib/python*/site-packages/*.pth"):
        lines = [
            line.strip() for line in path.read_text(errors="replace").splitlines() if line.startswith(("import ", "import\t"))
        ]
        if not lines:
            continue
        imported: list | None = []
        for statement in (part.strip() for line in lines for part in line.split(";") if part.strip()):
            names = re.fullmatch(r"import\s+([\w.]+(?:\s*,\s*[\w.]+)*)", statement)
            if names:
                imported += [name.strip() for name in names.group(1).split(",")]
            elif not re.fullmatch(r"[\w.]+\(\)", statement):
                imported = None
                break
        hooks[path.name] = imported
    return hooks
