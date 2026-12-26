"""Run a study analysis's ``callable.command`` as a process, the renderer ``execution.backend: command`` names (:data:`tvbo.run.analysis.renderers.RENDERERS`).

A comparator is another framework's released code: a binary, a container image, a package built for its own interpreter. ``Command`` declares how to start it, with the analysis's arguments filled into its argument list, and which arrays it writes. Its evaluations are timed through the same :class:`~tvbo.run.timing.RunTiming` an experiment's are, so a comparator's ``timing__*`` record reads like a run's.
"""

from __future__ import annotations

import itertools
import os
import re
import shutil
import string
import subprocess
import tempfile
from collections import deque
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from tvbo.run.analysis.mapping import cell_value
from tvbo.run.analysis.sweeps import swept_axes
from tvbo.specify.elaboration.analyses import analysis_name, arg_items
from tvbo.specify.records import as_list, slot_of
from tvbo.specify.sources.files import file_iri

WORKDIR = "workdir"
"""The placeholder every template may use for the evaluation's working directory."""

CONTAINER_RUNTIMES = ("apptainer", "singularity")
"""The runtimes a ``container`` is run through, the first one installed."""

PART = "command"
"""The label of a command's one timed part on the record's ``part`` dimension."""

CODE_FLAGS = {
    **dict.fromkeys(("python", "pypy"), ("-c",)),
    **dict.fromkeys(("sh", "bash", "zsh", "dash", "ksh", "fish"), ("-c", "--command")),
    **dict.fromkeys(("node", "nodejs", "bun"), ("-e", "-p", "--eval", "--print")),
    "perl": ("-e", "-E"),
    "ruby": ("-e",),
    **dict.fromkeys(("Rscript", "R"), ("-e",)),
    "julia": ("-e", "-E", "--eval", "--print"),
    "lua": ("-e",),
    "php": ("-r",),
}
"""The code interpreters a command can run, by program name less any version suffix (``python3.12`` is ``python``), and the flags after which each takes code written into the declaration."""


def placeholders(command) -> set[str]:
    """Every name a ``{name}`` of the command's templates reads: ``argv``, ``container``, ``binds`` and each output's ``file``."""
    return {field for text in _templates(command, whole=True) for _, field, _, _ in _parse(text) if field is not None}


def render_command(analysis, kwargs: dict) -> dict:
    """The arrays the analysis's command writes, keyed by output name, and under ``execution.timing`` its timing record as ``timing__<name>``.

    The command runs as ``Command`` states: placeholders filled from *kwargs*, in a working directory emptied before each evaluation, inside its ``container`` when it declares one. Its outputs are read once the last evaluation has ended, an output declared so that it cannot be read being refused before the first (:func:`_refuse_unreadable_outputs`). The record's ``peak_memory`` is the largest peak read of one evaluation's process (:class:`~tvbo.run.timing.ProcessPeak`), start-up included, and not a number when every evaluation exited before its memory was read. A declared ``null_argv`` is timed first, the same way, as the part :data:`~tvbo.run.timing.NULL_PART`, and its largest peak read is the record's ``baseline_memory``; without one the record has no baseline.
    """
    call = slot_of(analysis, "callable")
    command = slot_of(call, "command")
    where = f"analysis {analysis_name(analysis)!r}"
    if command is None or slot_of(call, "module"):
        raise ValueError(
            f"{where}: `execution.backend: command` runs a `callable.command`, declared with no `module` beside it."
        )
    if WORKDIR in kwargs:
        raise ValueError(
            f"{where}: declares an argument named `{WORKDIR}`, the placeholder of the evaluation's working directory."
        )
    if slot_of(command, "binds") and not slot_of(command, "container"):
        raise ValueError(f"{where}: declares `binds` and no `container`; a bind mount is a container's.")
    _refuse_unreadable_outputs(where, command)
    with tempfile.TemporaryDirectory(prefix="tvbo-command-") as scratch:
        workdir, log = Path(scratch) / WORKDIR, Path(scratch) / "output.log"
        values, paths = _values(where, kwargs, Path(scratch) / "inputs")
        values[WORKDIR] = str(workdir)
        argv = _process_argv(where, command, values, paths + [str(workdir)])
        produced: dict = {}

        def fresh() -> None:
            shutil.rmtree(workdir, ignore_errors=True)
            workdir.mkdir()

        def read(_=None) -> dict:
            produced.update(_outputs(where, command, values, workdir, log))
            return produced

        if slot_of(slot_of(analysis, "execution"), "timing") is None:
            fresh()
            run_command(where, argv, workdir, log)
            return read()
        from tvbo.run.timing import NULL_PART, RunTiming

        timing, peaks = RunTiming.declared(analysis), {PART: [], NULL_PART: []}

        def time_part(part: str, process: list[str], result) -> None:
            timing.run(part, lambda _: peaks[part].append(run_command(where, process, workdir, log)), fresh, result)

        if slot_of(command, "null_argv"):
            time_part(NULL_PART, _process_argv(where, command, values, paths + [str(workdir)], "null_argv"), lambda _: {})
        time_part(PART, argv, read)
    record = timing.record(max(filter(None, peaks[PART]), default=np.nan), max(filter(None, peaks[NULL_PART]), default=None))
    return produced | {f"timing__{key}": value for key, value in record.items()}


def study_code(analysis, root: Path) -> list[str]:
    """What of the analysis's command is the study's own code rather than a released program, one line each, empty for an analysis that runs no command.

    Two kinds: code written into the declaration for a code interpreter (:func:`inline_code`), and a program or path that resolves inside the study *root* but outside its ``sourcedata/``, links kept. Every value an argument can take is judged: its literal ``value``, or for a swept argument each value its axis in the analysis's ``explorations`` takes (:func:`tvbo.run.analysis.sweeps.swept_axes`), and the path a ``used:`` file reference names, which counts wherever it points, while a relative literal counts only where it names something under *root*. A released package run by module, a binary on ``PATH``, an environment outside the study or staged under ``sourcedata/``, and an image's own entry point are none of the study's code.
    """
    command = slot_of(slot_of(analysis, "callable"), "command")
    if command is None:
        return []
    root = Path(os.path.abspath(root))
    arguments = dict(arg_items(slot_of(analysis, "arguments")))
    choices = {}
    for key, arg in arguments.items():
        iri, value = file_iri(slot_of(arg, "used")), slot_of(arg, "value")
        if iri is not None:
            choices[key] = [os.path.abspath(root / iri)]
        elif isinstance(value, (str, int, float, bool)):
            choices[key] = [str(value)]
    for axis in swept_axes(analysis):
        key = axis.parameter.partition(".")[2]
        declared = slot_of(arguments[key], "value")
        choices[key] = [str(cell_value(declared, v, axis)) for v in axis.values]
    templates = _templates(command)
    argv, null_argv = ([str(t) for t in as_list(slot_of(command, slot))] for slot in ("argv", "null_argv"))
    fields = sorted({field for template in templates for _, field, _, _ in _parse(template) if field is not None})
    found = []
    for cell in itertools.product(*(choices.get(field, [""]) for field in fields)):
        values = dict(zip(fields, cell, strict=True))
        for process in (argv, null_argv):
            flag = inline_code([_filled(template, values) for template in process], root)
            if flag is not None:
                found.append(f"runs inline code after {flag!r}")
        for word in (_filled(template, values) for template in templates):
            for text in filter(None, {word, word.rpartition("=")[2]}):
                own = named_study_file(text, root)
                if own is not None:
                    found.append(f"runs the study file {own}")
    return list(dict.fromkeys(found))


def named_study_file(text: str, root: Path) -> str | None:
    """The study file (:func:`study_file`) a word names, as an absolute path or one that exists relative to the study *root*, else ``None``."""
    named = Path(text).is_absolute() or os.path.lexists(root / text)
    return study_file(root / text, root) if named else None


def study_file(path, root: Path) -> str | None:
    """*path* relative to the study *root* when it lies inside the study but outside its ``sourcedata/``, links kept, else ``None``: the test by which a program, a path or a module is the study's own code rather than a released program's."""
    from tvbo.specify.sources.study_layout import study_path

    root = Path(os.path.abspath(root))
    path = Path(os.path.abspath(path))
    staged = Path(os.path.abspath(study_path("sourcedata", root)))
    inside = path != root and path.is_relative_to(root) and not path.is_relative_to(staged)
    return str(path.relative_to(root)) if inside else None


def inline_code(argv: list[str], root: Path) -> str | None:
    """The word of a filled argument list after which its program, a code interpreter of :data:`CODE_FLAGS`, takes code written into the declaration, else ``None``.

    The program is the first word named as a code interpreter, so one a launcher starts (``env``, ``timeout 10``, ``uv run``, ``conda run -n e``, ``apptainer exec image``) is judged as one run directly. Its words are read up to ``--``, ``-m`` or the first that names an existing file, where the interpreter's own options end and a script's begin. A code flag counts as the word itself (``-c``, ``--eval``), the last of a cluster of short flags (``bash -lc``, ``perl -ne``), with the code attached (``python -cprint(1)``, ``node --eval=…``), and is followed by its code; code that is a number or names an existing file, relative to *root* or absolute, is no code.
    """

    def exists(text: str) -> bool:
        return bool(text) and os.path.lexists(Path(root) / text)

    names = [re.sub(r"[\d.]+$", "", Path(word).name) for word in argv]
    start = next((at for at, name in enumerate(names) if name in CODE_FLAGS), None)
    words = list(argv[start:]) if start is not None else []
    flags = CODE_FLAGS[names[start]] if start is not None else None
    for word, following in zip(words[1:], [*words[2:], None], strict=True) if flags else ():
        if word in ("--", "-m") or exists(word):
            return None
        name, equals, attached = word.partition("=")
        if word in flags or (re.fullmatch(r"-[A-Za-z]+", word) and f"-{word[-1]}" in flags):
            code = following
        elif name.startswith("--") and equals and name in flags:
            code = attached
        elif not word.startswith("--") and word[:2] in flags and len(word) > 2:
            code = word[2:]
        else:
            continue
        if code is not None and not exists(code) and not _number(code):
            return word
    return None


def _number(text: str) -> bool:
    """Whether *text* reads as a number."""
    try:
        float(text)
    except ValueError:
        return False
    return True


def _filled(template: str, values: Mapping[str, str]) -> str:
    """*template* with each placeholder replaced by its value in *values*, an empty text where it has none."""
    return "".join(text + (values.get(field, "") if field is not None else "") for text, field, _, _ in _parse(template))


def _templates(command, whole: bool = False) -> list[str]:
    """The command's templates that start a process: each ``argv`` and ``null_argv`` entry, the ``container`` and the host side of each of ``binds``; with *whole*, each of ``binds`` whole and each output's ``file`` besides."""
    binds = [str(b) if whole else str(b).partition(":")[0] for b in as_list(slot_of(command, "binds"))]
    files = [slot_of(output, "file") for _, output in arg_items(slot_of(command, "outputs"), "outputs")] if whole else []
    argvs = [*as_list(slot_of(command, "argv")), *as_list(slot_of(command, "null_argv"))]
    return [str(t) for t in [*argvs, slot_of(command, "container"), *binds, *files] if t]


def _parse(template: str):
    """``(literal_text, field, format_spec, conversion)`` for each piece of *template*, as :class:`string.Formatter` reads it."""
    return string.Formatter().parse(template)


def _fill(where: str, template: str, values: Mapping[str, str]) -> str:
    """*template* with every placeholder replaced by its value; a placeholder naming no argument, reaching into one, or formatting its value is refused."""
    for _, field, spec, conversion in _parse(template):
        if field is not None and (spec or conversion):
            raise ValueError(
                f"{where}: the command template {template!r} gives `{{{field}}}` a conversion or format spec; a placeholder takes its argument's text as it is."
            )
        if field is not None and field not in values:
            raise ValueError(
                f"{where}: the command template {template!r} reads `{{{field}}}`, which names no argument of the analysis (have {sorted(values)})."
            )
    return template.format_map(values)


def _values(where: str, kwargs: dict, inputs: Path) -> tuple[dict[str, str], list[str]]:
    """Each argument as the text a placeholder takes (``Command``), and the paths among them, which a container binds."""
    import xarray as xr

    values, paths = {}, []
    for key, value in kwargs.items():
        if isinstance(value, Path):
            values[key] = str(value)
            paths.append(str(value))
        elif isinstance(value, (xr.DataArray, np.ndarray)) and np.ndim(value) == 0:
            values[key] = str(np.asarray(value).item())
        elif isinstance(value, (xr.DataArray, np.ndarray)):
            inputs.mkdir(exist_ok=True)
            path = inputs / f"{key}.npy"
            np.save(path, np.asarray(value))
            values[key] = str(path)
            paths.append(str(path))
        elif isinstance(value, (str, int, float, bool, np.generic)):
            values[key] = str(value)
        else:
            raise ValueError(
                f"{where}, argument {key!r}: a command takes a scalar, a path or an array for each placeholder, and this argument is a {type(value).__name__}; sweep a list of values with the analysis's `explorations`."
            )
    return values, paths


def _process_argv(where: str, command, values: dict, paths: list[str], slot: str = "argv") -> list[str]:
    """The process's argument list: the filled ``argv``, or the filled *slot* (``null_argv``), run inside the filled ``container`` when one is declared, the first runtime of :data:`CONTAINER_RUNTIMES` installed, with each of *paths* the filled ``argv`` names mounted at its own path and the declared ``binds`` beside them."""
    argv = [_fill(where, str(part), values) for part in as_list(slot_of(command, slot))]
    image = slot_of(command, "container")
    if not argv:
        raise ValueError(f"{where}: the command's `{slot}` is empty; its first entry is the program.")
    if image is None:
        return [found_program(where, argv[0]), *argv[1:]]
    binds = [_fill(where, str(bind), values) for bind in as_list(slot_of(command, "binds"))]
    return container_argv(where, _fill(where, str(image), values), argv, paths, binds)


def container_argv(where: str, image: str, argv: list[str], paths: list[str], binds: list[str] = ()) -> list[str]:
    """The argument list that runs *argv* inside *image*, an image file or a ``scheme://`` reference such as ``docker://``, through the first runtime of :data:`CONTAINER_RUNTIMES` installed, with each of *paths* that *argv* names mounted at its own path and *binds* beside them; an image file or a runtime that is not there is refused."""
    if "://" not in image and not Path(image).is_file():
        raise FileNotFoundError(f"{where}: the container image {image} is not on this machine.")
    runtime = next((found for found in map(shutil.which, CONTAINER_RUNTIMES) if found), None)
    if runtime is None:
        raise FileNotFoundError(
            f"{where}: runs in the container {image}, and none of {', '.join(CONTAINER_RUNTIMES)} is installed here."
        )
    mounts = [f"{path}:{path}" for path in dict.fromkeys(paths) if any(path in part for part in argv)] + list(binds)
    return [runtime, "exec", *(flag for bind in mounts for flag in ("--bind", bind)), image, *argv]


def found_program(where: str, program: str) -> str:
    """The program a command runs: a path that exists, or a name found on ``PATH``."""
    found = (program if Path(program).is_file() else None) if "/" in program else shutil.which(program)
    if found is None:
        raise FileNotFoundError(f"{where}: the command's program {program} is not on this machine.")
    return found


def run_command(where: str, argv: list[str], workdir: Path, log: Path, failure: str | None = None) -> int | None:
    """One evaluation: the process run to its exit in *workdir*, its standard output kept in *log* and its standard error beside it, with the suffix ``.err``, and the peak resident set size of its largest process in bytes, ``None`` when it exited before it was read (:meth:`tvbo.run.timing.ProcessPeak.bytes`); refused with the end of what it printed when its status is not zero, as the command's exit or, given *failure*, as that failing."""
    with open(log, "w+b") as out, open(log.with_suffix(".err"), "w+b") as err:
        from tvbo.run.timing import ProcessPeak

        process = subprocess.Popen(argv, cwd=workdir, stdin=subprocess.DEVNULL, stdout=out, stderr=err)
        peak = ProcessPeak(process.pid)
        try:
            _, status, usage = os.wait4(process.pid, 0)
        except BaseException:
            process.kill()
            process.wait()
            raise
        finally:
            peak.stop()
        process.returncode = os.waitstatus_to_exitcode(status)
        if process.returncode:
            printed = []
            for stream in (out, err):
                stream.seek(0)
                printed += stream.read().decode(errors="replace").strip().splitlines()
            tail = "\n".join(printed[-20:])
            said = f"{failure} failed" if failure else f"the command {argv[0]} exited"
            raise RuntimeError(f"{where}: {said} with status {process.returncode}:\n{tail}")
    return peak.bytes(usage)


def _refuse_unreadable_outputs(where: str, command) -> None:
    """Refuse, before the command runs and naming *where* and the output, a declared output that cannot be read: one declaring both or neither of ``file`` and ``stdout``, and one read from ``stdout``, which is one number, that declares ``dims`` or whose pattern has several groups."""
    for key, output in arg_items(slot_of(command, "outputs"), "outputs"):
        at, file, pattern = f"{where}, output {key!r}", slot_of(output, "file"), slot_of(output, "stdout")
        if (file is None) == (pattern is None):
            said = (
                "declares `file` and `stdout`; an output is read from one" if file else "declares neither `file` nor `stdout`"
            )
            raise ValueError(f"{at}: {said}, the file the command writes or what it prints.")
        if pattern is None:
            continue
        if slot_of(output, "dims"):
            raise ValueError(f"{at}: declares `dims` beside `stdout`, which reads one number.")
        groups = re.compile(pattern).groups
        if groups > 1:
            raise ValueError(
                f"{at}: the pattern `{pattern}` captures {groups} groups; it captures the one number the output is."
            )


def _outputs(where: str, command, values: dict, workdir: Path, log: Path) -> dict:
    """Each declared output read from the file the last evaluation wrote in *workdir*, under its declared dims, or from its standard output *log*, read once where an output declares ``stdout`` (:func:`_printed`), the declarations checked before the command ran (:func:`_refuse_unreadable_outputs`)."""
    from tvbo.specify.sources.array_formats import read_array

    outputs = arg_items(slot_of(command, "outputs"), "outputs")
    printed = log.read_text(errors="replace") if any(slot_of(o, "stdout") is not None for _, o in outputs) else ""
    out = {}
    for key, output in outputs:
        file, pattern = slot_of(output, "file"), slot_of(output, "stdout")
        if pattern is not None:
            out[key] = _printed(f"{where}, output {key!r}", pattern, printed)
            continue
        path = (workdir / _fill(where, str(file), values)).resolve()
        if not path.is_relative_to(workdir.resolve()):
            raise ValueError(f"{where}, output {key!r}: its file {path} is outside the evaluation's working directory.")
        if not path.is_file():
            wrote = sorted(str(p.relative_to(workdir)) for p in workdir.rglob("*") if p.is_file())
            raise FileNotFoundError(f"{where}, output {key!r}: the command wrote no {path.name} (it wrote {wrote}).")
        out[key] = read_array(path, slot_of(output, "key"), dims=tuple(as_list(slot_of(output, "dims"))))
    return out


def _printed(where: str, pattern: str, printed: str) -> float:
    """The number the regular expression *pattern*, of at most one group (:func:`_refuse_unreadable_outputs`), captures in its last match of *printed*, the command's standard output: its group, or the whole match where it has none. Refused, naming *where*: no match, and a capture that is no number."""
    last = next(iter(deque(re.finditer(pattern, printed, re.MULTILINE), maxlen=1)), None)
    if last is None:
        raise ValueError(f"{where}: the command printed nothing that matches `{pattern}` on its standard output.")
    captured = last.group(1 if last.re.groups else 0) or ""
    if not _number(captured):
        raise ValueError(f"{where}: the pattern `{pattern}` captured {captured!r}, which is no number.")
    return float(captured)
