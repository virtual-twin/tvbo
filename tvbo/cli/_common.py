"""Shared helpers for CLI verbs: SPEC resolution, output, error reporting.

Keeps the per-verb modules as thin as possible.
"""

from __future__ import annotations

import json as _json
import logging
import os
from contextlib import contextmanager
from email.message import Message
from pathlib import Path
from typing import Annotated, Any
from urllib.parse import unquote, urlsplit

import typer

logger = logging.getLogger("tvbo.cli")


# A SPEC is a path, a CURIE (`dynamics:JansenRit`), or a bare DB name.
_CURIE_TO_CLASS = {
    "study": "SimulationStudy",
    "experiment": "SimulationExperiment",
    "dynamics": "Dynamics",
    "model": "Dynamics",
    "network": "Network",
    "coupling": "Coupling",
    "integrator": "Integrator",
    "function": "Function",
    "observation": "Observation",
    "atlas": "BrainAtlas",
    "continuation": "Continuation",
}


def is_web_address(spec: str) -> bool:
    return spec.startswith(("http://", "https://"))


def fetched(ctx: typer.Context, spec: str) -> str:
    """*spec*, or the file in the current directory that holds its content when *spec* is a web address.

    The file has the name the server gives it (``Content-Disposition``), else the last part of the address. A file of that name with other content is never overwritten: it may be a recipe somebody edited. A link of that name is read through and keeps its name, which a kit is called by. Shell completion parses the arguments too and fetches nothing.
    """
    if ctx.resilient_parsing or not is_web_address(spec):
        return spec
    import requests

    from tvbo.common.addresses import without_credentials
    from tvbo.common.files import written_whole

    address = without_credentials(spec)
    try:
        response = requests.get(spec, timeout=60)
        response.raise_for_status()
    except requests.RequestException as error:
        raise typer.BadParameter(f"Could not fetch {address}: {without_credentials(str(error))}") from error
    if response.headers.get("Content-Type", "").startswith("text/html"):
        raise typer.BadParameter(
            f"{address} is a web page. Give the address of the file itself, on GitHub the one behind 'Raw'."
        )
    header = Message()
    header["Content-Disposition"] = response.headers.get("Content-Disposition", "")
    name = Path(header.get_filename() or unquote(urlsplit(spec).path)).name
    if not Path(name).suffix:
        raise typer.BadParameter(f"{address} names no file.")
    target = Path.cwd() / name
    try:
        if not os.path.lexists(target):
            with written_whole(target) as part:
                part.write_bytes(response.content)
        elif target.read_bytes() != response.content:
            raise typer.BadParameter(f"{target} exists and differs from {address}. Run it by its path, or move it away.")
    except OSError as error:
        raise typer.BadParameter(f"Could not save {address}: {error}") from error
    logger.info("fetched %s to %s", address, target)
    return str(target)


SpecArg = Annotated[str, typer.Argument(help="Path, web address, CURIE, or DB name.", callback=fetched)]
"""The study, experiment or model a command works on. A web address is fetched into the current directory, where the run writes its results."""


SEVERAL = "Several: comma-separated or by repeating the option."
"""What the help of an option that takes names says of giving more than one; :func:`tvbo.common.names.listed_names` reads both forms."""


def _is_pathlike(spec: str) -> bool:
    return ("/" in spec) or spec.startswith(".") or Path(spec).suffix != ""


def resolve_spec(spec: str) -> tuple[str, Any]:
    """Resolve *spec* to ``(kind, obj)``.

    *kind* is one of ``'study'``, ``'experiment'``, ``'dynamics'``,
    ``'network'``, … and *obj* is the loaded class instance.

    A web address is no spec here: :data:`SpecArg` has fetched the file by the time a command runs.
    """
    if spec.startswith("file://"):
        spec = spec[len("file://") :]

    # Path?
    if _is_pathlike(spec):
        path = Path(spec).expanduser()
        if not path.exists():
            raise typer.BadParameter(f"No such file: {path}")
        return _load_from_file(path)

    # CURIE? (`prefix:name`)
    if ":" in spec and not spec.startswith(":"):
        prefix, _, name = spec.partition(":")
        cls_name = _CURIE_TO_CLASS.get(prefix.lower())
        if cls_name is None:
            raise typer.BadParameter(f"Unknown CURIE prefix {prefix!r}. Known: {', '.join(sorted(_CURIE_TO_CLASS))}")
        return _load_from_db(cls_name, name)

    # Bare name — try Study, then Experiment, then Dynamics
    for cls_name in ("SimulationStudy", "SimulationExperiment", "Dynamics"):
        try:
            return _load_from_db(cls_name, spec)
        except FileNotFoundError:
            continue
    raise typer.BadParameter(f"Could not resolve {spec!r}: not a path, CURIE, or known DB entry.")


def followed_document(spec: str, obj: Any = None) -> str:
    """The recipe a run or a kit of *spec* follows: for a file that only names a TVB-O document, as an openMINDS graph does, that document, so paths and records are those of the document; else *spec*. *obj* is what *spec* resolves to, resolved here when it is not given."""
    from tvbo.specify.sources.study_layout import spec_file

    path = spec_file(spec)
    if path is None or path.suffix.lower() in {".yaml", ".yml"}:
        return spec
    source = getattr(obj if obj is not None else resolve_spec(spec)[1], "_source_file", None)
    return str(source) if source else spec


def parse_assignment(raw: str, flag: str, form: str = "key=value") -> tuple[str, str]:
    """Split one ``KEY=VALUE`` command-line assignment into its stripped key and its verbatim value.

    Leading dashes are dropped, so ``--slurm.account=foo`` and ``slurm.account=foo`` are the same assignment. A missing ``=`` is a usage error naming *flag* and the *form* it expects.
    """
    s = raw.lstrip("-")
    if "=" not in s:
        raise typer.BadParameter(f"{flag} {raw!r} must be of the form {form}")
    key, _, value = s.partition("=")
    return key.strip(), value


def listed_parts(listing: Path | None) -> list[Path]:
    """The parts the ``--parts-from`` file *listing* names, one per non-blank line; empty without a listing.

    A listing that names no part is a usage error, since a gather of nothing would write an empty result.
    """
    if listing is None:
        return []
    parts = [Path(line.strip()) for line in listing.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not parts:
        raise typer.BadParameter(f"{listing} names no part.", param_hint="--parts-from")
    return parts


def _load_from_file(path: Path) -> tuple[str, Any]:
    """Best-effort type detection by reading the YAML's `class:` / shape."""
    import tvbo

    suffix = path.suffix.lower()
    if suffix not in {".yaml", ".yml"}:
        # Try the registry's importer (e.g. *.bidsdir, *.sedml, *.omex)
        from tvbo.generate.formats import load as _load
        from tvbo.generate.formats import resolve_by_extension

        try:
            fmt = resolve_by_extension(suffix)
        except ValueError as e:
            raise typer.BadParameter(str(e)) from e
        if fmt.importer is None:
            raise typer.BadParameter(f"Format {fmt.key!r} has no importer; cannot load {path}.")
        obj = _load(fmt.key, path)
        return _classify(obj), obj

    # YAML — try Study (it can contain Experiments, and a study-of-studies is just one with `studies:`), falling back to Experiment. `declares_study` takes a file that names its own class in the `tvbo_class:` envelope at its word and reads the shape of one that does not.
    from tvbo.specify.sources.yaml_loader import declared_class, declares_study

    text = path.read_text(encoding="utf-8")
    declared = declared_class(text)
    if declared not in ("SimulationStudy", "SimulationExperiment", "Dynamics") and hasattr(
        getattr(tvbo, declared or "", None), "from_file"
    ):
        try:
            obj = getattr(tvbo, declared).from_file(str(path))
        except Exception as e:
            raise typer.BadParameter(f"Could not load {path} as the {declared} it declares: {type(e).__name__}: {e}") from e
        return _classify(obj), obj
    looks_like_study = declares_study(text)
    # Each fallback's error is kept: when they all fail, the last one (Dynamics) is about the least likely interpretation, so reporting only that sends the reader chasing a "bad Dynamics" that was never what the file is. A spec the running tvbo is too old to parse looked exactly like a malformed Dynamics until the earlier errors were surfaced.
    attempts: list[tuple[str, Exception]] = []
    if looks_like_study:
        try:
            obj = tvbo.SimulationStudy.from_file(str(path))
            return "study", obj
        except Exception as e:
            attempts.append(("study", e))

    try:
        obj = tvbo.SimulationExperiment.from_file(str(path))
        return "experiment", obj
    except Exception as e:
        attempts.append(("experiment", e))

    try:
        obj = tvbo.Dynamics.from_file(str(path))
        return "dynamics", obj
    except Exception as e:
        attempts.append(("dynamics", e))

    # Report the most specific interpretation the file actually looked like — the first one tried — and list the rest so nothing is hidden.
    kind, primary = attempts[0]
    detail = "\n".join(f"  - as {k}: {type(x).__name__}: {x}" for k, x in attempts)
    raise typer.BadParameter(
        f"Could not load {path} as a study, experiment or dynamics.\n{detail}\n"
        f"The {kind} error above is the most likely one to act on."
    ) from primary


def _load_from_db(cls_name: str, name: str) -> tuple[str, Any]:
    import tvbo

    cls = getattr(tvbo, cls_name)
    obj = cls.from_db(name)
    return _classify(obj), obj


def _classify(obj: Any) -> str:
    cls_name = type(obj).__name__
    return {
        "SimulationStudy": "study",
        "SimulationExperiment": "experiment",
        "Dynamics": "dynamics",
        "Network": "network",
        "Coupling": "coupling",
        "ScientificArgument": "argument",
    }.get(cls_name, cls_name.lower())


# Output helpers


def emit_json(payload: Any) -> None:
    """Write a single JSON line to stdout (CLI machine-readable contract)."""
    typer.echo(_json.dumps(payload, default=str, sort_keys=True))


def info(msg: str) -> None:
    """Human-facing progress line, routed through the central ``tvbo`` logger.

    Emits at INFO on ``tvbo.cli`` (stderr by default), so ``--quiet`` / ``TVBO_LOG_LEVEL`` govern it exactly as they govern in-process ``.run()``.
    """
    logger.info(msg)


def warn(msg: str) -> None:
    """Human-facing warning line, routed through the central ``tvbo`` logger.

    Emits at WARNING on ``tvbo.cli`` (stderr by default), so ``--quiet`` / ``TVBO_LOG_LEVEL`` govern it exactly as they govern ``info`` / ``.run()``.
    """
    logger.warning(msg)


def die(msg: str, code: int = 1) -> None:
    """Log *msg* at ERROR and abort the CLI with *code*.

    A fatal abort must always explain itself: when the configured level would suppress ERROR (e.g. ``--log-level OFF`` / ``TVBO_LOG_LEVEL=OFF``) the reason still goes to stderr, so the CLI never exits non-zero in silence.
    """
    if logger.isEnabledFor(logging.ERROR):
        logger.error(msg)
    else:
        typer.echo(f"error: {msg}", err=True)
    raise typer.Exit(code)


@contextmanager
def fatal():
    """Report a :class:`tvbo.run.study.errors.StudyRunError` raised inside the block through :func:`die`.

    The library never exits the process, so the Python API sees an exception rather than ``typer.Exit``; this is where the command line turns that refusal into its error line and exit code 1. Every other exception propagates untouched.
    """
    from tvbo.run.study.errors import StudyRunError

    try:
        yield
    except StudyRunError as e:
        die(str(e))
