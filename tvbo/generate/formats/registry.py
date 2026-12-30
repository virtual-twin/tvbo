"""Export-format registry.

Single source of truth for *all* SimulationExperiment export backends: serialisation formats (YAML, openMINDS), reports (markdown, PDF), and code generators (TVB, JAX, tvboptim, Julia, NeuroML/LEMS, …).

A backend self-registers an :class:`ExportFormat` describing:

* canonical key + aliases  (resolution)
* human label, file extension, MIME type   (UI / API)
* a renderer callable                       (dispatch)
* optional flags                            (``supports_with_data``, …)

Adding a new backend = calling :func:`register` once in :mod:`tvbo.generate.formats.builtin`. Dispatch (`SimulationExperiment.render`), discovery (`/api/v1/experiments/formats`, OntologyAPI), and the extension/UI dropdown all light up automatically.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

# Renderer signature: (experiment, **kwargs) -> str
Renderer = Callable[..., str]
# Importer signature: (path) -> SimulationExperiment | SimulationStudy | Network | Dynamics | ...
Importer = Callable[..., Any]


@dataclass(frozen=True)
class ExportFormat:
    """Descriptor for an export backend."""

    key: str
    label: str
    extension: str
    media_type: str
    renderer: Renderer | None = None
    aliases: tuple[str, ...] = ()
    supports_with_data: bool = False
    description: str = ""
    importer: Importer | None = None
    # Whether the renderer writes the file itself, given its path as `outputfile`, because what it writes depends on where the file goes.
    writes_file: bool = False
    # The options of `tvbo export` its renderer reads, by name, any other being refused.
    options: tuple[str, ...] = ()
    extensions: tuple[str, ...] = ()  # extra accepted file suffixes (incl. leading dot)
    # Output language for `tvbo.generate.printing.style`; empty means "return verbatim".
    language: str = ""
    # False for a format that writes the recipe out, such as YAML or a report: it integrates nothing, so it is neither lowered nor held to a backend's capabilities.
    integrates: bool = True
    # Whether the file it writes says by which method to integrate (`tvbo.specify.elaboration.features.refuse_unoffered_method`).
    states_method: bool = True
    # The class of record it writes, for a format that writes neither an experiment nor a part of one.
    record: str = ""

    def to_public_dict(self) -> dict[str, Any]:
        """Serialisable view (without the renderer callable)."""
        d = asdict(self)
        d.pop("renderer", None)
        d["aliases"] = list(self.aliases)
        d["format"] = d.pop("key")  # back-compat with previous _EXPORT_FORMATS shape
        return d


_REGISTRY: dict[str, ExportFormat] = {}


def register(fmt: ExportFormat, *, overwrite: bool = False) -> ExportFormat:
    """Register *fmt* under its canonical key and all aliases.

    Raises ``ValueError`` if a key is already taken (unless ``overwrite``).
    """
    keys = (fmt.key, *fmt.aliases)
    if not overwrite:
        for k in keys:
            if k in _REGISTRY:
                raise ValueError(f"Export format key '{k}' is already registered (by '{_REGISTRY[k].key}').")
    for k in keys:
        _REGISTRY[k.lower()] = fmt
    return fmt


def resolve(key: str) -> ExportFormat:
    """Look up an :class:`ExportFormat` by canonical key or alias."""
    fmt = _REGISTRY.get(key.lower())
    if fmt is None:
        valid = sorted({f.key for f in _REGISTRY.values()})
        raise ValueError(f"Unknown export format '{key}'. Valid: {', '.join(valid)}")
    return fmt


def refuse_other_record(fmt: ExportFormat, kind: str) -> None:
    """Raise a ``ValueError`` where *fmt* writes one class of record (`ExportFormat.record`) and a record of class *kind* is not of it."""
    if fmt.record and fmt.record != kind:
        raise ValueError(f"the {fmt.key!r} format writes a {fmt.record}, and not a {kind}.")


def list_formats() -> list[ExportFormat]:
    """Return all registered formats (deduplicated, ordered by canonical key)."""
    seen: dict[str, ExportFormat] = {}
    for fmt in _REGISTRY.values():
        seen.setdefault(fmt.key, fmt)
    return list(seen.values())


def list_format_dicts(of_experiments: bool = False) -> list[dict[str, Any]]:
    """Public dict view of all formats — for API/UI dropdowns — or only of those an experiment or a part of one is written in or read from (*of_experiments*), which leaves out those of another class of record (`ExportFormat.record`)."""
    return [f.to_public_dict() for f in list_formats() if not (of_experiments and f.record)]


def has(key: str) -> bool:
    """Report whether a format is registered under the given key or alias.

    Args:
        key: Canonical key or alias to check (matched case-insensitively).

    Returns:
        `True` if a format is registered under `key`, otherwise `False`.
    """
    return key.lower() in _REGISTRY


def keys() -> Iterable[str]:
    """Return a view of every registered key and alias.

    Returns:
        A view over all lookup keys, including canonical keys and aliases (all lowercased). The same format may appear under several keys.
    """
    return _REGISTRY.keys()


def _all_extensions(fmt: ExportFormat) -> tuple[str, ...]:
    """All file suffixes claimed by *fmt* (canonical + extras), lowercased."""
    exts = (fmt.extension, *fmt.extensions)
    return tuple(e.lower() for e in exts if e)


def resolve_by_extension(suffix: str) -> ExportFormat:
    """Look up a format by file suffix (e.g. ``'.yaml'``, ``'.nml'``).

    Raises ``ValueError`` if no format claims the suffix or if multiple formats claim it ambiguously.
    """
    suffix = suffix.lower()
    if not suffix.startswith("."):
        suffix = "." + suffix
    matches = [f for f in list_formats() if suffix in _all_extensions(f)]
    if not matches:
        raise ValueError(f"No export format registered for suffix {suffix!r}.")
    if len(matches) > 1:
        keys_ = sorted({f.key for f in matches})
        raise ValueError(f"Suffix {suffix!r} is ambiguous — claimed by: {', '.join(keys_)}. Pass an explicit format.")
    return matches[0]


def is_foreign(path: str | Path) -> bool:
    """Whether the file at *path* is in a format foreign to a study's analyses: one whose suffix the importer of the ``table`` format claims (``.xlsx``, ``.csv``, ``.tsv``, ``.npz``). An analysis reads such a file in one place, the declared conversion of its ``table`` into a container, and every other analysis reads that container; outside the analyses tvbo reads a CSV or TSV itself too, such as a network's delimited matrix or a cohort's members file."""
    return Path(path).suffix.lower() in _all_extensions(resolve("table"))
