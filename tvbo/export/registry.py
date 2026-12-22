"""Export-format registry.

Single source of truth for *all* SimulationExperiment export backends: serialisation formats (YAML, openMINDS), reports (markdown, PDF), and code generators (TVB, JAX, tvboptim, Julia, NeuroML/LEMS, …).

A backend self-registers an :class:`ExportFormat` describing:

* canonical key + aliases  (resolution)
* human label, file extension, MIME type   (UI / API)
* a renderer callable                       (dispatch)
* optional flags                            (``supports_with_data``, …)

Adding a new backend = importing this module and calling :func:`register` once. Dispatch (`SimulationExperiment.render`), discovery (`/api/v1/experiments/formats`, OntologyAPI), and the extension/UI dropdown all light up automatically.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

# Renderer signature: (experiment, **kwargs) -> str
Renderer = Callable[..., str]
# Importer signature: (path) -> SimulationExperiment | SimulationStudy | Network | Dynamics | ...
Importer = Callable[..., Any]


class StartKind(StrEnum):
    """What a backend must do to honour a `tvbo.adapters.base.ParameterStart`: draw a dynamics parameter per node, draw a coupling parameter per node or per connection, evaluate a parameter's equation once, or draw a start again for each trial of an `n_trials` ensemble; or, for a distribution declared with ``axis: time``, draw again at every step a dynamics parameter (``TIME``), a coupling parameter (``COUPLING_TIME``), the one such parameter of a stimulus whose signal is an equation of time (``STIMULUS_TIME``), or any other event's (``EVENT_TIME``: a state-triggered, recorded or sourced event's, or one of several on one event). ``tuple(StartKind)`` is every kind, and each value is the `BackendCapability` a backend lists under `supports` to honour it."""

    NODE = "ParameterStartNode"
    COUPLING = "ParameterStartCoupling"
    EQUATION = "ParameterStartEquation"
    TRIAL = "ParameterStartTrial"
    TIME = "ParameterStartTime"
    COUPLING_TIME = "ParameterStartCouplingTime"
    STIMULUS_TIME = "ParameterStartStimulusTime"
    EVENT_TIME = "ParameterStartEventTime"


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
    extensions: tuple[str, ...] = ()  # extra accepted file suffixes (incl. leading dot)
    # Output language for `tvbo.codegen.style`; empty means "return verbatim".
    language: str = ""
    # False for a format that writes the recipe out, such as YAML or a report: it integrates nothing, so it is neither lowered nor held to a backend's capabilities.
    integrates: bool = True
    # How this backend draws a noise the experiment declares: "per_state" an amplitude per state variable, "shared" one amplitude for every state variable it drives, "none" no noise at all (`refuse_undrawn_noise`); None leaves it unchecked.
    noise: str | None = None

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


def list_formats() -> list[ExportFormat]:
    """Return all registered formats (deduplicated, ordered by canonical key)."""
    seen: dict[str, ExportFormat] = {}
    for fmt in _REGISTRY.values():
        seen.setdefault(fmt.key, fmt)
    return list(seen.values())


def list_format_dicts() -> list[dict[str, Any]]:
    """Public dict view of all formats — for API/UI dropdowns."""
    return [f.to_public_dict() for f in list_formats()]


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


#: `ExportFormat.noise` for the run-only backends, which no format registers.
RUN_ONLY_NOISE = {"pyrates": "none"}


def noise_backends(*draws: str) -> str:
    """The keys of the formats whose `ExportFormat.noise` is one of *draws*, sorted and comma-separated, for a message that names where a refused noise runs."""
    return ", ".join(sorted(f.key for f in list_formats() if f.noise in draws))


def refuse_undrawn_noise(experiment, key: str) -> None:
    """Raise where the backend *key* draws no noise (`ExportFormat.noise`, else `RUN_ONLY_NOISE`) and a noise of *experiment* drives a state variable (`SimulationExperiment.noise_driven`), which the backend would integrate without it: the one check `render` and the run path share."""
    fmt = _REGISTRY.get(key.lower())
    draws = RUN_ONLY_NOISE.get(key.lower()) if fmt is None else fmt.noise
    driven = getattr(experiment, "noise_driven", None) if draws == "none" else None
    if driven:
        raise NotImplementedError(
            f"the {key if fmt is None else fmt.key} backend draws no noise, so the noise this experiment declares on {', '.join(driven)} would be dropped. "
            f"Run it on a backend that draws noise ({noise_backends('per_state', 'shared')})."
        )


def render(experiment, fmt_key: str, **kwargs) -> str:
    """Resolve *fmt_key*, read *experiment* elaborated (`SimulationExperiment.elaborate`, which leaves the record it is given as it was), lower it (:func:`tvbo.multiscale.lower`) for a format that integrates, refuse what it needs and the backend does not support (`tvbo.semantics.refuse_unsupported`), a noise the backend would not draw (`refuse_undrawn_noise`), a transform aimed at a layer its network lacks (`Network.refuse_transforms_without_a_layer`) and a model, a coupling or the experiment's own functions declaring a name the format's language reserves (:func:`tvbo.codegen.code.refuse_reserved_names`), invoke its renderer with every bound argument holding its value (`SimulationExperiment.arguments_bound`), refuse a render that does not read a bound array into its module constant, prune its dead imports, and format it.

    All three happen here rather than in each renderer so that every backend — including the ones that render through an adapter and never touch the template helpers — is held to the same house style. Pruning precedes formatting because it edits statements and black only edits layout. See :mod:`tvbo.codegen.prune` and :mod:`tvbo.codegen.style`.
    """
    from tvbo.adapters.base import dynamics_library
    from tvbo.codegen.code import refuse_reserved_names
    from tvbo.utils import keyed_items

    fmt = resolve(fmt_key)
    if fmt.renderer is None:
        raise ValueError(f"Export format {fmt.key!r} is import-only; it has no renderer.")
    if hasattr(experiment, "elaborate"):
        experiment = experiment.elaborate()
    if fmt.integrates:
        from tvbo.multiscale import lower
        from tvbo.run.cells import refuse_unexpanded_run_cells
        from tvbo.semantics import refuse_unsupported

        experiment = lower(experiment)
        refuse_unsupported(experiment, fmt.key)
        refuse_unexpanded_run_cells(experiment)
    refuse_undrawn_noise(experiment, fmt.key)
    network = getattr(experiment, "network", None)
    couplings = [coupling for _, coupling in keyed_items(getattr(network, "coupling", None), "coupling")]
    refuse_reserved_names([*dynamics_library(experiment).values(), *couplings, experiment], fmt.language)
    if fmt.integrates and hasattr(network, "refuse_transforms_without_a_layer"):
        network.refuse_transforms_without_a_layer()
    bind = getattr(experiment, "arguments_bound", None) if fmt.integrates else None
    with bind() if bind is not None else nullcontext():
        rendered = fmt.renderer(experiment, **kwargs)
        unread = [array.name for array in experiment.staged_arrays() if f"{array.name} = " not in rendered] if bind else []
    if unread:
        raise ValueError(
            f"Export format {fmt.key!r} does not read an array bound with `used:` ({', '.join(unread)}); render the experiment for a backend that does, such as tvboptim, or bind a scalar."
        )
    if not fmt.language:
        return rendered
    if fmt.language == "python":
        from tvbo.codegen.prune import prune

        rendered = prune(rendered)
    from tvbo.codegen.style import format_source

    return format_source(rendered, fmt.language)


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
    """Whether the file at *path* is in a format foreign to a study's analyses: one whose suffix the importer of the ``table`` format claims (``.xlsx``, ``.csv``, ``.tsv``). An analysis reads such a file in one place, the declared conversion of its ``table`` into a container, and every other analysis reads that container; outside the analyses tvbo reads a CSV or TSV itself too, such as a network's delimited matrix or a cohort's members file."""
    return Path(path).suffix.lower() in _all_extensions(resolve("table"))


@dataclass(frozen=True)
class ArrayFormat:
    """A file format arrays are read from: the suffixes that name it, the factory that opens a store on a file (`tvbo.data.array_formats`), and whether tvbo writes companions in it."""

    key: str
    extensions: tuple[str, ...]
    store: Callable[..., Any]
    writes: bool = False


_ARRAY_FORMATS: dict[str, ArrayFormat] = {}


def register_array_format(fmt: ArrayFormat) -> ArrayFormat:
    """Register *fmt* under its key; a key or suffix already taken by another format raises."""
    taken = _ARRAY_FORMATS.get(fmt.key)
    if taken is not None and taken is not fmt:
        raise ValueError(f"Array format key {fmt.key!r} is already registered.")
    for other in _ARRAY_FORMATS.values():
        if other.key != fmt.key and set(other.extensions) & set(fmt.extensions):
            raise ValueError(f"Array format {fmt.key!r} claims a suffix {other.key!r} already claims.")
    _ARRAY_FORMATS[fmt.key] = fmt
    return fmt


def resolve_array_format(key: str) -> ArrayFormat:
    """The array format registered under *key*."""
    try:
        return _ARRAY_FORMATS[key]
    except KeyError:
        raise ValueError(f"No array format registered as {key!r}; known: {sorted(_ARRAY_FORMATS)}.") from None


def array_format_for(path: str | Path) -> ArrayFormat:
    """The array format a file's suffix names; a suffix-less directory holding a Zarr marker is Zarr.

    Raises ``ValueError`` for a suffix no format claims, naming the suffixes that are claimed.
    """
    path = Path(path)
    suffix = path.suffix.lower()
    if not suffix and path.is_dir() and any((path / marker).exists() for marker in ("zarr.json", ".zgroup")):
        suffix = ".zarr"
    for fmt in _ARRAY_FORMATS.values():
        if suffix in fmt.extensions:
            return fmt
    known = sorted(e for f in _ARRAY_FORMATS.values() for e in f.extensions)
    raise ValueError(f"{path} is not an array file tvbo reads: no array format claims {suffix!r} (known: {known}).")


def load(fmt_key: str, path: str | Path, **kwargs) -> Any:
    """Resolve *fmt_key* and invoke its importer on *path*.

    Raises ``ValueError`` if the format has no importer registered.
    """
    fmt = resolve(fmt_key)
    if fmt.importer is None:
        raise ValueError(f"Export format {fmt.key!r} has no importer registered.")
    return fmt.importer(path, **kwargs)
