"""Writes an experiment, or a part of one, in any registered format, and reads one back.

:mod:`tvbo.generate.formats.registry` holds what a format is and finds one by key or file suffix, :mod:`tvbo.generate.formats.builtin` registers every format tvbo ships, and :func:`render`, :func:`write` and :func:`load` are the steps they all share.
"""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from typing import Any

from tvbo.generate.formats import builtin  # noqa: F401  (registers every format)
from tvbo.generate.formats.code_in_record import refuse_code_in_record
from tvbo.generate.formats.registry import (
    ExportFormat,
    has,
    is_foreign,
    keys,
    list_format_dicts,
    list_formats,
    refuse_other_record,
    register,
    resolve,
    resolve_by_extension,
)

__all__ = [
    "ExportFormat",
    "has",
    "is_foreign",
    "keys",
    "list_format_dicts",
    "list_formats",
    "load",
    "refuse_code_in_record",
    "refuse_other_record",
    "register",
    "render",
    "resolve",
    "resolve_by_extension",
    "write",
]


def render(experiment, fmt_key: str, **kwargs) -> str:
    """Write *experiment*, or a part of one (`tvbo.generate.parts.render`), in the format *fmt_key*.

    An experiment is read elaborated (`SimulationExperiment.elaborate`, which leaves the record as it was) and, for a format that integrates, as its backend integrates it (`tvbo.specify.elaboration.integration.as_integrated`). Every backend passes through the same steps here, those that render through an adapter included: what is refused, then the render with every bound argument holding its value (`SimulationExperiment.arguments_bound`), then the pruning of unused imports (`tvbo.generate.printing.prune`) and the formatting (`tvbo.generate.printing.style`), in that order, since pruning edits statements and formatting the layout alone.

    Refused are a method the backend does not integrate by where the file states one (`tvbo.specify.elaboration.features.refuse_unoffered_method`), text that could act in the code (`refuse_code_in_record`), a name the language reserves (`tvbo.generate.printing.reserved.refuse_reserved_names`), a transform aimed at a layer the network lacks (`Network.refuse_transforms_without_a_layer`), a coordinate of an observation that cannot be evaluated (`tvbo.generate.printing.expressions.declared_observation_coords`), and a bound array the render does not read.
    """
    if not hasattr(experiment, "elaborate"):
        from tvbo.generate.parts import render as render_part

        return render_part(experiment, fmt_key, **kwargs)
    from tvbo.generate.printing.expressions import declared_observation_coords
    from tvbo.generate.printing.reserved import refuse_reserved_names
    from tvbo.specify.elaboration.nodes import dynamics_library
    from tvbo.specify.records import keyed_items

    fmt = resolve(fmt_key)
    if fmt.renderer is None:
        raise ValueError(f"Export format {fmt.key!r} is import-only; it has no renderer.")
    refuse_other_record(fmt, type(experiment).__name__)
    experiment = experiment.elaborate()
    declared_observation_coords(experiment)
    if fmt.integrates:
        from tvbo.specify.elaboration.features import refuse_unoffered_method
        from tvbo.specify.elaboration.integration import as_integrated

        experiment = as_integrated(experiment, fmt.key)
        if fmt.states_method:
            refuse_unoffered_method(experiment, fmt.key)
    refuse_code_in_record(experiment, fmt.key)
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
        from tvbo.generate.printing.prune import prune

        rendered = prune(rendered)
    from tvbo.generate.printing.style import format_source

    return format_source(rendered, fmt.language)


def write(experiment, fmt_key: str, path: str | Path, **kwargs) -> None:
    """Render *experiment* in the format *fmt_key* (:func:`render`) into the file *path*: through the renderer itself for a format that writes its own file (`ExportFormat.writes_file`), else as the text it returns."""
    if resolve(fmt_key).writes_file:
        render(experiment, fmt_key, outputfile=str(path), **kwargs)
    else:
        Path(path).write_text(render(experiment, fmt_key, **kwargs), encoding="utf-8")


def load(fmt_key: str, path: str | Path, **kwargs) -> Any:
    """Resolve *fmt_key* and invoke its importer on *path*.

    Raises ``ValueError`` if the format has no importer registered.
    """
    fmt = resolve(fmt_key)
    if fmt.importer is None:
        raise ValueError(f"Export format {fmt.key!r} has no importer registered.")
    return fmt.importer(path, **kwargs)
