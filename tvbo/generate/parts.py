# Copyright © 2024 Charité Universitätsmedizin Berlin.
# SPDX-License-Identifier: EUPL-1.2

"""One part of an experiment, a model, a coupling, a stimulus, an observation or a function, written as code of its own.

An `ExportFormat` writes a whole experiment. `PARTS` states which formats a part is written in and by what, a template or a function, so `render` is one function for every part and `entry` names what the code of each defines (`tvbo.run.runtimes.python.bound` loads it). A model or a network asked for in any other format is written as the experiment that declares it and nothing else (`alone`), for a tool that continues equilibria with the ``continuation`` the render is given.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from types import SimpleNamespace

from tvbo.specify.records import get_func_name


@dataclass(frozen=True)
class PartFormat:
    """How a part is written in one format.

    Attributes:
        write: The template, or the function of the part and the options of the render.
        language: The language written, which formats it (`tvbo.generate.printing.style`).
        entry: The name the code binds, given the part; empty for a format nothing executes.
        options: What the template is given beside the part and the options of the render, which win over it.
        resolve: What the template lays out, resolved from all it is given, for a template that reads no record itself.
    """

    write: str | Callable
    language: str = "python"
    entry: Callable | None = None
    options: Mapping = field(default_factory=dict)
    resolve: Callable[[dict], dict] = lambda context: {}


@dataclass(frozen=True)
class Part:
    """The formats of one class of record, by key, and what their templates read it as."""

    formats: Mapping[str, PartFormat]
    context: Callable[..., dict] = lambda part: {}


def _named(fallback: str) -> Callable:
    """The entry of code that names what it defines after the part, *fallback* for a part without a name."""
    return lambda part: get_func_name(part, fallback=fallback)


def _component_types(model, **options) -> str:
    """The LEMS `ComponentType` of *model*."""
    from tvbo.generate.backends.neuroml.adapter import NeuroMLAdapter

    return NeuroMLAdapter(model).render_dynamics(**options)


def _coupling_expression(coupling) -> str:
    """The whole coupling as one Python expression."""
    from tvbo.generate.printing.code import render_expression

    return render_expression(coupling.fill_post_expression().equation, format="python")


def _function(format: str) -> Callable:
    """The writer of a function in *format*."""

    def write(function, **options):
        from tvbo.generate.printing.functions import generate_function

        return generate_function(function, format=format, **options)

    return write


def _loss(format: str) -> Callable:
    """The writer of a loss function in *format*."""

    def write(loss, **options):
        from tvbo.generate.printing.functions import generate_loss_function

        return generate_loss_function(loss, format=format, **options)

    return write


def _tvboptim_dynamics(context: dict) -> dict:
    """The class of a model on its own as a tvboptim program defines it."""
    from tvbo.generate.backends.tvboptim.program.model import dynamics_class

    return dynamics_class(context["model"])


def _tvboptim_coupling(context: dict) -> dict:
    """The class of a coupling on its own as a tvboptim program defines it."""
    from tvbo.generate.backends.tvboptim.program.wiring import coupling_classes

    return coupling_classes({str(context["coupling"].name): context["coupling"]})


def _dfun(part) -> str:
    return "dfun"


def _name(part) -> str:
    return str(part.name)


PARTS: dict[str, Part] = {
    "Dynamics": Part(
        {
            "tvb": PartFormat("tvbo-tvb-model.py.mako", entry=_named("GeneratedDynamics")),
            "tvboptim": PartFormat(
                "tvbo-tvboptim-dynamics.py.mako", entry=_named("GeneratedDynamics"), resolve=_tvboptim_dynamics
            ),
            "python": PartFormat("tvbo-python-model.py.mako", entry=_named("dfun")),
            "python-network": PartFormat(
                "tvbo-python-model.py.mako", entry=_named("dfun"), options={"coupling_as_argument": True}
            ),
            "jax": PartFormat("tvbo-jax-dfuns.py.mako", entry=_dfun, options={"fmt": "jax"}),
            "numpy": PartFormat("tvbo-jax-dfuns.py.mako", entry=_dfun, options={"fmt": "numpy"}),
            "julia": PartFormat("tvbo-julia-DifferentialEquations.jl.mako", "julia"),
            "neuroml": PartFormat(_component_types, "xml"),
            "lems": PartFormat(_component_types, "xml"),
        },
        lambda model: {"model": model},
    ),
    "Coupling": Part(
        {
            "tvb": PartFormat("tvbo-tvb-coupling.py.mako", entry=_name),
            "tvboptim": PartFormat("tvbo-tvboptim-coupling.py.mako", entry=_name, resolve=_tvboptim_coupling),
            "jax": PartFormat("tvbo-jax-coupling.py.mako"),
            "python": PartFormat(_coupling_expression),
        },
        lambda coupling: {"coupling": coupling.fill_post_expression(), "model": None},
    ),
    "Stimulus": Part(
        {
            "tvb": PartFormat("tvbo-tvb-stimulus_equation.py.mako", entry=lambda stimulus: f"{stimulus.identifier}Equation"),
            "python": PartFormat(
                "tvbo-python-stimulus.py.mako", entry=lambda stimulus: stimulus.identifier, options={"jax": False}
            ),
            "jax": PartFormat(
                "tvbo-python-stimulus.py.mako", entry=lambda stimulus: stimulus.identifier, options={"jax": True}
            ),
        },
        lambda stimulus: {"stimulus": stimulus},
    ),
    "Observation": Part(
        {"tvb": PartFormat("tvbo-tvb-observation.py.mako", entry=lambda observation: "monitors")},
        lambda observation: {"experiment": SimpleNamespace(observations={str(observation.name): observation})},
    ),
    "Function": Part({format: PartFormat(_function(format), entry=_name) for format in ("jax", "numpy", "python")}),
    "LossFunction": Part({format: PartFormat(_loss(format), entry=_name) for format in ("jax", "numpy")}),
}
"""Every class of record that is written as code of its own."""


def kind_of(part) -> str:
    """The class of the schema *part* is."""
    from tvbo.specify.records import schema_class_of

    return schema_class_of(type(part))


def part_format(kind: str, format: str) -> tuple[str, PartFormat | None]:
    """The key of *format*, in any spelling the registry of formats knows, and how a *kind* of record is written in it, None where it is not."""
    from tvbo.generate import formats

    held = PARTS[kind].formats if kind in PARTS else {}
    key = format.lower()
    if key not in held and formats.has(key):
        key = formats.resolve(key).key
    return key, held.get(key)


def source_language(format: str) -> str:
    """The language the format of a model or of an experiment is written in, empty for one written in none."""
    from tvbo.generate import formats

    key, spec = part_format("Dynamics", format)
    if spec is not None:
        return spec.language
    return formats.resolve(key).language if formats.has(key) else ""


def entry(part, format: str) -> str:
    """The name the code of *part* in *format* binds, which its templates and `tvbo.run.runtimes.python.bound` read here.

    Raises:
        ValueError: The code of *format* defines nothing that can be called from here.
    """
    _, spec = part_format(kind_of(part), format)
    if spec is None or spec.entry is None:
        raise ValueError(
            f"the {format} code of a {kind_of(part)} defines nothing to execute; render it and hand it to its tool."
        )
    return spec.entry(part)


def alone(part, continuation=None, **slots):
    """The experiment that declares the model or the network *part* and nothing else but *continuation*, where one is given, and *slots*."""
    from tvbo.specify.datamodel import SimulationExperiment

    if continuation is not None:
        slots["continuations"] = {str(continuation.name or "continuation"): continuation}
    slot = "network" if kind_of(part) == "Network" else "dynamics"
    return SimulationExperiment(**{slot: part}, label=part.label or getattr(part, "name", None), **slots)


def render(part, format: str, **options) -> str:
    """*part* in *format*: written out as it is by a format that integrates nothing, such as YAML or a report, or as the code `PARTS` declares, refused where its text could act in that code (`tvbo.generate.formats.refuse_code_in_record`).

    Raises:
        ValueError: *part* is not written in *format*, is a model without a state variable, or declares a name the language reserves.
    """
    from tvbo.common import templates
    from tvbo.generate import formats
    from tvbo.generate.printing.reserved import refuse_reserved_names
    from tvbo.generate.printing.style import format_source

    kind = kind_of(part)
    key, spec = part_format(kind, format)
    if spec is None and formats.has(key) and not formats.resolve(key).integrates:
        fmt = formats.resolve(key)
        formats.refuse_other_record(fmt, kind)
        return fmt.renderer(part, **options)
    if spec is None:
        if kind in ("Dynamics", "Network"):
            return formats.render(alone(part, options.pop("continuation", None)), format, **options)
        written = ", ".join(PARTS[kind].formats) if kind in PARTS else "no code of its own"
        raise ValueError(f"a {kind} is written as yaml or {written}, and not as {format}.")
    formats.refuse_code_in_record(part, key, *_beside(part, options))
    if kind in ("Dynamics", "Coupling"):
        refuse_reserved_names([part], spec.language)
    if callable(spec.write):
        return format_source(spec.write(part, **options), spec.language)
    if kind == "Dynamics" and not part.state_variables:
        raise ValueError(
            f"dynamics {part.name!r} declares no state variables, so the {format} format has no right-hand side to emit."
        )
    context = {**PARTS[kind].context(part), **spec.options, **options}
    return format_source(templates.render(spec.write, **context, **spec.resolve(context)), spec.language)


def _beside(part, options: dict) -> tuple[set, set]:
    """The functions the caller of a render defines beside *part*, and the names a loss without arguments takes from its own expression, so neither is refused as unknown."""
    functions = {*(options.get("user_functions") or ()), *(options.get("inner_func_names") or ())}
    inferred = getattr(part.equation, "rhs", None) if kind_of(part) == "LossFunction" and not part.arguments else None
    return functions, set(re.findall(r"[^\W\d]\w*\b(?!\s*\()", inferred or "")) - functions
