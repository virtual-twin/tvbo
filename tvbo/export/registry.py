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

import re
from collections.abc import Callable, Iterable
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from enum import StrEnum
from functools import cache
from pathlib import Path
from typing import Any

# Renderer signature: (experiment, **kwargs) -> str
Renderer = Callable[..., str]
# Importer signature: (path) -> SimulationExperiment | SimulationStudy | Network | Dynamics | ...
Importer = Callable[..., Any]


class StartKind(StrEnum):
    """What a backend must do to honour a `tvbo.adapters.base.ParameterStart`: draw a dynamics parameter per node, draw a coupling parameter per node or per connection, evaluate a parameter's equation once, or draw a start again for each trial of an `n_trials` ensemble; or, for a distribution declared with ``axis: time``, draw again at every step a dynamics parameter (``TIME``), a coupling parameter (``COUPLING_TIME``), the one such parameter of a stimulus whose signal is an equation of time (``STIMULUS_TIME``), or any other event's (``EVENT_TIME``: a state-triggered, recorded or sourced event's, or one of several on one event). ``tuple(StartKind)`` is every kind."""

    NODE = "node"
    COUPLING = "coupling"
    EQUATION = "equation"
    TRIAL = "trial"
    TIME = "time"
    COUPLING_TIME = "coupling_time"
    STIMULUS_TIME = "stimulus_time"
    EVENT_TIME = "event_time"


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
    # Output language for `tvbo.codegen.style`; empty means "return verbatim".
    language: str = ""
    # The `StartKind`s this backend honours, every other one refused by name before rendering; None for a format that integrates nothing and writes the declaration out.
    parameter_starts: tuple[str, ...] | None = ()
    # How this backend treats an event the experiment declares (`EVENT_HANDLING`).
    events: str = "dropped"
    # Whether this backend applies the affect of an event a model declares, such as a spike's reset (`refuse_unapplied_model_events`).
    model_events: bool = False
    # Whether a run on this backend writes the timing record an experiment declares under `execution.timing` (`refuse_unhonoured_timing`).
    timing: bool = False
    # How this backend draws a noise the experiment declares: "per_state" an amplitude per state variable, "shared" one amplitude for every state variable it drives, "own" only the amplitude a state variable declares itself, "none" no noise at all (`refuse_undrawn_noise`); None leaves it unchecked.
    noise: str | None = None
    # Whether the file it writes says by which method to integrate (`tvbo.run.backends.refuse_unoffered_method`).
    states_method: bool = True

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


def refuse_unlowered_parameter_starts(experiment, key: str) -> None:
    """Raise where the backend *key* would integrate a parameter start it does not lower at one constant, or run every trial on one realisation of a network built per trial: the one check `render` and the run path share.

    A key no format registers lowers nothing, so every start and a network built per trial are refused; a format whose ``parameter_starts`` is None integrates nothing and is not checked.
    """
    fmt = _REGISTRY.get(key.lower())
    lowered = () if fmt is None else fmt.parameter_starts
    if lowered is not None:
        from tvbo.adapters.base import refuse_parameter_starts, refuse_trial_network

        backend = key if fmt is None else fmt.key
        refuse_parameter_starts(experiment, backend, lowered)
        refuse_trial_network(experiment, backend, lowered)


#: What a backend does with an event the experiment declares, each value refused by name but the first: "integrated", "dropped" for a backend with no stimulus path, "continuation" for one that continues an equilibrium.
EVENT_HANDLING = {
    "dropped": "has no stimulus path, so it would run the unstimulated model",
    "continuation": "continues an equilibrium, where a stimulus has no place",
}
#: `ExportFormat.events` for the run-only backends, which no format registers: python and pyrates evaluate a stimulus, gillespie none.
RUN_ONLY_EVENTS = {"python": "integrated", "pyrates": "integrated", "gillespie": "dropped", "ssa": "dropped"}


def refuse_undeclared_events(experiment, key: str) -> None:
    """Raise where the backend *key* would drop an event *experiment* declares, in whatever form it is declared, named under its `events` or read by an equation: the one check `render` and the run path share.

    A run-only key reads `RUN_ONLY_EVENTS`, any other key no format registers integrates no event, and a format whose ``parameter_starts`` is None integrates nothing and is not checked. A model rendered on its own carries only its own events, a spike's reset among them, which are part of the model and not checked here.
    """
    from tvbo.utils import keyed_items

    fmt = _REGISTRY.get(key.lower())
    if (fmt is not None and fmt.parameter_starts is None) or not hasattr(experiment, "dynamics"):
        return
    handling = RUN_ONLY_EVENTS.get(key.lower(), "dropped") if fmt is None else fmt.events
    declared = [str(name) for name, _ in keyed_items(getattr(experiment, "events", None), "events")]
    if declared and handling != "integrated":
        raise NotImplementedError(
            f"the {key if fmt is None else fmt.key} backend {EVENT_HANDLING[handling]}, and the experiment declares event {', '.join(map(repr, declared))}. "
            "Run the experiment on a backend that integrates a stimulus (tvboptim, tvb, jax), or remove the event."
        )


def refuse_unapplied_model_events(experiment, key: str) -> None:
    """Raise where the backend *key* has no path for the affect of an event a model of *experiment* declares, such as a spike's reset, and would integrate the model without it: the one check `render` and the run path share.

    The refusal reads the declaration alone, each event that carries an affect and what it sets, so a model is refused by what it declares under whatever name. An event without an affect, a condition that only marks a spike or the name of an experiment event an equation reads, changes no trajectory and passes. A key no format registers applies no affect, and a format whose ``parameter_starts`` is None integrates nothing and is not checked.
    """
    from tvbo.adapters.base import dynamics_library
    from tvbo.utils import keyed_items

    fmt = _REGISTRY.get(key.lower())
    if fmt is not None and (fmt.parameter_starts is None or fmt.model_events):
        return
    unapplied = [
        f"event {str(name)!r} sets {event.affect.rhs}"
        for model in dynamics_library(experiment).values()
        for name, event in keyed_items(getattr(model, "events", None), "events")
        if getattr(getattr(event, "affect", None), "rhs", None)
    ]
    if unapplied:
        applying = ", ".join(sorted(f.key for f in list_formats() if f.model_events))
        raise NotImplementedError(
            f"the {key if fmt is None else fmt.key} backend has no path for the affect of an event a model declares, so it would integrate the model without it: {' and '.join(unapplied)}. "
            f"Run the experiment on a backend that applies a model's events ({applying}), or remove the event."
        )


#: The collections of an experiment whose members carry an `execution` of their own.
EXECUTION_OWNERS = ("explorations", "optimizations", "algorithms", "inferences", "continuations")


def refuse_unhonoured_timing(experiment, key: str) -> None:
    """Raise where *experiment* declares a timing record (``execution.timing``) the backend *key* would not write, or declares one on the ``execution`` of one of its parts, which no backend reads: the one check `render` and the run path share.

    A key no format registers times nothing, and a format whose ``parameter_starts`` is None integrates nothing and is not checked.
    """
    from tvbo.utils import keyed_items

    fmt = _REGISTRY.get(key.lower())
    if fmt is not None and fmt.parameter_starts is None:
        return
    nested = [
        f"{owner}.{name}"
        for owner in EXECUTION_OWNERS
        for name, member in keyed_items(getattr(experiment, owner, None), owner)
        if getattr(getattr(member, "execution", None), "timing", None) is not None
    ]
    if nested:
        raise NotImplementedError(
            f"`execution.timing` is declared on {', '.join(nested)}, and a timing record is the run's: no backend times one part of an experiment by its own setting. "
            "Declare it under the experiment's own `execution`."
        )
    if getattr(getattr(experiment, "execution", None), "timing", None) is not None and not (fmt is not None and fmt.timing):
        timing = ", ".join(sorted(f.key for f in list_formats() if f.timing))
        raise NotImplementedError(
            f"the {key if fmt is None else fmt.key} backend does not time a run, so it would accept `execution.timing` and store no timing record. "
            f"Run the experiment on a backend that writes one ({timing}), or remove `execution.timing`."
        )


#: `ExportFormat.noise` for the run-only backends, which no format registers.
RUN_ONLY_NOISE = {"pyrates": "none", "python": "none"}


def noise_backends(*draws: str) -> str:
    """The keys of the formats whose `ExportFormat.noise` is one of *draws*, sorted and comma-separated, for a message that names where a refused noise runs."""
    return ", ".join(sorted(f.key for f in list_formats() if f.noise in draws))


def refuse_undrawn_noise(experiment, key: str) -> None:
    """Raise where the backend *key* would integrate *experiment* without a noise it declares, by how it draws noise (`ExportFormat.noise`, else `RUN_ONLY_NOISE`): one that draws none refuses a noise that drives a state variable (`SimulationExperiment.noise_driven`), and one that draws a state variable's own refuses the amplitude ``integration.noise`` declares for the whole run. The one check `render` and the run path share."""
    fmt = _REGISTRY.get(key.lower())
    draws = RUN_ONLY_NOISE.get(key.lower()) if fmt is None else fmt.noise
    name = key if fmt is None else fmt.key
    driven = getattr(experiment, "noise_driven", None) if draws == "none" else None
    if driven:
        raise NotImplementedError(
            f"the {name} backend draws no noise, so the noise this experiment declares on {', '.join(driven)} would be dropped. "
            f"Run it on a backend that draws noise ({noise_backends('per_state', 'shared')})."
        )
    if draws == "own":
        dropped = _states_driven_by_the_run(experiment)
        if dropped:
            raise NotImplementedError(
                f"the {name} backend draws only the noise a state variable declares itself, so the one `integration.noise` declares on {', '.join(dropped)} would be dropped. "
                f"Declare `noise` on the state variable, or run it on a backend that draws the integration's noise ({noise_backends('per_state', 'shared')})."
            )


def _states_driven_by_the_run(experiment) -> list[str]:
    """The state variables of *experiment*'s models that take their amplitude from ``integration.noise``, having declared none of their own."""
    from tvbo.adapters.base import dynamics_library
    from tvbo.utils import noise_sigma

    noise = getattr(getattr(experiment, "integration", None), "noise", None)
    if not noise_sigma(noise):
        return []
    targets = {str(target) for target in getattr(noise, "targets", None) or []}
    return [
        str(name)
        for model in dynamics_library(experiment).values()
        for name, state in (getattr(model, "state_variables", None) or {}).items()
        if noise_sigma(getattr(state, "noise", None)) is None and (not targets or str(name) in targets)
    ]


_QUOTED = frozenset(
    "label description definition comment acronym alternateName author reference references how_to_acknowledge symbol unit units output_variable_name region color diagnosis "
    "source_code pycode lhs "
    "path bids_dir bids_root data_file dataLocation data_source mesh_file members_file subjects_file phenotype_file iri grounding url source_url doi dtype".split()
)
"""The slots whose text may hold any character: prose, source code, paths and addresses, the type an array is stored as (`|S15`), and the left side of an equation, which is notation (`\\dot{V}`, `d(x)/dt`) and stands in no code. A template that writes one quotes it."""

_EQUATIONS = frozenset({"rhs", "condition", "expression"})
"""The slots that state what an equation computes, or a condition or a case of one."""


@cache
def _equation_functions() -> frozenset[str]:
    """The functions any equation may call beside those of mathematics: the array vocabulary, NumPy's element-wise functions and the differential operators of a field equation."""
    import numpy as np

    from tvbo.codegen.code import _MODULE_ARRAY_FUNCTIONS
    from tvbo.parse.expression import ARRAY_FUNCTIONS
    from tvbo.templates.pde.utils import _OPERATOR_NAMES

    elementwise = {name for name, function in vars(np).items() if isinstance(function, np.ufunc)}
    named = {*ARRAY_FUNCTIONS, *_MODULE_ARRAY_FUNCTIONS, *_OPERATOR_NAMES, *elementwise}
    return frozenset({*named, "iround", "cross", "norm", "bandpass"})


_STEP_NAMES = frozenset("t dt X X_ dX dX0 noise stimulus".split())
"""What the code around an integration step defines: the time and its step, the state, its change over the step, its first slope, and the noise and stimulus of the step."""

_EDGE_NAMES = frozenset("t x_i x_j gx v_src v_dst e_dst obsout".split())
"""What the code around a coupling's equations defines besides its parameters: the time, the states at both ends of an edge, the summed input, and in a Julia edge function its arguments."""

_EVENT_NAMES = frozenset("t tau u p".split())
"""What the code around an event defines: the time, the time since the event fired, and in Julia the states and parameters of its component, read by name as in `u[:P]`."""

_BY_NAME = " An event of the experiment is written into Julia code as it stands, where it reads a state or a parameter by name, as in `u[:x]` or `p[:a]`; the networkdynamics backend applies such events on edges."
"""What a refusal adds for the condition or the effect of an event of the experiment in a Julia format."""

_GIVEN = frozenset("t dt X data fs i j k n".split())
"""What an equation a parser reads may hand to a function without its record declaring it: the time and its step, the signal an observation or a step of it reads and its sampling rate, and the indices of a sum."""

_STATEMENTS = re.compile(r"[;\n\r]|^[^(=]*(?<![<>!])=(?!=)")
"""What an equation holds that is written for one backend, more than one statement or an assignment."""


@cache
def _slots(kind: type) -> tuple[tuple[str, bool], ...]:
    """The slots of the record class *kind*, each with whether its text may hold any character (``_QUOTED``, the free-form `source` a model or a parameter cites, and the `condition` of a session, which names one in words). None for a record tvbo reads itself and writes into no code: a graph generator, an atlas and its coordinate space, a reference to stored data, the import of a publisher's table, where a record came from and runs, and the command line of an outside program."""
    from tvbo import datamodel as dm

    read_by_tvbo = dm.GraphGenerator | dm.BrainAtlas | dm.CommonCoordinateSpace | dm.DataRef | dm.TableImport
    if issubclass(kind, read_by_tvbo | dm.Provenance | dm.SoftwareEnvironment | dm.WorkflowConfig | dm.Command):
        return ()
    quoted = _QUOTED
    if issubclass(kind, dm.Dynamics | dm.Parameter):
        quoted |= {"source"}
    elif issubclass(kind, dm.Session):
        quoted |= {"condition"}
    return tuple((slot, slot in quoted) for slot in kind.model_fields)


_VARIABLES = (
    "parameters",
    "derived_parameters",
    "derived_variables",
    "coupling_inputs",
    "state_variables",
    "arguments",
    "hyperparameters",
)
"""The slots under which a record declares the variables the code of its equations defines."""


def _variables(node) -> set[str]:
    """The names of the variables *node* declares in its own slots (``_VARIABLES``), the outputs a parameter binds from its producer among them (:func:`tvbo.data.param_io.bundle_outputs`), with those of the model an experiment runs."""
    from tvbo.data.param_io import bundle_outputs
    from tvbo.utils import keyed_items

    slots = getattr(type(node), "model_fields", ())
    held = [item for slot in _VARIABLES if slot in slots for item in keyed_items(getattr(node, slot), slot)]
    names = {str(name) for name, _ in held}
    names.update(output for _, variable in held for output in bundle_outputs(variable))
    models = getattr(node, "dynamics", None) or {} if "dynamics" in slots else {}
    for model in models.values() if isinstance(models, dict) else [models]:
        names |= _variables(model)
    return names


def _mentions(node) -> set[str]:
    """The names *node* gives or refers to outside its equations: the keys of its mappings and the words of its checked texts, such as its `name` or the `source` of an observation."""
    names = set()
    for slot, quoted in _slots(type(node)):
        item = getattr(node, slot)
        if isinstance(item, dict):
            names.update(map(str, item))
        elif not quoted and slot not in _EQUATIONS:
            texts = [item] if isinstance(item, str) else item if isinstance(item, list | tuple) else ()
            names.update(*(re.findall(r"[^\W\d]\w*", text) for text in texts if isinstance(text, str)))
    return names


def refuse_code_in_record(record, key: str, functions: Iterable[str] = (), names: Iterable[str] = ()) -> None:
    """Raise where text of *record*, an experiment or a part of one that writes code of its own, could act in the code the backend *key* generates (:func:`tvbo.parse.text.require_writable`): a name, a value or a reference that holds a quote, a call or a line break. Every slot is checked but those a template quotes (``_QUOTED``). An equation (``_EQUATIONS``) may hold more, since a backend writes some as they stand, and call the functions the record declares, the *functions* its caller defines beside it, the arguments of the function it is the body of and the array vocabulary (:func:`tvbo.parse.text.require_inert`). An equation a parser would read is not checked where Python code is written and the record gives its own `pycode` in its place.

    A name the code around an equation does not define would be whatever the language defines under it, such as a function. So an equation written as it stands names, and any other equation hands to a function that could apply it, only what the records around it declare and what their code gives, the time `t` everywhere. In a model, a coupling or an integrator, whose equations become functions of their own, that is the variables (``_VARIABLES``) of the records from there down, beside ``_EDGE_NAMES`` in a coupling and ``_STEP_NAMES`` and the stages in an integration step. Elsewhere it is also what those records mention (:func:`_mentions`) and the *names* its caller binds beside it. An event adds ``_EVENT_NAMES``, and an equation a parser reads ``_GIVEN`` and the variables of the experiment's model, which a coupling may read by name. The condition and the effect of an event of the experiment are Julia's own where the code is Julia: they read every value by name from `u` and `p`, and name nothing of the record.

    The one check `render`, the run path and the code a part writes on its own share. A parameter of a node or an edge may be a mere property of the region, such as its colour, so it is checked where a model or a coupling declares one of its name, whose value it then replaces. A format whose ``parameter_starts`` is None writes a declaration, not code, and is not checked.
    """
    from pydantic import BaseModel

    from tvbo import datamodel as dm
    from tvbo.parse.text import RESERVED_NAMES, NotMathematicsError, require_inert, require_writable

    fmt = _REGISTRY.get(key.lower())
    if fmt is not None and fmt.parameter_starts is None:
        return
    calls, owners, places = (dm.Function, dm.FunctionCall), (dm.Dynamics, dm.Coupling, dm.Integrator), (dm.Node, dm.Edge)
    records, sequences = (BaseModel, dict), (str, list, tuple)
    declared, placed, equations, texts, functions, bound_by_caller = set(), [], [], set(), set(functions), set(names)

    def refuse(rule, text: str, path: tuple, *known, hint: str = "") -> None:
        try:
            rule(text, *known)
        except NotMathematicsError as error:
            raise NotMathematicsError(f"{'/'.join(map(str, path))}: {error}{hint}") from None

    language = getattr(fmt, "language", None)

    def reads_by_name(around: tuple, as_it_stands: bool) -> bool:
        """Whether an equation is the condition or the effect of an event of the experiment where the code is Julia."""
        in_event = any(isinstance(node, dm.Event) for node in around)
        return as_it_stands and language == "julia" and in_event and not isinstance(around[0], owners)

    def defined(around: tuple, as_it_stands: bool) -> frozenset[str]:
        """The names the code around an equation defines, given the records `around` it from its model, coupling or integrator, or else from *record*, down. An equation a parser reads may name a variable like a command or a builtin only in one of those three, whose own code binds it."""
        first, event = around[0], any(isinstance(node, dm.Event) for node in around)
        if reads_by_name(around, as_it_stands):
            return _EVENT_NAMES
        stages = getattr(first, "intermediate_expressions", None) or () if isinstance(first, dm.Integrator) else ()
        names = {"t", *stages, *(f"d{stage}" for stage in stages), *(_STEP_NAMES if isinstance(first, dm.Integrator) else ())}
        names |= (_EDGE_NAMES if isinstance(first, dm.Coupling) else set()) | (_EVENT_NAMES if event else set())
        for node in around:
            names |= _variables(node) if isinstance(first, owners) else _variables(node) | _mentions(node)
        if as_it_stands:
            return frozenset(names)
        bound = names if isinstance(first, owners) else set()
        return frozenset(bound | (names | bound_by_caller | _GIVEN | _variables(record)) - RESERVED_NAMES)

    def check(node, path: tuple, own: frozenset | None = None, around: tuple = (), as_written: bool = False) -> None:
        if isinstance(node, str):
            if node not in texts:
                refuse(require_writable, node, path)
                texts.add(node)
        elif isinstance(node, BaseModel):
            around = (*around, node)
            if isinstance(node, calls):
                functions.add(str(node.name))
            elif isinstance(node, owners):
                own, around, as_written = (
                    frozenset(getattr(node, "functions", None) or ()),
                    (node,),
                    isinstance(node, dm.Integrator),
                )
            for slot, quoted in _slots(type(node)):
                item = getattr(node, slot)
                if item is None:
                    continue
                if slot == "parameters" and isinstance(item, dict):
                    if isinstance(node, places):
                        placed.append((item, (*path, slot)))
                        continue
                    declared.update(item)
                if not quoted and slot in _EQUATIONS and isinstance(item, str):
                    as_it_stands = as_written or slot == "condition" or bool(_STATEMENTS.search(item.strip()))
                    if as_it_stands or language != "python" or not getattr(node, "pycode", None):
                        equations.append((item, (*path, slot), own, around, as_it_stands))
                elif isinstance(item, records) or not quoted and isinstance(item, sequences):
                    acts = isinstance(node, dm.Event) and slot in ("condition", "affect", "affect_negative")
                    check(item, (*path, slot), own or frozenset() if acts else own, around, as_written or acts)
        elif isinstance(node, dict):
            for name, item in node.items():
                check(name, (*path, name))
                check(item, (*path, name), own, around, as_written)
        elif isinstance(node, list | tuple):
            for at, item in enumerate(node):
                check(item, (*path, at), own, around, as_written)

    check(record, ())
    for parameters, path in placed:
        check({name: item for name, item in parameters.items() if name in declared}, path)
    for equation, path, own, around, as_it_stands in equations:
        passed = {name for node in around if isinstance(node, dm.Function) for name in node.arguments or ()}
        known = _equation_functions() | (functions if own is None else own) | passed
        hint = _BY_NAME if reads_by_name(around, as_it_stands) else ""
        refuse(require_inert, equation, path, defined(around, as_it_stands), known, as_it_stands, hint=hint)


def render(experiment, fmt_key: str, **kwargs) -> str:
    """Resolve *fmt_key*, lower *experiment* (:func:`tvbo.multiscale.lower`) for a format that integrates and refuse a transform aimed at a layer its network lacks (`Network.refuse_transforms_without_a_layer`), a run exploration it would have to evaluate in one program (:func:`tvbo.run.cells.refuse_unexpanded_run_cells`) and a model, a coupling or the experiment's own functions declaring a name the format's language reserves (:func:`tvbo.codegen.code.refuse_reserved_names`), invoke its renderer with every bound argument holding its value (`SimulationExperiment.arguments_bound`), refuse a render that does not read a bound array into its module constant, prune its dead imports, and format it.

    All three happen here rather than in each renderer so that every backend — including the ones that render through an adapter and never touch the template helpers — is held to the same house style. Pruning precedes formatting because it edits statements and black only edits layout. See :mod:`tvbo.codegen.prune` and :mod:`tvbo.codegen.style`.
    """
    from tvbo.adapters.base import dynamics_library
    from tvbo.codegen.code import refuse_reserved_names
    from tvbo.run.backends import refuse_unoffered_method
    from tvbo.run.cells import refuse_unexpanded_run_cells
    from tvbo.utils import keyed_items

    fmt = resolve(fmt_key)
    if fmt.renderer is None:
        raise ValueError(f"Export format {fmt.key!r} is import-only; it has no renderer.")
    if fmt.parameter_starts is not None:
        from tvbo.multiscale import lower

        experiment = lower(experiment)
    refuse_unlowered_parameter_starts(experiment, fmt.key)
    refuse_undeclared_events(experiment, fmt.key)
    refuse_unapplied_model_events(experiment, fmt.key)
    refuse_unhonoured_timing(experiment, fmt.key)
    refuse_undrawn_noise(experiment, fmt.key)
    if fmt.states_method:
        refuse_unoffered_method(experiment, fmt.key)
    if fmt.parameter_starts is not None:
        refuse_unexpanded_run_cells(experiment)
    refuse_code_in_record(experiment, fmt.key)
    network = getattr(experiment, "network", None)
    couplings = [coupling for _, coupling in keyed_items(getattr(network, "coupling", None), "coupling")]
    refuse_reserved_names([*dynamics_library(experiment).values(), *couplings, experiment], fmt.language)
    if fmt.parameter_starts is not None and hasattr(network, "refuse_transforms_without_a_layer"):
        network.refuse_transforms_without_a_layer()
    bind = getattr(experiment, "arguments_bound", None) if fmt.parameter_starts is not None else None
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


def write(experiment, fmt_key: str, path: str | Path, **kwargs) -> None:
    """Render *experiment* in the format *fmt_key* (:func:`render`) into the file *path*: through the renderer itself for a format that writes its own file (`ExportFormat.writes_file`), else as the text it returns."""
    if resolve(fmt_key).writes_file:
        render(experiment, fmt_key, outputfile=str(path), **kwargs)
    else:
        Path(path).write_text(render(experiment, fmt_key, **kwargs), encoding="utf-8")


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
