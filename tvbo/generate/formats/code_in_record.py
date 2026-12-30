"""Refuses text of a record that could act in the code generated from it."""

from __future__ import annotations

import re
from collections.abc import Iterable
from functools import cache

from tvbo.generate.formats.registry import has, resolve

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
    """The functions any equation may call beside those of mathematics: the array vocabulary, the choices by a condition, NumPy's element-wise functions and the differential operators of a field equation."""
    import numpy as np

    from tvbo.generate.backends.pde.utils import OPERATOR_NAMES
    from tvbo.generate.printing.array_names import MODULE_ARRAY_FUNCTIONS
    from tvbo.specify.equations.array_functions import ARRAY_FUNCTIONS
    from tvbo.specify.equations.python_syntax import CHOICES

    elementwise = {name for name, function in vars(np).items() if isinstance(function, np.ufunc)}
    named = {*ARRAY_FUNCTIONS, *CHOICES, *MODULE_ARRAY_FUNCTIONS, *OPERATOR_NAMES, *elementwise}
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
    from tvbo.specify import datamodel as dm

    read_by_tvbo = dm.GraphGenerator | dm.BrainAtlas | dm.CommonCoordinateSpace | dm.DataRef | dm.TableImport
    if issubclass(kind, read_by_tvbo | dm.Provenance | dm.SoftwareEnvironment | dm.WorkflowConfig | dm.Command):
        return ()
    quoted = _QUOTED
    if issubclass(kind, dm.Dynamics | dm.Parameter):
        quoted |= {"source"}
    elif issubclass(kind, dm.Session):
        quoted |= {"condition"}
    return tuple((slot, slot in quoted) for slot in kind.model_fields)


VARIABLES = (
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
    """The names of the variables *node* declares in its own slots (``VARIABLES``), the outputs a parameter binds from its producer among them (:func:`tvbo.specify.sources.param_io.bundle_outputs`), with those of the model an experiment runs."""
    from tvbo.specify.records import keyed_items
    from tvbo.specify.sources.param_io import bundle_outputs

    slots = getattr(type(node), "model_fields", ())
    held = [item for slot in VARIABLES if slot in slots for item in keyed_items(getattr(node, slot), slot)]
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
    """Raise where text of *record*, an experiment or a part of one that writes code of its own, could act in the code the backend *key* generates (:func:`tvbo.specify.equations.text.require_writable`): a name, a value or a reference that holds a quote, a call or a line break. Every slot is checked but those a template quotes (``_QUOTED``). An equation (``_EQUATIONS``) may hold more, since a backend writes some as they stand, and call the functions the record declares, the *functions* its caller defines beside it, the arguments of the function it is the body of and the array vocabulary (:func:`tvbo.specify.equations.text.require_inert`). An equation a parser would read is not checked where Python code is written and the record gives its own `pycode` in its place.

    A name the code around an equation does not define would be whatever the language defines under it, such as a function. So an equation written as it stands names, and any other equation hands to a function that could apply it, only what the records around it declare and what their code gives, the time `t` everywhere. In a model, a coupling or an integrator, whose equations become functions of their own, that is the variables (``VARIABLES``) of the records from there down, beside ``_EDGE_NAMES`` in a coupling and ``_STEP_NAMES`` and the stages in an integration step. Elsewhere it is also what those records mention (:func:`_mentions`) and the *names* its caller binds beside it. An event adds ``_EVENT_NAMES``, and an equation a parser reads ``_GIVEN`` and the variables of the experiment's model, which a coupling may read by name. The condition and the effect of an event of the experiment are Julia's own where the code is Julia: they read every value by name from `u` and `p`, and name nothing of the record.

    The one check `render`, the run path and the code a part writes on its own share. A parameter of a node or an edge may be a mere property of the region, such as its colour, so it is checked where a model or a coupling declares one of its name, whose value it then replaces. A format that does not integrate (`ExportFormat.integrates`) writes a declaration, not code, and is not checked.
    """
    from pydantic import BaseModel

    from tvbo.specify import datamodel as dm
    from tvbo.specify.equations.text import RESERVED_NAMES, NotMathematicsError, require_inert, require_writable

    fmt = resolve(key) if has(key) else None
    if fmt is not None and not fmt.integrates:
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
