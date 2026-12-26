"""What a written experiment is refused for or folded from before it becomes a record."""

from __future__ import annotations

from tvbo.specify.records import keyed_items
from tvbo.specify.sources.matrix_io import _slot


def _strip_private_yaml_keys(text: str) -> str:
    """Drop private/runtime keys (``_source_file``, a codegen ``_coupling_key`` on a Parameter, …) from a serialized YAML at any depth, so the spec round-trips through ``from_file``. A private key line and its whole value block go too. The value block includes deeper-indented lines and a block-sequence value whose ``-`` items YAML writes at the key's own indentation (not deeper); without that case a private list-valued cache (e.g. ``_model_labels_from_bids``) would leave its items orphaned as a bare list at the document root."""
    import re as _re

    key = _re.compile(r"^(\s*)_[A-Za-z]\w*\s*:")
    kept, drop_indent = [], None
    for line in text.splitlines():
        if drop_indent is not None:
            stripped = line.strip()
            indent = len(line) - len(line.lstrip())
            same_indent_seq_item = indent == drop_indent and (stripped == "-" or stripped.startswith("- "))
            if stripped == "" or indent > drop_indent or same_indent_seq_item:
                continue
            drop_indent = None
        m = key.match(line)
        if m:
            drop_indent = len(m.group(1))
            continue
        kept.append(line)
    return "\n".join(kept) + "\n"


def _stated_seed(experiment) -> int | None:
    """The ``random_seed`` the ``execution`` of *experiment* states, each written as a mapping or built as a record; ``None`` when it states none."""
    return _slot(_slot(experiment, "execution"), "random_seed")


def _hoist_coupling_parameters(parameters, declared: int) -> None:
    """Address a coupling's parameters as ``coupling.*``, whatever holds the coupling.

    The parameter collection is the flat namespace generated code addresses — the JAX backend emits ``state.parameters.coupling`` — so it is a view for codegen, not the record's shape. A coupling is declared on the network, and this is what keeps that from being something every backend has to know: the coupling of a network of one flattens to ``coupling.<param>``, and those of a network that declares several (*declared*, their number) stay keyed by role as ``coupling.<role>.<param>``, also where only one of them has parameters.
    """
    network = parameters.get("network")
    couplings = network.pop("coupling", None) if isinstance(network, dict) else None
    if couplings:
        parameters["coupling"] = next(iter(couplings.values())) if declared == 1 else couplings


NAMED_COLLECTIONS = {"events": "event", "observations": "observation", "functions": "function"}
"""Keyed slots whose key is a name — one the rest of the spec addresses and codegen emits.

Distinct from a slot that merely *holds* a name. An entry here is referred to by its key
from elsewhere in the same recipe, and every Python backend turns that key into a
definition or a binding, so the key belongs to TVBO's grammar rather than to prose.
"""


DYNAMICS_NAMED_COLLECTIONS = {"functions": "function", "events": "event"}
"""The same, for the slots a `Dynamics` carries. See `_reject_unnamed_members`."""


def _reject_unnamed(kind: str, entries) -> None:
    """Fail on an entry whose name is not a name, pointing at the key that says so.

    These keys are addressed and emitted, not displayed. An event is the part before the dot in ``priors: {stimulus.amplitude: ...}``, the free symbol of the dfun that receives it, and five separate positions in the rendered module. An observation is named by ``source:`` and ``likelihood.source`` and rendered as a ``def`` under jax and an attribute assignment under tvboptim. A function is named by the pipeline step that calls it and rendered as a ``def``. So each is a name in TVBO's own grammar, not merely in the grammar of whichever backend renders it.

    Rejecting is the alternative to mangling, which cannot be made safe. Mangling would have to rewrite the author's own references too — including the ones inside equations — and for events it cannot: ``resolve_config_access`` answers an unrecognised dotted prefix with the dynamics scope rather than an error, so a prior naming the event the way the author spelled it would have moved a same-named model parameter and reported nothing. Mangling only some of the five event positions is worse still: the mismatch is not a syntax error but a ``hasattr`` that fails, substituting 0.0 for the stimulus.

    Every spelling an entry can be emitted under is checked, not just the key it is filed under. ``_resolve_events`` replaces an event's name with its ``target_variable`` when one is given, so checking the key alone let a recipe keyed ``drive`` reach codegen carrying the name ``flash burst``.

    Every shape the schema allows is read, and a shape it does not allow raises rather than passing — see :func:`tvbo.specify.records.keyed_items`.
    """
    from tvbo.specify.records import is_name

    lines = []
    for key, entry in keyed_items(entries, kind):
        spellings = dict.fromkeys(
            str(value)
            for value in (key, getattr(entry, "name", None), getattr(entry, "target_variable", None))
            if value is not None and not is_name(str(value))
        )
        if not spellings:
            continue
        label = getattr(entry, "label", None)
        suffix = f" (label: {label!r})" if label else ""
        lines += [f"  {spelling!r}{suffix}" for spelling in spellings]
    if not lines:
        return
    raise ValueError(
        "{} name is not a name:\n{}\nAn entry is addressed by its name and rendered as a "
        "Python definition, so it has to read as one: letters, digits and underscores, "
        "not starting with a digit. Put the prose in `label:`.".format(kind, "\n".join(lines))
    )


def _reject_unnamed_members(experiment) -> None:
    """Hold every addressed key on *experiment* to being a name. See `_reject_unnamed`.

    A model's own ``functions`` and ``events`` are emitted the same way and so are held to the same rule. Its ``parameters`` and ``state_variables`` are not, yet: they are emitted as identifiers too, but one shipped NeuroML kinetic scheme keys a parameter ``from``, so enforcing there rejects existing data and is a decision of its own.
    """
    for slot, kind in NAMED_COLLECTIONS.items():
        entries = getattr(experiment, slot, None)
        if entries:
            _reject_unnamed(kind, entries)

    dynamics = getattr(experiment, "dynamics", None)
    models = dynamics.values() if hasattr(dynamics, "values") else [dynamics]
    for model in models:
        for slot, kind in DYNAMICS_NAMED_COLLECTIONS.items():
            entries = getattr(model, slot, None)
            if entries:
                _reject_unnamed(kind, entries)


def _refuse_written_names(experiment) -> None:
    """Refuse an observation or exploration of *experiment* whose name, its key or its ``name``, meets in the result container a name tvbo gives a meaning there or the name of another entry, each as the container spells it (`tvbo.specify.elaboration.outputs.container_name`).

    An observation is stored under its bare key at the top of a sweep's container and beside what tvbo writes under the integration, an exploration and an algorithm, so it may take no name of `tvbo.specify.elaboration.outputs.WRITTEN_NAMES` and no slot of the experiment. An exploration's name is only the first segment of its outputs (``<exploration>__results``) and a part of the timing record, whose forward run is the part ``integration``, and the container's tree reads its outputs as a group of that name, so it may take no name of `tvbo.specify.elaboration.outputs.PART_NAMES` or `tvbo.specify.elaboration.outputs.AXIS_NAMES` and no slot of the experiment. Two entries of one section, observations, explorations, algorithms, optimizations, inferences or continuations, spelled alike in the container (``x_mean`` and ``x__mean``) would write one variable, since each key leads the names of its outputs.

    Raises:
        ValueError: Naming the entries and the name they take.
    """
    from tvbo.specify.elaboration.outputs import AXIS_NAMES, PART_NAMES, WRITTEN_NAMES, container_name

    slots = set(type(experiment).model_fields)
    who = getattr(experiment, "label", None) or getattr(experiment, "id", None)
    for slot, taken, listed in (
        ("observations", slots | WRITTEN_NAMES, "WRITTEN_NAMES"),
        ("explorations", slots | PART_NAMES | AXIS_NAMES, "PART_NAMES` or `AXIS_NAMES"),
        *((slot, frozenset(), "") for slot in ("algorithms", "optimizations", "inferences", "continuations")),
    ):
        spelled: dict[str, str] = {}
        for key, entry in keyed_items(getattr(experiment, slot, None), slot):
            for name in dict.fromkeys(str(n) for n in (key, getattr(entry, "name", None)) if n is not None):
                written = container_name(name)
                if written in taken:
                    raise ValueError(
                        f"{slot} {name!r} of experiment {who!r} would take a name the result already uses, {written!r}, a slot of the experiment or a name tvbo writes into the result container itself (`tvbo.run.results.io.{listed}`); give it a name of its own."
                    )
                first = spelled.setdefault(written, str(key))
                if first != str(key):
                    raise ValueError(
                        f"{slot} {first!r} and {str(key)!r} of experiment {who!r} are both written to the result container as {written!r}, which collapses a run of underscores; give them names that differ there."
                    )
