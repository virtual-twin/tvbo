"""Explorations whose every cell is a whole run (`Exploration.each_cell: run`).

Such an exploration is not a sweep a backend evaluates in one program: each cell is the experiment run at the cell's point, exactly as a run pinned there (`tvbo run --pin <axis>=<value>`) computes it, so a fit or a tuning keeps its own wall-time budget, histories, timing record and stopping records in every cell. `tvbo run` runs the cells one after another and a Snakemake kit fans them out as jobs; both gather the cells' containers into the experiment's one container through :func:`tvbo.run.results.shards.reassemble_experiment_results`, every output stacked on the swept axes, each axis named by its `name`, else by its parameter.
"""

import copy
import functools
import hashlib
import json
import math
import re
from itertools import combinations, pairwise, product
from typing import Any

import numpy as np

from tvbo.specify.elaboration.exploration import (
    cell_values,
    fields,
    keyed_collection,
    pin_scope,
    record_class,
    redraws,
    run_explorations,
    runs_each_cell,
    slot_path,
    slot_step,
    slot_type,
    takes_numbers,
)
from tvbo.specify.records import keyed_items

_SWEEP_SLOTS = (
    "observable",
    "record",
    "algorithms",
    "objectives",
    "parameters",
    "execution",
    "average",
    "parallel_mode",
    "parallel_batch_size",
    "block_size",
)
"""Slots that shape a sweep a backend evaluates in one program, which a run cell has no place for."""

_DEFAULTS = {"strategy": "grid", "mode": "product", "sweep_seeding": "independent", "n_trials": 1, "n_parallel": "auto"}
"""Slots a run cell takes only at their default: a search, a zipped grid, a branch-following scan, a trial ensemble and a vectorised batch are all shapes of one program."""

_AXIS_SLOTS = ("builder", "element_domains", "reduce")
"""Axis slots that size or reduce an axis inside the backend's program."""


def run_cell_axes(experiment) -> list:
    """The axes of *experiment*'s run explorations as the workflow plan fans them (:func:`tvbo.run.axes.extract_axes`), sorted by parameter so that no order the author declared them in reaches the cells or the gathered container."""
    from tvbo.run.axes import extract_axes

    return [axis for axis in extract_axes(experiment) if axis.whole_run]


def cell_pins(axes) -> list[list[tuple[str, Any]]]:
    """Every cell over the whole-run *axes* (:func:`run_cell_axes`) as its pins, ``(parameter, label)`` for each axis at one of its labels, in the order of the axes: the one reading of a cell, which builds every cell (:func:`built_cells`) where ``tvbo run`` runs them and where a kit's plan reads them; empty for no axis."""
    if not axes:
        return []
    return [list(zip((a.parameter for a in axes), labels, strict=True)) for labels in product(*(a.values for a in axes))]


def cell_name(pins) -> str:
    """The cell at *pins*, ``(parameter, label)`` pairs, as a message names it: ``<parameter> = <label>`` for each, in their order."""
    return ", ".join(f"{p} = {v!r}" for p, v in pins)


def label_text(label) -> str:
    """*label* (:func:`axis_labels`) as a kit spells it in a wildcard, a ``--pin`` value and a path: a boolean as YAML writes it, ``true`` or ``false``, any other label as ``str`` gives it."""
    return str(label).lower() if isinstance(label, bool) else str(label)


def pinned_cell(experiment, pins):
    """A copy of *experiment* pinned at the cell *pins* (:func:`cell_pins`) as its run pins it (:func:`tvbo.run.study.pins.apply_axis_pins`), without logging each pin."""
    from tvbo.common.log import log_level
    from tvbo.run.study.pins import apply_axis_pins

    run = copy.deepcopy(experiment)
    with log_level("WARNING"):
        apply_axis_pins(run, pins)
    return run


def _built(spec, pins, read, said: str):
    """What *read* takes of *spec* pinned at the cell *pins* (:func:`pinned_cell`): the one place a cell is built, so a cell that fails to build or to be read is named whatever the failure.

    Raises:
        ValueError: Building or reading the cell fails, *said* with ``{cell}`` the cell's name (:func:`cell_name`) and ``{error}`` the failure, which is chained.
    """
    try:
        return read(pinned_cell(spec, pins))
    except Exception as exc:
        raise ValueError(said.format(cell=cell_name(pins), error=exc)) from exc


def built_cells(experiment, read=None, shared=()):
    """Each cell of *experiment*'s whole-run explorations over the axes no pin among *shared* names (:func:`cell_pins`), as its pins, *shared* among them, the pins every cell takes besides its own (:func:`tvbo.run.study.experiment.pin_run`), and the copy of the experiment pinned there (:func:`pinned_cell`), or what *read* takes of that copy, built one at a time, so every cell is built before any of them runs or a kit is emitted and no copy is held past its turn; two cells that run alike (:func:`_digest`) are refused.

    Raises:
        ValueError: A cell cannot be built or read, naming it and why (:func:`_built`), or two cells run alike, naming both.
    """
    said = "A whole-run exploration of the experiment cannot run the cell at {cell}, where {error}. Every cell is built before any of them runs."
    pinned, ran = {str(parameter) for parameter, _ in shared}, {}
    for pins in cell_pins([axis for axis in run_cell_axes(experiment) if axis.parameter not in pinned]):
        pins = [*pins, *shared]
        own = [pin for pin in pins if not ELEMENT_PIN.fullmatch(str(pin[0]))]
        digest, held = _built(
            experiment, pins, lambda run, own=own: (_digest(run, own), (read or (lambda cell: cell))(run)), said
        )
        if digest in ran:
            raise ValueError(
                f"A whole-run exploration of the experiment would run the cells at {cell_name(ran[digest])} and at {cell_name(pins)} alike, once each is set where its pins and the axes swept inside it set it; declare each value once, differing where no other axis sets it."
            )
        ran[digest] = pins
        yield pins, held


def referenced_pins(experiment, results_root, pinned=()) -> list[tuple[str, Any]]:
    """``(parameter, value)`` for each axis of *experiment*'s run explorations that reads its point from a reference (``values``, :func:`tvbo.specify.elaboration.exploration.axis_values`) and is not among *pinned*, the parameters a run pins already, the value the reference holds when read against *results_root*, in the type of its slot (:func:`slot_type`): such an axis is one point, counted before the run, which every cell runs at.

    Raises:
        ValueError: A reference holds more than one value, or one its slot cannot take (:func:`_unpinnable`), naming the axis.
    """
    from tvbo.run import inputs
    from tvbo.specify.elaboration.exploration import axis_points, axis_references

    pins = []
    for name, expl in run_explorations(experiment):
        for parameter, ref in axis_references([expl])[0]:
            if parameter in pinned:
                continue
            points = axis_points(parameter, inputs.axis_reference(experiment, ref, results_root))
            if points.shape != (1,):
                raise ValueError(
                    f"exploration axis {parameter!r}: its `values` reference holds {points.shape[0]} point(s) of shape {points.shape[1:]}, and an axis of an exploration whose every cell is a whole run reads one value from a reference, since its cells are counted before the reference is read. Select one value in the reference's `sel`, or list the points under `explored_values`."
                )
            if why := _unpinnable(experiment, parameter, [points.item()]):
                raise ValueError(
                    f"exploration {name!r} runs each cell as a whole run (`each_cell: run`) pinned at what its `values` references hold, so it cannot read {why}."
                )
            kind = slot_type(experiment, parameter)
            pins.append((parameter, kind(points.item()) if kind in (int, float) else points.item()))
    return pins


ELEMENT_PIN = re.compile(r"(?P<path>[^\[\]]+)\[(?P<element>[^\[\]]+)\]")
"""A pin of one element of a per-node parameter, ``<path>[<element>]`` (:func:`tvbo.run.study.pins._pin_element`), which every cell takes alike and which writes no slot of its own."""

_LABEL = re.compile(r"[A-Za-z0-9_.:/+-]+")
"""A cell's label (:func:`axis_labels`): one word a file path and a command line both carry unquoted."""


def _validated(steps, value):
    """*value* as the slot at the end of *steps* (:func:`slot_path`) holds it once a run sets it there (:func:`tvbo.run.study.overrides.set_slot`), set on a shallow copy of its holder, or, for an entry of a keyed collection, of the record declaring the collection, so the datamodel validates it and the experiment is left as it was.

    Raises:
        TypeError, ValueError: The slot does not take *value*.
    """
    from tvbo.run.study.overrides import record_for_slot, set_slot

    holder, leaf = steps[-1]
    if keyed_collection(steps) is None:
        trial = copy.copy(holder)
        set_slot([trial], [leaf], record_for_slot(trial, leaf, copy.deepcopy(value)))
        return getattr(trial, leaf)
    owner, collection = steps[-2]
    trial = copy.copy(owner)
    set_slot([trial, holder], [collection, leaf], copy.deepcopy(value))
    return getattr(trial, collection)[leaf]


def axis_labels(axis) -> list:
    """The label of each value *axis* lists (``explored_values``), the one spelling of its cell as a wildcard, a ``--pin`` value and a coordinate: its ``explored_labels`` where it declares one per value, each read as a command line reads it (:func:`tvbo.specify.records.coerce_value`) where every one spells a number, so they are a numeric coordinate, and kept as text otherwise; else each value itself, a mapping whose only key is ``iri`` labelled by that IRI. Whether a whole-run cell can be named by them is :func:`_unlabelled`'s."""
    from tvbo.specify.records import coerce_value

    values = list(getattr(axis, "explored_values", None) or [])
    declared = list(getattr(axis, "explored_labels", None) or [])
    if declared and len(declared) == len(values):
        read = [coerce_value(str(label)) for label in declared]
        return read if all(isinstance(r, (int, float)) and not isinstance(r, bool) for r in read) else declared
    return [v["iri"] if isinstance(v, dict) and set(v) == {"iri"} else v for v in values]


def _unlabelled(parameter: str, axis) -> str | None:
    """Why the labels of the whole-run *axis* over *parameter* (:func:`axis_labels`) cannot name its cells; ``None`` where they can: a value is any other mapping and the axis declares no labels, the labels do not match the values one for one, repeat, or one is not a word of letters, digits and ``_.:/+-``, has a ``..`` segment or starts with ``/``, which would place its cell's results outside the experiment's folder (:func:`tvbo.run.workflow.outputs.cell_out_relpath`), or one, as a command line reads it back where it is text (:func:`tvbo.specify.records.coerce_value`), names another label or none (:func:`tvbo.run.results.shards.label_hits`), such as ``true`` or a number within a relative 1e-9 of another, so a kit's ``--pin`` would not name its cell alone, or the axis declares labels and lists no mapping."""
    from tvbo.run.results.shards import label_hits
    from tvbo.specify.records import coerce_value

    values = list(getattr(axis, "explored_values", None) or [])
    declared = list(getattr(axis, "explored_labels", None) or [])
    where = f"axis {parameter!r}"
    structured = [v for v in values if isinstance(v, dict)]
    if declared and not structured:
        return f"{where} with `explored_labels` for values that are their own labels ({values}); labels name values that are records"
    if not declared and (unlabelled := [v for v in structured if set(v) != {"iri"}]):
        return f"{where} listing the record {unlabelled[0]!r}, which no label names; declare one label per value in `explored_labels`"
    if declared and len(declared) != len(values):
        return f"{where} with {len(declared)} label(s) for {len(values)} value(s); declare one per value"
    labels = axis_labels(axis)
    if len({str(label) for label in labels}) != len(labels):
        return f"{where} repeating a label of {labels}, which would name two cells alike"
    if unsafe := [label for label in labels if isinstance(label, str) and not _LABEL.fullmatch(label)]:
        return f"{where} with the label(s) {unsafe}, which a file path or a command line cannot carry unquoted; a label is one word of letters, digits and `_.:/+-`"
    if escaping := [label for label in labels if isinstance(label, str) and (label[:1] == "/" or ".." in label.split("/"))]:
        return f"{where} with the label(s) {escaping}, which would place a cell's results outside the experiment's results folder; a label has no `..` segment and does not start with `/`"
    reread = {
        label: read
        for i, label in enumerate(labels)
        if list(label_hits(labels, read := coerce_value(label) if isinstance(label, str) else label)) != [i]
    }
    if reread:
        return f"{where} with the label(s) {list(reread)}, which a command line reads back as {list(reread.values())}, naming another label or none (numbers within a relative 1e-9 name each other), so a kit's `--pin` would not name its cell alone; declare labels that read back to themselves"
    return None


def pinned_value(axis, label):
    """The point of the whole-run *axis* whose label (:func:`axis_labels`) is *label*, as :func:`tvbo.run.results.shards.label_hits` matches them: a value the axis lists, or a number its ``domain`` spans (:func:`cell_values`); *label* itself on an axis that lists no point, whose one point a ``values`` reference holds (:func:`referenced_pins`).

    Raises:
        ValueError: *label* names none of the points the axis lists, or more than one.
    """
    from tvbo.run.results.shards import label_hits

    values = cell_values(axis)
    if not values:
        return label
    labels = axis_labels(axis) or values
    hits = label_hits(labels, label)
    if len(hits) != 1:
        raise ValueError(
            f"exploration axis {str(axis.parameter)!r} labels its points {labels}, and {label!r} names {len(hits) or 'none'} of them."
        )
    return values[hits[0]]


def noise_holders(experiment) -> list[tuple[str, ...]]:
    """The path from *experiment* to each noise a ``noise.<p>`` pin writes on it (:func:`tvbo.run.study.pins._set_noise_amplitude`), that of every noise that drives a state variable at an amplitude (:func:`tvbo.specify.elaboration.noise.noise_sigma`): the integration's, and each state variable's own, so the pin drives every driven state at its value, as a ``noise.<p>`` axis of a rendered sweep does."""
    from tvbo.specify.elaboration.noise import noise_sigma

    states = getattr(getattr(experiment, "dynamics", None), "state_variables", None) or {}
    noises = {("integration", "noise"): getattr(getattr(experiment, "integration", None), "noise", None)}
    noises.update(
        {("dynamics", "state_variables", str(name), "noise"): getattr(sv, "noise", None) for name, sv in states.items()}
    )
    return [path for path, noise in noises.items() if noise_sigma(noise)]


def parameter_holder(scope: str | None, key) -> tuple[str, ...] | None:
    """The path to the record whose parameter a pin in *scope* writes (:func:`pin_scope`), *key* the coupling's or the external input's; ``None`` for a scope no record's parameters hold."""
    return {
        "network": ("network",),
        "dynamics": ("dynamics",),
        "coupling": ("network", "coupling", key),
        "external": ("events", key),
    }.get(scope)


def slots_written(experiment, parameter: str) -> list[tuple[str, ...]]:
    """The path from *experiment* as it stands to each slot a pin of *parameter* writes there: a slot path, and an initial condition's, which names no slot, its own; ``noise.<p>`` that parameter of each noise the experiment drives (:func:`noise_holders`); any other name that parameter of the record it names (:func:`pin_scope`, :func:`parameter_holder`), none where it names none. A name is read only on the experiment a cell runs, whose records decide what it names."""
    scope, key, leaf = pin_scope(experiment, parameter)
    if scope in ("slot", "initial_conditions"):
        return [tuple(str(parameter).split("."))]
    holders = noise_holders(experiment) if scope == "noise" else [parameter_holder(scope, key)]
    return [(*holder, "parameters", leaf, "value") for holder in holders if holder is not None]


def axis_spelling(experiment, parameter: str, beside=()) -> str:
    """*parameter*, a pin's path, spelled as the axis of *experiment* that writes exactly the slots a pin of it writes there (:func:`slots_written`), read on the experiment as declared, so ``Generic2dOscillator.a`` pins the axis ``a``; as given, to be read in the cell it is set in, for an element pin (:data:`ELEMENT_PIN`), where no axis writes its slots or it writes none there, and where one of *beside*, the paths set in the same cell, sets a record its slots lie in (``dynamics``), since that record decides what the name means."""
    from tvbo.specify.records import keyed_items

    slots = set() if ELEMENT_PIN.fullmatch(parameter) else set(slots_written(experiment, parameter))
    set_beside = {tuple(path.split(".")) for path in beside}
    if any(slot[:n] in set_beside for slot in slots for n in range(1, len(slot))):
        return parameter
    axes = explored_axes(keyed_items(getattr(experiment, "explorations", None), "explorations"))
    return next((axis for axis in axes if slots and set(slots_written(experiment, axis)) == slots), parameter)


def colliding(pins, axes, slots) -> str | None:
    """Why *pins* and the *axes* declared beside them, ``(exploration, parameter, whole_run)``, cannot be set in one cell, each writing the slots *slots* holds for it (:func:`slots_written`): two axes write one slot, one of them a whole-run axis, two pins do, or a pin and an axis other than its own write some of one another's slots and not all; ``None`` where none do. An axis writing exactly a pin's slots is the pin's to drop (:func:`tvbo.run.study.pins.apply_axis_pins`)."""
    for (one, p, first), (other, q, second) in combinations(sorted(axes), 2):
        if (first or second) and (shared := slots[p] & slots[q]):
            return f"the axis {p!r} of exploration {one!r} and the axis {q!r} of exploration {other!r} set one slot, {'.'.join(min(shared))}, so a cell would set it twice; declare one axis on it"
    pinned = [str(parameter) for parameter, _ in pins]
    for p, q in combinations(pinned, 2):
        if shared := slots[p] & slots[q]:
            return f"the pins {p!r} and {q!r} set one slot, {'.'.join(min(shared))}; pin it once"
    for p in pinned:
        for name, q, _ in axes:
            if q != p and slots[q] != slots[p] and (shared := slots[q] & slots[p]):
                return f"the pin {p!r} sets {'.'.join(min(shared))}, one of the slots the axis {q!r} of exploration {name!r} sets and not all of them, so that axis would sweep the others beside it; pin the axis itself"
    return None


def axis_setting(parameters, slot: tuple[str, ...]) -> str | None:
    """The whole-run axis among *parameters* that decides *slot*, such as ``("execution", "backend")``: of those whose path is *slot* or a slot holding it, an axis over the whole ``execution`` record among them, the innermost, which a cell pins last (:func:`tvbo.run.study.pins.apply_axis_pins`), the first in sorted order among equals; ``None`` where none sets it. No name sets ``execution``, so a path is read as written."""
    holding = [p for p in sorted(map(str, parameters)) if slot[: p.count(".") + 1] == tuple(p.split("."))]
    return max(holding, key=lambda p: p.count("."), default=None)


def _unpinnable(experiment, parameter: str, values) -> str | None:
    """Why the axis *parameter* of *experiment* cannot be set at *values*; ``None`` where it can at every one.

    The path names a slot of the experiment (:func:`slot_path`) that a cell can set and its run reads as set: not its ``id``, a ``workflow.`` slot, its ``explorations`` or a path into a whole-run exploration or any exploration's ``space``, nor a path through a slot the schema marks ``deprecated`` or ``readonly`` (:func:`_unread`), a list or a record the experiment leaves unset, the last segment a slot of a record or an entry of a keyed collection a record declares, such as ``dynamics.parameters.a``; the value of a parameter, however its path spells it (:func:`takes_numbers`), is set at a number. Every value is one the slot takes, as the datamodel validates it where a run sets it (:func:`_validated`), an entry as the record a recipe declaring it there builds (:func:`tvbo.run.study.overrides.keyed_entry`), and no number is NaN.
    """
    segments = str(parameter).split(".")
    where = f"axis {parameter!r}"
    if segments[0] in ("id", "workflow"):
        return f"{where}, the experiment's `{segments[0]}`, which a cell cannot set"
    if segments[0] == "explorations":
        if len(segments) == 1 or segments[1] in dict(run_explorations(experiment)):
            return f"{where}, a path that reaches a whole-run exploration, which the cells are"
        if "space" in segments[2:]:
            return f"{where}, a path through an exploration's `space`, which the gather stacks the cells on"
    if any(isinstance(v, float) and math.isnan(v) for v in values):
        return f"{where} at NaN, which labels no cell"
    not_numbers = [v for v in values if not isinstance(v, (int, float)) or isinstance(v, bool)]
    if not_numbers and takes_numbers(experiment, parameter):
        return f"{where}, a parameter, at values that are not numbers ({not_numbers})"
    if pin_scope(experiment, parameter)[0] != "slot":
        return None
    try:
        steps = slot_path(experiment, parameter)
    except LookupError as exc:
        return f"{where}, a path that names no slot of the experiment ({exc})"
    if unread := _unread(steps):
        return f"{where}, {unread}"
    for (_, through), (holder, _) in pairwise(steps):
        if isinstance(holder, type):
            return (
                f"{where}, a path through `{through}`, which the experiment leaves unset; declare the record in the experiment"
            )
        if isinstance(holder, list):
            return f"{where}, a path through `{through}`, a list, whose entries have no name to set"
    holder, leaf = steps[-1]
    collection = keyed_collection(steps)
    if collection is None and leaf not in fields(holder):
        return f"{where}, which names no slot of {type(holder).__name__}"
    record = record_class(collection, keyed=True) if collection is not None else record_class(fields(holder)[leaf])
    if uncurated := [v for v in values if isinstance(v, dict) and "iri" in v and not _curated(record, v["iri"])]:
        return f"{where} at {uncurated[0]!r}, whose `iri` names no curated {getattr(record, '__name__', 'record')}"
    for value in values:
        try:
            _validated(steps, value)
        except (TypeError, ValueError) as exc:
            return f"{where} at {value!r}, which its slot does not take: {refusal(exc)}"
    return None


def _unread(steps) -> str | None:
    """The first slot along *steps* (:func:`slot_path`) that a run does not read as an axis sets it, as the schema says: one it marks ``deprecated``, kept only so an older recipe loads, or ``readonly``, which the experiment sets for itself, quoting the schema's text; ``None`` where it marks none."""
    from tvbo.specify.datamodel.dialect import linkml_meta

    for holder, segment in steps:
        meta = linkml_meta(fields(holder).get(segment))
        if said := next(((m, meta[m]) for m in ("deprecated", "readonly") if meta.get(m)), None):
            return f"whose slot `{segment}` the schema marks {said[0]}: {said[1].rstrip('.')}"
    return None


def refusal(exc: Exception) -> str:
    """Why *exc*, or the error it was raised from, refuses a value: the first message pydantic gives for a validation error, the text of any other."""
    from pydantic import ValidationError

    exc = exc.__cause__ or exc
    return exc.errors()[0]["msg"] if isinstance(exc, ValidationError) else str(exc)


def _curated(record, iri) -> bool:
    """Whether *iri* names a record of the datamodel class *record* in the curated database (:func:`tvbo.specify.datamodel.dialect.curated_entry`), as a record that names it by ``iri`` is filled from it."""
    from tvbo.explore.database import curated_key
    from tvbo.specify.datamodel.dialect import curated_entry, invoked_class

    if record is None:
        return False
    addressed = invoked_class(record.__name__)
    key = curated_key(str(iri), addressed)
    return key is not None and curated_entry(addressed, key) is not None


def refuse_renumbering(experiment, parameters) -> None:
    """Refuse to hold the *parameters* at a value while the rest of their sweep runs, where one of them is an axis of an exploration of *experiment* that `redraws`: what is left counts its points from its own first one, so it would open from draws that belong to other points of the whole."""
    declared = keyed_items(getattr(experiment, "explorations", None), "explorations")
    held = sorted(set(explored_axes([(name, expl) for name, expl in declared if redraws(expl)])).intersection(parameters))
    if held:
        raise ValueError(
            f"axis {', '.join(held)} cannot be held at one value or fanned out as jobs: its exploration draws the initial state of each point by the point's number in the sweep (`sweep_seeding: redrawn`), and each part would count its own points from the first. Split the sweep with `--shard` or `distribute.chunk`, which keep the numbers."
        )


def refuse_run_cell_slots(experiment) -> None:
    """Raise where a run exploration of *experiment* declares what only a sweep evaluated in one program reads, since each cell is the whole run and nothing else.

    Refused are :data:`_SWEEP_SLOTS`, a slot of :data:`_DEFAULTS` off its default, an axis slot of :data:`_AXIS_SLOTS` or a ``transform``, an axis whose cells exist only at run time, whose values cannot be labelled (:func:`_unlabelled`) or set (:func:`_unpinnable`), or which has no ``domain``, ``explored_values`` or ``values`` reference, an exploration with no axis, an optimization that starts from the exploration, two axes the gathered container would name alike (:func:`axis_names`), a name it would store otherwise (:func:`tvbo.specify.elaboration.outputs.container_name`), and an axis whose coordinate would meet a name the result container writes bare (an observation's, an axis an exploration sweeps in one program, or one of :data:`tvbo.specify.elaboration.outputs.WRITTEN_NAMES` that is no part's first segment, :data:`tvbo.specify.elaboration.outputs.PART_NAMES`). Each is read off the declaration alone, so the gather of a kit checks it too; whether every cell can be built, its pins and axes set together and no two cells alike, is :func:`built_cells`'s.
    """
    from tvbo.specify.elaboration.exploration import axis_values
    from tvbo.specify.elaboration.optimization import seed_name
    from tvbo.specify.elaboration.outputs import PART_NAMES, WRITTEN_NAMES, container_name
    from tvbo.specify.records import keyed_items

    explorations = run_explorations(experiment)
    if not explorations:
        return
    cell_axes = {axis.parameter: axis for axis in run_cell_axes(experiment)}
    for name, expl in explorations:
        declared = [slot for slot in _SWEEP_SLOTS if getattr(expl, slot, None) not in (None, [], {})]
        set_off_default = {slot: getattr(getattr(expl, slot, None), "value", getattr(expl, slot, None)) for slot in _DEFAULTS}
        declared += [f"{slot}: {value}" for slot, value in set_off_default.items() if value not in (None, _DEFAULTS[slot])]
        axes = keyed_items(getattr(expl, "space", None), "space")
        for key, axis in axes:
            parameter = str(getattr(axis, "parameter", None) or key)
            declared += [
                f"{slot} on axis {parameter!r}" for slot in _AXIS_SLOTS if getattr(axis, slot, None) not in (None, [])
            ]
            if str(getattr(axis, "transform", None) or "none") != "none":
                declared.append(f"transform on axis {parameter!r}")
            values = list(getattr(axis, "explored_values", None) or [])
            declared += [
                why for why in (_unlabelled(parameter, axis), _unpinnable(experiment, parameter, cell_values(axis))) if why
            ]
            if getattr(cell_axes.get(parameter), "runtime_sized", False):
                declared.append(
                    f"axis {parameter!r}, whose cells exist only at run time (a per-node parameter or a branch restart), so they cannot be counted as runs of their own: give it `explored_values` or a `domain`"
                )
            elif getattr(axis, "domain", None) is None and not values and axis_values(axis) is None:
                declared.append(f"axis {parameter!r} without `domain` or `explored_values`")
        if not axes:
            declared.append("no axis")
        names = {name, str(getattr(expl, "name", None) or name)}
        declared += [
            f"optimization {opt_name!r} starting from it (`depends_on: {name}`)"
            for opt_name, opt in keyed_items(getattr(experiment, "optimizations", None), "optimizations")
            if seed_name(opt) in names
        ]
        if declared:
            raise ValueError(
                f"exploration {name!r} runs each cell as a whole run (`each_cell: run`), so it cannot declare {'; '.join(declared)}. "
                "Each cell computes what a run pinned at its point computes, and only static axes say which points those are."
            )
    written = (WRITTEN_NAMES - PART_NAMES) | {
        container_name(n)
        for key, observation in keyed_items(getattr(experiment, "observations", None), "observations")
        for n in (key, getattr(observation, "name", None))
        if n is not None
    }
    stated = axis_names(experiment)
    named = {parameter: stated.get(parameter, parameter) for parameter in explored_axes(explorations)}
    if unstored := next((n for n in named.values() if container_name(n) != n), None):
        raise ValueError(
            f"whole-run axis {unstored!r} is recorded in the result container as the coordinate {container_name(unstored)!r}, a name a reference would have to spell otherwise; give the axis a `name` of letters, digits and `._-`."
        )
    swept = explored_axes(
        [(n, e) for n, e in keyed_items(getattr(experiment, "explorations", None), "explorations") if not runs_each_cell(e)]
    )
    if shared := [(p, q) for p, q in combinations(sorted(named), 2) if named[p] == named[q]]:
        (p, q), name = shared[0], named[shared[0][0]]
        raise ValueError(
            f"whole-run axes {p!r} and {q!r} are both recorded in the result container as the coordinate {name!r}; give each axis a `name` of its own."
        )
    if clash := sorted(set(named.values()) & written | set(stated.values()) & set(swept)):
        raise ValueError(
            f"whole-run axis {clash[0]!r} is recorded in the result container as a coordinate of that name, beside the variable or axis {clash[0]!r} the container writes, which that coordinate would replace; give the observation another name, or the axis another `name`."
        )


def _digest(cell, pins) -> str:
    """What the *pins* set on *cell*, an experiment pinned at a cell: the value at each slot each pin writes there (:func:`slots_written`), a record as its dump without the slots the axes still declared in the cell sweep inside it, so two cells that run alike share it."""
    from pydantic import BaseModel

    from tvbo.specify.records import keyed_items

    explorations = keyed_items(getattr(cell, "explorations", None), "explorations")
    swept = [slot for parameter in explored_axes(explorations) for slot in slots_written(cell, parameter)]
    held = {}
    for parameter, _ in pins:
        for slot in slots_written(cell, str(parameter)):
            value = functools.reduce(slot_step, slot, cell)
            inner = [s[len(slot) :] for s in swept if len(s) > len(slot) and s[: len(slot)] == slot]
            held[".".join(slot)] = _without(value.model_dump(mode="json"), inner) if isinstance(value, BaseModel) else value
    return hashlib.sha256(json.dumps(held, sort_keys=True, default=repr).encode()).hexdigest()


def _without(form: dict, paths) -> dict:
    """*form*, a record's dump, with the slot at each of *paths*, paths into it, taken out."""
    for path in paths:
        holder = functools.reduce(lambda held, segment: held.get(segment) if isinstance(held, dict) else None, path[:-1], form)
        if isinstance(holder, dict):
            holder.pop(path[-1], None)
    return form


def _carries_reference(value) -> bool:
    """Whether *value*, or a mapping or list inside it, carries a ``used:`` reference."""
    if isinstance(value, dict):
        return "used" in value or any(map(_carries_reference, value.values()))
    return isinstance(value, list) and any(map(_carries_reference, value))


def axis_names(experiment) -> dict[str, str]:
    """The name each axis of *experiment*'s whole-run explorations states (``ExplorationAxis.name``) for its dimension and coordinate in the gathered container, by parameter; an axis that states none is named by its parameter."""
    return {
        parameter: str(axis.name)
        for parameter, axis in explored_axes(run_explorations(experiment)).items()
        if getattr(axis, "name", None)
    }


def explored_axes(explorations) -> dict[str, Any]:
    """Each axis of *explorations*, ``(name, exploration)`` pairs, by the parameter it sweeps, its key in the exploration's ``space`` where it names none."""
    from tvbo.specify.records import keyed_items

    return {
        str(getattr(axis, "parameter", None) or key): axis
        for _, expl in explorations
        for key, axis in keyed_items(getattr(expl, "space", None), "space")
    }


def reaches_network(experiment, parameter: str) -> bool:
    """Whether a pin of *parameter* can change what *experiment*'s network builds: a slot path into the network, not a parameter's (:func:`pin_scope`), which is set without a rebuild, or the seed a network that keeps a random subset of its source's nodes drew it from (:func:`tvbo.run.study.overrides.seed_redraws_network`)."""
    from tvbo.run.study.overrides import seed_redraws_network

    segments = str(parameter).split(".")
    return pin_scope(experiment, parameter)[0] == "slot" and (
        segments[0] == "network" or seed_redraws_network(experiment, segments)
    )


def built_network(experiment) -> tuple:
    """The node labels, weights and tract lengths *experiment*'s network builds, a matrix it does not hold as an empty one; empty for an experiment without a network."""
    network = experiment.network
    if network is None:
        return ()
    matrices = (network.matrix(layer, format="dense") for layer in ("weight", "length"))
    return (np.asarray(network.node_labels).tolist(), *(np.asarray([] if m is None else m, dtype=float) for m in matrices))


def unpinned_network(spec, axis: str) -> tuple:
    """The network *spec* builds pinned at no cell (:func:`built_network`), read when a kit is emitted because the whole-run *axis* can change it (:func:`reaches_network`).

    Raises:
        ValueError: The network's data cannot be read, naming *axis*.
    """
    from tvbo.run.study.errors import CELL_ERRORS

    try:
        return built_network(spec)
    except CELL_ERRORS as exc:
        raise ValueError(
            f"whole-run axis {axis!r} can change the network, whose data cannot be read when the kit is emitted ({exc}), so the kit cannot check that each cell builds the network the study builds; run the experiment with `tvbo run`."
        ) from exc


def _same_network(one: tuple, other: tuple) -> bool:
    """Whether two builds of a network (:func:`built_network`) hold the same node labels and matrices, a NaN matching a NaN."""
    if not one or not other:
        return one == other
    return one[0] == other[0] and all(np.array_equal(a, b, equal_nan=True) for a, b in zip(one[1:], other[1:], strict=True))


def refuse_kit_cells(experiment, frozen, networks) -> None:
    """Raise where a cell of *experiment*'s whole-run explorations would run otherwise in a kit, which pins each cell on the spec it froze (*frozen*), than in the study: an axis on the whole ``network``, which the frozen spec holds as the connectome it froze; a value carrying a ``used:`` reference, which the kit does not stage; and, where an axis can change the network (:func:`reaches_network`), a cell whose pins build another network on *frozen* than the one *networks* holds for it, ``(pins, network)`` for each cell, the network it built on *experiment* when the kit's plan built it (:func:`built_network`, :attr:`tvbo.run.workflow.planner.WorkflowPlan.cell_networks`), as a node count does on a network a generator builds and the frozen spec stores, or that cannot be pinned on *frozen*, or any cell where the network's data cannot be read when the kit is emitted, so that no cell can be checked (:func:`unpinned_network`). Only such an axis builds the network.

    Raises:
        ValueError: Naming the axis or the cell.
    """
    listed = explored_axes(run_explorations(experiment))
    axes = run_cell_axes(experiment)
    for cell_axis in axes:
        where = f"whole-run axis {cell_axis.parameter!r}"
        if cell_axis.parameter == "network":
            raise ValueError(
                f"{where} sets the whole network, which a kit's cell would set on the connectome its frozen spec stores; declare each network in an experiment of its own."
            )
        if any(map(_carries_reference, getattr(listed[cell_axis.parameter], "explored_values", None) or [])):
            raise ValueError(
                f"{where} lists a value carrying a `used:` reference, which a kit does not stage for its cells; run the experiment with `tvbo run`, or declare the referenced value in an experiment of its own."
            )
    reaching = [axis.parameter for axis in axes if reaches_network(experiment, axis.parameter)]
    if not reaching:
        return
    unpinned = [unpinned_network(spec, reaching[0]) for spec in (experiment, frozen)]
    for pins, network in networks:
        built = [
            network,
            _built(frozen, pins, built_network, "the cell at {cell} cannot be pinned on the spec a kit freezes: {error}"),
        ]
        if not all(map(_same_network, built, unpinned)) and not _same_network(*built):
            raise ValueError(
                f"the cell at {cell_name(pins)} builds another network on the spec a kit freezes, which stores the connectome the study built, than on the study's own spec; run the experiment with `tvbo run`, or declare each network in an experiment of its own."
            )
