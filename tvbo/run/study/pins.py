"""Pins an experiment or an analysis on one cell of its sweep."""

from __future__ import annotations

import difflib
import functools
import logging
import re
from collections.abc import Iterable
from typing import Any

from tvbo.run.axes import dynamics_parameter, is_per_node
from tvbo.run.study.errors import StudyRunError
from tvbo.run.study.overrides import apply_overrides, rebuild_invalidated
from tvbo.specify.records import keyed_items

logger = logging.getLogger(__name__)


def apply_axis_pins(experiment, pins: Iterable[tuple[str, Any]]) -> None:
    """Pin fanned exploration axes to single values for THIS run — the workflow fan-out's per-cell restriction (the model-scope sibling of ``--subject``).

    For each ``(parameter, value)``: set the axis's parameter on the experiment so the base (representative) run uses it — every DECLARED observation, host or not, is computed on that run, so this is what makes a fanned cell's host observation land at the cell's coordinates — AND drop that axis from every exploration so the sweep does not re-expand it. An exploration left with no axes is removed, collapsing the run to a single point. The run's container records each axis pinned whole as a scalar coordinate at the pinned value, so a cell of a fan-out says which point of the sweep it is and keeps the dimensions of an unpinned run.

    A pin's path names a slot of the experiment, which it means in every cell, or a name, a model, coupling, network or noise parameter or an initial condition, which means something only in the experiment a cell runs (:func:`tvbo.specify.elaboration.exploration.pin_scope`). The pins on slots are set first, an outer slot before one inside it, so a model parameter, or the amplitude of the noises a model drives, is set on the model a ``dynamics`` pin sets. Every other pin and every axis still declared, whole-run or swept inside the run, is then read on the experiment as those pins leave it, as the slots it writes (:func:`tvbo.run.cells.slots_written`), and what cannot be set together is refused (:func:`tvbo.run.cells.colliding`) before the other pins are set. A pin drops its own axis, whatever value it sets, and every axis writing exactly its slots, however that axis spells it, and records each as its coordinate under the axis's own parameter at the pin's label. A pin of a whole-run axis names one of the points the axis lists by its label (:func:`tvbo.run.cells.pinned_value`), which is set and recorded as the coordinate, so a cell of a ``dynamics`` axis is pinned and placed by the IRI of its model; a pin of any other axis sets the value it gives. A run whose pins set another model keeps the model the experiment declared before them in its result stem, none where it declared none (:func:`tvbo.specify.sources.bids.stem_model`), and a run whose pins set no other model names whatever model its dynamics declares when it is saved.

    A parameter written ``<path>[<element>]`` pins one element of a per-node parameter (:func:`_pin_element`): the element is the index its ``element:`` declares or a node label, and the other elements keep sweeping.
    """
    from tvbo.run.cells import ELEMENT_PIN, colliding, explored_axes, pinned_value, refuse_renumbering, slots_written
    from tvbo.specify.elaboration.exploration import pin_scope, run_explorations, runs_each_cell
    from tvbo.specify.sources.bids import declared_model, stem_model

    pins = [(str(parameter), label) for parameter, label in pins]
    if not pins:
        return
    declared = stem_model(experiment)
    whole_run = explored_axes(run_explorations(experiment))
    elements = [pin for pin in pins if ELEMENT_PIN.fullmatch(pin[0])]
    pins = [pin for pin in pins if not ELEMENT_PIN.fullmatch(pin[0])]
    axes = [
        (str(name), str(getattr(axis, "parameter", None) or key), runs_each_cell(expl))
        for name, expl in keyed_items(getattr(experiment, "explorations", None), "explorations")
        for key, axis in keyed_items(getattr(expl, "space", None), "space")
    ]

    def value(parameter, label):
        try:
            return pinned_value(whole_run[parameter], label) if parameter in whole_run else label
        except ValueError as exc:
            raise StudyRunError(f"--pin {parameter}={label}: {exc}") from exc

    on_slots = {parameter for parameter, _ in pins if pin_scope(experiment, parameter)[0] == "slot"}
    for parameter, label in sorted((pin for pin in pins if pin[0] in on_slots), key=lambda pin: pin[0].count(".")):
        _set_axis_parameter(experiment, parameter, value(parameter, label))
    slots = {parameter: set(slots_written(experiment, parameter)) for parameter in {*dict(pins), *(q for _, q, _ in axes)}}
    if why := colliding(pins, axes, slots):
        raise StudyRunError(f"--pin: {why}")
    reached = {q for q in slots for p, _ in pins if q == p or slots[q] == slots[p] != set()}
    try:
        refuse_renumbering(experiment, reached)
    except ValueError as exc:
        raise StudyRunError(f"--pin: {exc}") from exc
    for parameter, label in pins:
        if parameter not in on_slots:
            _set_axis_parameter(experiment, parameter, value(parameter, label))
        for dropped in _drop_exploration_axis(
            experiment, lambda q, own=parameter: q == own or slots[q] == slots[own] != set()
        ):
            _record_pin(experiment, dropped, label)
        logger.info(f"--pin {parameter} = {label!r}")
    for parameter, label in elements:
        element = ELEMENT_PIN.fullmatch(parameter)
        _pin_element(experiment, element["path"], element["element"], label)
        logger.info(f"--pin {parameter} = {label!r}")
    if declared_model(experiment) != declared:
        experiment._declared_model = declared


def _record_pin(owner, parameter: str, value) -> None:
    """Keep *value* as the pin of *parameter* in *owner*'s ``_pinned_axes``, which its container records as a scalar coordinate."""
    owner._pinned_axes = {**(getattr(owner, "_pinned_axes", None) or {}), parameter: value}


def pin_analysis_cell(analysis, pins: Iterable[tuple[str, Any]]) -> None:
    """Hold each axis *pins* names at its value for THIS run, so *analysis* computes one cell of its sweep: the swept argument's literal ``value`` is set, in the type a run of the whole sweep hands that cell (:func:`tvbo.run.analysis.mapping.cell_value`), and the axis dropped (:func:`_drop_exploration_axis`), as :func:`apply_axis_pins` does for an experiment's cell. Each pin is kept in the analysis's ``_pinned_axes`` (:func:`_record_pin`), by parameter, which its container holds as a scalar coordinate (:func:`tvbo.run.analysis.execute.run_analysis`), so a gather of the cells places each by what it holds.

    Raises:
        StudyRunError: A pin names no argument the analysis sweeps (:func:`tvbo.run.analysis.sweeps.swept_axes`); its axis over curated functions is no argument and is not pinned.
    """
    from tvbo.run.analysis.mapping import cell_value
    from tvbo.run.analysis.record import CURATED_AXIS
    from tvbo.run.analysis.sweeps import swept_axes
    from tvbo.specify.elaboration.analyses import analysis_name

    swept = {axis.parameter: axis for axis in swept_axes(analysis) if axis.parameter != CURATED_AXIS}
    arguments = dict(keyed_items(analysis.arguments))
    for parameter, value in pins:
        if parameter not in swept:
            raise StudyRunError(
                f"--pin {parameter}: analysis {analysis_name(analysis)!r} sweeps {', '.join(sorted(swept)) or 'no argument'}, and a pin holds one of its swept arguments."
            )
        argument = arguments[parameter.partition(".")[2]]
        argument.value = cell_value(argument.value, value, swept[parameter])
        _drop_exploration_axis(analysis, lambda p, pinned=parameter: p == pinned)
        _record_pin(analysis, parameter, argument.value)
        logger.info(f"--pin {parameter} = {value!r}")


def _pin_element(experiment, path: str, element: str, value) -> None:
    """Pin element *element* of the per-node parameter *path* to *value*, leaving the axis sweeping its other elements.

    The axis's domain for that element is replaced by the one value (each ``element_domains`` entry for it gets ``explored_values: [value]``, one added where the axis declares none), never removed, and the node declares the parameter at *value* (``network.nodes[i].parameters``, the per-node value every backend reads), so the base run and every cell agree on it. A parameter per node only through the values its nodes declare is declared per node (``shape: '(n_nodes,)'``), since a pin at the shared value would leave no node differing and the generated code would sweep it in lockstep. Everything is checked before anything is written, so a refused pin leaves the experiment as it was.

    Raises:
        StudyRunError: *value* is not a number, no exploration axis sweeps *path*, an axis that does takes its values from a ``builder`` or a referenced array (``values``), each point a value for every node, which no element domain overrides, the element is neither a node index of the network nor one of its node labels, *path* binds somewhere other than the dynamics (a coupling, an external input or a reserved scope, as :func:`tvbo.generate.backends.tvboptim.keypaths.parameter_keypath` resolves it), or the parameter is not a per-node parameter of the dynamics.
    """
    from tvbo.specify import datamodel as dm

    what = f"--pin {path}[{element}]"
    axes = [ax for ax in _exploration_axes(experiment) if str(getattr(ax, "parameter", "")) == path]
    if not axes:
        raise StudyRunError(f"{what}: no exploration axis sweeps {path!r}.")
    if any(getattr(ax, "builder", None) is not None or getattr(ax, "values", None) is not None for ax in axes):
        raise StudyRunError(
            f"{what}: the axis sweeping {path!r} takes its values from a builder or a referenced array, each point a value for every node, so no element of it can be held. Pin the whole axis (--pin {path}=VALUE), or sweep it through `element_domains`."
        )
    index = _node_index(experiment, element, what)
    leaf = path.rsplit(".", 1)[-1]
    try:
        value = float(value)
        binds, param = dynamics_parameter(experiment, path)
    except (TypeError, ValueError) as refusal:
        raise StudyRunError(f"{what}: {refusal}") from None
    if param is None:
        raise StudyRunError(
            f"{what}: {path!r} names no parameter of the dynamics (it binds {binds!r}), so it has no per-node value to pin."
        )
    nodes = list(experiment.network.nodes)
    if not is_per_node(param, leaf, nodes):
        raise StudyRunError(
            f"{what}: {leaf!r} holds one value for every node, so the axis sweeps it in lockstep and has no element to pin; pinning one would split it into an axis per node. Pin the whole axis (--pin {path}=VALUE), or declare the parameter per node (shape: '(n_nodes,)')."
        )
    for ax in axes:
        keyed = [
            d
            for i, d in enumerate(ax.element_domains or [])
            if (d.element if getattr(d, "element", None) is not None else i) == index
        ]
        for d in keyed:
            for slot in ("lo", "hi", "n", "step"):
                setattr(d, slot, None)
            d.explored_values = [value]
        if not keyed:
            ax.element_domains.append(dm.Range(element=index, explored_values=[value]))
    if "n_nodes" not in str(getattr(param, "shape", None) or ""):
        param.shape = "(n_nodes,)"
    if getattr(nodes[index], "parameters", None) is None:
        nodes[index].parameters = {}
    nodes[index].parameters[leaf] = dm.Parameter(name=leaf, value=value)


def _exploration_axes(experiment) -> list:
    """Every exploration axis declared on *experiment*, in declaration order."""
    from tvbo.specify.records import as_list

    return [ax for expl in as_list(getattr(experiment, "explorations", None)) for ax in as_list(getattr(expl, "space", None))]


def _node_index(experiment, element: str, what: str) -> int:
    """The position *element* names among *experiment*'s network nodes: an integer index, or a node label resolved through the network's region aliases.

    Raises:
        StudyRunError: An index outside the network, a label the network does not carry, or a label given for a network that declares no node labels.
    """
    net = getattr(experiment, "network", None)
    if re.fullmatch(r"\s*-?\d+\s*", element, flags=re.ASCII):
        index, n = int(element), len(getattr(net, "nodes", None) or [])
        if not 0 <= index < n:
            raise StudyRunError(f"{what}: element {index} is outside the network's {n} nodes.")
        return index
    labels = list(getattr(net, "node_labels", None) or [])
    if not labels:
        raise StudyRunError(
            f"{what}: {element!r} names a node by label, but the network declares no node labels; name the element by its index."
        )
    try:
        aliases = net.region_alias_map() if hasattr(net, "region_alias_map") else {}
    except ValueError as ambiguous:
        raise StudyRunError(f"{what}: {ambiguous}") from ambiguous
    canonical = aliases.get(element, element)
    if canonical not in labels:
        near = ", ".join(difflib.get_close_matches(element, labels, n=3)) or "none close"
        raise StudyRunError(f"{what}: the network has no node labelled {element!r} (nearest: {near}).")
    return labels.index(canonical)


def _set_axis_parameter(experiment, parameter: str, value) -> None:
    """Write an exploration axis's value onto the slot its path names, in the scope a rendered sweep binds it in (:func:`tvbo.specify.elaboration.exploration.pin_scope`), so a pinned run and the swept grid write the same target.

    A slot path is set as ``tvbo run --set`` sets it (:func:`apply_overrides`), which rebuilds what the value invalidates. A parameter's path sets the value of that parameter of the record it names on the experiment as it stands (:func:`tvbo.run.cells.parameter_holder`), the network, a network coupling, an external input or the dynamics, and a ``noise.`` path the amplitude of every noise that drives a state variable (:func:`_set_noise_amplitude`).

    Raises:
        StudyRunError: The path names nothing the experiment holds, such as a prefix that names none of its couplings, external inputs or dynamics, an initial condition, which no slot holds, or a record the experiment does not declare, or its slot does not take *value*, naming ``--pin`` and why.
    """
    from tvbo.run.cells import parameter_holder, refusal
    from tvbo.specify.elaboration.exploration import pin_scope, slot_step

    scope, key, leaf = pin_scope(experiment, parameter)
    where = f"--pin: cannot resolve axis parameter {parameter!r}"
    if scope == "slot":
        try:
            invalidated = apply_overrides(experiment, [(parameter, value)])
        except (StudyRunError, ValueError) as exc:
            raise StudyRunError(f"{where}: {refusal(exc)}") from exc
        rebuild_invalidated(invalidated, experiment)
        return
    if scope == "noise":
        _set_noise_amplitude(experiment, leaf, value, where)
        return
    if scope is None:
        dynamics = getattr(experiment, "dynamics", None)
        model = f"not the dynamics {dynamics.name!r}" if dynamics is not None else "the experiment declares no dynamics"
        raise StudyRunError(f"{where}: {key!r} names no coupling of the network, no external input, and {model}")
    if scope == "initial_conditions":
        raise StudyRunError(
            f"{where}: an initial condition, which a sweep the backend evaluates in one program sets and no slot of the experiment holds"
        )
    holder, path = experiment, parameter_holder(scope, key)
    for segment in path:
        holder = slot_step(holder, segment)
        if holder is None:
            raise StudyRunError(f"{where}: the experiment declares no {segment}")
    entry = (slot_step(holder, "parameters") or {}).get(leaf)
    if entry is None:
        raise StudyRunError(f"{where}: {getattr(holder, 'name', None) or '.'.join(path)!r} has no parameter {leaf!r}")
    entry.value = value


def _set_noise_amplitude(experiment, leaf: str, value, where: str) -> None:
    """Set the parameter *leaf* of every noise a ``noise.<leaf>`` pin writes (:func:`tvbo.run.cells.noise_holders`), the integration's and each state variable's own wherever it drives at an amplitude, to *value*, so every driven state runs at it, as a ``noise.<leaf>`` axis of a rendered sweep drives them.

    Raises:
        StudyRunError: *leaf* names no noise parameter an axis sweeps, the experiment drives no state variable, or it drives them at different amplitudes, which one value would overwrite; each message starts with *where*.
    """
    from tvbo.generate.backends.tvboptim.keypaths import noise_axis_param
    from tvbo.run.cells import noise_holders
    from tvbo.specify import datamodel as dm
    from tvbo.specify.elaboration.exploration import slot_step
    from tvbo.specify.elaboration.noise import NOISE_SCOPE

    try:
        noise_axis_param(NOISE_SCOPE + leaf)
        driven = experiment.noise_driven
    except ValueError as exc:
        raise StudyRunError(f"{where}: {exc}") from exc
    if not driven:
        raise StudyRunError(f"{where}: the experiment drives no state variable with noise, so it has no amplitude to set")
    if len(set(driven.values())) > 1:
        raise StudyRunError(
            f"{where}: the experiment drives its state variables at the noise amplitudes {driven}, which one value would overwrite"
        )
    for path in noise_holders(experiment):
        noise = functools.reduce(slot_step, path, experiment)
        parameters = noise.parameters if noise.parameters is not None else {}
        if leaf in parameters:
            parameters[leaf].value = value
        else:
            parameters[leaf] = dm.Parameter(name=leaf, value=value)
        noise.parameters = parameters


def _drop_exploration_axis(owner, pinned) -> list[str]:
    """Remove from every exploration of *owner* each axis whose parameter *pinned* accepts, and return their parameters; drop an exploration left with no axes so a fully-pinned run collapses to a single point (no empty sweep)."""
    explorations = getattr(owner, "explorations", None) or {}
    expl_items = list(explorations.items()) if hasattr(explorations, "items") else list(enumerate(list(explorations)))
    emptied, dropped = [], []
    for key, expl in expl_items:
        space = getattr(expl, "space", None)
        if not space:
            continue
        if hasattr(space, "items"):  # keyed by parameter (LinkML keyed collection)
            for axk in list(space.keys()):
                if pinned(parameter := str(getattr(space[axk], "parameter", axk))):
                    del space[axk]
                    dropped.append(parameter)
            if len(space) == 0:
                emptied.append(key)
        else:  # plain list of axes
            dropped += [str(ax.parameter) for ax in space if pinned(str(getattr(ax, "parameter", None)))]
            expl.space = [ax for ax in space if not pinned(str(getattr(ax, "parameter", None)))]
            if len(expl.space) == 0:
                emptied.append(key)
    # Reverse order so deleting by positional index from a list-form explorations does not shift later indices (dict keys are order-independent).
    for key in reversed(emptied):
        try:
            del explorations[key]
        except Exception:
            pass
    return dropped
