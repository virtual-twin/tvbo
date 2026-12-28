"""The behaviour of a `SimulationExperiment`: binding local dynamics, a network, coupling, integration settings, monitors and stimulation into one YAML-round-trippable object, configuring and resolving its coupling and delay metadata, rendering backend code, and running it on any supported backend.

Attached to the generated ``SimulationExperiment`` by ``hatch_build``, so every construction path — a recipe, a study's experiment, a hand-built object — yields the one class. The public import location stays `tvbo.classes.experiment.SimulationExperiment`.
"""

from __future__ import annotations

import copy
import inspect
import logging
import os
import re
import warnings
from collections import Counter
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, ClassVar

import jax
import jax.numpy as jnp
import numpy as np
import xarray as xr
from pydantic import model_validator

from tvbo import _configure_jax_backend as _cfg_jax
from tvbo import templates
from tvbo.behaviour._runtime import Copyable, YamlDocument, _dm
from tvbo.behaviour.network import NoDelays, drawing_from, realised_per_trial
from tvbo.data import cohort as _cohort
from tvbo.data.matrix_io import _slot
from tvbo.log import ensure_configured
from tvbo.utils import Bunch, as_list, edge_label, keyed_items, network_couplings, traverse_metadata
from tvbo.utils.source import constructing_as_written, current_source_file
from tvbo.utils.units import DEFAULT_TIME_UNIT, time_unit_of

_cfg_jax()

try:
    from lems.base.util import validate_lems
except ImportError:
    validate_lems = None  # PyLEMS is optional (neuroml extra)

if TYPE_CHECKING:
    from tvbo.data.types import ExperimentResult, TimeSeries
    from tvbo.datamodel import SimulationExperiment


sessionid = 1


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


def _hoist_coupling_parameters(parameters) -> None:
    """Address a coupling's parameters as ``coupling.*``, whatever holds the coupling.

    The parameter collection is the flat namespace generated code addresses — the JAX backend emits ``state.parameters.coupling`` — so it is a view for codegen, not the record's shape. A coupling is declared on the network, and this is what keeps that from being something every backend has to know: one coupling flattens to ``coupling.<param>``, several stay keyed by role as ``coupling.<role>.<param>``.
    """
    network = parameters.get("network")
    couplings = network.pop("coupling", None) if isinstance(network, dict) else None
    if couplings:
        parameters["coupling"] = next(iter(couplings.values())) if len(couplings) == 1 else couplings


def _fill_network_couplings(network):
    """Fill each of *network*'s couplings from the function it names (`Coupling.filled`). A parameter nothing reads is refused where a backend reads the couplings (`BaseAdapter.resolve_couplings`), not here, so an experiment or result saved with one still loads."""
    for coup in network_couplings(network).values():
        coup.filled()


def default_coupling():
    """The coupling a network gets that needs one and names none, filled in, because backends need its expressions and parameters at codegen time and not just its name."""
    return _dm().Coupling(iri="tvbo:Linear").enrich()


def is_default_coupling(coupling) -> bool:
    """Whether *coupling* computes what `default_coupling` does, beside the slots `configure` resolves from the model and the network."""
    resolved = {"incoming_states", "local_states", "delayed"}
    return coupling.model_dump(exclude=resolved) == default_coupling().model_dump(exclude=resolved)


def _resolve_coupling(experiment):
    """Give a network that needs a coupling one, and tell each coupling what it reads.

    Single source of truth for both ``__init__`` and ``from_datamodel`` paths.

    A coupling acts over a connectivity, so ``network.coupling`` is the only place one is declared and there is nothing to reconcile it against. What is left is supplying the default: a model whose ``coupling_inputs`` declare coupling targets needs a coupling to compute them, and a network that names none gets ``Linear``.

    Each coupling is then told which states it reads, from the dynamics' ``state_variables[*].coupling_variable`` flag — but only when it declares neither incoming nor local states, so a vectorized flavour that states its own is left alone.
    """
    dyn = getattr(experiment, "dynamics", None)
    network = getattr(experiment, "network", None)
    if network is None:
        return

    if getattr(dyn, "coupling_inputs", None) and not getattr(network, "coupling", None):
        network.coupling["Linear"] = default_coupling()

    if dyn:
        cvars = [str(sv.name) for sv in dyn.state_variables.values() if getattr(sv, "coupling_variable", False)]
        if cvars:
            for coup in network_couplings(network).values():
                if not getattr(coup, "incoming_states", None) and not getattr(coup, "local_states", None):
                    coup.incoming_states = list(cvars)


RUN_ONLY_SLOTS = ("step_size", "time_unit", "transient_time", "noise", "noise_draw", "state_wise_sigma", "block_size")
"""The slots of an integration a fit takes from the experiment, whose step its observations, its settling window and its delay history are counted in, and so refuses to state otherwise."""

FIT_INTEGRATION_SLOTS = (
    "method",
    "abs_tol",
    "rel_tol",
    "duration",
    "differentiation",
    "coupling_evaluation",
    *RUN_ONLY_SLOTS,
)
"""The slots a fit's own integration takes from the experiment's where it does not state them."""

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

    Every shape the schema allows is read, and a shape it does not allow raises rather than passing — see :func:`tvbo.utils.keyed_items`.
    """
    from tvbo.templates.base.utils import is_name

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
    """Refuse an observation or exploration of *experiment* whose name, its key or its ``name``, meets in the result container a name tvbo gives a meaning there or the name of another entry, each as the container spells it (`tvbo.data.experiment_result_io.container_name`).

    An observation is stored under its bare key at the top of a sweep's container and beside what tvbo writes under the integration, an exploration and an algorithm, so it may take no name of `tvbo.data.experiment_result_io.WRITTEN_NAMES` and no slot of the experiment. An exploration's name is only the first segment of its outputs (``<exploration>__results``) and a part of the timing record, whose forward run is the part ``integration``, and the container's tree reads its outputs as a group of that name, so it may take no name of `tvbo.data.experiment_result_io.PART_NAMES` or `tvbo.data.experiment_result_io.AXIS_NAMES` and no slot of the experiment. Two entries of one section, observations, explorations, algorithms, optimizations, inferences or continuations, spelled alike in the container (``x_mean`` and ``x__mean``) would write one variable, since each key leads the names of its outputs.

    Raises:
        ValueError: Naming the entries and the name they take.
    """
    from tvbo.data.experiment_result_io import AXIS_NAMES, PART_NAMES, WRITTEN_NAMES, container_name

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
                        f"{slot} {name!r} of experiment {who!r} would take a name the result already uses, {written!r}, a slot of the experiment or a name tvbo writes into the result container itself (`tvbo.data.experiment_result_io.{listed}`); give it a name of its own."
                    )
                first = spelled.setdefault(written, str(key))
                if first != str(key):
                    raise ValueError(
                        f"{slot} {first!r} and {str(key)!r} of experiment {who!r} are both written to the result container as {written!r}, which collapses a run of underscores; give them names that differ there."
                    )


def axis_values(axis):
    """The reference an exploration *axis* reads its points from, its ``values``, else ``None``.

    Refused, naming the axis: ``values`` on the seed axis (``execution.random_seed``), whose seeds are fixed when the code is generated, and ``values`` beside another source of points, ``explored_values``, ``domain``, ``element_domains`` or a ``builder``, one of which would otherwise be dropped.
    """
    values = getattr(axis, "values", None)
    if values is None:
        return None
    where = f"exploration axis {str(axis.parameter)!r}"
    if str(axis.parameter) == "execution.random_seed":
        raise ValueError(
            f"{where} reads its `values` when the experiment runs, but the seeds are fixed when the code is generated. State the seeds with `explored_values` or `domain`."
        )
    beside = [slot for slot in ("explored_values", "domain", "element_domains", "builder") if getattr(axis, slot, None)]
    if beside:
        raise ValueError(
            f"{where} declares `values` beside `{'`, `'.join(beside)}`, and an axis takes its points from one of them. Keep the one meant."
        )
    return values


def _axis_references(explorations) -> tuple[list, list]:
    """The ``used:`` references the axes of *explorations* read when the experiment runs, each as ``(key, ref)`` under the key the generated run looks its array up by: the axes' own ``values`` (:func:`axis_values`) under the axis's name, and the builders' arguments under ``<axis>::<argument>``."""
    axes = [axis for expl in as_list(explorations) for axis in as_list(getattr(expl, "space", None))]
    values = [(str(axis.parameter), ref) for axis in axes if (ref := axis_values(axis)) is not None]
    arguments = [
        (f"{axis.parameter}::{key}", item.used)
        for axis in axes
        for key, item in keyed_items(getattr(getattr(axis, "builder", None), "arguments", None), "arguments")
        if getattr(item, "used", None) is not None
    ]
    return values, arguments


def _axis_points(name: str, da) -> np.ndarray:
    """The points of the exploration axis *name* in *da*, the array its ``values`` reference reads: one per entry along the leading axis, or one point where the array holds one value.

    Refused: an array whose leading axis carries node labels (:func:`tvbo.data.dataref.node_axes`) while other axes follow it, which would sweep the nodes.
    """
    from tvbo.data.dataref import node_axes

    where = f"exploration axis {name!r}: its `values` reference"
    if da.ndim == 0:
        return np.asarray(da.values).reshape(1)
    if da.ndim > 1 and da.dims[0] in node_axes(da):
        raise ValueError(
            f"{where} reads an array on {list(da.dims)} whose leading axis {da.dims[0]!r} is labelled by node, and the leading axis gives the points, so the sweep would run over the nodes. Store the points on the leading axis."
        )
    return np.asarray(da.values)


def _step_grid(total: float, dt: float) -> np.ndarray:
    """The times ``0, dt, …, total`` a Python run of *total* time units records, both ends included, so the window after the settle holds the ``duration / dt`` samples every other backend records."""
    return dt * np.arange(int(round(total / dt)) + 1)


def _unit_name(unit) -> str:
    """*unit*, an enum member or its text, as the curated name it normalises to, else as written."""
    from tvbo.utils.units import normalize_unit

    text = str(getattr(unit, "value", unit))
    return normalize_unit(text) or text


def _refuse_unanchored(ref, root, subject, where: str, source_file=None) -> None:
    """Raise, naming *where*, for a bound reference with no one value to read: another experiment's or an analysis's output when no results directory *root* is known, as for an experiment outside a study run without a results root, and a value saved per subject (:func:`tvbo.data.dataref.saved_per_subject`, :func:`tvbo.data.cohort.follows_run`) when no *subject* is running, which would read every subject's value stacked. A result of another study than the one *source_file* belongs to is none of this study's experiments (:func:`tvbo.run.workflow.reference_experiment`)."""
    from tvbo.data.dataref import iri_scope, saved_per_subject
    from tvbo.run.workflow import reference_experiment

    source = reference_experiment(ref, source_file)
    if root is None and (source is not None or ref.analysis is not None or iri_scope(ref.iri)[0] is not None):
        raise ValueError(
            f"{where}: it reads another run's or an analysis's output and no results directory is known, since the experiment was not loaded from a study and no results root was given. Load the experiment from its study (`SimulationStudy.from_file`), whose results it then reads, or run it with a results root (`run(results_root=...)`, `tvbo run --results-root`)."
        )
    if subject is None and (_cohort.follows_run(ref) or (source is not None and saved_per_subject(root, source))):
        raise ValueError(
            f"{where}: its source is saved per subject and no subject is running, so it would read every subject's value stacked; run the experiment for one subject (`--subject`)."
        )


def _held_value(read, argument, where: str, directory=None):
    """*read*, the value of the bound *argument*, as :meth:`SimulationExperimentBehaviour.arguments_bound` holds it: a scalar as the literal it is, an array as the :class:`tvbo.data.matrix_io.StagedArray` read from the file it is staged in under *directory* (:func:`tvbo.data.param_io.stage_array`). A source whose ``units`` are not the argument's ``unit`` and a scalar that is not finite are refused, naming *where*."""
    from tvbo.data.matrix_io import StagedArray
    from tvbo.data.param_io import stage_array

    stored, declared = getattr(read, "attrs", {}).get("units"), getattr(argument, "unit", None)
    if stored is not None and declared is not None and _unit_name(stored) != _unit_name(declared):
        raise ValueError(
            f"{where}: its source is in {str(stored)!r} and the argument is declared in {_unit_name(declared)!r}; a bound value is not converted, so declare the unit the source holds or bind a source in the argument's unit."
        )
    values = np.asarray(read)
    if values.ndim == 0:
        if values.dtype.kind in "fc" and not np.isfinite(values):
            raise ValueError(
                f"{where}: its source holds {values.item()!r}, which no literal carries; a bound scalar has to be finite."
            )
        return values.tolist()
    path = stage_array(values, directory)
    return StagedArray(f"_bound_{re.sub(r'[^0-9A-Za-z_]', '_', str(argument.name))}_{path.stem.split('.')[1]}", str(path))


class SimulationExperimentBehaviour(Copyable, YamlDocument):
    """The central runnable object in TVBO: a complete brain-network simulation spec.

    Bundles `dynamics`, `network` (with its `coupling`), `integration`, `observations`, and any analysis layers (stimulation, algorithms, explorations, …) into one declarative specification. The same instance can be:

    - **executed** in any registered backend (`run("jax")`, `run("tvb")`, …)
    - **serialized** to YAML, BIDS, openMINDS, or LEMS
    - **rendered** as code for inspection or external use (`render_code(...)`)
    - **reported** as Markdown or HTML (`report(...)`)

    Construct via direct kwargs, from a `Dynamics` instance, by name from the curated database (`from_db`), or by loading a YAML / BIDS export.

    Examples:
        ```python from tvbo import Dynamics, SimulationExperiment

        exp = SimulationExperiment(dynamics=Dynamics.from_db("Generic2dOscillator")) result = exp.run("jax", duration=5_000)

        # Or fully declarative exp = SimulationExperiment( dynamics={"iri": "tvbo:ReducedWongWangExcInh"}, network={"parcellation": {"atlas": {"iri": "tvbo:DesikanKilliany"}}, "tractogram":   {"iri": "tvbo:dTOR"}, "coupling":     {"long_range": {"iri": "tvbo:Linear"}}}, integration={"method": "Heun", "duration": 10_000, "noise": None}, )
        ```

    See the [Simulation experiments](/2-specify/SimulationExperiments.qmd) page for the full constructor surface and the [`running-simulations`](../../../skills/running-simulations/SKILL.md) skill for backend choices.
    """

    @model_validator(mode="wrap")
    @classmethod
    def _mint_id(cls, data, handler):
        """Mint the ``id`` the schema requires for a record stating none, from the process-wide counter, and leave it out of `model_fields_set`: a minted id is not a written slot, so a save omits it and a reload mints afresh, while an id the author wrote stays written."""
        global sessionid

        minted = isinstance(data, dict) and data.get("id") is None
        if minted:
            data = {**data, "id": sessionid}
            sessionid += 1
        record = handler(data)
        if minted:
            record.__pydantic_fields_set__.discard("id")
        return record

    @model_validator(mode="wrap")
    @classmethod
    def _spellings(cls, data, handler):
        """What an experiment's own constructor reads before the dialect: the ``dynamics`` mapping takes the conveniences every load path applies to a model and the curated record its ``iri`` names. The record is then validated within :func:`drawing_from` its ``execution.random_seed``, so a network built from a mapping, on construction or on assignment (where Pydantic hands this validator the record itself), draws its random subset from that seed."""
        if isinstance(data, dict) and isinstance(data.get("dynamics"), dict):
            from tvbo.classes.dynamics import _resolve_dynamics_aliases
            from tvbo.datamodel.dialect import expand_iri

            dynamics = dict(data["dynamics"])
            _resolve_dynamics_aliases(dynamics)
            expand_iri("Dynamics", dynamics)
            data = {**data, "dynamics": dynamics}
        with drawing_from(_stated_seed(data)):
            return handler(data)

    def model_post_init(self, context) -> None:
        """Settle an experiment built in Python. One a document loader builds is settled by the loader once the whole document is in hand, so until then the record reads as written."""
        if not constructing_as_written():
            self.settle()

    def settle(self) -> None:
        """Give this experiment what it runs with, from what it declares; idempotent.

        Every addressed name is held to being a name, no observation or exploration takes a name the result already uses (`_refuse_written_names`), each value an exploration axis lists as text that spells a number is read as one where the axis's slot is numeric (`tvbo.run.cells.numbers_from_text`), and an exploration the backend evaluates in one program lists numbers only (`tvbo.run.cells.refuse_whole_run_values`). ``model`` and ``dynamics.name`` mirror each other, since the schema field is a string and the object carries the model. An observation naming a curated model by ``iri`` takes that model's pipeline, parameters and class reference where it states none of its own, and the helper functions the model ships join the experiment's. A network is given where none is declared and settled against the recipe's directory, and then each of its couplings, the ones its file states among them, is filled from the function it names. An integrator is given where none is declared and populated from the ontology, so a loaded one ends up populated exactly like a defaulted one.

        Coupling resolution (incoming states, the default network coupling) is deliberately left to `configure`, so it runs at the execution boundary across all backends and the resolved state is observable only once the experiment is explicitly prepared.
        """
        from tvbo.run.cells import numbers_from_text, refuse_whole_run_values

        _reject_unnamed_members(self)
        _refuse_written_names(self)
        numbers_from_text(self)
        refuse_whole_run_values(self)

        if getattr(self, "model", None) and not getattr(self, "dynamics", None):
            self.dynamics = _dm().Dynamics(name=self.model)

        self._propagate_event_names_to_dynamics()

        if getattr(self, "dynamics", None):
            self.model = self.dynamics.name

        self._fill_curated_observations()

        if not getattr(self, "network", None):
            self.network = _dm().Network()

        self._source_file = current_source_file()
        with drawing_from(_stated_seed(self)):
            self.network.settle(source_dir=Path(self._source_file).parent if self._source_file else None)
        _fill_network_couplings(self.network)

        if not getattr(self, "integration", None):
            self.integration = _dm().Integrator()
        self.integration.enrich()
        self._validate_trajectory_observations()
        self._validate_optimization_losses()
        self._validate_fit_controls()

    def fit_integration(self, fit):
        """The integration of *fit*'s own solves: the slots its ``integration`` states, and this experiment's for the others. None where it states no integration, so it runs the experiment's. A slot written as null is not stated, and values are compared as a backend reads them, a method by its canonical name and a clock as the unit it resolves to.

        A record an earlier tvbo saved spells out every slot, a default nobody stated among them. Where the experiment differs, a slot of `RUN_ONLY_SLOTS` held at the schema's default is taken from the experiment, and in a record that holds one, any other slot at its default takes effect; each is named in a warning. A clock is no such sign, since a recipe states its unit whether or not it is the default.

        Raises:
            NotImplementedError: it states a slot of `RUN_ONLY_SLOTS` at a value of its own, which a fit does not read.
        """
        from tvbo.adapters.base import BaseAdapter

        own = fit.integration
        if not own:
            return None

        def resolved(integration, clock) -> dict:
            values = {slot: BaseAdapter.declared_integration(integration, slot) for slot in FIT_INTEGRATION_SLOTS}
            values |= {slot: value.model_dump() for slot, value in values.items() if hasattr(value, "model_dump")}
            return values | {
                "method": BaseAdapter.canonical_integration_method(values["method"]),
                "time_unit": time_unit_of(integration, default=clock),
            }

        mine, run = resolved(own, self._clock()), resolved(self.integration, self._clock())
        default = resolved(_dm().Integrator(), DEFAULT_TIME_UNIT)
        stated = {slot for slot in FIT_INTEGRATION_SLOTS if slot in own.model_fields_set and getattr(own, slot) is not None}
        defaults = {slot for slot in stated if mine[slot] == default[slot]}
        differing = [
            slot for slot in FIT_INTEGRATION_SLOTS if mine[slot] != run[slot] and (slot in stated or slot == "time_unit")
        ]
        run_only = [slot for slot in differing if slot in RUN_ONLY_SLOTS]
        unread = [slot for slot in run_only if mine[slot] != default[slot]]
        if unread:
            raise NotImplementedError(
                f"optimization {fit.name!r} states its own {', '.join(unread)}, which a fit takes from the experiment's integration. State it there, or leave it out of the fit."
            )
        if run_only:
            warnings.warn(
                f"optimization {fit.name!r} takes {', '.join(run_only)} from the experiment's integration, and not the schema's default its record holds.",
                stacklevel=2,
            )
        kept = [slot for slot in differing if slot in defaults and slot not in RUN_ONLY_SLOTS]
        if kept and defaults & set(RUN_ONLY_SLOTS) - {"time_unit"}:
            warnings.warn(
                f"optimization {fit.name!r} integrates by the schema's default for {', '.join(kept)}, which its record holds, and not by the experiment's. An earlier tvbo wrote every default into a saved fit: leave out what the fit does not state.",
                stacklevel=2,
            )
        return own.model_copy(
            update={
                slot: BaseAdapter.declared_integration(self.integration, slot)
                for slot in FIT_INTEGRATION_SLOTS
                if slot not in stated or slot in run_only
            }
            | {"time_unit": run["time_unit"]}
        )

    @classmethod
    def from_datamodel(cls, dm: _dm().SimulationExperiment) -> SimulationExperiment:
        """A `SimulationExperiment` built from the slots *dm* states, through the one constructor every path shares.

        Only the slots *dm* was given are passed on, so a default the record never stated is not restated; the network observations are then checked and the events lowered, as `configure` does before a run.
        """
        obj = super().from_datamodel(dm)
        obj._validate_network_observations()
        obj._resolve_events()
        return obj

    @classmethod
    def from_pyrates(cls, filepath: str) -> SimulationExperiment:
        """Load a SimulationExperiment from a PyRates YAML template file.

        Parses all OperatorTemplates in the file and creates a keyed dict of Dynamics objects.

        Parameters
        ----------
        filepath : str
            Path to PyRates YAML file.

        Returns:
        -------
        SimulationExperiment
            New instance with primary dynamics and network.dynamics for multi-operator files.

        Example:
        -------
        >>> exp = SimulationExperiment.from_pyrates("synaptic_plasticity.yaml")
        >>> print(exp.dynamics.name)  # 'tsodyks'
        >>> print(list(exp.network.dynamics.keys()))  # ['tsodyks', 'depression', 'facilitation']
        """
        from tvbo.codegen.pyrates import from_pyrates_yaml_all

        dynamics_dicts = from_pyrates_yaml_all(filepath)

        # Convert dicts to _dm().Dynamics instances using lightweight construction
        dynamics = {}
        for name, dyn_dict in dynamics_dicts.items():
            dyn = _dm().Dynamics(**dyn_dict)
            dynamics[name] = dyn

        # Use the first dynamics as the primary model
        primary_dyn = None
        if dynamics:
            first_key = next(iter(dynamics))
            primary_dyn = dynamics[first_key]

        # Store all dynamics in network.dynamics for heterogeneous support
        network_kwargs = {}
        if len(dynamics) > 1:
            network_kwargs["dynamics"] = dynamics

        return cls(
            dynamics=primary_dyn,
            network=_dm().Network(**network_kwargs) if network_kwargs else None,
        )

    @classmethod
    def from_pydantic(cls, pyd_obj: Any) -> SimulationExperiment:
        """Create a SimulationExperiment from a Pydantic model instance.

        Args:
            pyd_obj: A Pydantic BaseModel instance (e.g., from tvbo.datamodel.tvbopydantic)

        Returns:
            SimulationExperiment instance
        """
        return cls.from_datamodel(pyd_obj)

    @classmethod
    def from_tvb_simulator(cls, tvb_simulator):
        """Build a `SimulationExperiment` from a configured TVB `Simulator`.

        Delegates to the [TVB adapter](../adapters/tvb.qmd) to capture the simulator's model, connectivity, coupling, integrator, and monitors, then constructs an equivalent experiment from that datamodel.

        Args:
            tvb_simulator: A configured `tvb.simulator.simulator.Simulator`.

        Returns:
            A new `SimulationExperiment` mirroring the TVB simulator.
        """
        from tvbo.adapters.tvb import from_tvb_simulator as _from_tvb_simulator

        return cls.from_datamodel(_from_tvb_simulator(tvb_simulator))

    @classmethod
    def from_file(cls, filepath: str):
        """Load a `SimulationExperiment` from a YAML file on disk.

        The resolved source path is recorded on the instance as `_source_file`, so later serialization can reference its origin. The recipe's `code/` subdirectory goes on the import path first, so a custom builder or callable resolves by bare module name without a `PYTHONPATH` prefix — it has to happen before loading, because construction resolves the network builder eagerly.

        Args:
            filepath: Path to a YAML file defining the experiment.

        Returns:
            A new `SimulationExperiment` populated from the file.
        """
        from tvbo.utils import register_recipe_code_paths
        from tvbo.utils.source import loading_from

        with loading_from(filepath) as source_file:
            register_recipe_code_paths(source_file)
            exp = cls._from_document(filepath)
            exp._source_file = source_file
        return exp

    def __setattr__(self, name, value):
        """Fill reassigned observations as construction fills them: each one naming a curated model by ``iri`` is filled from it (:meth:`_fill_curated_observations`). A document being built as written is left as written, as its construction is."""
        super().__setattr__(name, value)
        if name == "observations" and not constructing_as_written():
            self._fill_curated_observations()

    def _fill_curated_observations(self) -> None:
        """Fill each observation that names a curated model by ``iri`` from that model, and add the helper functions its pipeline calls to ``functions``.

        A curated model may ship the helper functions its pipeline calls; they are collected into a fresh sink, so an experiment with no iri-referenced model keeps its functions table untouched, and a function the experiment already declares wins.
        """
        from tvbo.classes.observation import populate_observation_from_iri

        sink: dict = {}
        for _, observation in keyed_items(getattr(self, "observations", None), "observations"):
            if observation is not None and getattr(observation, "iri", None):
                populate_observation_from_iri(observation, functions_sink=sink)
        if not sink:
            return
        if self.functions is None:
            self.functions = {}
        for k, v in sink.items():
            self.functions.setdefault(k, v)
        _reject_unnamed_members(self)  # a curated model may key a function badly too

    @classmethod
    def from_string(cls, yaml_string: str) -> SimulationExperiment:
        """Create a SimulationExperiment from a YAML string.

        This is useful for defining experiments inline in notebooks or scripts using human-readable YAML syntax.

        Parameters
        ----------
        yaml_string : str
            YAML-formatted string defining the experiment.

        Returns:
        -------
        SimulationExperiment
            New instance populated from the YAML definition.

        Example:
        -------
        >>> exp = SimulationExperiment.from_string('''
        ... id: 1
        ... label: My Experiment
        ... dynamics:
        ...   name: JansenRit
        ...   parameters:
        ...     A: {value: 3.25}
        ... ''')
        """
        return cls._from_document(yaml_string)

    @classmethod
    def from_dict(cls, data: dict) -> SimulationExperiment:
        """Create a SimulationExperiment from a mapping already in hand, such as a raw experiment a study kept from its own parse.

        Normalised as a loaded document is, on a copy, so the caller's mapping is left untouched however construction merges registry entries into what it is handed; nothing is dumped and reparsed, so every mapping keeps its declared order.

        Args:
            data: The experiment as a mapping, in any spelling a YAML recipe may use.

        Returns:
            A new `SimulationExperiment` populated from the mapping.
        """
        return cls._from_document(data)

    @classmethod
    def from_bids(
        cls, dataset: str | Path, simulation: str, subject: str | None = None, session: str | None = None
    ) -> SimulationExperiment:
        """Load the experiment `sim-<simulation>` from a BIDS dataset in the layout of the revised BEP034, as its description states it for *subject* and *session* (`tvbo.adapters.bids.read_description`).

        Args:
            dataset: The root of the dataset.
            simulation: The label of the `sim-` entity.
            subject: The label of the `sub-` entity whose values are laid over the description, if any.
            session: The label of the `ses-` entity of that subject whose values are laid over it, if any.

        Returns:
            A new `SimulationExperiment`, each file its description names by BIDS URI read from the dataset, and the modules its callables name importable from the dataset's `code/` where it has one (`tvbo.utils.register_recipe_code_paths`).

        Raises:
            FileNotFoundError: The dataset has no such subject or session.
            ValueError: A session is named without its subject.
        """
        from tvbo.adapters.bids import read_description
        from tvbo.utils import register_recipe_code_paths

        description = read_description(dataset, simulation, subject, session)
        register_recipe_code_paths(Path(dataset) / "dataset_description.json")
        return cls.from_dict(description)

    @classmethod
    def _from_document(cls, source) -> SimulationExperiment:
        """The one construction path `from_file`, `from_string` and `from_dict` share.

        *source* is parsed at most once and normalised by `yaml_loader.load_as_dict`, which works on a copy; its private keys (`_source_file`, …) are dropped, since they are no schema slots, so a round-tripped `to_yaml()` reloads cleanly. The mapping then goes straight to the constructor, so every mapping keeps the order its author declared it in.
        """
        from tvbo.utils import yaml_loader

        data = yaml_loader.load_as_dict(source) or {}
        if isinstance(data, dict):
            data = {k: v for k, v in data.items() if not str(k).startswith("_")}
        experiment = yaml_loader.construct(data, cls)
        experiment.settle()
        return experiment

    # ── Platform retrieval ────────────────────────────────────────

    TVBO_PLATFORM_URL: ClassVar[str] = "https://tvbo.charite.de"

    @classmethod
    def from_platform(
        cls,
        name: str,
        base_url: str = TVBO_PLATFORM_URL,
    ) -> SimulationExperiment:
        """Load a simulation experiment from the tvbo platform API.

        Fetches the full LinkML-valid YAML definition from the platform.

        Parameters
        ----------
        name : str
            Experiment label/ID (e.g., "RWW_BOLD_FC_Optimization").
        base_url : str
            Platform base URL.

        Returns:
        -------
        SimulationExperiment Experiment loaded from the platform.
        """
        import requests

        api = f"{base_url.rstrip('/')}/api/v1/experiments"
        resp = requests.get(f"{api}/{name}/sidecar", params={"format": "yaml"})
        resp.raise_for_status()
        return cls.from_string(resp.text)

    @classmethod
    def list_platform_experiments(
        cls,
        base_url: str = TVBO_PLATFORM_URL,
    ) -> list:
        """List available experiments on the tvbo platform.

        Parameters
        ----------
        base_url : str
            Platform base URL.

        Returns:
        -------
        list[dict] List of experiment summaries.
        """
        import requests

        api = f"{base_url.rstrip('/')}/api/v1/experiments"
        resp = requests.get(api)
        resp.raise_for_status()
        return resp.json()

    @classmethod
    def from_db(cls, name: str) -> SimulationExperiment:
        """Load a SimulationExperiment by name from the tvbo database."""
        from tvbo.data.registry import resolve

        return cls.from_file(str(resolve("SimulationExperiment", name)))

    @classmethod
    def list_db(cls) -> list[str]:
        """List available experiments in the tvbo database."""
        from tvbo.data.registry import list_entries

        return list_entries("SimulationExperiment")

    @property
    def metadata(self):
        """The experiment itself, exposed as its own metadata container."""
        return self

    @property
    def coupling(self):
        """The network's default coupling — the first it declares. Read-only.

        A coupling acts over a connectivity, so ``network.coupling`` is where one is declared and an experiment has none of its own; this is a read of the network's, not a second place to put one.

        *Default* is what a backend that expresses a single coupling asks for — JAX, LEMS, RateML and the pure-Python network each render one. A network declaring several is written for a backend that routes per coupling, and reading it through here silently answers with one of them; those backends read ``network.coupling`` directly and should be the ones to say a network they cannot express is one they cannot express.
        """
        return next(iter(network_couplings(self.network).values()), None)

    def couplings_by_input(self) -> dict:
        """Each coupling input of the model mapped to the coupling of the network that feeds it, by the wiring the reference backend runs (:func:`tvbo.templates.tvboptim.utils.resolve_coupling_input_map`): the input's declared ``source``, else the coupling of its name, else the one coupling no input names, or the unnamed couplings in turn where there are as many as unnamed inputs; a local input is fed by none."""
        from tvbo.templates.tvboptim.utils import normalize_coupling_aliases, resolve_coupling_input_map

        couplings = normalize_coupling_aliases(network_couplings(self.network), self.dynamics)
        wiring, _ = resolve_coupling_input_map(self.dynamics, couplings)
        return {name: coupling for name, (_, coupling) in wiring.items()}

    def symbolic(self, integrate=False, indexed=False, delays=False, evaluate=True):
        """Symbolic representation of the full experiment equations.

        Without flags the dynamics stand apart, each coupling term a free symbol and each coupling under ``'coupling'``, keyed by the input it feeds. *integrate* substitutes each coupling for its input in the dynamics. *indexed* writes the model at a receiving node ``i``: its state and derived variables in the coupling's own form of a state at that node, and each parameter that takes a value per node, by its declared layout or a node of the network setting it, as ``p[i]``, with every derived parameter that reads one. *delays* reads every state at its time, the incoming ones delayed, ``theta_j(t - tau[i, j])`` and ``theta_i(t)`` (:meth:`Coupling._edge_indexing`); it implies *indexed*. All three together are a network's equation as a paper prints it. Without *evaluate* the dynamics are the model's equations as written (:meth:`Dynamics.get_equations`), their terms in the recipe's order and every variable a plain symbol, where by default they are its analysis view (:attr:`Dynamics.symbolic`), each state a function of time.

        Every symbol substituted away, a state ``y0(t)``, a parameter, a coupling term, is taken from the model's own table rather than rebuilt. The table's symbols carry assumptions, `Function("y0") != Function("y0", real=True)`, and `subs` across that mismatch replaces nothing at all instead of raising.

        Parameters
        ----------
        integrate : bool
            Substitute coupling expressions into state equations.
        indexed : bool
            Write the model at a receiving node ``i``.
        delays : bool
            Read every state at its time, the incoming ones delayed. Implies ``indexed=True``.
        evaluate : bool
            Start from the analysis view rather than from the equations as written.

        Returns:
        -------
        dict
            Keys: ``'state'``, ``'coupling'``, ``'functions'``, ``'derived_parameters'``, ``'derived'``, ``'parameters'``.
        """
        import sympy as sp
        from sympy import IndexedBase

        from tvbo.parse.symbols import symbol_in

        if delays:
            indexed = True

        dyn_sym = self.dynamics.symbolic if evaluate else self._written_dynamics()

        coupling_map = self.couplings_by_input()

        # If no coupling to resolve, return dynamics as-is
        if not coupling_map:
            dyn_sym["coupling"] = {}
            return dyn_sym

        # Build coupling symbolic expressions
        coupling_exprs = {}
        for ct_name, coup in coupling_map.items():
            coupling_exprs[ct_name] = coup.symbolic(delays=delays, states=self._coupled_states(coup))

        subs_index = {}
        subs_coupling = {}

        scope = self.dynamics.get_symbolic_elements(time_dependent=evaluate)
        if indexed:
            from tvbo.behaviour.coupling import CouplingBehaviour

            i, _, _, _, local = CouplingBehaviour._edge_indexing(delays)
            indexable = list(self.dynamics.state_variables) + list(self.dynamics.derived_variables)
            subs_index = {scope[str(name)]: local(str(name)) for name in indexable if str(name) in scope}
            per_node = self._node_varying(dyn_sym["derived_parameters"])
            subs_index |= {scope[name]: IndexedBase(name)[i] for name in per_node if name in scope}

        # _dm().Coupling substitution: Symbol(ct_name) → Sum(...)
        if integrate:
            for ct_name, expr in coupling_exprs.items():
                subs_coupling[symbol_in(scope, ct_name)] = expr

        # Apply substitutions to all equation lists
        with sp.evaluate(False):

            def _apply_subs(eq):
                """Apply node indexing + coupling substitution to an Eq."""
                lhs = eq.lhs.subs(subs_index)
                rhs = eq.rhs.subs(subs_index).subs(subs_coupling)
                return sp.Eq(lhs, rhs)

            state_eqs = [_apply_subs(eq) for eq in dyn_sym["state"]]
            dv_eqs = [_apply_subs(eq) for eq in dyn_sym["derived"]]
            dp_eqs = [_apply_subs(eq) for eq in dyn_sym["derived_parameters"]]
            func_eqs = list(dyn_sym["functions"])  # no state vars here

        return {
            "state": state_eqs,
            "coupling": coupling_exprs,
            "functions": func_eqs,
            "derived_parameters": dp_eqs,
            "derived": dv_eqs,
            "parameters": dyn_sym["parameters"],
        }

    def _coupled_states(self, coupling) -> list[str]:
        """The states *coupling* reads where it declares none, as the reference backend resolves them (:func:`tvbo.templates.tvboptim.utils.resolve_coupling_spec`): the model's states its pre-expression names, else its coupling variables."""
        from tvbo.templates.base.utils import referenced

        states = {str(name): state for name, state in self.dynamics.state_variables.items()}
        pre = getattr(coupling.pre_expression, "rhs", None)
        named = [name for name in states if referenced([name, f"{name}_i", f"{name}_j"], pre)]
        return named or [name for name, state in states.items() if getattr(state, "coupling_variable", False)]

    def _written_dynamics(self) -> dict:
        """The model's equations as written (:meth:`Dynamics.get_equations` without evaluation), under the keys of its analysis view (:attr:`Dynamics.symbolic`)."""
        form = self.dynamics.get_equations(format="dict", evaluate=False)
        return {
            "state": form["state-equations"],
            "functions": form["functions"],
            "derived_parameters": form["derived-parameters"],
            "derived": form["derived-variables"],
            "parameters": self.dynamics.keyed_parameters,
        }

    def _node_varying(self, derived_parameters) -> set[str]:
        """The names of the model's parameters that take a value per node, by their declared layout (:func:`tvbo.classes.optimization.layout`) or a node of the network setting them, and of every derived parameter among *derived_parameters* that reads one."""
        from tvbo.classes.optimization import layout
        from tvbo.codegen.dims import N_NODES

        varying = {str(name) for name, p in (self.dynamics.parameters or {}).items() if layout(p)[:1] == (N_NODES,)}
        varying |= {
            str(name)
            for node in (getattr(self.network, "nodes", None) or [])
            for name in (getattr(node, "parameters", None) or {})
        }
        while reads := {str(eq.lhs) for eq in derived_parameters if {str(s) for s in eq.rhs.free_symbols} & varying} - varying:
            varying |= reads
        return varying

    @property
    def noise_sigma_array(self) -> np.ndarray:
        """Each state variable's noise amplitude, one entry per state variable in model order, as `tvbo.utils.noise_sigmas` reads it off the dynamics and the integration's noise.

        Raises:
            ValueError: The integration's noise targets a name that is not a state variable of the model.
        """
        from tvbo.utils import noise_sigmas

        return np.array(list(noise_sigmas(self.dynamics, getattr(self.integration, "noise", None)).values()))

    @property
    def noise_driven(self) -> dict[str, float]:
        """The state variables a noise drives, each keyed by name to its positive amplitude, in model order: the positive entries of `noise_sigma_array`.

        Raises:
            ValueError: The integration's noise targets a name that is not a state variable of the model.
        """
        from tvbo.utils import noise_sigmas

        sigmas = noise_sigmas(self.dynamics, getattr(self.integration, "noise", None))
        return {name: sigma for name, sigma in sigmas.items() if sigma > 0}

    @property
    def run_noise(self):
        """The noise process a run draws from, or ``None`` for a deterministic run.

        The integration's declared noise when it declares one; otherwise, when only state variables declare an amplitude, a default `Noise` standing for them, which carries the process settings (additive, seed) every backend then applies. Built on each read and never stored, so reading it cannot change what the experiment serialises to or what a later reader of `integration.noise` sees.
        """
        declared = self.integration.noise_wrapper
        if declared is not None or not any(sigma > 0 for sigma in self.noise_sigma_array):
            return declared
        from tvbo.classes.noise import Noise

        return Noise()

    def __str__(self):
        """The label, else ``SimulationExperiment<id>``."""
        return str(self.label) if self.label else f"SimulationExperiment{self.id}"

    def __repr__(self):
        return self.__str__()

    def to_yaml(self, filepath: str | None = None, format: str = "tvbo", edges: bool = True) -> str:
        """Export the experiment to YAML format.

        Parameters
        ----------
        filepath : str, optional
            Path to write the YAML file. If None, returns the YAML string.
        format : str
            Output format: "tvbo" (default) or "pyrates".
        edges : bool
            For "pyrates", whether the circuit is run with the edges written here (`to_pyrates_yaml_string`); the PyRates adapter passes False where it adds the edges from the matrices.

        Returns:
        -------
        str YAML string or filepath if written to file.
        """
        if format.lower() == "pyrates":
            from tvbo.adapters.base import run_seed
            from tvbo.classes.dynamics import Dynamics as DynamicsClass
            from tvbo.codegen.pyrates import to_pyrates_yaml_string

            _resolve_coupling(self)

            # Get network
            network = getattr(self, "network", None)

            # Build dynamics dict: primary model + any network dynamics
            dynamics = self.dynamics

            # Convert datamodel _dm().Dynamics to full _dm().Dynamics class with methods
            if dynamics is not None and not hasattr(dynamics, "render_equation"):
                dynamics = DynamicsClass.from_datamodel(dynamics)

            # For network case, build full dynamics dict
            if network is not None:
                dynamics_dict = {}
                if dynamics:
                    dynamics_dict[dynamics.name] = dynamics

                # Add any additional dynamics from network.dynamics
                net_dynamics = getattr(network, "dynamics", None)
                if isinstance(net_dynamics, dict):
                    for name, dyn in net_dynamics.items():
                        if name not in dynamics_dict:
                            if dyn is not None and not hasattr(dyn, "render_equation"):
                                dynamics_dict[name] = DynamicsClass.from_datamodel(dyn)
                            else:
                                dynamics_dict[name] = dyn

                return to_pyrates_yaml_string(
                    dynamics=dynamics_dict,
                    network=network,
                    filepath=filepath,
                    seed=run_seed(self),
                    time_unit=self._clock(),
                    edges=edges,
                )
            else:
                return to_pyrates_yaml_string(
                    dynamics=dynamics,
                    network=network,
                    filepath=filepath,
                    seed=run_seed(self),
                    time_unit=self._clock(),
                    edges=edges,
                )
        else:
            from pathlib import Path as _Path

            from tvbo.utils import to_yaml as _to_yaml

            network = getattr(self, "network", None)
            folder = _Path(filepath).parent if filepath else None
            with network._naming_files_from(folder) if isinstance(network, _dm().Network) else nullcontext():
                text = _strip_private_yaml_keys(_to_yaml(self, None))
            if filepath:
                _Path(filepath).write_text(text, encoding="utf-8")
                return filepath
            return text

    def render_yaml(self) -> str:
        """Deprecated Render the YAML representation as a string.

        Use to_yaml(filepath=None) instead.
        """
        return self.to_yaml(filepath=None)

    def configure(self):
        """Resolve coupling declarations and normalize delay flags.

        Runs at the execution boundary and is backend-agnostic and idempotent: the resolved state persists on the experiment so YAML re-serialization and metadata export reflect what was actually executed. Delayed integration/coupling is disabled when the network has no delays (`Network.integrated_delays`, asked with this experiment's integration step and clock) or they are all zero, as with an infinite conduction speed. Tract lengths or a delay layer that depend on a ``used:`` reference, their own or an argument's of a transform on them (:meth:`Network.reads_references`), have no values until a run binds the network's references (:meth:`Network.bind_references`), so until then the declared delay flags stand, and once they are bound an error reading them is raised here. So is an error reading the delays of a network that declares them (:meth:`Network.declares_delays`): a delay layer in a unit that is no time is refused, not answered with an undelayed run. A transform aimed at a layer the network does not have is refused (:meth:`Network.refuse_transforms_without_a_layer`). Declarative stimulus events are lowered at the same boundary, turning `target_variable` into a name and `target_regions` into node indices — the fields codegen consumes. An optimization's ``trajectory_observations``, its loss and its fit controls are checked here too (`_validate_trajectory_observations`, `_validate_optimization_losses`, `_validate_fit_controls`), so one set after construction is refused before any backend renders it, and so are the coordinates the observations declare, which read literals only and are evaluated here (:func:`tvbo.data.types.declared_observation_coords`).
        """
        from tvbo.data.types import declared_observation_coords

        _resolve_coupling(self)
        self._resolve_events()
        self._validate_trajectory_observations()
        self._validate_optimization_losses()
        self._validate_fit_controls()
        declared_observation_coords(self)

        network = getattr(self, "network", None)
        if network is None:
            return
        conn = network if isinstance(network, _dm().Network) else _dm().Network.from_datamodel(network)
        conn.refuse_transforms_without_a_layer()

        must_read = False
        # Delayed logic is switched off where the network's delays are absent or all zero.
        try:
            step, clock = self._delay_step(), self._clock()

            if conn.delays_await_binding():
                # Tract lengths that read a reference are lengths even while no run has named what it resolves against: the declared delay flags stand.
                return
            integrates_delays = any(coup.delayed for coup in network_couplings(self.network).values())
            must_read = conn.delays_read_references() or (integrates_delays and conn.delay_source() is not None)
            try:
                delays = conn.integrated_delays(step, clock)
            except NoDelays:
                delays = None
            except Exception:
                if must_read:
                    raise
                delays = None  # any other network is read best-effort: the declared flags stand where the read fails

            if delays is None or np.allclose(np.nan_to_num(delays, nan=0.0), 0):
                if getattr(self, "integration", None) is not None:
                    self.integration.delayed = False
                # A network with no delays has none for any of its couplings, and so no history for a declared buffer_strategy to store.
                for coup in network_couplings(self.network).values():
                    coup.delayed = False
                    coup.buffer_strategy = None
        except Exception as e:
            if must_read:
                raise
            # Best-effort; keep defaults if anything goes wrong
            import warnings

            warnings.warn(f"Could not configure delays: {e}", stacklevel=2)

    def add_stimulus(self, stimulus):
        """Attach a stimulus to the experiment.

        Args:
            stimulus: Either a `Stimulus` instance, or a name/ontology class (`str` or `owlready2.ThingClass`) resolved to a `Stimulus` via `Stimulus.from_ontology`.
        """
        import owlready2 as owl

        if isinstance(stimulus, _dm().Stimulus):
            self.stimulation = stimulus
        elif isinstance(stimulus, (str, owl.ThingClass)):
            self.stimulation = _dm().Stimulus.from_ontology(stimulus)

    def collect_state(self, initial_conditions: TimeSeries | None = None):
        """Assemble a `SimulationState` pytree for the JAX-style backends.

        Gathers the parameter collection (expanding coupling parameters with shape annotations, wrapping array-valued parameters as ndarrays so the JAX backend receives real arrays, and giving a parameter the declared nodes set a per-node column), the network with the weight and length matrices its kernel reads resident, integration step/step-count, and the noise wrapper into a single state object.

        Args:
            initial_conditions: History to seed the state with. When omitted, initial conditions are collected from the experiment via `collect_initial_conditions`.

        Returns:
            A `SimulationState` carrying initial conditions, network, `dt`, step count, noise, and parameters.
        """
        from tvbo.data.types import SimulationState

        parameters = self.get_parameters_collection(
            keys_to_exclude=[
                "derived_parameters",
                "conduction_speed",
                "coupling_inputs",
            ]
        )
        # Wrap array-valued (per-mode) parameters as ndarrays so the JAX backend receives jnp arrays. Bare Python lists would survive convert_dtype's tree_map (which descends into the list and only converts the scalar elements, leaving a list[Array]) and then break `scalar * param` arithmetic in the generated dfun. Mirrors render_jax_default (tvboptim).
        self._arrayify_parameter_values(parameters)
        for name, values in self._node_parameter_arrays().items():
            parameters.dynamics[name] = values[:, None]  # a column over (node, mode), the state rows' layout

        network = self.network
        if network is not None:
            network = network.materialize(*(name for name in ("weight", "length") if network.carries(name)))
        state = SimulationState(
            initial_conditions=(initial_conditions if initial_conditions is not None else self.collect_initial_conditions()),
            network=network,
            dt=self.integration.step_size,
            nt=int(np.ceil(self.integration.duration / self.integration.step_size)),
            noise=self.run_noise,
            parameters=parameters,
            stimulus=None,
            monitor_parameters=None,
        )
        # Attach state variable names for ergonomic noise setters
        try:
            state._svar_names = list(self.dynamics.state_variables.keys())
        except Exception:
            pass
        return state

    def _node_parameter_arrays(self) -> dict[str, np.ndarray]:
        """`tvbo.adapters.base.node_parameter_arrays` for this experiment's network and dynamics."""
        from tvbo.adapters.base import node_parameter_arrays

        return node_parameter_arrays(self.network, self.dynamics)

    def _arrayify_parameter_values(self, parameters: Bunch) -> None:
        """Convert list/tuple-valued parameters in the collection to ``np.array``.

        Array-valued constants (e.g. the Stefanescu-Jirsa per-mode coupling vectors/matrices) arrive as nested Python lists from the metadata. The JAX backend evaluates the dfun with these values as ``_p`` leaves, and ``scalar * list`` raises ``TypeError`` under JAX. Wrapping them as ndarrays makes ``SimulationState.convert_dtype`` emit real ``jnp`` arrays (an ndarray is a single pytree leaf, whereas a list is traversed element-wise). Recurses through the nested ``dynamics``/``coupling`` Bunches; scalars and existing arrays are left untouched.
        """
        from tvbo.utils import is_array_valued

        def _walk(container):
            for key, value in list(container.items()):
                if isinstance(value, dict):
                    _walk(value)
                elif is_array_valued(value) and not isinstance(value, np.ndarray):
                    try:
                        container[key] = np.asarray(value)
                    except (TypeError, ValueError):
                        pass

        _walk(parameters)

    def execute(self, format="tvb", rendered_code=None, **kwargs):
        """Render and build the executable object for a backend without running it.

        Calls `configure` to normalize coupling/delay metadata, renders the backend code, and executes it to produce a ready-to-run artefact. The return type depends on `format`:

        - `"tvb"`: a configured `tvb` `Simulator`.
        - `"tvboptim"` / `"tvb-optim"`: a `Bunch` namespace of the generated functions.
        - `"autodiff"` / `"jax"`: the JAX `kernel` callable (JIT-compiled unless `jit=False`).
        - `"pde"` / `"pde-fem"` / `"pde-python"`: the generated namespace.

        What it returns computes at the 64-bit setting JAX has in force where it is called, which the tvboptim script sets to the declared `execution.precision` when it is executed.

        Args:
            format: Backend identifier selecting what to build.
            rendered_code: Optional pre-rendered backend script to execute instead of calling `render_code(format)`. When given, no code is generated: the string is executed as-is, so a kit frozen once (via `render_code(format)`) runs on a stock tvbo runtime with no codegen step. Must match `format`. When `None` (default) the behaviour is unchanged — the code is rendered on the fly.
            **kwargs: Backend-specific options. Forwarded to the TVB simulator factory, to `render_code`, or interpreted as JAX flags (`jit`, `_return_namespace`) depending on `format`.

        Returns:
            The backend-specific executable object described above.

        Raises:
            ValueError: If `format` is not one of the supported backends.
        """
        from tvbo.codegen import templater
        from tvbo.data.types import TimeSeries

        # Ensure coupling resolution / delay flags are normalized before any backend code generation. Idempotent — safe if called twice via run().
        self.configure()
        if format.lower() == "tvb":
            code = rendered_code if rendered_code is not None else self.render_code(format=format)
            namespace = templater.exec_globals
            exec(code, namespace)
            namespace["NODE_PARAMETERS"] = self._node_parameter_arrays()  # this record's, not those a frozen script states
            kwargs.setdefault("model_kwargs", namespace["NODE_PARAMETERS"])
            sim = namespace["define_simulation"](connectivity=self.network.execute("tvb", time_unit=self._clock()), **kwargs)
            sim.initial_conditions = self.collect_initial_conditions().data
            sim.configure()
            return sim

        elif format.lower() in ["tvboptim", "tvb-optim"]:
            namespace = {}
            code = rendered_code if rendered_code is not None else self.render_code("tvboptim")
            exec(code, namespace)
            return Bunch(**namespace)

        elif format.lower() in ["autodiff", "jax"]:
            _return_namespace = kwargs.pop("_return_namespace", False)
            jit = kwargs.get("jit", True)
            code = rendered_code if rendered_code is not None else self.render_code(format=format, **kwargs)
            # Use a fresh namespace each time to avoid JAX tracer leaks between repeated executions (stale tracers in shared globals cause UnexpectedTracerError on re-runs).
            namespace = {"TimeSeries": TimeSeries}
            exec(code, namespace)
            jax_model = namespace["kernel"]
            if jit:
                jax_model = jax.jit(jax_model)
            if _return_namespace:
                return jax_model, namespace
            return jax_model

        elif format.lower() in ["pde", "pde-fem", "pde-python"]:
            code = rendered_code if rendered_code is not None else self.render_code(format="pde")
            namespace = templater.exec_globals
            exec(code, namespace)
            return namespace

        else:
            raise ValueError(f"Format {format} not supported. Valid formats: tvb, tvboptim, jax.")

    def _locate_source_result(self, results_root, source_id):
        """Path to the ``from_experiment`` source run's saved result HDF5.

        Delegates to the shared cross-experiment container locator (:func:`tvbo.data.dataref.locate_exp_container`) — globs ``results_root`` (or cwd) by the ``exp-<id>_`` stem, or ``sim-<id>_`` in a BEP034 dataset, skipping the network sidecar, and raises if the source hasn't been run yet. A per-subject source is read at this run's own active subject and session, so a per-subject experiment warm-starts from the same subject's shard. Shared by the seed / branch / parameter resolvers and by every ``DataRef`` consumer, so all locate one code path.
        """
        from tvbo.data import dataref as _dref

        return _dref.locate_exp_container(
            results_root,
            source_id,
            subject=getattr(self, "_active_subject", None),
            session=getattr(self, "_active_session", None),
        )

    def _resolve_from_experiment_seed(self, results_root=None):
        """Load the operating point for ``initial_state.method == from_experiment``.

        The source experiment exposes its settled per-node state as observations named ``<state_variable>_final`` (e.g. ``theta_final``). This locates that experiment's saved result in ``results_root`` (:meth:`_locate_source_result`) and reads one ``<sv>_final`` per state variable of *this* experiment. Everything is keyed by name/dim, never positional, the source's nodes laid out on this network's by name (:func:`tvbo.data.dataref.on_node_order`): the result is a ``{state_variable_name: (n_nodes,)}`` dict that the generated code places into its own canonical rows. For a swept source (an adiabatic ramp) the operating point is the last recorded point (``source_point``; default ``'endpoint'``).

        Returns the name-keyed IC dict, or ``None`` when this experiment does not use ``from_experiment``. For ``source_point == 'branch'`` this returns ``None`` — the whole recorded branch is a per-cell seed, resolved by :meth:`_resolve_from_experiment_branch`.
        """
        return self._read_source_final(results_root, branch=False)

    def _resolve_from_experiment_branch(self, results_root=None):
        """Load the WHOLE recorded branch for ``source_point == 'branch'``.

        Where :meth:`_resolve_from_experiment_seed` picks one settled point, this keeps the source run's swept dimension, so every ``<sv>_final`` observation loads as ``(n_cells, n_nodes)`` and the swept-axis coordinate supplies the per-cell parameter values ``(n_cells,)``. An independent exploration can then restart an analysis (Lyapunov exponents, Jacobian/Floquet spectra, basin sampling, perturbation kicks, first-passage, …) at every branch point in parallel — the per-cell, cross-experiment counterpart of the single operating point above. Returns ``{axis_name, axis_values, seeds, n_cells}`` (``seeds`` a name-keyed ``{sv: (n_cells, n_nodes)}`` dict), or ``None`` when this experiment does not use ``from_experiment`` with ``source_point='branch'``.
        """
        return self._read_source_final(results_root, branch=True)

    def _read_source_final(self, results_root=None, *, branch: bool):
        """Shared loader behind the two ``from_experiment`` resolvers.

        Locates the source run and reads the ``<sv>_final`` settled-state observations, keyed by state-variable name (never positional). With ``branch=False`` it selects a single point (``source_point``; default ``endpoint``) → ``{sv: (n_nodes,)}``; with ``branch=True`` it keeps the swept dimension → the branch dict described in :meth:`_resolve_from_experiment_branch`. Returns ``None`` when the experiment's ``source_point`` mode does not match ``branch``.
        """
        ini = getattr(self, "initial_state", None)
        if ini is None or str(getattr(ini, "method", "") or "") != "from_experiment":
            return None
        point = str(getattr(ini, "source_point", "") or "endpoint")
        # Each resolver owns exactly one mode, so the run() call site can invoke both.
        if branch != (point == "branch"):
            return None
        src = getattr(ini, "source_experiment", None)
        if src is None:
            raise ValueError("initial_state.method=from_experiment requires source_experiment")
        source_id = int(getattr(src, "id", src))

        # State variables of THIS experiment → which <sv>_final observations to load. Keyed by name; the generated code places each into its own row.
        declared = keyed_items(self.dynamics.state_variables, "state_variables")
        sv_names = [getattr(sv, "name", None) or key for key, sv in declared]

        src_h5 = self._locate_source_result(results_root, source_id)
        n_nodes = len(self.network.nodes) if self.network.nodes else None

        def _node_dim(da):
            if n_nodes is not None:
                for d in da.dims:
                    if da.sizes[d] == n_nodes:
                        return d
            for d in da.dims:
                if "node" in str(d).lower():
                    return d
            return da.dims[-1]

        # Last-declared first: that is the algorithm whose endpoint the run actually finished at, and guessing would warm-start from an untuned state that looks tuned. A consumer that runs no algorithm of its own reads the order the source declared.
        alg_names = [key for key, _ in keyed_items(getattr(self, "algorithms", None), "algorithms")]
        seed_producers = [str(a) for a in reversed(alg_names) if a]
        from tvbo.data import dataref as _dref

        if not seed_producers:
            seed_producers = _dref.source_producers(src_h5)

        def _final_key(ds, sv):
            try:
                return _dref.match_output(ds.data_vars, f"{sv}_final", prefer=seed_producers)
            except KeyError as exc:
                if "is recorded by" in str(exc):
                    raise  # an ambiguity, not an absence — its own message names the candidates
                raise KeyError(
                    f"initial_state.from_experiment: source experiment {source_id} does not "
                    f"record '{sv}_final'. The source must expose its settled state as an "
                    f"observation named '{sv}_final' for each state variable."
                ) from None

        def _final(ds, sv):
            what = f"initial_state.from_experiment: '{sv}_final' of source experiment {source_id}"
            return _dref.on_node_order(ds[_final_key(ds, sv)], None, self._node_order, what)

        ds = xr.open_dataset(src_h5, engine="h5netcdf")
        try:
            _dref.refuse_whole_run_source(ds, source_id)
            if not branch:
                seed = {}
                sel = -1 if (point in ("", "endpoint")) else int(point)
                for sv in sv_names:
                    da = _final(ds, sv)
                    for d in [d for d in da.dims if d != _node_dim(da)]:
                        da = da.isel({d: sel})
                    seed[sv] = jnp.asarray(da.values).ravel()
                return seed

            seeds, axis_values, axis_name, n_cells = {}, None, None, None
            for sv in sv_names:
                da = _final(ds, sv)
                nd = _node_dim(da)
                sweep = [d for d in da.dims if d != nd]
                if len(sweep) != 1:
                    raise ValueError(
                        "initial_state.from_experiment source_point='branch' expects the source "
                        f"'{sv}_final' to have exactly one swept dimension besides nodes; got "
                        f"dims {tuple(da.dims)}. Only a single-axis branch can be restarted per cell."
                    )
                sd = sweep[0]
                da = da.transpose(sd, nd)  # (n_cells, n_nodes), by name
                seeds[sv] = jnp.asarray(da.values)
                if axis_values is None:
                    axis_name = str(sd)
                    if sd not in da.coords:
                        raise ValueError(
                            "initial_state.from_experiment source_point='branch': the source's "
                            f"'{sv}_final' has no coordinate on its swept dim '{sd}', so the per-cell "
                            "parameter values are unavailable — the restart would run at wrong values. "
                            "The source experiment must record its swept axis (a warm-start scan does)."
                        )
                    axis_values = np.asarray(da.coords[sd].values)
                    n_cells = int(da.sizes[sd])
                elif int(da.sizes[sd]) != n_cells:
                    raise ValueError(
                        "initial_state.from_experiment source_point='branch': state variables "
                        "disagree on the number of recorded branch points."
                    )
        finally:
            ds.close()
        return {
            "axis_name": axis_name,
            "axis_values": jnp.asarray(axis_values, dtype=float),
            "seeds": seeds,
            "n_cells": n_cells,
        }

    def _resolve_from_experiment_params(self, results_root=None):
        """Load model PARAMETERS sourced from another experiment.

        A parameter (dynamics **or** coupling) obtains its value from a sibling run in one of two spellings, both resolved through the one shared ``DataRef`` path (:mod:`tvbo.data.dataref`):

        * ``used: {experiment, output, sel, reconcile}`` — the explicit cross-container reference: any experiment's recorded observation, a tuned free parameter it persisted as ``estimate__<name>`` (warm-start / prior location, e.g. ``wLRE``), optionally one swept point (``sel``) and label ``reconcile``. Self-contained, so it resolves with or without ``initial_state.from_experiment``.
        * ``measure: <name>`` in a ``method=from_experiment`` experiment — the no-``sel`` shorthand whose WHERE is the enclosing ``source_experiment`` and whose value is the settled operating point (``source_point``).

        Per-node **vectors and per-edge matrices** are both handled; a source array with node-label coordinates is reconciled to THIS experiment's network **by label** (alias-aware, on every node axis), unless its ``used:`` declares ``reconcile: none``. An unlabelled source array is taken in model order. Returns ``{param_name: ndarray}``, or ``None`` when nothing sources a value.

        A *local* ``used:`` — one carrying neither ``experiment`` nor ``iri`` — names one of this experiment's own outputs and is resolved by the in-run machinery instead, so it is skipped here rather than reaching ``locate_container``, which raises on a reference with no WHERE.
        """
        from tvbo.codegen.dims import dynamics_sizes, resolve_shape, shape_terms
        from tvbo.data import dataref as _dref

        ini = getattr(self, "initial_state", None)
        is_from_exp = ini is not None and str(getattr(ini, "method", "") or "") == "from_experiment"

        # Each sourced parameter -> ('used', DataRef) | ('measure', name). A ``used:`` edge carries its own WHERE, so it resolves independently of from_experiment; a bare ``measure:`` needs the from_experiment source that supplies its WHERE.
        wanted: dict = {}
        declared_shapes: dict = {}
        param_sets = [getattr(getattr(self, "dynamics", None), "parameters", None)]
        param_sets += [getattr(c, "parameters", None) for c in network_couplings(getattr(self, "network", None)).values()]
        for ps in param_sets:
            for key, p in keyed_items(ps, "parameters"):
                nm = getattr(p, "name", None) or key
                if not nm or nm in wanted:
                    continue
                used = getattr(p, "used", None)
                if used is not None and not _dref.is_local_ref(used):
                    wanted[nm] = ("used", used)
                    declared_shapes[nm] = getattr(p, "shape", None)
                elif is_from_exp:
                    m = str(getattr(p, "measure", "") or "")
                    if m:
                        wanted[nm] = ("measure", m)
        if not wanted:
            return None

        # WHERE fallback for a bare ``measure:`` (and a ``used:`` naming no experiment/ iri): the enclosing from_experiment source, named once.
        fallback = None
        if is_from_exp:
            src = getattr(ini, "source_experiment", None)
            # Normalise the exp-id spelling (``exp-3``/``3``/an Experiment) to the int locate_container globs by, so a from_experiment source written ``exp-3`` does not raise on ``int('exp-3')`` (matches _source_id_int in dataref).
            _sid = _dref.experiment_id(getattr(src, "id", src)) if src is not None else None
            fallback = int(_sid) if _sid is not None else None

        n_nodes = len(self.network.nodes) if self.network.nodes else None
        sizes = dynamics_sizes(self.dynamics) if getattr(self, "dynamics", None) is not None else {}
        point = str(getattr(ini, "source_point", "") or "endpoint") if is_from_exp else "endpoint"
        # 'branch' has no single point for a parameter value; settle to the endpoint.
        settle = -1 if point in ("", "endpoint", "branch") else int(point)

        def _fit_declared_shape(arr, shape_decl, pname, spec, n_nodes):
            """The sourced array in the shape the parameter declares, or a refusal naming both.

            A declared shape that is not checked is not a declaration. An algorithm writes a tuned weight twice -- as the observation the tuning measured, which keeps the monitor's leading axis, and as ``estimate__<param>``, which is the operating point on a labelled node axis -- so binding the first where the second was meant hands the model a ``(1, n)`` where it declared ``(n,)``. Unchecked, that inflates the model's mode axis and fails several layers down inside the solver's output assembly, in a message naming neither the parameter nor the experiment it came from.

            The declared shape is sized by the one shape reader (:func:`tvbo.codegen.dims.resolve_shape`), with the network's node count and the dynamics' sizes; without a node count a shape naming ``n_nodes`` is not checked. Size-one axes are dropped only when doing so lands exactly on the declared shape, which is unambiguous and lossless. Anything else raises.
            """
            if not shape_decl or (n_nodes is None and "n_nodes" in (shape_terms(shape_decl) or ())):
                return arr
            want = str(shape_decl).strip()
            expected = resolve_shape(want, owner=f"Parameter {pname!r}", sizes=sizes, n_nodes=n_nodes)
            if arr.shape == expected:
                return arr
            if [d for d in arr.shape if d != 1] == [d for d in expected if d != 1]:
                return arr.reshape(expected)
            raise ValueError(
                f"Parameter {pname!r} declares shape {want}, {expected}, but its `used:` reference "
                f"{_dref.describe(spec) if hasattr(_dref, 'describe') else spec} resolves to an array of shape {arr.shape}. "
                f"An algorithm records a tuned parameter twice: as the observation it measured, which keeps a leading "
                f"monitor axis, and as `estimate__<param>`, which is the operating point on a labelled node axis. "
                f"Bind `output: estimate__{pname}` rather than the observation."
            )

        def _node_dims(da):
            labelled = [d for d in da.dims if str(d).startswith("node")]
            if labelled:
                return labelled
            if n_nodes is not None:
                by_size = [d for d in da.dims if da.sizes[d] == n_nodes]
                if by_size:
                    return by_size[:1]
            return [da.dims[-1]]

        out = {}
        for pname, (kind, spec) in wanted.items():
            if kind != "used":
                continue
            da = _dref.resolve_dataref(
                spec,
                results_root=results_root,
                fallback_experiment=fallback,
                **self._reference_context(),
            )
            out[pname] = jnp.asarray(
                _fit_declared_shape(np.asarray(da.values), declared_shapes.get(pname), pname, spec, n_nodes)
            )

        # Legacy ``measure:`` params all share the one from_experiment source — locate and open it ONCE, then settle each to the operating point and reconcile labelled node axes. WHERE is the source; the swept dims settle positionally (source_point).
        measures = [(p, s) for p, (k, s) in wanted.items() if k == "measure"]
        if measures:
            if fallback is None:
                raise ValueError("initial_state.method=from_experiment requires source_experiment")
            ds = xr.open_dataset(self._locate_source_result(results_root, fallback), engine="h5netcdf")
            try:
                _dref.refuse_whole_run_source(ds, fallback)
                for pname, measure in measures:
                    da = ds[_dref.match_output(ds.data_vars, measure)]
                    node_dims = _node_dims(da)
                    for d in [d for d in da.dims if d not in node_dims]:
                        da = da.isel({d: settle})  # settle swept dims to the operating point
                    da = da.load()
                    if any(d in da.coords for d in node_dims):
                        labels, amap = self._node_order()
                        da = _dref.reconcile_by_label(da, amap, labels, node_dims=node_dims)
                    out[pname] = jnp.asarray(da.values)
            finally:
                ds.close()
        return out

    def _bind_network_references(self, results_root=None) -> None:
        """Name what the network's ``used:`` layers and transform arguments, and the ``used:`` arguments of a producer given this experiment, resolve against in this run.

        The run's subject selects the cohort member a layer reads, a cohort is looked up in this experiment's own dataset and in those of the study it belongs to, and analysis and experiment containers are read from *results_root*. A producer reads its containers through the experiment's network (:func:`tvbo.data.param_io._reference_context`), so a run of a kit, whose *results_root* holds the containers the kit staged, finds them there. A network that declares no reference, and that no producer of the experiment reads through, is left as it is.
        """
        from tvbo.data.param_io import producer_references

        net = getattr(self, "network", None)
        if not isinstance(net, _dm().Network) or not (net.declares_references() or producer_references(self)):
            return
        context = self._reference_context()
        del context["node_order"]  # the network lays what it reads out on its own nodes
        net.bind_references(results_root=results_root, **context)

    def _refuse_per_subject_reads_on_device(self, results_root=None) -> None:
        """Raise before an on-device cohort run reads something one subject at a time (:func:`tvbo.run.workflow.refuse_per_subject_reads_on_device`): a cohort through a reference that follows the run, or an experiment whose saved result under the run's results directory is one shard per subject."""
        from tvbo.data import dataref as _dref
        from tvbo.run import workflow as _wf

        source_file = getattr(self, "_source_file", None)
        root = _dref.reference_results_root(results_root, Path(source_file).parent if source_file else None)

        per_subject = [d for d in _wf.result_dependencies(self) if _dref.saved_per_subject(root, d)]
        _wf.refuse_per_subject_reads_on_device(self, per_subject)

    def _reference_context(self) -> dict:
        """What a ``used:`` reference of this run resolves against besides its results directory: the nodes its array is laid out on (:meth:`_node_order`), the run's subject and the session of that subject it runs, the datasets a ``cohort`` is declared in (:meth:`_reference_datasets`) and the directory a relative ``bids_root`` is read from, as keyword arguments of :func:`tvbo.data.dataref.resolve_dataref`."""
        source_file = getattr(self, "_source_file", None)
        return {
            "node_order": self._node_order,
            "subject": getattr(self, "_active_subject", None),
            "session": getattr(self, "_active_session", None),
            "datasets": self._reference_datasets(),
            "source_dir": Path(source_file).parent if source_file else None,
        }

    def _node_order(self) -> tuple[list, dict]:
        """The model network's nodes as :meth:`tvbo.behaviour.network.Network.node_order` gives them, under the labels a network loaded lazily resolves to (:meth:`_resolve_model_node_labels`), or none without a network."""
        if self.network is None:
            return [], {}
        return self._resolve_model_node_labels(), self.network.region_alias_map()

    def _reference_datasets(self) -> list:
        """The datasets a ``cohort`` reference of this experiment is looked up in: its own, then those of the study it belongs to."""
        own = getattr(self, "dataset", None)
        return [*([own] if own is not None else []), *as_list(getattr(self, "_study_datasets", None))]

    def declared_references(self) -> list:
        """Every ``used:`` reference this experiment reads from outside itself, in the order a plan records them: those its own declaration holds (:meth:`held_references`), the arguments of every producer it declares, an observer's constants among them (:func:`tvbo.data.param_io.producer_references`), then the network's layers and transform arguments (:meth:`Network.declared_references`), each followed by those a ``sel`` of it reads its labels from (:func:`tvbo.data.dataref.with_label_references`).

        A local reference (:func:`tvbo.data.dataref.is_local_ref`) names one of this experiment's own outputs and is left out. A plan's ordering edges, the per-subject fan-out, a kit's bundle and the cohorts a kit carries are all read from this one list, so a reference counts in each wherever it is declared.
        """
        from tvbo.data.dataref import is_local_ref, with_label_references
        from tvbo.data.param_io import producer_references

        net = getattr(self, "network", None)
        refs = with_label_references(self.held_references() + producer_references(self))
        refs += net.declared_references() if isinstance(net, _dm().Network) else []
        return [ref for ref in refs if not is_local_ref(ref)]

    def held_references(self) -> list:
        """The ``used:`` references the experiment's own declaration holds, local ones included: the sourced parameters of the dynamics and of each coupling, the events' parameters (a stimulus recording), the exploration axes' ``values`` and builders' arguments (:func:`_axis_references`), the optimization losses' arguments (:meth:`_loss_references`) and the bound arguments (:meth:`bound_arguments`)."""
        net = getattr(self, "network", None)
        holders = [getattr(getattr(self, "dynamics", None), "parameters", None)]
        holders += [getattr(coupling, "parameters", None) for coupling in network_couplings(net).values()]
        holders += [getattr(event, "parameters", None) for _, event in keyed_items(getattr(self, "events", None), "events")]
        refs = [
            item.used
            for held in holders
            for _, item in keyed_items(held, "parameters")
            if getattr(item, "used", None) is not None
        ]
        refs += [ref for found in _axis_references(getattr(self, "explorations", None)) for _, ref in found]
        refs += [ref for _, ref in self._loss_references()]
        return refs + [argument.used for _, argument in self.bound_arguments()]

    RESOLVED_WHERE_READ: ClassVar[tuple[str, ...]] = ("network", "connectivity")
    """The slots of the experiment whose arguments' ``used:`` the network resolves when it is built: its own and the alias it is still accepted under."""

    def bound_arguments(self) -> list[tuple[str, Any]]:
        """``(path, argument)`` for every argument of this experiment whose value a ``used:`` reference reads from outside it, such as a function's or an observation step's argument, or an equation's parameter as an observation stage declares one, bound to another experiment's or an analysis's output; *path* names the argument by the slots that hold it.

        Each is resolved when the code is rendered or run (:meth:`arguments_bound`), so the script carries the value as it carries a literal. Left out are a local reference, which names one of this experiment's own outputs, a reference to a network's array, which the code generator embeds as a module constant (:func:`tvbo.templates.tvboptim.utils.collect_used_argument_arrays`), and the arguments a reader resolves itself when the experiment runs: those under :attr:`RESOLVED_WHERE_READ`, under a parameter's ``producer`` or ``source_arguments``, under an exploration axis's ``builder`` (``explorations.*.space.*.builder``), an optimization loss's arguments (``optimizations.*.loss.arguments``), which a fit resolves when it runs (:meth:`_resolve_loss_datarefs`), and a reference's ``sel`` entries, whose labels the reference reads when it is resolved (:func:`tvbo.data.dataref.resolve_dataref`).
        """
        from tvbo.data.dataref import is_local_ref, names_a_network

        source_dir = self._reference_context()["source_dir"]
        read_by_parameters: list[list] = []
        found = []

        def keep(_name, item, path):
            if isinstance(item, _dm().Parameter):
                read_by_parameters.extend([*path, slot] for slot in ("producer", "source_arguments"))
                if tuple(str(part) for part in path[-3:-1]) != ("equation", "parameters"):
                    return
            ref = item.used
            exploration_builder = len(path) > 4 and (path[0], path[2], path[4]) == ("explorations", "space", "builder")
            loss_argument = len(path) > 3 and (path[0], path[2], path[3]) == ("optimizations", "loss", "arguments")
            label_entry = len(path) > 1 and str(path[-2]) == "sel"
            if (
                ref is None
                or exploration_builder
                or loss_argument
                or label_entry
                or any(path[: len(prefix)] == prefix for prefix in read_by_parameters)
                or is_local_ref(ref)
                or names_a_network(ref, source_dir) is not None
            ):
                return
            found.append((".".join(str(part) for part in path), item))

        own = {
            name: value
            for name, value in vars(self).items()
            if not name.startswith("_") and name not in self.RESOLVED_WHERE_READ
        }
        traverse_metadata(SimpleNamespace(**own), (_dm().Argument, _dm().Parameter), callback=keep)
        return found

    def staged_arrays(self) -> list:
        """The arrays bound with ``used:`` that the experiment holds while :meth:`arguments_bound` runs (:class:`tvbo.data.matrix_io.StagedArray`), each once, in name order: the module constants a generated module reads them into."""
        from tvbo.data.matrix_io import StagedArray

        found: dict = {}

        def keep(_name, argument, _path):
            if isinstance(argument.value, StagedArray):
                found[argument.value.name] = argument.value

        traverse_metadata(self, (_dm().Argument, _dm().Parameter), callback=keep)
        return [found[name] for name in sorted(found)]

    @contextmanager
    def references_bound(self, results_root=None, *, arguments: bool = True, subject_pending: bool = False):
        """Bind what this experiment's references read in a run whose containers lie under *results_root*: its network's and its producers' ``used:`` references (:meth:`_bind_network_references`), which stay bound after the block as a run leaves them, and, when *arguments*, its bound arguments, which hold their values while the block runs (:meth:`arguments_bound`).

        :meth:`run` executes inside it, its arguments held unless it runs pre-rendered code, and a kit renders its frozen script inside it (``tvbo.cli.workflow._freeze_backend_script``), so the two render the same code. *subject_pending* states that the code is rendered before the subject it runs for is named, as a kit's frozen script is: an experiment that reads the running subject's own member of a cohort (:meth:`per_subject_cohorts`) then leaves its references unbound, and each subject's run binds its own member.
        """
        if not (subject_pending and self.per_subject_cohorts()):
            self._bind_network_references(results_root)
        with self.arguments_bound(results_root) if arguments else nullcontext():
            yield self

    @contextmanager
    def arguments_bound(self, results_root=None):
        """Hold, while the block runs, each bound argument's value (:meth:`bound_arguments`) as its ``value`` in place of its reference, which is restored after it.

        The value is read through :func:`tvbo.data.analysis_io.argument_value`, against *results_root*, else the results of the study the experiment belongs to (:func:`tvbo.data.dataref.reference_results_root`), and what the experiment's references resolve against (:meth:`_reference_context`). A scalar is held as the Python literal it is, so the code rendered inside the block is the code the same literal renders; an array is staged in a file named by its content (:func:`tvbo.data.param_io.stage_array`), under ``$TVBO_CONSTANTS_DIR`` when it is set, as a kit rule sets it, else in the results directory's ``constants/``, and held as the module constant a generated module reads it into (:class:`tvbo.data.matrix_io.StagedArray`), which a kit stages in its ``constants/``. Refused, naming the argument: a source that does not exist, another run's or an analysis's output when no results directory is known, a value saved per subject when no subject is running, a scalar that is not finite, which no literal spells, and a source whose ``units`` differ from the argument's ``unit``, which is not converted. Nothing reshapes the value: an argument declares no shape, so an array whose ``sel`` leaves several values is carried whole.

        The values are held on the experiment itself, so two threads must not bind the same experiment at once.
        """
        from tvbo.data.analysis_io import argument_value
        from tvbo.data.dataref import reference_results_root

        bound = self.bound_arguments()
        declared = [(argument.value, argument.used) for _, argument in bound]
        context = self._reference_context()
        root = reference_results_root(results_root, context["source_dir"])
        staging = Path(root).resolve() / "constants" if root is not None else None
        try:
            for path, argument in bound:
                where = f"argument `{path}` of experiment {self.id}"
                _refuse_unanchored(argument.used, root, context["subject"], where, getattr(self, "_source_file", None))
                read = argument_value(argument, where, results_root=root, **context)
                argument.used, argument.value = None, _held_value(read, argument, where, staging)
            yield self
        finally:
            for (_, argument), (value, ref) in zip(bound, declared, strict=True):
                argument.value, argument.used = value, ref

    def _referenced(self, where: str) -> list[str]:
        """The distinct names this experiment's references give for *where* (``cohort``, ``analysis``), in declaration order."""
        return list(dict.fromkeys(str(name) for ref in self.declared_references() if (name := getattr(ref, where, None))))

    def referenced_cohorts(self) -> list[str]:
        """The cohorts a reference of this experiment names (:meth:`declared_references`), whichever of their members it reads: the ones a kit has to carry."""
        return self._referenced("cohort")

    def per_subject_cohorts(self) -> list[str]:
        """The cohorts a reference of this experiment reads the running subject's own member of (:func:`tvbo.data.cohort.follows_run`), in declaration order. A run's subject has to belong to all of them, so they narrow the fan-out; a reference pinned to named members reads those whichever subject runs and narrows nothing."""
        return list(dict.fromkeys(str(ref.cohort) for ref in self.declared_references() if _cohort.follows_run(ref)))

    def referenced_analyses(self) -> list[str]:
        """The analyses whose containers a reference of this experiment reads, so a run needs them under its results directory."""
        return self._referenced("analysis")

    def _resolve_stimulus_datarefs(self, results_root=None):
        """Resolve each sourced data-driven stimulus's recording, keyed by event name, for the run.

        A stimulus event whose ``data`` parameter carries a ``used:`` DataRef plays another run's recorded output instead of a file (``dataLocation``). The reference is resolved here, on the Python side where ``results_root`` and the active subject are known, so a per-subject run plays its own subject's recording, and handed to the generated run as ``stimulus_data`` rather than inlined into the code, which is what lets one rendered script serve every subject.

        A stimulus that declares no ``channel`` plays the recording's columns at the nodes themselves, so they are laid out on the network's nodes by name (:func:`tvbo.data.dataref.on_node_order`); a declared ``channel`` picks columns by their stored position, which the recording then keeps.

        The recording is laid out ``(trial, sample, channel)``: size-one axes are dropped and the remaining ones kept in the order the source stored them, a leading trial axis first when there are three. A one- or two-axis recording is a single trial. Returns ``None`` when no stimulus sources its samples.
        """
        from tvbo.data import dataref as _dref

        out: dict = {}
        for name, ev in keyed_items(getattr(self, "events", None), "events"):
            params = dict(ev.parameters) if getattr(ev, "parameters", None) else {}
            ref = getattr(params.get("data"), "used", None)
            if ref is None:
                continue
            context = self._reference_context()
            if "channel" in params:
                context["node_order"] = None
            da = _dref.resolve_dataref(ref, results_root=results_root, **context)
            arr = np.asarray(da.values, dtype=float)
            arr = arr.reshape([n for n in arr.shape if n != 1])
            if arr.ndim > 3:
                raise ValueError(
                    f"stimulus {name!r}: its `data` reference resolves to an array of shape {da.shape} with "
                    f"{arr.ndim} non-trivial axes; a recording to play is (trial, sample, channel) at most. Slice it "
                    f"with the reference's `sel:`."
                )
            arr = arr.reshape((1,) * (3 - arr.ndim) + arr.shape) if arr.ndim < 3 else arr
            n_seeds = self._random_seed_axis_length()
            if n_seeds is not None and n_seeds > arr.shape[0] > 1:
                raise ValueError(
                    f"stimulus {name!r}: the random-seed axis has {n_seeds} members but the recording holds "
                    f"{arr.shape[0]} trials, and seed i plays trial i. Record at least as many trials as seeds."
                )
            out[str(getattr(ev, "name", None) or name)] = arr
        return out or None

    def _random_seed_axis_length(self):
        """Number of seeds an exploration's ``execution.random_seed`` axis declares, or ``None`` without one."""
        for expl in as_list(getattr(self, "explorations", None)):
            for key, axis in keyed_items(getattr(expl, "space", None), "space"):
                if str(getattr(axis, "parameter", None) or key) != "execution.random_seed":
                    continue
                values = getattr(axis, "explored_values", None)
                if values:
                    return len(list(values))
                dom = getattr(axis, "domain", None)
                if dom is not None and getattr(dom, "n", None):
                    return int(dom.n)
        return None

    def _resolve_builder_datarefs(self, results_root=None):
        """Resolve the ``used:`` DataRefs of the exploration axes to arrays, keyed for the run.

        An axis's ``values`` and an ``ExplorationAxis.builder`` argument may source a labelled array from another experiment with ``used:``, such as a fit's per-node vectors to sweep or the operating-point Lyapunov vector a control-mask builder needs. Each is resolved here, on the Python side where ``results_root`` and the network are available, through the one shared ``DataRef`` path (:mod:`tvbo.data.dataref`), and handed to the generated run as ``builder_data={'<axis>': points, '<axis>::<arg>': array}`` (looked up at runtime by ``_bdv``), so the array is never inlined into the emitted code. An axis's ``values`` give its points along their leading axis (:func:`_axis_points`). Returns ``None`` when no axis sources a value.
        """
        values, arguments = _axis_references(getattr(self, "explorations", None))
        out = {key: np.asarray(self._resolve_ref(ref, results_root).values) for key, ref in arguments}
        out |= {key: _axis_points(key, self._resolve_axis_values(ref, results_root)) for key, ref in values}
        return out or None

    def _loss_references(self) -> list[tuple[str, Any]]:
        """``(argument name, DataRef)`` for every optimization loss argument that sources its array with ``used:``, in declaration order."""
        return [
            (str(name), arg.used)
            for _, optimization in keyed_items(getattr(self, "optimizations", None), "optimizations")
            for name, arg in keyed_items(getattr(getattr(optimization, "loss", None), "arguments", None), "arguments")
            if getattr(arg, "used", None) is not None
        ]

    def _resolve_loss_datarefs(self, results_root=None, taken=()):
        """Resolve each optimization loss argument's ``used:`` DataRef to an array keyed by the argument's name, the runtime input the generated loss reads from its kwargs; ``None`` when no loss sources one.

        Each of these would hand a loss the wrong array, so each is refused: a local reference (one of this experiment's own outputs, which the loss reads as ``value: observations.<name>``), an argument name that two different references share, and a name in *taken*, the inputs the run passes under their own names.
        """
        from tvbo.data.dataref import is_local_ref

        refs: dict = {}
        for name, ref in self._loss_references():
            if is_local_ref(ref):
                raise ValueError(
                    f"loss argument {name!r} reads one of this experiment's own outputs through `used:`; declare it as `value: observations.<name>`."
                )
            if name in taken:
                raise ValueError(
                    f"loss argument {name!r} has the name of an input the run passes itself; give the argument another name."
                )
            if refs.setdefault(name, ref) != ref:
                raise ValueError(f"loss argument {name!r} reads two different references; give each its own name.")
        return {name: np.asarray(self._resolve_ref(ref, results_root).values) for name, ref in refs.items()} or None

    def _resolve_ref(self, ref, results_root=None):
        """Resolve one ``used:`` DataRef to its labelled array, laid out on the model's nodes by name (:meth:`_reference_context`)."""
        from tvbo.data import dataref as _dref

        return _dref.resolve_dataref(ref, results_root=results_root, **self._reference_context())

    def _resolve_axis_values(self, ref, results_root=None):
        """Resolve the ``values`` reference of an exploration axis to its labelled array, each point's nodes laid out on the model's by name (:func:`tvbo.data.dataref.on_node_order`).

        The leading axis gives the points (:func:`_axis_points`), so an array with no other axis keeps its stored order, also where its points are named like nodes, unless the reference asks for ``by_label``: a zipped axis pairs its points with these by position.
        """
        from tvbo.data import dataref as _dref

        da = _dref.resolve_dataref(ref, results_root=results_root, reconcile=False, **self._reference_context())
        mode = _dref.reconcile_mode(ref)
        if mode is None and da.ndim < 2:
            return da
        return _dref.on_node_order(da, mode, self._node_order, _dref.reference_text(ref))

    def run(self, format=None, initial_conditions=None, results_root=None, rendered_code=None, **kwargs):
        """Configure, build, and run the experiment on a backend.

        Dispatches on `format` to the corresponding backend (`tvb`, `tvboptim`, `jax`/`autodiff`, `cuda`, `python`, or `pde`), executes the simulation, and wraps the output in an [`ExperimentResult`](../data/types.qmd).

        Args:
            format: Backend identifier selecting how to run the experiment. When omitted, it is resolved from the experiment's declared ``execution.backend`` (e.g. a spiking model that sets ``brian2``), falling back to ``tvboptim``.
            initial_conditions: Optional history to seed the simulation (used by the JAX backend); defaults to conditions collected from the experiment.
            results_root: Directory under which sibling experiments' saved results are searched when this experiment's `initial_state.method == from_experiment` (see `_resolve_from_experiment_seed`). Defaults to the current directory; the CLI passes the run's output-directory parent.
            rendered_code: Optional pre-rendered backend script executed instead of generating code at run time (forwarded to `execute`). All orchestration around it — subject/dataset resolution, seeds, network observations, saving — is unchanged, so a frozen script and the from-spec render produce byte-identical results. `None` (default) keeps the render-at-runtime behaviour.
            **kwargs: Backend-specific run options. `enable_x64`, where given, decides whether the run computes in 64 bits in place of `execution.precision`. A `duration` value is applied to the integration settings before running, `active_subject` and `active_session` name the subject the run is of and the session of that subject (`_activate_subject`), and other keys (e.g. `benchmark`, `mode`) are passed through to the backend runner.

        The run computes at the declared `execution.precision` whatever 64-bit setting JAX has where it is called, a caller's `enable_x64` context included, and leaves JAX's process-wide setting and the calling thread's own as it found them (`tvbo.utils.jax_precision.computing_at`), so what the process computes after a float32 run is not computed in float32.

        Returns:
            An `ExperimentResult` holding the integrated time series and any observations, with `source` set to this experiment.

        Raises:
            StudyRunError: The experiment declares a package this environment lacks or holds at a version it excludes; a run inside one that checked its own packages already, a study's or a sweep's, asks for none (:func:`tvbo.run.study.declared_checked`).

        Everything the backend needs but the spec does not carry inline is resolved just before the call: network-sourced observations such as an empirical FC target, this subject's dataset-sourced targets reconciled to the model's node labels, parameters sourced from another experiment's operating point (injected as `seed_params`), exploration-builder arguments sourced from another experiment (injected as `builder_data`), and, against *results_root*, the network's ``used:`` references and the arguments bound to another run's or an analysis's output, which the rendered code carries as literals (`references_bound`). Each is set only when present, so an experiment declaring none is unaffected.

        """
        from tvbo.adapters.base import require_observations
        from tvbo.run.study import declared_checked
        from tvbo.utils.jax_precision import computing_at

        x64 = kwargs.pop("enable_x64", None)
        self._activate_subject(kwargs)
        with (
            declared_checked(self),
            computing_at(self._declares_x64() if x64 is None else bool(x64)),
            self.references_bound(results_root, arguments=rendered_code is None),
        ):
            result = self._run_backend(format, initial_conditions, results_root, rendered_code, **kwargs)
            require_observations(self, result, self._backend(format))
        return result

    def _backend(self, format=None) -> str:
        """The backend a run uses (`tvbo.run.backends.effective_backend`), an alias under its canonical name."""
        from tvbo.run.backends import backend_name, effective_backend

        return backend_name(effective_backend(self, format))

    def _declares_x64(self) -> bool:
        """Whether a run computes in 64 bits: its ``execution.precision`` is ``float64`` or unset, the schema's default."""
        return str(getattr(self.execution, "precision", None) or "float64") == "float64"

    def _activate_subject(self, kwargs: dict) -> None:
        """Take the subject a run is of and the session of that subject out of its *kwargs*, so that every reference the run reads follows them and no backend runner receives either.

        The subject is ``active_subject``, which the per-subject fan-out sets, else the dataset's own. The session is ``active_session`` as a result's file name spells it (:func:`tvbo.data.dataref.session_label`), so the name a run writes is the one a later run of the same session looks for.

        Raises:
            ValueError: A session is given and no subject.
        """
        from tvbo.data.dataref import session_label

        active_subject = kwargs.pop("active_subject", None)
        if active_subject is None:
            active_subject = getattr(getattr(self, "dataset", None), "active_subject", None)
        self._active_subject = str(active_subject) if active_subject is not None else None
        self._active_session = session_label(kwargs.pop("active_session", None))
        if self._active_session is not None and self._active_subject is None:
            raise ValueError(
                f"experiment {self.id} is run with the session {self._active_session!r} and no subject; a session is one of a subject's, so name the subject too (`tvbo run --subject <id> --session <label>`)."
            )

    def _run_backend(self, format, initial_conditions, results_root, rendered_code, **kwargs):
        """The run on backend *format* that :meth:`run` documents, before its result is checked against the declared observations."""
        from tvbo.data.types import ExperimentResult, SimulationResult, TimeSeries, tvb_monitor_results, tvb_observation_name
        from tvbo.run.graph import GraphRunner as _Network

        # The switch the CLI uses, so ``exp.run(...)`` and ``tvbo run`` log identically; a no-op once the embedding application has configured logging itself.
        ensure_configured()

        if "duration" in kwargs:
            self.integration.duration = kwargs.pop("duration")

        if self._active_subject is None and self.dataset_on_device():
            self._refuse_per_subject_reads_on_device(results_root)

        self.configure()
        Bunch()

        # The experiment's own ``execution.backend`` selects the engine when the caller passed none (a spiking network declares ``brian2``).
        format = self._backend(format)

        # Checked here as well as at render, for the run paths that never render through the export registry (python, pyrates, gillespie).
        from tvbo import export as _export
        from tvbo.multiscale import lower
        from tvbo.run.backends import refuse_unoffered_method
        from tvbo.run.cells import refuse_unexpanded_run_cells

        lower(self)
        _export.refuse_unlowered_parameter_starts(self, format)
        _export.refuse_undeclared_events(self, format)
        _export.refuse_unapplied_model_events(self, format)
        _export.refuse_unhonoured_timing(self, format)
        _export.refuse_undrawn_noise(self, format)
        refuse_unoffered_method(self, format, kwargs.get("solver"))
        refuse_unexpanded_run_cells(self)
        _export.refuse_code_in_record(self, format)

        if format.lower() == "tvb":
            declared = [str(name) for name, _ in keyed_items(self.explorations, "explorations")]
            if declared:
                raise ValueError(
                    f"Backend 'tvb' runs no exploration in-process, and {self.label!r} declares {', '.join(declared)}. Emit a workflow kit (`tvbo workflow snakemake|nextflow|slurm --backend tvb`), whose tasks run each cell as a TVB run of its own, or run the sweep on a backend that runs explorations (tvboptim)."
                )
            from tvbo.adapters.base import BaseAdapter
            from tvbo.run.timing import RunTiming

            host = self._host_observations()  # read before the run, so a missing subject is refused before it
            timing = RunTiming.declared(self)

            def build():
                return self.execute(rendered_code=rendered_code)

            def integrate(simulator):
                """Run *simulator* over the declared window: the simulator, the step it opened at, and what its monitors recorded. TVB stamps step k at k * dt, and `execute`'s one configure on a history of H rows counted H - 1 steps before the first."""
                return simulator, simulator.current_step, simulator.run(**kwargs)

            # A timed evaluation integrates a simulator built anew from the same script, off the clock, so every evaluation covers the declared window from the declared opening.
            simulator_, start_step, simres = (
                integrate(build())
                if timing is None
                else timing.run("integration", integrate, setup=build, read=lambda run: run[2])
            )
            settle = float(BaseAdapter.declared_integration(self.integration, "transient_time"))
            monitors = tvb_monitor_results(simulator_, simres, settle, start_step)

            observations = {}
            sim_result = None
            declared = {name for name, _ in keyed_items(self.observations, "observations")}
            for m, recorded in monitors:
                name = tvb_observation_name(m)
                if type(m).__name__ == "Raw":
                    sim_result = recorded
                    # The raw trajectory is the integration series, and it is also an observation whenever the experiment asked for one. Recorded only under `.data`, a declared raw observation is missing from `observations` entirely, so a caller asking each backend by name whether it emitted what was declared is told this one did not — while the template's own default `Raw()`, which no experiment asked for, stays out of `observations`.
                    if name not in declared:
                        continue
                observations[name] = recorded
            observations.update(host)

            if sim_result is None:
                # No Raw monitor: a copy of the first one recorded stands as the integration series.
                sim_result = copy.copy(monitors[0][1])

            # A Bunch so tvb results carry dot-access (result.observations.BOLD_TVB) like the jax/tvboptim backends; assigned after construction, which bypasses SimulationResult's own normalization.
            sim_result.observations = Bunch(observations)
            return ExperimentResult(
                integration=sim_result,
                source=self,
                name=self.label,
                **({} if timing is None else {"timing": timing.record()}),
            )

        elif format.lower() in ["tvboptim", "tvb-optim"]:
            # Heterogeneous networks (different dynamics per node) run in process through the tvboptim HeterogeneousNetwork engine rather than the homogeneous codegen path below.
            from tvbo.adapters.tvboptim import (
                handed_network,
                is_heterogeneous,
                run_heterogeneous_tvboptim,
                solver_weights,
            )

            if is_heterogeneous(self):
                # The in-process HeterogeneousNetwork engine integrates from the network's own defaults and does not yet apply the cross-experiment seeds resolved from ``results_root``, so a declared seed refuses loudly rather than returning a default-seeded (wrong) result.
                _declared = [
                    label
                    for label, seed in (
                        ("initial_state.from_experiment", self._resolve_from_experiment_seed(results_root)),
                        ("sourced Parameter (used:/measure:)", self._resolve_from_experiment_params(results_root)),
                        ("initial_state.source_point='branch'", self._resolve_from_experiment_branch(results_root)),
                        ("ExplorationAxis values or builder used:", self._resolve_builder_datarefs(results_root)),
                        ("stimulus data used:", self._resolve_stimulus_datarefs(results_root)),
                        ("optimization loss used:", self._loss_references() or None),
                    )
                    if seed is not None
                ]
                if _declared:
                    raise NotImplementedError(
                        "Heterogeneous tvboptim runs do not yet apply cross-experiment "
                        "seeds, but this experiment declares: "
                        + ", ".join(_declared)
                        + ". Run the homogeneous tvboptim path, or remove the seed until "
                        "the HeterogeneousNetwork engine supports it."
                    )
                if getattr(self.execution, "timing", None) is not None:
                    raise NotImplementedError(
                        "`execution.timing` is declared on a network of different dynamics per node, which tvboptim integrates in process through its HeterogeneousNetwork engine, and that path times nothing. Time a network of one dynamics, or remove `execution.timing`."
                    )
                return run_heterogeneous_tvboptim(self, **kwargs)

            import time

            benchmark = kwargs.pop("benchmark", False)
            timings = Bunch() if benchmark else None

            # Get the namespace (reuse execute to avoid code duplication)
            if benchmark:
                t0 = time.perf_counter()
            ns = self.execute("tvboptim", rendered_code=rendered_code)
            if benchmark:
                timings.code_generation = time.perf_counter() - t0

            # Mode defaults to 'all' - run complete workflow
            mode = kwargs.pop("mode", "all")

            node_labels = self.network.node_labels or None  # the xarray 'node' coord

            # One delayed coupling is enough to need the matrix, however many there are.
            any_delayed = any(getattr(coup, "delayed", False) for coup in network_couplings(self.network).values())
            delay_matrix = self.network_delays() if any_delayed else None

            net_obs = self.bound_observations()
            if not getattr(self, "_active_subject", None) and self.dataset_on_device():
                # On-device cohort: stack the whole cohort into a leading subject axis (B, ...) so the generated vmap driver maps one lane per subject, instead of one workflow job per subject.
                _batched, _subj_ids = self.resolve_dataset_observations_batched()
                net_obs.update(_batched)
                self._cohort_subject_ids = _subj_ids
            if net_obs:
                kwargs.setdefault("network_observations", net_obs)

            # Resolve InitialState.from_experiment -> the operating point another experiment already reached, loaded from its saved run and handed to the generated code as seed_dynamics. No-op unless method == from_experiment.
            _seed = self._resolve_from_experiment_seed(results_root)
            if _seed is not None:
                kwargs.setdefault("seed_dynamics", _seed)

            _pseed = self._resolve_from_experiment_params(results_root)
            if _pseed is not None:
                kwargs.setdefault("seed_params", _pseed)

            # source_point='branch': the source run's WHOLE branch is a per-cell seed (axis values + settled state per point), handed over as branch_seed so an independent exploration can restart an analysis at every branch point.
            _branch = self._resolve_from_experiment_branch(results_root)
            if _branch is not None:
                kwargs.setdefault("branch_seed", _branch)

            _bdata = self._resolve_builder_datarefs(results_root)
            if _bdata is not None:
                kwargs.setdefault("builder_data", _bdata)

            _sdata = self._resolve_stimulus_datarefs(results_root)
            if _sdata is not None:
                kwargs.setdefault("stimulus_data", _sdata)

            _ndata = self.network.sourced_transform_data("weight")
            if _ndata:
                kwargs.setdefault("network_data", _ndata)

            _lanes = self.network_realisations()
            if _lanes is not None:
                kwargs.setdefault("network_realisations", _lanes)

            kwargs = {**handed_network(ns, self.network), **kwargs}
            if mode in ("optimization", "all"):
                _named = (
                    p.name for p in inspect.signature(ns.run_experiment).parameters.values() if p.kind is not p.VAR_KEYWORD
                )
                kwargs.update(self._resolve_loss_datarefs(results_root, taken={*_named, *kwargs}) or {})

            # Run the experiment with optional per-step timing
            if benchmark:
                # Run with detailed timing
                t0 = time.perf_counter()
                results = ns.run_experiment(
                    weights=solver_weights(self.network),
                    distances=self.network.distances,
                    delays=delay_matrix,
                    region_labels=node_labels,
                    mode=mode,
                    **kwargs,
                )
                # Wait for JAX async dispatch to complete
                jax.block_until_ready(results.result.data if hasattr(results, "result") else results)
                timings.total = time.perf_counter() - t0

                # Add timings to results and wrap in ExperimentResult
                results.timings = timings
                return ExperimentResult(results, experiment_name=self.label, source=self)
            else:
                raw_results = ns.run_experiment(
                    weights=solver_weights(self.network),
                    distances=self.network.distances,
                    delays=delay_matrix,
                    region_labels=node_labels,
                    mode=mode,
                    **kwargs,
                )
                return ExperimentResult(raw_results, experiment_name=self.label, source=self)

        elif format.lower() in ["autodiff", "jax"]:
            state = self.collect_state(initial_conditions=initial_conditions)
            state = state.convert_dtype(target_dtype=jnp.float64 if jax.config.read("jax_enable_x64") else jnp.float32)

            jax_model, _jax_ns = self.execute(format="jax", _return_namespace=True, rendered_code=rendered_code, **kwargs)
            _run_fn = _jax_ns.get("run_experiment")
            if _run_fn is not None:
                # Template builds ExperimentResult directly (mirrors tvboptim backend).
                result = _run_fn(state)
                result.source = self
                result.name = result.name or self.label
                return result
            # Fallback: IC-finding kernel returns a tuple, not an ExperimentResult.
            ts = jax_model(state)
            return ExperimentResult.from_timeseries(ts, source=self, name=self.label)

        elif format.lower() == "cuda":
            from tvbo.codegen.cuda import run_cuda

            cuda_result = run_cuda(self, **kwargs)
            if isinstance(cuda_result, TimeSeries):
                return ExperimentResult.from_timeseries(cuda_result, source=self, name=self.label)
            return ExperimentResult(integration=cuda_result, source=self, name=self.label)

        elif format.lower() == "python":
            from tvbo.adapters.base import (
                BaseAdapter,
                declared_node_count,
                on_the_measurement_clock,
                refuse_observations,
                run_seed,
            )

            refuse_observations(self, "python")
            dt = self.integration.step_size
            settle = float(BaseAdapter.declared_integration(self.integration, "transient_time") or 0.0)
            total = settle + kwargs.get("duration", self.integration.duration)
            net = self.network
            # A single explicit node still declares a network, so the graph runner takes it; the count alone decides for every other form.
            declared = net is not None and (declared_node_count(net) > 1 or bool(getattr(net, "nodes", None)))
            if not declared:
                opening = self.dynamics.get_initial_values(seed=run_seed(self))
                ts = self.dynamics.run(format="python", t=_step_grid(total, dt), integration=self.integration, u_0=opening)
            else:
                # normalize_weights=False: weight transforms are declared in the spec; the runner must not mutate the experiment's network in place.
                bnm = _Network(net, normalize_weights=False, dt=dt, time_unit=self._clock())
                bnm.add_local_model(self.dynamics)
                bnm.add_coupling(BaseAdapter(self).get_default_coupling())
                ts = bnm.run(duration=total, dt=dt, integration=self.integration, seed=run_seed(self))
            recorded = ExperimentResult.from_timeseries(ts, source=self, name=self.label).integration
            data, n_settle = on_the_measurement_clock(recorded.data, settle, dt)
            measured = SimulationResult(data=data, n_transient=n_settle, observations=dict(recorded.observations or {}))
            return ExperimentResult(integration=measured, source=self, name=self.label)

        elif format.lower() in ["pde", "pde-fem", "pde-python"]:
            ns = self.execute(format="pde", rendered_code=rendered_code)
            solve = ns.get("solve_pde")
            viz = ns.get("visualize")
            meta = ns.get("meta")

            if solve is None:
                raise RuntimeError("PDE backend did not expose solve_pde.")

            steps = kwargs.get("steps", None)
            out = kwargs.get("out", None)

            # Optional node-based initial condition and source
            u0_override = None
            src = kwargs.get("source", None)

            # Accept explicit u0 or u0_override kwarg
            u0_kw = kwargs.get("u0", None)
            if u0_kw is None:
                u0_kw = kwargs.get("u0_override", None)

            if u0_kw is not None:
                arr = np.asarray(u0_kw, dtype=float).ravel()
                if meta and isinstance(meta, dict):
                    ndofs = int(meta.get("ndofs", arr.size) or arr.size)
                    n_vars = int(meta.get("n_vars", 1))
                    # Either one variable's field, or the whole stacked state.
                    if arr.size not in (ndofs, n_vars * ndofs):
                        raise ValueError(
                            f"u0 length {arr.size} != ndofs {ndofs} (or {n_vars * ndofs} for all {n_vars} variables)"
                        )
                u0_override = arr
            elif initial_conditions is not None:
                # A TimeSeries contributes its final sample across ALL variables (stacked variable-major, like u0).
                if isinstance(initial_conditions, TimeSeries):
                    arr = np.asarray(
                        initial_conditions.data.isel(time=-1).values,
                        dtype=float,
                    ).ravel()
                else:
                    arr = np.asarray(initial_conditions, dtype=float).ravel()
                if meta and isinstance(meta, dict):
                    ndofs = int(meta.get("ndofs", arr.size) or arr.size)
                    n_vars = int(meta.get("n_vars", 1))
                    if arr.size not in (ndofs, n_vars * ndofs):
                        raise ValueError(
                            f"initial_conditions length {arr.size} != ndofs {ndofs} "
                            f"(or {n_vars * ndofs} for all {n_vars} variables)"
                        )
                u0_override = arr

            # Always compute and return a full TimeSeries (save_timeseries=True)
            solve_kwargs = dict(save_timeseries=True, outpath=out)
            if u0_override is not None:
                solve_kwargs["u0_override"] = u0_override
            if src is not None:
                solve_kwargs["source"] = src

            if steps is not None:
                solve_kwargs["steps"] = int(steps)
            u, U = solve(**solve_kwargs)

            if kwargs.get("visualize", False) and viz is not None:
                try:
                    viz(u)
                except Exception:
                    pass

            T = U.shape[0] if U is not None else 1
            t = np.arange(T) * float(meta.get("dt", 1.0))
            n_vars = int(meta.get("n_vars", 1))
            names = list(meta.get("variables") or [str(meta.get("unknown", "u"))])
            data_raw = U if U is not None else np.asarray(u)[np.newaxis, ...]
            data_np = np.asarray(data_raw, dtype=float).reshape(T, n_vars, -1)
            n_region = data_np.shape[-1]

            da = xr.DataArray(
                data=data_np,
                dims=["time", "variable", "node"],
                coords={
                    "time": t,
                    "variable": names[:n_vars],
                    "node": [str(i) for i in range(n_region)],
                },
            )
            sim = SimulationResult(data=da)
            return ExperimentResult(
                integration=sim,
                source=self,
                name=self.label,
            )

        elif format.lower() == "pyrates":
            return self._run_pyrates(**kwargs)

        elif format.lower() in ["networkdynamics", "nd", "networkdynamics.jl"]:
            return self._run_networkdynamics(**kwargs)

        elif format.lower() in ["mtk", "modelingtoolkit", "modelingtoolkit.jl"]:
            return self._run_modelingtoolkit(**kwargs)

        elif format.lower() in [
            "bifurcationkit",
            "bifurcationkit.jl",
            "bifurcation",
            "bifurcation-julia",
        ]:
            return self._run_bifurcation(**kwargs)

        elif format.lower() in [
            "pyrates-bifurcation",
            "pyrates-bif",
            "pycobi",
            "bifurcation-pyrates",
        ]:
            return self._run_pyrates_bifurcation(**kwargs)

        elif format.lower() in [
            "numcont",
            "auto",
            "auto-07p",
            "auto07p",
            "bifurcation-auto7p",
            "bifurcation-numcont",
        ]:
            return self._run_numcont(**kwargs)

        elif format.lower() in [
            "julia",
            "diffeq",
            "differentialequations",
            "differentialequations.jl",
        ]:
            return self._run_julia(**kwargs)

        elif format.lower() in ["neuroml", "nml", "lems"]:
            from tvbo.adapters.neuroml import NeuroMLAdapter

            return NeuroMLAdapter(self).run(**kwargs)

        elif format.lower() in ["brian2", "brian"]:
            from tvbo.adapters.brian2 import Brian2Adapter

            return Brian2Adapter(self).run(**kwargs)

        elif format.lower() in ["gillespie", "ssa"]:
            from tvbo.adapters.gillespie import GillespieAdapter

            return GillespieAdapter(self).run(**kwargs)

        else:
            raise ValueError(
                f"Format {format} not supported. Valid formats: tvb, jax, python, pyrates, "
                "networkdynamics, mtk, modelingtoolkit, bifurcationkit.jl, "
                "pyrates-bifurcation, julia, neuroml, nml, lems, brian2"
            )

    def _run_pyrates(
        self,
        solver: str | None = None,
        inputs: dict | None = None,
        outputs: list[str] | None = None,
        matrix_edge_threshold: int = 100,
        **kwargs,
    ) -> ExperimentResult:
        """Run simulation using PyRates backend.

        Parameters
        ----------
        solver : str, optional
            ODE solver: "euler", "heun", "scipy". Defaults to mapped integration.method.
        inputs : dict, optional
            External inputs as {node/op/var: array} or will be auto-generated.
        outputs : list[str], optional
            Variables to monitor. If None, monitors all state variables.
        matrix_edge_threshold : int, optional
            For networks with N > threshold nodes, use add_edges_from_matrix instead of YAML edges for efficiency. Default is 100. **kwargs Additional kwargs passed to circuit.run().

        Returns:
        -------
        ExperimentResult
        """
        from tvbo.adapters.pyrates import PyRatesAdapter

        adapter = PyRatesAdapter(self)
        return adapter.run(
            solver=solver,
            inputs=inputs,
            outputs=outputs,
            matrix_edge_threshold=matrix_edge_threshold,
            **kwargs,
        )

    def _run_networkdynamics(self, **kwargs) -> ExperimentResult:
        """Run simulation using NetworkDynamics.jl via pyjulia."""
        from tvbo.adapters.networkdynamics import NetworkDynamicsAdapter

        adapter = NetworkDynamicsAdapter(self)
        return adapter.run(**kwargs)

    def _run_modelingtoolkit(self, **kwargs) -> ExperimentResult:
        """Run simulation using pure ModelingToolkit.jl via pyjulia."""
        from tvbo.adapters.modelingtoolkit import ModelingToolkitAdapter

        adapter = ModelingToolkitAdapter(self)
        return adapter.run(**kwargs)

    def _run_bifurcation(self, **kwargs) -> ExperimentResult:
        """Run bifurcation analysis via BifurcationKit.jl."""
        from tvbo.adapters.bifurcationkit import BifurcationKitAdapter
        from tvbo.data.types import ExperimentResult

        exploration_kwargs = kwargs.pop("exploration_kwargs", {})
        adapter = BifurcationKitAdapter(self)
        bif_result = adapter.run(**kwargs)
        return ExperimentResult(
            continuations=self._wrap_bifurcation_result(bif_result),
            explorations=self._run_python_explorations(**exploration_kwargs),
            source=self,
            name=self.label,
        )

    def _run_pyrates_bifurcation(self, **kwargs) -> ExperimentResult:
        """Run bifurcation analysis via PyRates/PyCoBi (AUTO-07p)."""
        from tvbo.adapters.pyrates_bifurcation import PyRatesBifurcationAdapter
        from tvbo.data.types import ExperimentResult

        exploration_kwargs = kwargs.pop("exploration_kwargs", {})
        adapter = PyRatesBifurcationAdapter(self)
        bif_result = adapter.run(**kwargs)
        return ExperimentResult(
            continuations=self._wrap_bifurcation_result(bif_result),
            explorations=self._run_python_explorations(**exploration_kwargs),
            source=self,
            name=self.label,
        )

    def _run_numcont(self, **kwargs) -> ExperimentResult:
        """Run bifurcation analysis via the in-tree AUTO-07p (numcont) adapter."""
        from tvbo.adapters.numcont import NumContAdapter
        from tvbo.data.types import ExperimentResult

        exploration_kwargs = kwargs.pop("exploration_kwargs", {})
        adapter = NumContAdapter(self)
        bif_result = adapter.run(**kwargs)
        return ExperimentResult(
            continuations=self._wrap_bifurcation_result(bif_result),
            explorations=self._run_python_explorations(**exploration_kwargs),
            source=self,
            name=self.label,
        )

    def _run_python_explorations(self, **kwargs):
        """Run declared time-series explorations directly from the dynamics object."""
        from tvbo.data.types import ExplorationResult

        explorations = getattr(self, "explorations", None) or {}
        if not explorations:
            return {}

        from itertools import product

        results = {}
        from tvbo.adapters.base import BaseAdapter

        duration = kwargs.get("duration", getattr(self.integration, "duration", 1200))
        dt = kwargs.get("dt", getattr(self.integration, "step_size", 0.1))
        settle = float(BaseAdapter.declared_integration(self.integration, "transient_time") or 0.0)

        for name, exploration in explorations.items():
            axes = as_list(getattr(exploration, "space", None))
            axis_values = []
            axis_info = []
            for axis in axes:
                parameter = str(axis.parameter)
                values = list(getattr(axis, "explored_values", None) or [])
                if not values:
                    # Fall back to the axis domain (lo/hi + n or step) so a domain-based sweep works here too, not only explicit lists.
                    dom = getattr(axis, "domain", None)
                    lo = getattr(dom, "lo", None) if dom is not None else None
                    hi = getattr(dom, "hi", None) if dom is not None else None
                    if lo is not None and hi is not None:
                        lo, hi = float(lo), float(hi)
                        n = int(getattr(dom, "n", 0) or 0)
                        step = getattr(dom, "step", None)
                        if n >= 1:
                            # n==1 -> linspace(lo, hi, 1) == [lo] (a single-point axis), not the 11-point default below.
                            values = [float(v) for v in jnp.linspace(lo, hi, n)]
                        elif step:
                            values = [float(v) for v in jnp.arange(lo, hi + float(step) / 2, float(step))]
                        else:
                            values = [float(v) for v in jnp.linspace(lo, hi, 11)]
                if not values:
                    raise ValueError(f"Exploration {name!r} axis {parameter!r} needs explored_values or a domain (lo/hi)")
                axis_values.append(values)
                # Harmonized axis shape shared by every backend: Bunch(name, explored_values, n) — the coordinate source for ExplorationResult.as_grid().
                axis_info.append(Bunch(name=parameter, explored_values=jnp.asarray(values), n=len(values)))

            obs = getattr(exploration, "observable", None)
            output_name = getattr(obs, "output", None) or getattr(obs, "function", None) or getattr(obs, "name", None)
            output_names = [str(output_name)] if output_name else [next(iter(self.dynamics.state_variables))]
            state_names = list(self.dynamics.state_variables)
            output_indices = [state_names.index(var) for var in output_names]

            dyn = self.dynamics.copy()
            data = []
            for values in product(*axis_values):
                for axis, value in zip(axes, values, strict=True):
                    parameter = str(axis.parameter)
                    parameter_name = parameter.split(".")[-1]
                    dyn.parameters[parameter_name].value = float(value)
                ts = dyn.run(format="python", t=_step_grid(settle + duration, dt), integration=self.integration)
                measured = np.asarray(ts.time) > settle + dt / 2  # the measured window, as every backend records it
                data.append(ts.data[measured][:, output_indices, 0, 0])

            results[str(name)] = ExplorationResult(
                name=str(name),
                axes=axis_info,
                results=np.asarray(data),
                observable=", ".join(output_names),
                dt=dt,
                output_names=output_names,
            )

        return results

    def _wrap_bifurcation_result(self, bif_result):
        """Map adapter return (single result or dict) to named continuations dict."""
        if isinstance(bif_result, dict):
            return bif_result
        conts = getattr(self, "continuations", None) or {}
        name = next(iter(conts.keys())) if conts else "default"
        return {name: bif_result}

    def _run_julia(self, **kwargs) -> ExperimentResult:
        """Run simulation using DifferentialEquations.jl via juliacall."""
        from tvbo.adapters.diffeq import DiffEqAdapter

        adapter = DiffEqAdapter(self)
        return adapter.run(**kwargs)

    def plot(self, layout=None, panels=None, run_kwargs=None, auto=True, **kwargs):
        """Plot experiment outputs directly or compose multi-panel layouts.

        By default (``auto=True``), this runs the experiment once, infers task-aware panels, and renders a flexible subplot_mosaic layout.
        """
        from tvbo.plot.experiment_layout import plot_experiment_layout

        fig = kwargs.pop("fig", None)
        axes = kwargs.pop("axes", None)
        if auto or layout is not None or panels is not None or fig is not None or axes is not None:
            return plot_experiment_layout(
                self,
                layout=layout,
                panels=panels,
                figsize=kwargs.pop("figsize", None),
                subplot_kwargs=kwargs.pop("subplot_kwargs", None),
                run_kwargs=run_kwargs,
                fig=fig,
                axes=axes,
            )

        result = self.run(**(run_kwargs or {}))
        return result.plot(**kwargs)

    def get_experiment_file_prefix(self):
        """Build a BIDS-style filename prefix for this experiment.

        Returns:
            A string of the form `ses-<id>_desc-<label>`, where the description is the dynamics label, else its name, else `"simulation"`, each value reduced to its alphanumeric characters as a BIDS entity value must be (`tvbo.adapters.bids.entity_value`).
        """
        from tvbo.adapters.bids import entity_value

        desc = self.dynamics.label or self.dynamics.name or "simulation"
        return f"ses-{entity_value(self.id)}_desc-{entity_value(desc)}"

    def freeze_yaml(self, out_dir, network_stem="network"):
        """Render a self-contained spec YAML with the connectome frozen alongside.

        When the experiment has a resolved multi-node network, its matrices are written as an HDF5 companion (``<network_stem>.h5`` + ``.yaml`` sidecar) in *out_dir* and the returned YAML references them via ``network.data_file`` (inline coupling / transforms / parameters preserved). This makes the spec reproducible on reload without the original data sources — the same mechanism the workflow emitter uses. Without such a network the plain metadata YAML already round-trips and is returned unchanged.

        On a network realised per trial (``realisation: trial``) the companion holds trial 0's realisation, the network that trial integrates, and its sidecar records it as ``realised_trial``: trial 0 of the experiment's largest ``n_trials`` ensemble. Trial 0 is the same network in every ensemble, since a trial's seeds depend on the declared ones and the trial alone.
        """
        from pathlib import Path as _Path

        import numpy as _np

        net = getattr(self, "network", None)

        def _wider_than_one_node() -> bool:
            """Whether the weight matrix spans more than one node — read only when the declared node count has not already answered, so a lazy companion stays unread."""
            weight = net.matrix("weight")
            return weight is not None and int(_np.prod(weight.shape)) > 1

        has_matrices = net is not None and ((getattr(net, "number_of_nodes", None) or 0) > 1 or _wider_than_one_node())
        if not has_matrices:
            return self.to_yaml()

        out_dir = _Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        self.bake_real_node_labels()
        sidecar = out_dir / f"{network_stem}.yaml"
        if realised_per_trial(net):
            net.realised_trial = _dm().TrialRealisation(trial=0, n_trials=self._largest_n_trials())
        try:
            net.save(sidecar, binary_format="h5")
        finally:
            net.realised_trial = None  # the sidecar records which draw it holds; the recipe does not
        # The network sidecar goes through a different serializer; strip the same private runtime keys so the frozen connectome round-trips on reload.
        sidecar.write_text(_strip_private_yaml_keys(sidecar.read_text()), encoding="utf-8")

        ref = net.as_data_file_reference(f"{network_stem}.h5")

        original = self.network
        self.network = ref
        try:
            return self.to_yaml()
        finally:
            self.network = original

    def get_result_stem(self):
        """BIDS result basename (no extension), generated with pybids ``build_path``.

        Returns e.g. ``exp-<id>_model-<name>_result`` — the shared stem for this experiment's ``<stem>.h5`` data file and ``<stem>.yaml`` provenance sidecar, identical whether written by a local run or the HPC gather pass. The naming is driven by ``tvbo.adapters.bids.RESULT_PATTERNS`` (a pybids rule string), so it stays BIDS-compliant and customizable in one place.
        """
        from tvbo.adapters.bids import build_result_path

        path = build_result_path(self, extension=".h5")
        return os.path.splitext(path)[0] if path else "result"

    def get_network_stem(self):
        """BIDS basename for the frozen connectome companion beside a result.

        The result's own stem with ``_network`` in place of ``_result``: one suffix, which is all BIDS allows. The companion was previously ``<stem>_result_network``, two suffixes and no legal reading.
        """
        return f"{self.get_result_stem().rsplit('_', 1)[0]}_network"

    def _largest_n_trials(self) -> int:
        """The largest ``n_trials`` any exploration of this experiment runs, 1 when none runs more than one trial."""
        return max(
            (int(getattr(e, "n_trials", None) or 1) for _, e in keyed_items(self.explorations, "explorations")), default=1
        )

    def network_realisations(self) -> dict[str, np.ndarray | None] | None:
        """The weights and tract lengths of this experiment's network as realised for each trial of its largest ``n_trials`` ensemble (:meth:`tvbo.classes.network.Network.trial_realisations`), which the run hands the generated module as ``network_realisations``; None when the network is built once per run or no exploration runs more than one trial. A network that keeps a random subset of its source's nodes draws it from ``execution.random_seed`` in every realisation, as its build did."""
        n_trials = self._largest_n_trials()
        if not realised_per_trial(self.network) or n_trials < 2:
            return None
        with drawing_from(_stated_seed(self.execution)):
            return self.network.trial_realisations(n_trials)

    def _delay_step(self) -> float | None:
        """This experiment's integration step, which a transform on the network's ``delay`` may name as ``dt`` (`Network.calculate_delays`), or ``None`` without an integration."""
        step = getattr(getattr(self, "integration", None), "step_size", None)
        return None if step is None else float(step)

    def _clock(self) -> str:
        """The time unit this experiment integrates in: the integration's, else the experiment's, else ms (`time_unit_of`)."""
        return time_unit_of(getattr(self, "integration", None), self)

    def network_delays(self):
        """The delay of every connection as this experiment integrates it: `Network.integrated_delays` with this experiment's integration step and clock.

        The one read behind the delay matrix a run hands its graph, the longest delay the history is sized by and the check that switches delayed logic off, so the three cannot disagree. Every network comes back on the integration's clock, whatever unit its source states.
        """
        return self.network.integrated_delays(self._delay_step(), self._clock())

    def derived_delay_clock_factor(self) -> float:
        """`Network.derived_delay_clock_factor` on this experiment's integration clock: what a backend that divides tract length by conduction speed in its own code scales by."""
        return self.network.derived_delay_clock_factor(self._clock())

    @property
    def max_delay(self) -> float:
        """The longest delay of the current network as this experiment integrates it (`network_delays`); zero for a network with no delays, and for one whose delays read a reference no run has bound yet (`Network.delays_await_binding`)."""
        if self.network is None or self.network.delays_await_binding():
            return 0.0
        try:
            delays = self.network_delays()
        except NoDelays:
            return 0.0
        # Use nanmax to ignore NaN values for non-existent edges
        max_val = np.nanmax(delays)
        return float(max_val) if not np.isnan(max_val) else 0.0

    @property
    def horizon(self, dt: float | None = None) -> int:
        """Number of history steps needed given delays and dt, like the old `horizon` attribute."""
        if dt is None:
            dt = float(self.integration.step_size)
        md = self.max_delay
        return int(round(md / dt)) + 1 if dt > 0 else 1

    @property
    def network_observation_measures(self) -> dict:
        """Map each network-sourced observation to its network measure.

        Resolves the declarative ``source: [network.observations.<measure>]`` (or ``network.edges.<measure>``) pointer once, in Python, so neither the codegen template nor the runtime re-parse the string. Returns e.g. ``{'fc_target': 'BoldCorrelation'}``; empty when no observation is network-sourced.
        """
        out: dict = {}
        for name, obs in keyed_items(self.observations, "observations"):
            src = getattr(obs, "source", None)
            if isinstance(src, (list, tuple)):
                src = src[0] if src else None
            if src is not None and hasattr(src, "name"):
                src = src.name
            s = str(src) if src is not None else ""
            if s.startswith("network.observations.") or s.startswith("network.edges."):
                out[name] = s.split(".")[-1]
        return out

    def _validate_network_observations(self) -> None:
        """Load-time check: every ``network.observations.<measure>`` an observation references must be declared in the network's ``observational_measures``. Cheap (names only, no data load) and turns a runtime ``NameError`` deep in generated JAX into a clear message at experiment-resolution time."""
        measures = self.network_observation_measures
        if not measures or self.network is None:
            return
        declared = set(self.network.observational_measures or [])
        for name, measure in measures.items():
            if declared and measure not in declared:
                raise ValueError(
                    f"Observation '{name}' sources 'network.observations."
                    f"{measure}', but network '{getattr(self.network, 'label', '?')}' "
                    f"declares observational_measures={sorted(declared)}. "
                    f"Add '{measure}' to the network or fix the observation source."
                )

    def _validate_trajectory_observations(self) -> None:
        """Hold each optimization's ``trajectory_observations`` to what can be observed at the saved iterates of a fit.

        They are evaluated at the saved iterates of a single-stage fit, so the experiment has to fit in one stage and the optimization must not refine the front of an exploration, whose seeds each run a fit of their own; and each must name an observation the experiment declares.
        """
        from tvbo.classes.optimization import optimization_stages, seed_name

        optimizations = keyed_items(self.optimizations, "optimizations")
        if not any(getattr(optimization, "trajectory_observations", None) for _, optimization in optimizations):
            return
        n_stages = sum(len(optimization_stages(optimization)) for _, optimization in optimizations)
        fronts = {
            str(name)
            for name, exploration in keyed_items(self.explorations, "explorations")
            if str(getattr(exploration, "strategy", None) or "grid") == "nsga2"
        }
        declared = [str(name) for name, _ in keyed_items(self.observations, "observations")]
        for name, optimization in optimizations:
            observed = [str(o) for o in (getattr(optimization, "trajectory_observations", None) or [])]
            if not observed:
                continue
            seed = seed_name(optimization)
            if seed in fronts or n_stages > 1:
                raise ValueError(
                    f"optimization {name!r}: trajectory_observations {observed!r} are observed at the saved iterates of a single-stage fit; "
                    f"{f'it refines the front of exploration {seed!r}' if seed in fronts else f'the experiment fits in {n_stages} stages'}, so drop them or fit in one stage."
                )
            unknown = [o for o in observed if o not in declared]
            if unknown:
                raise ValueError(
                    f"trajectory_observations names {', '.join(map(repr, unknown))}, which the experiment does not declare; its observations are {', '.join(declared) or 'none'}."
                )

    def _validate_optimization_losses(self) -> None:
        """Hold each optimization's loss to calling a name the generated code defines.

        A loss whose ``callable`` names its ``module`` is imported from it; any other loss calls a Function the experiment declares under ``functions:``. A loss naming neither is refused here, naming the optimization and the missing function, rather than generated into a ``loss_fn`` that raises ``NameError`` on its first evaluation.
        """
        from tvbo.classes.optimization import loss_callee

        declared = {str(name) for name, _ in keyed_items(self.functions, "functions")}
        for name, optimization in keyed_items(self.optimizations, "optimizations"):
            loss = getattr(optimization, "loss", None)
            if not loss:
                continue
            callee, module = loss_callee(loss)
            if module is None and callee not in declared:
                raise ValueError(
                    f"optimization {name!r}: its loss calls {callee!r}, which no `functions:` entry declares and no `callable: {{module: ...}}` imports; declare {callee!r} under `functions:` or name the module on the loss's `callable:`."
                )

    def _validate_fit_controls(self) -> None:
        """Hold each algorithm's wall-time budget to a positive number of seconds, its budget to a caller that does not trace it (`tvbo.classes.optimization.refuse_budget_under_a_trace`), its history interval and stage history to an algorithm that keeps such a history (`refuse_unkept_history`), its tracked quantities to names its history does not keep for itself (`refuse_reserved_tracks`), and each optimization's gradient clip, wall-time budget, history interval and multi-start declaration to what its fit honours (`tvbo.classes.optimization.refuse_unhonoured_fit_controls`)."""
        from tvbo.classes.optimization import (
            refuse_budget_under_a_trace,
            refuse_nonpositive_budget,
            refuse_reserved_tracks,
            refuse_unhonoured_fit_controls,
            refuse_unkept_history,
        )

        explorations = {str(name): exploration for name, exploration in keyed_items(self.explorations, "explorations")}
        algorithms = {str(name): algorithm for name, algorithm in keyed_items(self.algorithms, "algorithms")}
        for name, algorithm in algorithms.items():
            refuse_nonpositive_budget(f"algorithm {name!r}", getattr(algorithm, "wall_time_budget", None))
        refuse_budget_under_a_trace(algorithms, explorations, self.dataset_on_device())
        refuse_unkept_history(algorithms, explorations, self.dataset_on_device())
        refuse_reserved_tracks(algorithms)
        optimizations = keyed_items(self.optimizations, "optimizations")
        for name, optimization in optimizations:
            refuse_unhonoured_fit_controls(str(name), optimization, explorations, algorithms, len(optimizations))

    def resolve_network_observations(self) -> dict:
        """Resolve network-sourced observations to their matrices.

        Pairs :attr:`network_observation_measures` with the data the network carries (:attr:`Network.observations`), yielding ``{obs_name: matrix}`` ready to pass into the generated ``run_experiment(network_observations=...)``. Raises a clear error if a declared measure's data is absent.
        """
        measures = self.network_observation_measures
        if not measures:
            return {}
        available = self.network.observations if self.network is not None else {}
        resolved: dict = {}
        for name, measure in measures.items():
            if measure not in available:
                raise ValueError(
                    f"Observation '{name}' sources network measure "
                    f"'{measure}', but the network provides "
                    f"{sorted(available) or 'no observational data'}. "
                    f"Ensure the network's companion file carries '{measure}'."
                )
            resolved[name] = available[measure]
        return resolved

    def bound_observations(self) -> dict:
        """The value of each observation a run binds from data rather than simulates, by name.

        The network's measures (:meth:`resolve_network_observations`) and, while a subject is active, that subject's dataset targets of the active session (:meth:`resolve_dataset_observations`) as arrays: what tvboptim's run hands its generated code as ``network_observations``.
        """
        bound = dict(self.resolve_network_observations())
        subject = getattr(self, "_active_subject", None)
        if subject:
            targets = self.resolve_dataset_observations(subject, getattr(self, "_active_session", None))
            bound.update({name: np.asarray(da.values) for name, da in targets.items()})
        return bound

    def connectome_observations(self) -> dict:
        """The dense connectome matrix each pipeline-less observation of ``network.weight`` or ``network.length`` names, by observation name.

        It is the matrix tvboptim embeds for the observation (:func:`tvbo.templates.tvboptim.utils.collect_network_edge_arrays`). A ``network.edges.<label>`` source is one of the network's measures (:attr:`network_observation_measures`), which :meth:`bound_observations` binds as tvboptim's run binds it.

        Raises:
            ValueError: If the network has no matrix by the label an observation names.
        """
        measures = self.network_observation_measures
        matrices = {}
        for name, obs in keyed_items(self.observations, "observations"):
            if name in measures or getattr(obs, "pipeline", None):
                continue
            sources = [str(getattr(s, "name", None) or s) for s in as_list(getattr(obs, "source", None))]
            label = next((edge_label(s) for s in sources if s.startswith("network.") and edge_label(s)), None)
            if label is None:
                continue
            matrix = self.network.matrix(label, format="dense") if self.network is not None else None
            if matrix is None:
                raise ValueError(
                    f"The observation {name!r} reads the network's {label!r} matrix, which the network does not have."
                )
            matrices[str(name)] = np.asarray(matrix)
        return matrices

    def _host_observations(self) -> dict:
        """Each observation a tvb run takes from data rather than records, by name, with the axes :func:`tvbo.templates.tvboptim.utils.observation_dims` gives it and the network's node labels, bound as :class:`SimulationResult` binds tvboptim's.

        Raises:
            ValueError: If an observation reads one subject's data and no subject is active.
        """
        from tvbo.data.types import _known_observation_dims, _observation_dataarray

        values = {**self.bound_observations(), **self.connectome_observations()}
        unbound = sorted(set(self.dataset_observation_targets) - set(values))
        if unbound:
            raise ValueError(
                f"tvb reads {', '.join(repr(name) for name in unbound)} from one subject's data (`dataset.subject.*`), and no subject is active. "
                "Run it with `active_subject`, as the per-subject workflow fan-out does."
            )
        dims = _known_observation_dims(self)
        nodes = self.network.node_labels if self.network is not None else None
        return {name: _observation_dataarray(value, dims.get(name), nodes, name=name) for name, value in values.items()}

    def bake_real_node_labels(self) -> bool:
        """Replace the model network's placeholder labels with real ones in place.

        A network sourced by a ``bids:`` entity block carries only ``region_N`` placeholders until run time; freezing drops that block, so the real labels (hydrated from the db) are written onto the network's nodes here. This keeps a frozen kit self-contained and label reconciliation (never positional) working on reload. Returns True when labels were applied.
        """
        net = getattr(self, "network", None)
        nodes = list(getattr(net, "nodes", None) or []) if net is not None else []
        real_labels = self._resolve_model_node_labels()
        if not real_labels or len(real_labels) != len(nodes):
            return False
        if [str(getattr(nd, "label", "")) for nd in nodes] == real_labels:
            return False
        for nd, lbl in zip(nodes, real_labels, strict=True):
            nd.label = lbl
        return True

    def _resolve_model_node_labels(self) -> list:
        """Real node labels of the model network, hydrated if needed.

        A network sourced by a ``bids:`` entity block loads its weights lazily, so at parse time its node labels can be placeholders (``region_<i>``). Label reconciliation needs the true labels, so when the current ones look like placeholders this resolves the ``bids:`` entities against the tvbo database and reads the matched connectome's labels. Returns the existing labels unchanged when they are already real.
        """
        net = getattr(self, "network", None)
        if net is None:
            return []
        labels = [str(lbl) for lbl in (net.node_labels or [])]
        placeholder = bool(labels) and all(re.fullmatch(r"region_\d+", lbl) for lbl in labels)
        if labels and not placeholder:
            return labels
        # Placeholder path — resolving from the db is a directory glob + a sidecar parse, so cache it (the bids block + db are stable for the experiment).
        cached = getattr(self, "_model_labels_from_bids", None)
        if cached is not None:
            return cached
        bids = getattr(net, "bids", None)
        if bids is None:
            return labels
        from tvbo.behaviour.network import _filter_networks_by_entities

        ents = _cohort.short_entities(bids)
        matches = _filter_networks_by_entities(ents) if ents else []
        if len(matches) == 1:
            resolved = [str(lbl) for lbl in _dm().Network.load(str(matches[0])).node_labels]
            self._model_labels_from_bids = resolved
            return resolved
        return labels

    @property
    def dataset_observation_targets(self) -> dict:
        """Map each dataset-sourced observation to its measure name.

        Recognises ``source: [dataset.subject.<measure>]`` pointers — the per-subject empirical target selected by the observation's ``query`` under ``dataset.bids_root``. Returns e.g. ``{'empirical_fc': 'fc'}``; empty when no observation is dataset-sourced.
        """
        out: dict = {}
        for name, obs in keyed_items(self.observations, "observations"):
            src = getattr(obs, "source", None)
            if isinstance(src, (list, tuple)):
                src = src[0] if src else None
            if src is not None and hasattr(src, "name"):
                src = src.name
            s = str(src) if src is not None else ""
            if s.startswith("dataset.subject."):
                out[name] = s.split(".")[-1]
        return out

    @staticmethod
    def _bids_query_dict(query) -> tuple[dict, str | None]:
        """Split a ``BidsEntities`` query into (key-value entities, suffix).

        Maps the schema's attribute names to the short entity keys that :func:`tvbo.data.registry.stem_entities` emits. ``suffix`` is returned separately because it is the trailing filename component, not a ``key-value`` entity.
        """
        return _cohort.query_entities(query)

    @staticmethod
    def _match_subject_files(files, ents: dict, suffix: str | None):
        """Yield (subject, path) for files whose parsed entities match *ents* + *suffix*."""
        return _cohort.match_subject_files(files, ents, suffix)

    def _find_subject_file(self, root: Path, subject: str, query, session=None) -> Path:
        """Resolve the single per-subject file under *root* matching *query*, of the running *session* where the subject has several."""
        return _cohort.subject_file(root, subject, *self._bids_query_dict(query), session=session)

    def _find_subject_file_by_entities(self, root: Path, subject: str, ents: dict, suffix: str | None) -> Path:
        """Resolve the single per-subject file under *root* matching *ents* + *suffix*.

        The entity-level form of :meth:`_find_subject_file`, for a read that follows no running session: callers that need to tighten or override the query entities (a kit bundling one atlas variant out of several) build the ``(ents, suffix)`` pair themselves.
        """
        return _cohort.subject_file(root, subject, ents, suffix)

    @staticmethod
    def _reconcile_mode(obs) -> str:
        """The ``reconcile`` mode of an observation as a plain string (default by_label)."""
        m = getattr(obs, "reconcile", None)
        return str(getattr(m, "value", m) or "by_label")

    def _dataset_bids_root(self) -> Path:
        """``dataset.bids_root`` as a Path, or a clear error if a dataset target needs it.

        A relative root resolves against the spec file's directory (exactly like a network ``data_file``), so a kit that bundles its per-subject data under ``spec/dataset`` and records ``bids_root: dataset`` resolves on any host regardless of the working directory it is run from.
        """
        ds = getattr(self, "dataset", None)
        if ds is None or not getattr(ds, "bids_root", None):
            raise ValueError("A dataset-sourced observation needs experiment.dataset.bids_root.")
        source = getattr(self, "_source_file", None)
        return _cohort.dataset_root(ds, Path(source).parent if source else None)

    def _target_canonical_labels(self, target_net) -> list:
        """Each target node's label mapped to the model's canonical label, target order.

        Alias-aware: a target label that equals a model node's ``label`` or any of its ``alternateName`` entries maps to that node's canonical label; an unmatched label is returned unchanged (it will not intersect the model set and so is excluded from the reconciliation, counting against coverage). Mapping is by name only — a target whose nodes are permuted still maps correctly.
        """
        amap = self.network.region_alias_map()
        return [amap.get(str(tl), str(tl)) for tl in target_net.node_labels]

    def _shared_labels(self, model_labels: list, target_net) -> list:
        """Canonical labels shared by the model network and a target, in model order.

        Keyed and alias-aware (never positional): the target's labels are mapped to the model's canonical labels first, so a divergent nomenclature reconciles.
        """
        tset = set(self._target_canonical_labels(target_net))
        return [lbl for lbl in model_labels if lbl in tset]

    @staticmethod
    def _coverage_threshold(obs) -> float:
        """Minimum reconciliation coverage for a ``by_label`` dataset target.

        Absent ``min_coverage`` means require full coverage (``1.0``): silently fitting on a partial node subset must be an explicit opt-in.
        """
        mc = getattr(obs, "min_coverage", None)
        return 1.0 if mc is None else float(mc)

    def resolve_dataset_observations(self, active_subject: str, session=None) -> dict:
        """Resolve per-subject dataset-sourced targets for one subject.

        For each observation whose ``source`` is ``dataset.subject.<measure>``: query ``dataset.bids_root`` for the subject's matching file, of *session* where the subject has several (:func:`tvbo.data.cohort.subject_file`), load it as a Network, read ``<measure>``, and reconcile its nodes to the model network. ``reconcile: by_label`` maps each target node to the model's canonical label (alias-aware — a divergent nomenclature such as ``THALAMUS_LEFT`` for ``L_Thalamus`` still matches via the atlas ``alternateName`` crosswalk), then selects the shared labels in the model's order. Alignment is by name on both the empirical target and the simulated observable — never by row index — so a differing node count or order (or a swapped hemisphere block) cannot silently misalign the comparison. The realised coverage is logged, and falls back to requiring full coverage unless the observation sets ``min_coverage``.

        Returns ``{obs_name: xarray.DataArray}`` keyed by canonical node label on both axes, restricted to the labels shared with the model network. The model-side gather (which model nodes the shared labels are) is available via :meth:`dataset_reconcile_index` so the simulated observation selects the same sub-block.
        """
        targets = self.dataset_observation_targets
        if not targets:
            return {}
        root = self._dataset_bids_root()
        model_labels = self._resolve_model_node_labels()
        logger = logging.getLogger(__name__)
        resolved: dict = {}
        for name, measure in targets.items():
            obs = self.observations[name]
            path = self._find_subject_file(root, active_subject, getattr(obs, "query", None), session)
            target_net = _dm().Network.load(str(path))
            mat = np.asarray(target_net.matrix(measure, format="dense"))
            if mat.ndim != 2:
                raise ValueError(f"Observation '{name}': measure '{measure}' is not a 2-D matrix in {path.name}.")
            tlabels = list(target_net.node_labels)
            if self._reconcile_mode(obs) == "by_label" and model_labels:
                tcanon = self._target_canonical_labels(target_net)
                tcanon_set = set(tcanon)
                model_set = set(model_labels)
                counts = Counter(tcanon)
                dup = sorted(c for c in tcanon_set if c in model_set and counts[c] > 1)
                if dup:
                    raise ValueError(
                        f"Observation '{name}': target {path.name} maps multiple nodes "
                        f"onto the same model region(s) {dup} — ambiguous reconciliation."
                    )
                shared = [lbl for lbl in model_labels if lbl in tcanon_set]
                coverage = len(shared) / len(model_labels) if model_labels else 0.0
                logger.info(
                    "reconcile[%s] sub-%s: %d/%d model nodes matched (coverage %.3f) against %s",
                    name,
                    active_subject,
                    len(shared),
                    len(model_labels),
                    coverage,
                    path.name,
                )
                if not shared:
                    raise ValueError(
                        f"Observation '{name}': no node labels shared between the model "
                        f"network and target {path.name} (after alias reconciliation). "
                        f"Check the atlas alternateName crosswalk."
                    )
                threshold = self._coverage_threshold(obs)
                if coverage < threshold:
                    unmatched = [lbl for lbl in model_labels if lbl not in tcanon_set]
                    raise ValueError(
                        f"Observation '{name}': reconciliation coverage {coverage:.3f} "
                        f"< required {threshold:.3f} for {path.name}. "
                        f"{len(unmatched)} model node(s) unmatched, e.g. {unmatched[:5]}. "
                        f"Set observation.min_coverage to accept a partial subset."
                    )
                da = xr.DataArray(
                    mat,
                    dims=("node_i", "node_j"),
                    coords={"node_i": tcanon, "node_j": tcanon},
                )
                da = da.sel(node_i=shared, node_j=shared)
            else:
                da = xr.DataArray(
                    mat,
                    dims=("node_i", "node_j"),
                    coords={"node_i": tlabels, "node_j": tlabels},
                )
            resolved[name] = da
        return resolved

    def dataset_on_device(self) -> bool:
        """True when the cohort's per-subject fits run as one on-device vmap batch.

        Driven by ``dataset.batch_mode == on_device`` (default ``fan_out`` keeps the per-subject workflow fan-out). Only meaningful when the experiment actually has a per-subject dataset-sourced target to batch over.
        """
        ds = getattr(self, "dataset", None)
        if ds is None:
            return False
        mode = getattr(ds, "batch_mode", None)
        mode = getattr(mode, "value", mode)  # enum -> str
        return str(mode) == "on_device" and bool(self.dataset_observation_targets)

    def dataset_batch_size(self):
        """Subjects per on-device batch (``dataset.batch_size``), or ``None`` for auto.

        Bounds how many subjects the cohort driver holds in one vectorised batch, so a large cohort is chunked in-process instead of vmapped all at once. ``None`` lets the driver size the batch against the working-memory budget (as for exploration ``n_parallel: auto``). Only meaningful on-device.
        """
        ds = getattr(self, "dataset", None)
        bs = getattr(ds, "batch_size", None) if ds is not None else None
        return int(bs) if bs is not None else None

    def resolve_dataset_observations_batched(self, subjects: list = None):
        """Resolve every cohort subject's dataset target and stack over subjects.

        Returns ``({obs_name: ndarray (n_subjects, ...)}, subject_ids)``. Each subject is reconciled by :meth:`resolve_dataset_observations`, so the per-subject arrays already share one node-label set (identical across the cohort) and stack cleanly along a leading subject axis. This batched target feeds the on-device ``jax.vmap`` cohort driver; the shared network stays in the model closure, only these per-subject targets vary per lane.
        """
        subjects = subjects if subjects is not None else self.dataset_subject_ids()
        if not subjects:
            return {}, []
        per_subject = [self.resolve_dataset_observations(s) for s in subjects]
        names = list(per_subject[0].keys())
        batched = {name: np.stack([np.asarray(ps[name].values) for ps in per_subject], axis=0) for name in names}
        return batched, list(subjects)

    def dataset_reconcile_index(self, shared_labels: list, model_labels: list = None) -> np.ndarray:
        """Indices into the model network's nodes for *shared_labels* (keyed).

        The simulated observation selects this sub-block so it aligns, label for label, with a ``by_label``-reconciled empirical target. Pass *model_labels* to avoid re-resolving them.
        """
        model_labels = model_labels if model_labels is not None else self._resolve_model_node_labels()
        pos = {lbl: i for i, lbl in enumerate(model_labels)}
        return np.array([pos[lbl] for lbl in shared_labels], dtype=int)

    def dataset_reconcile_indices(self) -> dict:
        """Model-side gather index for each ``by_label`` dataset target (keyed).

        For every observation sourced from ``dataset.subject.<measure>`` with ``reconcile: by_label``, returns the positions of the shared node labels within the model network's node order — derived from the labels, never from position. The shared label set is identical across the cohort, so it is resolved once, reading only the node labels of one file and not its matrix: the running subject's, of the running session when there is one, and the first cohort subject's when no subject runs. Codegen uses this to gather the simulated observable onto the same shared labels as the reconciled empirical target before comparing them. Returns ``{}`` (no gather) when nothing is dataset-sourced or that file is not there; every other error, a model network whose atlas the registry refuses among them, raises.
        """
        targets = self.dataset_observation_targets
        subjects = self.dataset_subject_ids() if targets else []
        if not subjects:
            return {}
        root = self._dataset_bids_root()
        model_labels = self._resolve_model_node_labels()
        session = getattr(self, "_active_session", None)
        subject = getattr(self, "_active_subject", None) or subjects[0]
        out: dict = {}
        for name in targets:
            obs = self.observations[name]
            if self._reconcile_mode(obs) != "by_label":
                continue
            try:
                target = _dm().Network.load(str(self._find_subject_file(root, subject, getattr(obs, "query", None), session)))
            except FileNotFoundError:
                return {}
            out[name] = self.dataset_reconcile_index(self._shared_labels(model_labels, target), model_labels).tolist()
        return out

    def dataset_subject_ids(self) -> list:
        """Enumerate the cohort for the per-subject workflow fan-out: the dataset's subjects, narrowed to those its network can be built for.

        An explicit list wins (a curated subset): ``dataset.subjects``, or the file ``dataset.subjects_file`` names. Otherwise the subjects are discovered by querying ``dataset.bids_root`` with the first dataset-sourced observation's ``query`` — the same filter that resolves each shard's target, so discovery and resolution never diverge. An experiment that reads a cohort keeps only the members of every such cohort (:meth:`subject_selection`). Returns subject IDs without the ``sub-`` prefix; empty when the experiment has no dataset-sourced observation.
        """
        return list(self.subject_selection()["subjects"])

    def subject_selection(self) -> dict:
        """The per-subject fan-out and how it was reached, as ``{"dataset": n, "cohorts": {id: n_members}, "subjects": [...], "excluded": [...]}``.

        The dataset's subjects are kept in the dataset's order where they belong to every cohort a reference of the experiment reads the running subject's own member of (:meth:`per_subject_cohorts`: a network layer, a sourced parameter, a stimulus recording or a builder argument that pins no member), since a subject outside one has nothing to read there. ``cohorts`` is empty, and nothing is excluded, for an experiment that reads no cohort per subject. The selection is held with the dataset's subjects and each cohort's members it was reached from, and reached again only when one of them differs, so the restriction is logged once per fan-out. A workflow plan carries it, so it is stated wherever the fan-out is.
        """
        listed = self._dataset_subjects()
        cohort_ids = self.per_subject_cohorts() if listed else []
        context = self._reference_context() if cohort_ids else {}
        datasets = context.get("datasets", [])
        members = {
            c: tuple(_cohort.cohort_members(*_cohort.find_cohort(datasets, c), context.get("source_dir"))) for c in cohort_ids
        }
        reached_from = (tuple(listed), tuple(members.items()))
        cached = getattr(self, "_subject_selection", None)
        if cached is not None and cached[0] == reached_from:
            return cached[1]
        member_sets = [set(m) for m in members.values()]
        subjects = [s for s in listed if all(s in m for m in member_sets)]
        kept = set(subjects)
        selection = {
            "dataset": len(listed),
            "cohorts": {c: len(m) for c, m in members.items()},
            "subjects": subjects,
            "excluded": [s for s in listed if s not in kept],
        }
        if members:
            logging.getLogger(__name__).info(
                "experiment %s fans over %s", getattr(self, "id", None), _cohort.describe_selection(selection)
            )
        self._subject_selection = (reached_from, selection)
        return selection

    def _dataset_subjects(self) -> list:
        """The dataset's own subjects, before any cohort narrows them (:meth:`dataset_subject_ids`). Discovered subjects are held with the root and query they were found under, so the tree is listed once for each."""
        ds = getattr(self, "dataset", None)
        if ds is None:
            return []
        listed = _cohort.dataset_subjects(ds, self._reference_context()["source_dir"])
        if listed:
            return list(listed)
        targets = self.dataset_observation_targets
        root = getattr(ds, "bids_root", None)
        if not targets or not root:
            return []
        query = getattr(self.observations[next(iter(targets))], "query", None)
        ents, suffix = self._bids_query_dict(query)
        tree = self._dataset_bids_root()
        found_under = (str(tree), tuple(sorted(ents.items())), suffix)
        cached = getattr(self, "_subject_ids_from_query", None)
        if cached is not None and cached[0] == found_under:
            return cached[1]
        files = _cohort.subject_sidecars(tree)
        found = sorted({s for s, _ in self._match_subject_files(files, ents, suffix)})
        self._subject_ids_from_query = (found_under, found)
        return found

    @staticmethod
    def _sidecar_companions(sidecar: Path) -> list:
        """Data files a network sidecar references, resolved next to the sidecar.

        A per-subject FC file is a YAML sidecar plus its payload (``data_file``, an HDF5 matrix); some networks instead reference ``nodes``/``edges`` tables or an ``edge_matrix_files`` map, and a network saved with CSV companions names a CSV per array on the records of what they hold (:func:`~tvbo.data.matrix_io.csv_links`). Return every companion the sidecar points at, once, so a bundle copies the sidecar together with the bytes it needs — nothing more.
        """
        import yaml

        from tvbo.data.matrix_io import csv_links

        try:
            meta = yaml.safe_load(sidecar.read_text(encoding="utf-8")) or {}
        except Exception:
            return []
        if not isinstance(meta, dict):  # a malformed (non-mapping) sidecar has no companions
            return []
        refs: list = []
        for key in ("data_file", "nodes", "edges"):
            v = meta.get(key)
            if isinstance(v, str):
                refs.append(v)
        emf = meta.get("edge_matrix_files")
        if isinstance(emf, dict):
            refs += [v for v in emf.values() if isinstance(v, str)]
        elif isinstance(emf, list):
            for v in emf:
                path = v.get("path") if isinstance(v, dict) else v
                if isinstance(path, str) and path:
                    refs.append(path)
        refs += [link["file"] for link in csv_links(meta).values()]
        return [sidecar.parent / r for r in dict.fromkeys(refs)]

    def dataset_bundle_files(self, entity_overrides: dict | None = None) -> dict:
        """Per subject, the source file(s) a self-contained kit must carry.

        For each dataset-sourced observation, resolve the subject's matching sidecar under ``dataset.bids_root`` and pair it with the payload(s) it references, so a workflow kit can bundle exactly the empirical targets its fan-out consumes and drop its dependence on a machine-specific data tree. Each file the experiment's ``cohort`` references read travels the same way (:meth:`reference_cohort_files`), with or without a dataset target beside it, filed under the member it is read for: the running subject for a reference that follows the run, the named members for a pinned one, and every member for a run with no subject, which reads the whole cohort. *entity_overrides* pins or tightens the BIDS entities used for selection (e.g. ``{'atlas': 'HCPMMP1', 'suffix': 'relmat'}``) — the exact variant is chosen when a subject directory holds several. ``suffix`` overrides the trailing filename component; every other key overrides a ``key-value`` entity. The overrides disambiguate among the variants a subject already has; the cohort itself is still enumerated by the observation's own query (:meth:`dataset_subject_ids`).

        Returns ``{subject_id: [sidecar, payload, …]}`` (existing files, de-duplicated in first-seen order) for every subject a file is carried for, the fan-out's first; empty when the experiment has neither a dataset target nor a cohort reference. A pinned member the experiment does not fan over raises: a kit's dataset lists exactly the subjects its experiment runs, and a cohort's members have to be among a dataset's listed subjects.
        """
        targets = self.dataset_observation_targets
        if not targets and not self.referenced_cohorts():
            return {}
        root = self._dataset_bids_root() if targets else None
        overrides = dict(entity_overrides or {})
        suffix_override = overrides.pop("suffix", None)
        fan_out = self.dataset_subject_ids()
        picked: dict = {subject: [] for subject in fan_out}
        for subject in fan_out or [None]:
            for name in targets if subject is not None else ():
                obs = self.observations[name]
                ents, suffix = self._bids_query_dict(getattr(obs, "query", None))
                ents = {**ents, **overrides}
                if suffix_override is not None:
                    suffix = suffix_override
                sidecar = self._find_subject_file_by_entities(root, subject, ents, suffix)
                picked[subject] += [sidecar, *self._sidecar_companions(sidecar)]
            for member, sidecars in self.reference_cohort_files(subject).items():
                for sidecar in sidecars:
                    picked.setdefault(member, []).extend([sidecar, *self._sidecar_companions(sidecar)])
        outside = [f"sub-{m}" for m in picked if m not in fan_out] if fan_out else []
        if outside:
            raise ValueError(
                f"experiment {getattr(self, 'id', None)!r} reads {', '.join(outside)} through a reference pinned to it and does not fan over it. "
                "A kit's dataset lists exactly the subjects its experiment runs, and a cohort's members have to be among them, so this kit cannot declare the pinned member."
            )
        out: dict = {}
        for subject, files in picked.items():
            unique = list(dict.fromkeys(files))
            for f in unique:
                if not f.exists():
                    # A referenced payload absent from the tree would bundle a sidecar without its data — surface it now, not as a load failure on a node.
                    raise FileNotFoundError(
                        f"sub-{subject}: dataset target references {f.name}, absent under "
                        f"{f.parent} — the source tree is incomplete."
                    )
            if unique:
                out[subject] = unique
        return out

    def reference_cohort_files(self, subject=None) -> dict:
        """``{member: [sidecar, …]}``: the files the experiment's ``cohort`` references (:meth:`declared_references`) read in a run of *subject*, one per distinct file, each found under its cohort's dataset by the reference's ``query`` and filed under the member it is read for (:func:`tvbo.data.cohort.members_read`)."""
        context = self._reference_context()
        files: dict = {}
        for ref in self.declared_references():
            if not getattr(ref, "cohort", None):
                continue
            dataset, _ = _cohort.find_cohort(context["datasets"], ref.cohort)
            root = _cohort.dataset_root(dataset, context["source_dir"])
            entities = _cohort.query_entities(getattr(ref, "query", None))
            for member in _cohort.members_read(ref, context["datasets"], subject, context["source_dir"])[0]:
                path = _cohort.subject_file(root, member, *entities)
                held = files.setdefault(member, [])
                if path not in held:
                    held.append(path)
        return files

    def bundled_cohorts(self) -> list:
        """The cohorts the experiment's references name, as the experiment's own dataset declares them in a kit that bundles their members' files.

        A kit carries no study, so each cohort moves into the dataset the frozen experiment keeps, holding only the members the kit's runs read (:func:`tvbo.data.cohort.members_read`, over the fan-out's subjects or the one run that has none), since only their files travel, in the order they are first read. Its description records how the study's cohort admits its members, when it does not type them (:func:`tvbo.data.cohort.admission`), and how many it has. The members are typed on the returned record whichever way the study states them; a kit writes those the study keeps in a file or admits by a rule to a file of its own (:func:`tvbo.data.cohort.lists_from_file`). Empty for an experiment that reads no cohort.
        """
        context = self._reference_context()
        datasets, source_dir = context["datasets"], context["source_dir"]
        read: dict = {}
        references = self.declared_references()
        for subject in self.dataset_subject_ids() or [None]:
            for ref in references:
                if getattr(ref, "cohort", None):
                    read.setdefault(str(ref.cohort), {}).update(
                        dict.fromkeys(_cohort.members_read(ref, datasets, subject, source_dir)[0])
                    )
        cohorts = []
        for cohort_id, members in read.items():
            dataset, declared = _cohort.find_cohort(datasets, cohort_id)
            n_members = len(_cohort.cohort_members(dataset, declared, source_dir))
            note = f"Bundled into this kit: the {len(members)} of its {n_members} members the experiment reads."
            admitted = _cohort.admission(dataset, declared)
            if admitted:
                note = f"Admitted in the study as {admitted}. {note}"
            description = getattr(declared, "description", None)
            cohorts.append(
                _dm().Cohort(
                    cohort_id=cohort_id,
                    label=getattr(declared, "label", None),
                    description=f"{description} {note}" if description else note,
                    members=list(members),
                )
            )
        return cohorts

    def _propagate_event_names_to_dynamics(self) -> None:
        """Hand experiment-level event names down to the _dm().Dynamics before it parses.

        An event's name is a symbol its dfun references, so the Dynamics needs it in its symbolic scope at parse time or the name falls through to SymPy's global namespace (see `Dynamics.get_symbolic_elements`). Only the names travel; the events themselves are lowered later by `_resolve_events`.
        """
        events = getattr(self, "events", None)
        dynamics = getattr(self, "dynamics", None)
        if not events or dynamics is None:
            return
        names = [key for key, _ in keyed_items(events, "events")]
        is_mapping = isinstance(dynamics, dict)
        existing = dynamics.get("events") if is_mapping else getattr(dynamics, "events", None)
        if existing:
            return
        if is_mapping:
            dynamics["events"] = {str(n): {"name": str(n)} for n in names if n}
            return
        for n in names:
            if n:
                dynamics.events[str(n)] = _dm().Event(name=str(n))

    def _resolve_events(self) -> None:
        """Lower declarative stimulus/stimulation Event fields into the form the (shared) tvboptim codegen already consumes — done in Python at load time, exactly like graph-generator resolution, so no template change is needed and a sampled ``weight_distribution`` goes through the same printer-backed sampler a graph generator's `sample` step does.

        Applies to every event the codegen emits as an external input: the stimulus synonyms and the condition-triggered ``continuous`` / ``discrete`` types. A condition-triggered event needs the same name and region lowering as a stimulus does, because it reaches the dfun through the same ``external_input[name]`` port; skipping it left such an event bound to nothing, computed each step and silently discarded.

        Per event:
        - ``event_type: stimulation`` is normalised to ``stimulus`` (synonym), so the codegen's ``'stimulus' in event_type`` filter matches; a condition-triggered type is normalised to its lower-case spelling, which is what the codegen's own branch dispatches on. Every downstream filter compares case-sensitively, so an ``event_type`` left as written is how a ``Continuous`` event would be lowered here and then dropped by the very filter this lowering exists to satisfy.
        - ``target_variable`` becomes the event's effective ``name`` — the codegen exposes ``external_input[name]`` as the dfun variable.
        - ``target_regions: all`` (or labels/indices) is lowered to integer ``regions``; ``weight_distribution`` is sampled (seeded, reproducible) into the ``weighting`` array via the canonical resolver. Both are the legacy fields the codegen reads.
        - equation-level ``parameters`` are merged onto the event so the stimulus equation's symbols (e.g. ``T_drive``) resolve.
        """
        events = self.events
        if not events:
            return
        from tvbo.graph_generators.procedural import draw

        n_nodes = getattr(self.network, "number_of_nodes", None) or getattr(self.network, "number_of_regions", None) or 1
        labels = {}
        try:
            for i, node in enumerate(getattr(self.network, "nodes", None) or []):
                labels[str(getattr(node, "label", getattr(node, "id", i)))] = i
        except Exception:
            labels = {}

        for _key, ev in keyed_items(events, "events"):
            et = str(getattr(ev, "event_type", "stimulus") or "stimulus").lower()
            is_stimulus = "stimul" in et
            if not (is_stimulus or et in ("continuous", "discrete")):
                continue
            ev.event_type = "stimulus" if is_stimulus else et  # the spelling every codegen filter compares against

            tv = getattr(ev, "target_variable", None)
            if tv:
                ev.name = str(tv)

            # A data-driven waveform is named relative to the spec that declares it, exactly as a network `data_file` is, so a study says `sourcedata/<file>.npy` and runs from any working directory. The codegen inlines the path into the generated module, where a relative one would resolve against wherever the run happened to start.
            data_location = getattr(ev, "dataLocation", None)
            if data_location:
                from pathlib import Path as _Path

                path = _Path(str(data_location))
                if not path.is_absolute():
                    src_file = getattr(self, "_source_file", None)
                    base = _Path(src_file).parent if src_file else _Path.cwd()
                    ev.dataLocation = str((base / path).resolve())

            # target_regions ('all' | labels | indices) -> integer regions
            tr = getattr(ev, "target_regions", None) or []
            if isinstance(tr, str):
                tr = [tr]
            tr = [str(x) for x in tr]
            regions = list(getattr(ev, "nodes", None) or getattr(ev, "regions", None) or [])
            if tr and not (len(tr) == 1 and tr[0].lower() == "all"):
                regions = [int(labels.get(x, x)) for x in tr]

            weighting = list(getattr(ev, "weights", None) or getattr(ev, "weighting", None) or [])

            # weight_parameter -> weights array: a derived weighting states WHERE it came from (`source:`/`producer:`) and is read here, never inlined into the spec.
            wp = getattr(ev, "weight_parameter", None)
            if wp is not None and not weighting:
                from pathlib import Path as _Path

                from tvbo.data import param_io

                src_file = getattr(self, "_source_file", None)
                resolved = param_io.resolve(
                    wp,
                    source_dir=_Path(src_file).parent if src_file else None,
                    context=self,
                )
                if resolved is None:
                    raise ValueError(
                        f"event {_key!r}: `weight_parameter` "
                        f"{str(getattr(wp, 'name', '') or '<unnamed>')!r} declares no "
                        "`value`, `source` or `producer`, so there is no weighting to read."
                    )
                weighting = [float(x) for x in np.asarray(resolved).ravel()]
                if not regions:
                    regions = list(range(int(n_nodes)))
                if len(weighting) != len(regions):
                    raise ValueError(
                        f"event {_key!r}: `weight_parameter` resolved to {len(weighting)} "
                        f"weights but the event targets {len(regions)} node(s). A stimulus "
                        "weighting is aligned with `nodes`, so the two must agree."
                    )

            # A `subset` distribution stays declarative: the stimulus codegen draws one region mask per trial, so no static weighting is resolved here.
            wd = getattr(ev, "weight_distribution", None)
            is_subset = wd is not None and str(getattr(wd, "name", "") or "").lower() == "subset"

            # weight_distribution -> weights array (canonical, seeded resolver)
            if wd is not None and not is_subset and not weighting:
                n = len(regions) if regions else int(n_nodes)
                try:
                    samples = draw(wd, (n,), seed=getattr(wd, "seed", None))
                except ValueError as exc:
                    # The sampler names a graph-generator step, which says nothing about which stimulus is unresolvable. Fail — dropping the weighting silently is the bug this replaced — but name the event and field.
                    raise ValueError(f"event {_key!r}: `weight_distribution` cannot be sampled: {exc}") from exc
                weighting = [float(x) for x in samples]
                if not regions:
                    regions = list(range(int(n_nodes)))
            if regions:
                ev.nodes = regions
            if weighting:
                ev.weights = weighting

            # MUTATE the multivalued slot: assigning a dict re-coerces it to the list form and every later `dict(ev.parameters)` fails.
            eq = getattr(ev, "equation", None)
            eq_params = getattr(eq, "parameters", None) if eq is not None else None
            if eq_params:
                target = getattr(ev, "parameters", None)
                if target is None:
                    ev.parameters = {}
                    target = ev.parameters
                for pk, pv in keyed_items(eq_params, "parameters"):
                    if pk not in target:
                        target[pk] = pv

    def opening_state(self) -> np.ndarray:
        """The declared state a run opens on, by state variable, node and mode.

        A state variable that declares a `distribution` is sampled per node from the seed `resolve_distribution` gives it, its own or the run's (`run_seed`); every other one is seeded from its scalar `initial_value`. A node's own declared state (``nodes: [{state: {theta: {value: 0.8}}}]``) overrides either, through the reader the tvboptim backend uses.
        """
        from tvbo.adapters.base import node_initial_states, run_seed

        n_modes = getattr(self.dynamics, "number_of_modes", 1) or 1
        n_nodes = getattr(self.network, "number_of_nodes", None) or 1
        n_variables = len(self.dynamics.state_variables)
        state = self.dynamics.get_initial_values(N=n_nodes, seed=run_seed(self)).reshape(n_variables, -1)
        state = node_initial_states(self.network, self.dynamics, np.broadcast_to(state, (n_variables, n_nodes)))
        return np.repeat(state[:, :, None], repeats=n_modes, axis=2)

    def collect_initial_conditions(self):
        """Build the initial-history `TimeSeries` for the simulation: `opening_state` held over the delay window.

        Returns:
            A `TimeSeries` whose time axis is the history window `[-max_delay, 0]` and whose data, of shape `(horizon, n_state_vars, n_nodes, n_modes)`, is the opening state at every step.
        """
        from tvbo.data.types import TimeSeries

        steps = self.horizon
        return TimeSeries(np.linspace(-self.max_delay, 0, steps), np.repeat(self.opening_state()[None], repeats=steps, axis=0))

    def render_code(self, format="tvb", **kwargs):
        """Render generated code in *format* (back-compat shim around the registry)."""
        # Backend codegen requires resolved coupling/delay/stimulus metadata (configure lowers coupling + stimulus events; idempotent).
        self.configure()
        from tvbo import export as _export

        return _export.render(self, format, **kwargs)

    def render(self, format="yaml", **kwargs) -> str:
        """Unified entry point for rendering the experiment in any output format.

        Dispatches via the :mod:`tvbo.export.registry`.  All supported formats (YAML, openMINDS, markdown/PDF report, TVB, JAX, tvboptim, Julia, NeuroML/LEMS, …) are looked up by canonical key or alias.

        Parameters
        ----------
        format : str
            Target output format.  See :func:`tvbo.export.list_formats` for the current set. **kwargs Forwarded to the underlying renderer.

        Returns:
        -------
        str
        """
        from tvbo import export as _export

        return _export.render(self, format, **kwargs)

    @classmethod
    def supported_export_formats(cls) -> list[dict]:
        """Return metadata for API/UI export format dropdowns."""
        from tvbo import export as _export

        return _export.list_format_dicts()

    def save(
        self,
        path: str | Path,
        format: str | None = None,
        metadata_only: bool = True,
        **kwargs,
    ) -> str:
        """Render via :meth:`render` and persist to disk.

        Parameters
        ----------
        path : str or Path
            Output file path **or** directory.  When a directory is given the filename is derived from :meth:`get_experiment_file_prefix` and the correct extension for *format* (BIDS-style).
        format : str, optional
            Export format key (e.g. ``'yaml'``, ``'tvb'``, ``'neuroml'``). When omitted, inferred from *path* suffix; a file suffix no format claims is refused rather than written as YAML.
        metadata_only : bool
            When ``True`` (default) only the textual/metadata artefact is written.  When ``False`` and the experiment has a network, the network arrays are also saved as an HDF5 sidecar file next to *path*.
        """
        from tvbo import export as _export

        path = Path(path)

        if format is None:
            suffix = path.suffix.lower()
            # The format a suffix several formats claim, or none does, stands for; the registry names every other.
            preferred = {"": "yaml", ".yaml": "yaml", ".yml": "yaml", ".py": "tvb", ".jl": "julia"}
            format = preferred.get(suffix) or ("yaml" if path.is_dir() else _export.resolve_by_extension(suffix).key)

        fmt = _export.resolve(format)

        # If path is a directory, auto-generate BIDS-style filename
        if path.is_dir() or not path.suffix:
            path.mkdir(parents=True, exist_ok=True)
            path = path / f"{self.get_experiment_file_prefix()}{fmt.extension}"
        else:
            path.parent.mkdir(parents=True, exist_ok=True)

        _export.write(
            self, fmt.key, path, **kwargs
        )  # through render(), so the file carries the formatting render_code() returns

        if not metadata_only and self.network is not None:
            self.network.save(path.with_stem(path.stem + "_network").with_suffix(".yaml"), binary_format="h5")

        return str(path)

    def save_code(self, dir, file_name=None):
        """Render the experiment as TVB Python code and write it to disk.

        Args:
            dir: Target directory (or full path when combined with a BIDS-style auto-generated filename).
            file_name: Optional filename to write inside `dir`; when omitted, the path is derived from `get_experiment_file_prefix`.

        Returns:
            The path of the written file, as a string.
        """
        if file_name is not None:
            from pathlib import Path as _Path

            return self.save(_Path(dir) / file_name, format="tvb")
        return self.save(dir, format="tvb")

    def get_parameters_collection(self, **kwargs):
        """Collect all experiment parameters into a nested `Bunch`.

        Traverses the experiment metadata, gathering parameters from the dynamics, coupling, network, and integration into a single container keyed by component.

        Args:
            **kwargs: Traversal options. `keys_to_exclude` is a list of keys to skip; `connectivity` and `coupling_inputs` are always excluded when any exclusions are given.

        Returns:
            A `Bunch` mapping component names to their parameter values.
        """
        if keys_to_exclude := kwargs.get("keys_to_exclude", []):
            keys_to_exclude = keys_to_exclude + ["connectivity", "coupling_inputs"]
        parameters = Bunch()
        traverse_metadata(
            self,
            callback_kwargs={"parameters": parameters},
            keys_to_exclude=keys_to_exclude,
        )
        _hoist_coupling_parameters(parameters)
        return parameters

    @property
    def parameters(self):
        """The full collection of experiment parameters as a nested `Bunch`."""
        return self.get_parameters_collection()

    # ---- Reporting utilities (paralleling _dm().Dynamics) ----
    def report(
        self,
        format: str | None = "markdown",
        template_name: str = "tvbo-report-experiment",
        outputfile: str | None = None,
        derivative_notation: str = "dot",
        mul_symbol: str | None = None,
        reorder: bool = False,
    ) -> str:
        r"""Render a human-readable report for this experiment.

        - Reuses the model/dynamics report template via Mako include to avoid redundancy.
        - Summarizes integration, network/connectome, coupling, monitors, stimulation, and software info.

        Parameters
        - format: optional explicit fallback format ('markdown' or 'pdf')
        - template_name: base name of the template without extension
        - outputfile: optional path to write the rendered report; when provided, extension defines output format (.md or .pdf)
        - derivative_notation: 'dot' for `\\dot{x}`, anything else for `dx/dt`
        - mul_symbol: how products are written in the rendered equations — ``None`` (default) for implicit juxtaposition, or any symbol ``sympy.latex`` accepts (``'dot'``, ``'times'``, ``'*'``)
        - reorder: print each equation's terms in SymPy's canonical order rather than as the recipe writes them (:func:`tvbo.utils.report.equation_latex`)
        """
        normalized_format = format.lower() if isinstance(format, str) else None

        if outputfile:
            ext = os.path.splitext(outputfile)[1].lower()
            ext_to_format = {
                ".md": "markdown",
                ".markdown": "markdown",
                ".pdf": "pdf",
            }
            if ext not in ext_to_format:
                raise ValueError("outputfile extension must be one of: .md, .pdf")
            normalized_format = ext_to_format[ext]

        if normalized_format is None:
            normalized_format = "markdown"

        if normalized_format not in ["markdown", "md", "pdf"]:
            raise ValueError("format must be one of: markdown, pdf")

        md_template = templates.lookup.get_template(f"report/{template_name}.md.mako")
        md_render = md_template.render(
            experiment=self, derivative_notation=derivative_notation, mul_symbol=mul_symbol, reorder=reorder
        )

        render = md_render

        # Persist if requested
        if outputfile:
            if normalized_format in ["pdf"]:
                from tvbo.utils import report as _report

                _report.to_pdf(md_render, outputfile)
            else:
                with open(outputfile, "w", encoding="utf-8") as f:
                    f.write(render)

        return render

    def generate_report(
        self,
        format: str | None = "markdown",
        template_name: str = "tvbo-report-experiment",
        outputfile: str | None = None,
        derivative_notation: str = "dot",
    ) -> str:
        """Backward-compatible alias for :meth:`report`."""
        return self.report(
            format=format,
            template_name=template_name,
            outputfile=outputfile,
            derivative_notation=derivative_notation,
        )

    # ---- OpenMINDS JSON-LD conversion ----
    def to_openminds(self, filepath: str | Path | None = None, results: str | Path | None = None) -> dict:
        """The openMINDS v5.0 graph of this experiment's recorded runs, as JSON-LD, also written to *filepath* when given.

        Each run `tvbo run` recorded beside its result is a ``Simulation`` with its environment, the file it ran and the container and frozen spec it wrote (`tvbo.adapters.openminds.to_openminds`); loaded from such a frozen spec, the experiment's graph is that run's. *results* is the directory the runs wrote into when they were redirected (``tvbo run -o``). Paths are relative to where the graph is written, so it reads back from there. Needs the ``openminds`` extra.

        Raises:
            ValueError: The experiment was not loaded from a file or has no recorded run, or the graph does not validate against openMINDS.
        """
        from tvbo.adapters.openminds import to_openminds

        return to_openminds(self, filepath, results)

    @classmethod
    def from_openminds(
        cls, source: str | Path | dict, root: str | Path | None = None, run: str | None = None
    ) -> SimulationExperiment:
        """The experiment an openMINDS graph's simulations ran, as the document they read declares it (`tvbo.adapters.openminds.experiment_from_openminds`).

        Args:
            source: The graph, as a file path or as JSON-LD.
            root: The directory the graph's paths are relative to; by default the directory of the graph file.
            run: A simulation's lookup label, needed when the graph holds simulations of several experiments.
        """
        from tvbo.adapters.openminds import experiment_from_openminds

        return experiment_from_openminds(source, root=root, run=run)
