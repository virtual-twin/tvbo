"""What an experiment reads from other runs, analyses and cohorts, bound to the run it is read for."""

from __future__ import annotations

import re
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar

import numpy as np

from tvbo.specify.elaboration.connections import network_couplings
from tvbo.specify.elaboration.exploration import _axis_references
from tvbo.specify.methods._runtime import _dm
from tvbo.specify.pytree import traverse_metadata
from tvbo.specify.records import as_list, keyed_items
from tvbo.specify.sources import cohort as _cohort


def _unit_name(unit) -> str:
    """*unit*, an enum member or its text, as the curated name it normalises to, else as written."""
    from tvbo.specify.units import normalize_unit

    text = str(getattr(unit, "value", unit))
    return normalize_unit(text) or text


def _refuse_unanchored(ref, root, subject, where: str, source_file=None) -> None:
    """Raise, naming *where*, for a bound reference with no one value to read: another experiment's or an analysis's output when no results directory *root* is known, as for an experiment outside a study run without a results root, and a value saved per subject (:func:`tvbo.specify.sources.dataref.saved_per_subject`, :func:`tvbo.specify.sources.cohort.follows_run`) when no *subject* is running, which would read every subject's value stacked. A result of another study than the one *source_file* belongs to is none of this study's experiments (:func:`tvbo.specify.elaboration.references.reference_experiment`)."""
    from tvbo.specify.elaboration.references import reference_experiment
    from tvbo.specify.sources.dataref import iri_scope, saved_per_subject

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
    """*read*, the value of the bound *argument*, as :meth:`SimulationExperimentMethods.arguments_bound` holds it: a scalar as the literal it is, an array as the :class:`tvbo.specify.sources.matrix_io.StagedArray` read from the file it is staged in under *directory* (:func:`tvbo.specify.sources.param_io.stage_array`). A source whose ``units`` are not the argument's ``unit`` and a scalar that is not finite are refused, naming *where*."""
    from tvbo.specify.sources.matrix_io import StagedArray
    from tvbo.specify.sources.param_io import stage_array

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


class References:
    """The references of an experiment, and the arguments and network layers they fill for a run."""

    def _bind_network_references(self, results_root=None) -> None:
        """Name what the network's ``used:`` layers and transform arguments, and the ``used:`` arguments of a producer given this experiment, resolve against in this run.

        The run's subject selects the cohort member a layer reads, a cohort is looked up in this experiment's own dataset and in those of the study it belongs to, and analysis and experiment containers are read from *results_root*. A producer reads its containers through the experiment's network (:func:`tvbo.specify.sources.param_io._reference_context`), so a run of a kit, whose *results_root* holds the containers the kit staged, finds them there. A network that declares no reference, and that no producer of the experiment reads through, is left as it is.
        """
        from tvbo.specify.sources.param_io import producer_references

        net = getattr(self, "network", None)
        if not isinstance(net, _dm().Network) or not (net.declares_references() or producer_references(self)):
            return
        context = self._reference_context()
        del context["node_order"]  # the network lays what it reads out on its own nodes
        net.bind_references(results_root=results_root, **context)

    def _refuse_per_subject_reads_on_device(self, results_root=None) -> None:
        """Raise before an on-device cohort run reads something one subject at a time (:func:`tvbo.specify.elaboration.references.refuse_per_subject_reads_on_device`): a cohort through a reference that follows the run, or an experiment whose saved result under the run's results directory is one shard per subject."""
        from tvbo.specify.elaboration.references import refuse_per_subject_reads_on_device, result_dependencies
        from tvbo.specify.sources import dataref as _dref

        source_file = getattr(self, "_source_file", None)
        root = _dref.reference_results_root(results_root, Path(source_file).parent if source_file else None)

        per_subject = [d for d in result_dependencies(self) if _dref.saved_per_subject(root, d)]
        refuse_per_subject_reads_on_device(self, per_subject)

    def _reference_context(self) -> dict:
        """What a ``used:`` reference of this run resolves against besides its results directory: the nodes its array is laid out on (:meth:`_node_order`), the run's subject and the session of that subject it runs, the datasets a ``cohort`` is declared in (:meth:`_reference_datasets`) and the directory a relative ``bids_root`` is read from, as keyword arguments of :func:`tvbo.specify.sources.dataref.resolve_dataref`."""
        source_file = getattr(self, "_source_file", None)
        return {
            "node_order": self._node_order,
            "subject": getattr(self, "_active_subject", None),
            "session": getattr(self, "_active_session", None),
            "datasets": self._reference_datasets(),
            "source_dir": Path(source_file).parent if source_file else None,
        }

    def _node_order(self) -> tuple[list, dict]:
        """The model network's nodes as :meth:`tvbo.specify.datamodel.Network.node_order` gives them, under the labels a network loaded lazily resolves to (:meth:`_resolve_model_node_labels`), or none without a network."""
        if self.network is None:
            return [], {}
        return self._resolve_model_node_labels(), self.network.region_alias_map()

    def _reference_datasets(self) -> list:
        """The datasets a ``cohort`` reference of this experiment is looked up in: its own, then those of the study it belongs to."""
        own = getattr(self, "dataset", None)
        return [*([own] if own is not None else []), *as_list(getattr(self, "_study_datasets", None))]

    def declared_references(self) -> list:
        """Every ``used:`` reference this experiment reads from outside itself, in the order a plan records them: those its own declaration holds (:meth:`held_references`), the arguments of every producer it declares, an observer's constants among them (:func:`tvbo.specify.sources.param_io.producer_references`), then the network's layers and transform arguments (:meth:`Network.declared_references`), each followed by those a ``sel`` of it reads its labels from (:func:`tvbo.specify.sources.dataref.with_label_references`).

        A local reference (:func:`tvbo.specify.sources.dataref.is_local_ref`) names one of this experiment's own outputs and is left out. A plan's ordering edges, the per-subject fan-out, a kit's bundle and the cohorts a kit carries are all read from this one list, so a reference counts in each wherever it is declared.
        """
        from tvbo.specify.sources.dataref import is_local_ref, with_label_references
        from tvbo.specify.sources.param_io import producer_references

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

        Each is resolved when the code is rendered or run (:meth:`arguments_bound`), so the script carries the value as it carries a literal. Left out are a local reference, which names one of this experiment's own outputs, a reference to a network's array, which the code generator embeds as a module constant (:func:`tvbo.generate.backends.tvboptim.utils.collect_used_argument_arrays`), and the arguments a reader resolves itself when the experiment runs: those under :attr:`RESOLVED_WHERE_READ`, under a parameter's ``producer`` or ``source_arguments``, under an exploration axis's ``builder`` (``explorations.*.space.*.builder``), an optimization loss's arguments (``optimizations.*.loss.arguments``), which a fit resolves when it runs (:func:`tvbo.run.inputs.sourced_loss_arguments`), and a reference's ``sel`` entries, whose labels the reference reads when it is resolved (:func:`tvbo.specify.sources.dataref.resolve_dataref`).
        """
        from tvbo.specify.sources.dataref import is_local_ref, names_a_network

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
        """The arrays bound with ``used:`` that the experiment holds while :meth:`arguments_bound` runs (:class:`tvbo.specify.sources.matrix_io.StagedArray`), each once, in name order: the module constants a generated module reads them into."""
        from tvbo.specify.sources.matrix_io import StagedArray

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

        The value is read through :func:`tvbo.specify.sources.arguments.argument_value`, against *results_root*, else the results of the study the experiment belongs to (:func:`tvbo.specify.sources.dataref.reference_results_root`), and what the experiment's references resolve against (:meth:`_reference_context`). A scalar is held as the Python literal it is, so the code rendered inside the block is the code the same literal renders; an array is staged in a file named by its content (:func:`tvbo.specify.sources.param_io.stage_array`), under ``$TVBO_CONSTANTS_DIR`` when it is set, as a kit rule sets it, else in the results directory's ``constants/``, and held as the module constant a generated module reads it into (:class:`tvbo.specify.sources.matrix_io.StagedArray`), which a kit stages in its ``constants/``. Refused, naming the argument: a source that does not exist, another run's or an analysis's output when no results directory is known, a value saved per subject when no subject is running, a scalar that is not finite, which no literal spells, and a source whose ``units`` differ from the argument's ``unit``, which is not converted. Nothing reshapes the value: an argument declares no shape, so an array whose ``sel`` leaves several values is carried whole.

        The values are held on the experiment itself, so two threads must not bind the same experiment at once.
        """
        from tvbo.specify.sources.arguments import argument_value
        from tvbo.specify.sources.dataref import reference_results_root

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
        """The cohorts a reference of this experiment reads the running subject's own member of (:func:`tvbo.specify.sources.cohort.follows_run`), in declaration order. A run's subject has to belong to all of them, so they narrow the fan-out; a reference pinned to named members reads those whichever subject runs and narrows nothing."""
        return list(dict.fromkeys(str(ref.cohort) for ref in self.declared_references() if _cohort.follows_run(ref)))

    def referenced_analyses(self) -> list[str]:
        """The analyses whose containers a reference of this experiment reads, so a run needs them under its results directory."""
        return self._referenced("analysis")

    def _loss_references(self) -> list[tuple[str, Any]]:
        """``(argument name, DataRef)`` for every optimization loss argument that sources its array with ``used:``, in declaration order."""
        return [
            (str(name), arg.used)
            for _, optimization in keyed_items(getattr(self, "optimizations", None), "optimizations")
            for name, arg in keyed_items(getattr(getattr(optimization, "loss", None), "arguments", None), "arguments")
            if getattr(arg, "used", None) is not None
        ]
