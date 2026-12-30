"""Which experiments and modules of a study a run needs, in the order it needs them."""

from __future__ import annotations

import logging
from collections.abc import Iterable
from typing import Any

from tvbo.common.names import known_names
from tvbo.common.ordering import CyclicReads, in_reading_order
from tvbo.run.axes import writes_per_subject
from tvbo.run.study.errors import StudyRunError
from tvbo.specify.elaboration.references import experiment_ids, experiment_owner, result_dependencies

logger = logging.getLogger(__name__)


def select_experiments(study: Any, ids: str | Iterable[str] | None = None) -> list:
    """The experiment records of *study*, or those the *ids* (:func:`tvbo.common.names.listed_names`) name.

    An id is matched against every spelling :func:`experiment_ids` accepts, so ``--experiment`` selects the same way in every verb; one that names no experiment raises `StudyRunError`, whatever the others name. The records are datamodel objects — :func:`runtime_experiment` turns each into one that can ``run`` and ``render``, which callers do one at a time so a long study never holds every materialised experiment at once.
    """
    from tvbo.specify.records import as_list

    records = as_list(getattr(study, "experiments", None))
    spelled = {spelling: record.id for record in records for spelling in experiment_ids(record)}
    wanted = known_names(ids, spelled, "experiment", StudyRunError)
    return [record for record in records if experiment_ids(record) & set(wanted)] if wanted else records


def in_dependency_order(records: list, source_file=None) -> list:
    """*records* with each after every other one among them whose result it reads (:func:`tvbo.specify.elaboration.references.result_dependencies`, the study being the one *source_file* belongs to), and otherwise in declared order: of the experiments free to run next, the one declared first runs.

    Raises:
        StudyRunError: The records read each other's results in a ring, so none can run first.
    """
    owner = experiment_owner(records)
    reads = {i: {owner(d) for d in result_dependencies(record, source_file)} - {i} for i, record in enumerate(records)}
    try:
        return [records[i] for i in in_reading_order(reads)]
    except CyclicReads as exc:
        raise StudyRunError(
            f"Experiments {[getattr(records[i], 'id', i) for i in exc.names]} read each other's results, so none of them can run first."
        ) from exc


def refuse_reads_of_later_analyses(records: list, after: list) -> None:
    """Raise before a whole run where an experiment of *records* reads an analysis that runs after the experiments, one that reads an experiment's result itself: the experiment would read that analysis's container from an earlier run, or none."""
    from tvbo.specify.elaboration.analyses import analysis_name

    later = {analysis_name(a) for a in after}
    for record in records:
        read = [name for name in record.referenced_analyses() if name in later]
        if read:
            raise StudyRunError(
                f"Experiment {getattr(record, 'id', None)!r} reads analysis {read[0]!r}, which reads an experiment's result and so runs after the experiments in a whole-study run. Produce it first (`tvbo run <study> --analysis {read[0]}`), then run the experiment with `--experiment`."
            )


def runtime_experiment(study: Any, record: Any) -> Any:
    """*record* materialised through ``study.get_experiment``, which is keyed on its ``id``; a `StudyRunError` names what usually stops one from loading. An experiment that is not one of the study's own records is already materialised and is returned as it is."""
    from tvbo.specify.records import as_list

    if not hasattr(study, "get_experiment") or not any(record is own for own in as_list(getattr(study, "experiments", None))):
        return record
    record_id = getattr(record, "id", None)
    try:
        return study.get_experiment(record_id)
    except Exception as e:
        raise StudyRunError(
            f"Could not resolve experiment {record_id!r} to a runnable object: {e}\nIf the recipe references custom builder/analysis modules (e.g. `module: my_networks`), make them importable — run from their directory or set PYTHONPATH."
        ) from e


def figure_code_modules(figures: Any) -> list[str]:
    """The ``code_modules`` the *figures* declare, deduplicated in declaration order.

    Importing one registers the custom panels and transforms its figures name, which is why a study run imports them before its experiments and ``tvbo workflow`` bundles them into a kit's ``code/``.
    """
    from tvbo.specify.records import as_list

    return list(dict.fromkeys(str(m) for fig in as_list(figures) for m in as_list(getattr(fig, "code_modules", None))))


def import_code_modules(names: Iterable[str]) -> None:
    """Import each module in *names*, so the transforms and panels it registers are available to the run; one that does not import is warned about by name and skipped.

    This pass only fills the registries. A module that fails here is reported in full where something it registers is needed: a figure that draws its panel fails to render, and a ``used:`` transform it would have registered fails with the registry's error naming the transform.
    """
    import importlib

    for name in names:
        try:
            importlib.import_module(name)
        except Exception as e:
            logger.warning(
                f"code module {name!r} was not imported ({type(e).__name__}: {e}); what it registers is unavailable to this run."
            )


def import_figure_code_modules(study) -> None:
    """Import a study's figure ``code_modules`` (:func:`import_code_modules`) so their registered transforms/panels are available before its experiments run.

    A figure ``Layer.transform`` and a builder/parameter ``used:`` transform name the same ``bsplot.register_transform`` registry, but the latter is resolved during the experiment run, before any figure renders. Importing the declared modules up front (the study loader has already put ``code/`` on the path) fires their ``register_*`` decorators once, study-wide.
    """
    import_code_modules(figure_code_modules(getattr(study, "figures", None)))


def analyses_to_run(study, before, records, source_dir, held) -> list:
    """The analyses of the *before* stage that the experiments of *records* read and that no earlier run left behind, with the ones those read in turn, in schedule order.

    A run of some of a study's experiments (``--experiment``, a fan-out cell, a shard) computes these itself before them. An analysis is left alone where *held*, a predicate over its name, says that its container can be read; a transient one (``persist: false``) never has one.
    """
    from tvbo.run.analysis.order import analysis_closure
    from tvbo.specify.elaboration.analyses import analysis_name, is_persisted

    missing = {analysis_name(a) for a in before if not (is_persisted(a) and held(analysis_name(a)))}
    if not missing:
        return []
    read = {n for record in records for n in runtime_experiment(study, record).referenced_analyses() if n in missing}
    needed = analysis_closure(before, read, exists=lambda n: n not in missing, source_dir=source_dir, targets=study.targets)
    return [a for a in before if analysis_name(a) in needed]


def per_subject_in_study(study, identifier: str) -> bool:
    """Whether the experiment *study* holds under *identifier* (any spelling :func:`experiment_ids` accepts) writes one result per subject (:func:`writes_per_subject`). An identifier the study does not hold names nothing that does."""
    try:
        records = select_experiments(study, identifier)
    except StudyRunError:
        return False
    return any(writes_per_subject(runtime_experiment(study, record)) for record in records)
