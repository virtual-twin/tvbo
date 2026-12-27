"""Which experiments and analyses of a study read the results of which others, as their declared references state it."""

from __future__ import annotations

import re
from collections.abc import Iterable
from functools import cache
from pathlib import Path
from typing import Any

from tvbo.specify.elaboration.analyses import analysis_refs
from tvbo.specify.records import as_list


def declared_sources(study) -> tuple[set, set]:
    """The analysis names and experiment ids the study declares, which a reference reading a run must name one of (:func:`undeclared_source`)."""
    from tvbo.specify.elaboration.analyses import analysis_name, study_analyses
    from tvbo.specify.sources.references import experiment_id

    return {analysis_name(a) for a in study_analyses(study)}, {experiment_id(e.id) for e in as_list(study.experiments)}


def undeclared_source(study, used, declared: tuple[set, set] | None = None) -> str | None:
    """Why the reference *used* names nothing the study declares: an analysis or an experiment it does not declare; None where it names a declared one, an ``iri`` or a cohort. *declared* is the study's :func:`declared_sources`, where the caller holds them already."""
    from tvbo.specify.sources.references import experiment_id

    analyses, experiments = declared_sources(study) if declared is None else declared
    if used.analysis is not None and str(used.analysis) not in analyses:
        return f"reads analysis {str(used.analysis)!r}, which the study does not declare"
    if used.experiment is not None and experiment_id(used.experiment) not in experiments:
        return f"reads experiment {used.experiment!r}, which the study does not declare"
    return None


def result_dependencies(experiment, source_file=None, refs=None) -> list[str]:
    """The experiments whose saved results *experiment* reads, each as the identifier it is named by, in the order found: the source of a ``from_experiment`` initial state, a ``source:`` naming ``…exp<id>`` on an observation or a parameter, and a ``used:`` reference that names an experiment of its own study wherever the experiment declares it (:meth:`SimulationExperiment.declared_references`, :func:`reference_experiment`), its study being the one *source_file*, else the experiment's own, belongs to; *refs* are its declared references when the caller has them already. A plan orders the experiment after each of them."""
    # A ``from_experiment`` initial state makes this experiment depend on another experiment's completed result (its operating point). Recorded as an ordering edge so DAG engines run the source first (Snakemake input; SLURM afterok).
    depends_on: list[str] = []
    _ini = getattr(experiment, "initial_state", None)
    if _ini is not None and str(getattr(_ini, "method", "") or "") == "from_experiment":
        _src = getattr(_ini, "source_experiment", None)
        if _src is not None:
            # ``source_experiment`` is referenced by identifier; keep the raw reference (id, key, or name) as a string. The emitter resolves it to the source's canonical workflow key, so a non-numeric key/name here does not crash and an explicit ``key`` still matches its rule/output.
            _sid = getattr(_src, "id", None)
            depends_on.append(str(_sid if _sid is not None else (getattr(_src, "name", None) or _src)))

    # A post-hoc experiment (e.g. Fig 4 input-statistics) reads a prior fit's recorded parameters/observations by sourcing ``<study>.exp<id>`` on one of its observations or parameters. That is a result dependency exactly like ``from_experiment``, so record the referenced experiment id here — otherwise a DAG engine schedules the analysis before the fit it consumes. Match ``exp<id>`` as a whole dotted segment: the bare ref (``…exp30``) and a sub-reference into a prior result (``…exp30.observations.fc``) both depend on experiment 30. Anchoring on ``$`` alone would miss the dotted sub-reference.
    _exp_ref = re.compile(r"(?:^|\.)exp(\d+)(?:\.|$)")

    def _record_source_deps(container):
        _items = container.values() if hasattr(container, "values") else (container or [])
        for _it in _items:
            _src = getattr(_it, "source", None)
            if not _src:
                continue
            for _s in _src if isinstance(_src, (list, tuple)) else [_src]:
                _sn = _s if isinstance(_s, str) else (getattr(_s, "name", None) or str(_s))
                _m = _exp_ref.search(str(_sn))
                if _m and _m.group(1) != str(getattr(experiment, "id", "")) and _m.group(1) not in depends_on:
                    depends_on.append(_m.group(1))

    _record_source_deps(getattr(experiment, "observations", None))
    _dyn = getattr(experiment, "dynamics", None)
    if _dyn is not None:
        _record_source_deps(getattr(_dyn, "parameters", None))
    _record_source_deps(getattr(experiment, "parameters", None))

    # A ``used:`` reference that names an in-study experiment is the same result dependency: the PROV ``used`` edge is the ordering edge, wherever the experiment declares it (SimulationExperiment.declared_references).
    for _ref in refs if refs is not None else getattr(experiment, "declared_references", list)():
        _id = reference_experiment(_ref, source_file or getattr(experiment, "_source_file", None))
        if _id and _id != str(getattr(experiment, "id", "")) and _id not in depends_on:
            depends_on.append(_id)
    return depends_on


def reference_experiment(ref, source_file=None) -> str | None:
    """The identifier of the experiment of this study whose result a ``used:`` reference reads: its ``experiment``, its bare id when it is spelled as a token (``exp-30`` reads ``30``), or an ``iri`` whose last segment is an experiment token (``exp-30``, ``exp30``, ``30``), as :func:`tvbo.specify.sources.containers.locate_container` reads it; ``None`` for any other reference, so a curated or dataset iri that merely contains digits names no experiment, and for an ``iri`` of another study (:func:`of_another_study`), whose experiment numbers are that study's own."""
    from tvbo.specify.sources.references import experiment_id

    named = getattr(ref, "experiment", None)
    if named is not None:
        named = str(getattr(named, "id", named))
        return experiment_id(named) or named
    return None if of_another_study(ref, source_file) else experiment_id(getattr(ref, "iri", None))


def of_another_study(ref, source_file) -> bool:
    """Whether *ref* is an ``iri`` scoped to a study other than the one *source_file* belongs to (``tvbo:exp/<study>/exp-3``, ``tvbo:ana/<study>/<name>``). Without *source_file*, or outside a study, a scoped ``iri`` is taken as this study's."""
    from tvbo.specify.sources.references import iri_scope

    owner = iri_scope(getattr(ref, "iri", None))[1]
    home = _study_names(str(Path(source_file).resolve().parent)) if owner is not None and source_file else None
    return home is not None and owner not in home


@cache
def _study_names(inside: str) -> frozenset[str] | None:
    """Every name the study holding the directory *inside* answers to (:func:`tvbo.specify.sources.study_layout.study_names`), or ``None`` when *inside* belongs to no study."""
    from tvbo.specify.sources.study_layout import study_names, study_root

    try:
        return frozenset(study_names(study_root(inside)))
    except FileNotFoundError:
        return None


def refuse_circular_bindings(study) -> None:
    """Raise where an experiment's value reads, through any chain of analyses and experiments, that experiment's own result, naming the chain.

    The walk starts at every experiment, since any reference it declares can close such a chain, a parameter's producer as much as a bound argument. An experiment reads the experiments :func:`result_dependencies` names and the analyses its declared references name (:meth:`SimulationExperiment.declared_references`); an analysis reads the experiments and analyses its own arguments' references name, a target quantity's by what its published side reads (:func:`tvbo.specify.elaboration.analyses.analysis_refs`), and a network such an argument reads is not loaded to look further. An ``iri`` scoped to another study reads none of this study's experiments.
    """
    from tvbo.specify.elaboration.analyses import analysis_name, study_analyses
    from tvbo.specify.elaboration.references import experiment_owner
    from tvbo.specify.records import as_list

    records = as_list(getattr(study, "experiments", None))
    source_file = getattr(study, "_source_file", None)
    owners = experiment_owner(records)
    analyses = {analysis_name(a): a for a in study_analyses(study)}
    edges: dict = {}

    def reads(node) -> list:
        if node not in edges:
            kind, key = node
            if kind == "experiment":
                refs = records[key].declared_references()
                experiments = result_dependencies(records[key], source_file, refs)
            else:
                refs = analysis_refs(analyses[key], getattr(study, "targets", None))
                experiments = [reference_experiment(ref, source_file) for ref in refs]
            names = [str(ref.analysis) for ref in refs if getattr(ref, "analysis", None) is not None]
            found = [("experiment", owners(e)) for e in experiments if owners(e) is not None]
            edges[node] = list(dict.fromkeys(found + [("analysis", n) for n in names if n in analyses]))
        return edges[node]

    def label(node) -> str:
        return f"experiment {records[node[1]].id}" if node[0] == "experiment" else f"analysis {node[1]!r}"

    for index in range(len(records)):
        start = ("experiment", index)
        stack, seen = [(start, [start])], {start}
        while stack:
            node, path = stack.pop()
            for after in reads(node):
                if after == start:
                    raise ValueError(
                        f"A circular binding: {' → '.join(label(n) for n in [*path, start])}. A value an experiment takes through `used:` cannot be read from its own result, which exists only once it has run; settle it on data the experiment does not produce, or state the search over its own result as a target criterion."
                    )
                if after not in seen:
                    seen.add(after)
                    stack.append((after, [*path, after]))


def experiment_key(exp: Any) -> str:
    """The canonical short key for an experiment.

    An explicit ``key`` if set, else its ``id`` (the usual identifier, e.g. ``40``), else ``name``. Used for job names, result stems, and kit paths so they read ``…-40`` rather than a generic fallback — one source of truth shared by every emitter. :func:`experiment_ids` is the wider *match* set ``--experiment`` selects by.
    """
    return str(getattr(exp, "key", None) or getattr(exp, "id", None) or getattr(exp, "name", None) or "experiment")


def experiment_ids(exp: Any) -> set[str]:
    """The identifiers an experiment can be selected by.

    Its ``key``, ``name``, ``label``, and stringified ``id`` (dropping the empty ones), plus the bare numeric id those spell — ``exp-3``, ``exp3`` and ``3`` name one experiment, and an experiment carrying only ``key: exp-3`` must still answer to ``3``.
    Normalising HERE and in ``run.analysis.order.dependencies`` is what lets the two sides of the staleness walk intersect; normalising one side only makes every dotted spelling match nothing, and an empty stale set reads exactly like a clean one.

    Shared by ``tvbo run`` and ``tvbo workflow`` so ``--experiment`` matches the same way in both.
    """
    from tvbo.specify.sources.references import experiment_id

    spellings = {
        getattr(exp, "key", None),
        getattr(exp, "name", None),
        getattr(exp, "label", None),
        str(getattr(exp, "id", "")),
    } - {None, ""}
    return spellings | {experiment_id(s) for s in spellings} - {None}


def experiment_owner(records: list):
    """A lookup from an identifier an experiment of *records* answers to (:func:`experiment_ids`) to its position, ``None`` for one none of them answers to. An experiment's own ``id`` wins over another's ``key``, ``name`` or ``label`` spelling the same, and an identifier no experiment spells exactly is read as the bare id it spells (``exp-3`` as ``3``). The lookup raises `ValueError` for one that several experiments answer to and that is no experiment's ``id``, since choosing one of them would be a guess."""
    from tvbo.specify.sources.references import experiment_id

    ids = [{str(getattr(record, "id", ""))} - {""} for record in records]
    ids = [own | {experiment_id(s) for s in own} - {None} for own in ids]
    owners: dict[str, list[int]] = {}
    for index, record in enumerate(records):
        for spelling in experiment_ids(record) - ids[index]:
            owners.setdefault(spelling, []).append(index)
    for index, own in enumerate(ids):
        owners.update(dict.fromkeys(own, [index]))

    def owner(spelling) -> int | None:
        found = owners.get(str(spelling)) or owners.get(experiment_id(spelling)) or [None]
        if len(found) > 1:
            raise ValueError(
                f"{str(spelling)!r} names several experiments, {[records[i].id for i in found]}; name the one meant by its id."
            )
        return found[0]

    return owner


def refuse_per_subject_reads_on_device(experiment, per_subject_experiments: Iterable[str] = ()) -> None:
    """Raise when *experiment*, run as one on-device cohort job, would read something one subject at a time.

    The job has no subject of its own. A ``cohort`` reference that follows the run (:meth:`SimulationExperiment.per_subject_cohorts`) would read every member at once in the cohort's order, and the result of one of *per_subject_experiments* would be read as every shard at once or as the first shard, while the batch runs in the dataset's order. A reference pinned to named members reads the same values for every subject and is not refused.
    """
    cohorts = getattr(experiment, "per_subject_cohorts", list)()
    reads = [f"cohort {c!r}" for c in cohorts] + [f"the result of per-subject experiment {s}" for s in per_subject_experiments]
    if reads:
        raise ValueError(
            f"Experiment {getattr(experiment, 'id', None)!r} sets dataset.batch_mode: on_device, which runs the cohort as one job with no subject of its own, "
            f"but it reads {', '.join(reads)} one subject at a time. Use batch_mode: fan_out, or pin the reference to the member it means with `sel: {{subject: ...}}`."
        )
