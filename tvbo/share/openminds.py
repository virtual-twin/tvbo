# Copyright © 2024 Charité Universitätsmedizin Berlin.
# SPDX-License-Identifier: EUPL-1.2

"""openMINDS v5.0 for TVBO: the runs a study dataset recorded, as an openMINDS graph, and the TVB-O document such a graph names.

openMINDS describes what was done. Each recorded run becomes a ``Simulation`` (a run of an experiment) or a ``DataAnalysis`` (a run of an analysis), with the ``Environment`` it ran in, the files it read and the files it wrote, and a run that read the container of one other run is ``wasInformedBy`` it; a study's runs are the stages of one ``WorkflowExecution`` configured by the study document. All of it is read off the provenance record a run leaves in the sidecar of the container it wrote (:mod:`tvbo.run.provenance`), so nothing in the graph is invented, and a study or experiment that was never run has no graph. Files are ``LocalFile`` nodes whose paths are relative to the directory the graph is written to.

What openMINDS has no place for, the model, network, integrator and everything else a run needs to be repeated, stays in the TVB-O document the graph names: the study or experiment file a run followed, its YAML input, which carries its checksum unless it states details of its subjects. A graph is written only while each run's document still declares what that run ran, by the digest its record holds, and importing loads the study, or the experiment as that document declares it, only while the document is the one the graph was written from, those details apart, and the experiment the one its runs ran, so the round trip loses nothing.

Who the data a run read are of is stated where openMINDS holds it, on the subject and not on the run: the files of one subject, or of a whole cohort, are a ``FileBundle`` grouped by that ``Subject`` or ``SubjectGroup``, and the bundle is an input of the run (:class:`_Participants`). A subject or cohort that names its own openMINDS record by ``iri`` is referred to by it; any other is described from what the study document states.

The graph is built and validated with openMINDS' own library, ``openminds`` (the ``openminds`` extra), and a graph that does not validate is never written. No ``DatasetVersion``, ``ModelVersion`` or ``WorkflowRecipeVersion`` is written: openMINDS requires contributors, release dates and, for a dataset, an ethics jurisdiction, which TVB-O does not record.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
from dataclasses import dataclass
from datetime import datetime
from functools import cached_property
from pathlib import Path
from typing import Any
from urllib.parse import unquote

logger = logging.getLogger(__name__)

__all__ = ["to_openminds", "study_from_openminds", "experiment_from_openminds", "load_openminds"]

_FORMATS = {
    ".yaml": "application_yaml",
    ".yml": "application_yaml",
    ".h5": "application_x_netcdf",
    ".nc": "application_x_netcdf",
    ".json": "application_json",
    ".tsv": "text_tab_separated_values",
    ".csv": "text_csv",
}
"""The openMINDS content type of a file a run reads or writes, by suffix; a result container is netCDF-4 in HDF5."""

_NETWORK_FORMATS = _FORMATS | {".h5": "application_x_hdf"}
"""The same for the files of a dataset, whose arrays are plain HDF5."""


def _openminds():
    """The ``openminds`` library with its v5.0 modules, imported when a graph is built or read, since it is an optional dependency."""
    try:
        import openminds
        import openminds.v5
    except ImportError as e:
        raise ImportError("openMINDS export and import need the `openminds` package: pip install 'tvbo[openminds]'") from e
    return openminds


def to_openminds(
    owner,
    filepath: str | os.PathLike | None = None,
    results: str | os.PathLike | None = None,
    subject_details: bool = False,
) -> dict:
    """The openMINDS graph of the runs *owner* recorded, as JSON-LD, also written to *filepath* when given.

    *owner* is a ``SimulationStudy``, whose graph holds the runs of every study of its tree and one ``WorkflowExecution`` with them all as stages, configured by the study document, or a ``SimulationExperiment``, whose graph holds its own runs: of the experiment as its file declares it, or, for one loaded from the sidecar of a container, of the run that wrote it. Each study's runs are read where ``tvbo run`` puts them (:func:`tvbo.run.study.run.run_tree`); *results* is the directory the runs wrote into when they were redirected, as ``tvbo run -o`` or the results directory of ``SimulationStudy.run(root=...)``. Paths in the graph are relative to the directory of *filepath*, or of the document the runs followed when the graph is not written, so a graph file is read back from wherever it was written.

    A graph is made to be published, so it holds no sex, age or diagnosis of a subject, nor of a cohort, unless *subject_details* asks for them.

    Raises:
        ValueError: *owner* was not loaded from a file, has no recorded run, its document no longer declares what a run ran, or its graph does not validate against openMINDS.
        FileNotFoundError: The document the runs followed is not where their records name it.
    """
    from tvbo.specify.datamodel import SimulationStudy
    from tvbo.specify.sources.files import placed

    om = _openminds()
    study = isinstance(owner, SimulationStudy)
    name = getattr(owner, "citekey", None) or getattr(owner, "key", None) or getattr(owner, "id", None)
    what = f"{type(owner).__name__} {'' if name is None else name}".strip()
    if getattr(owner, "_source_file", None) is None:
        raise ValueError(
            f"{what} was not loaded from a file, so it has no recorded run: save it, run it with `tvbo run <file>`, and export it from that file."
        )
    spec = Path(owner._source_file).resolve()
    own = None if study else _own_run(owner, spec)
    sources = [(spec.parent, own)] if own is not None else _sources(owner, spec, results, study)
    runs = _runs(sources, None if study else _recorded_as(owner), what, spec)
    if own is not None:
        runs = [run for run in runs if run.sidecar.resolve() == spec]
    declared = _verify(runs, spec)
    frame = placed(filepath).parent if filepath is not None else sources[0][1].parent
    computations = _computations(runs, declared, frame, what, subject_details)
    if study:
        configuration = om.v5.core.Configuration(
            configuration=_configuration(spec, subject_details),
            format=om.v5.core.ContentType.application_yaml,
            lookup_label=_relative(spec, frame),
        )
        collection = om.Collection(om.v5.computation.WorkflowExecution(configuration=configuration, stages=computations))
    else:
        collection = om.Collection(*computations)
    failures = collection.validate()
    if failures:
        listed = "; ".join(
            f"{collection.nodes[node].type_.rsplit('/', 1)[-1]} {node}: {', '.join(m for ms in found.values() for m in ms)}"
            for node, found in failures.items()
        )
        raise ValueError(f"the openMINDS graph of {what} does not validate, so it is not written: {listed}")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(filepath) if filepath is not None else Path(tmp) / "graph.jsonld"
        collection.save(str(path))
        return json.loads(path.read_text(encoding="utf-8"))


def _configuration(spec: Path, subject_details: bool) -> str:
    """What the ``Configuration`` of a study's graph holds of the document *spec*: its text, or, where that states details of its subjects the graph is not to hold, :func:`_without_details`, with a warning that says so."""
    if subject_details or not _states_details(spec):
        return spec.read_text(encoding="utf-8")
    logger.warning(
        f"the openMINDS graph names {spec.name} and does not quote it, since it states details of its subjects, which a graph holds only with `subject_details`."
    )
    return _without_details(spec)


def _states_details(document: Path) -> bool:
    """Whether the TVB-O file *document* states details of its subjects, which a checksum of the whole file would let a reader find by trying values."""
    from tvbo.specify.sources.cohort import states_subject_details
    from tvbo.specify.sources.yaml_loader import load_as_dict

    return states_subject_details(load_as_dict(str(document)))


def _without_details(document: Path) -> str:
    """The checksum of what the TVB-O file *document* declares, every include expanded, without the details of its subjects, as a YAML mapping. The files a curated entry names count relative to the database, so the checksum is the same wherever ``tvbo`` is installed."""
    from tvbo.explore.database import DATABASE_ROOT
    from tvbo.specify.sources.cohort import without_subject_details
    from tvbo.specify.sources.yaml_loader import load_as_dict

    declared = json.dumps(without_subject_details(load_as_dict(str(document))), default=str)
    installed = json.dumps(f"{DATABASE_ROOT.resolve()}{os.sep}")[1:-1]
    declared = declared.replace(installed, "")
    return f"without_subject_details: {{sha256: {hashlib.sha256(declared.encode()).hexdigest()}}}\n"


@dataclass(frozen=True)
class _Run:
    """One recorded run, every file its record names resolved: the label :func:`tvbo.run.provenance.read_records` keys it by, its record, the document it followed, or ``None`` for a record that names none, the container and sidecar it wrote, and the containers it used."""

    label: str
    record: dict
    plan: Path | None
    container: Path
    sidecar: Path
    used: tuple[Path, ...]

    @classmethod
    def of(cls, label: str, record: dict) -> _Run:
        """The run *record* describes, its files named relative to the root it states."""
        act, ent = record["act"], record["ent"]
        root = Path(ent["root"])
        return cls(
            label,
            record,
            _located(act["plan"], root) if act.get("plan") else None,
            _located(ent["container"], root),
            _located(ent["sidecar"], root),
            tuple(_located(used, root) for used in act.get("used") or ()),
        )


def _sources(owner, spec: Path, results, study: bool) -> list[tuple[Path, Path]]:
    """Where the runs of *owner*, loaded from *spec*, are recorded: ``(results directory, document)`` once per place, *owner*'s first, then, for a study, each nested study's where :func:`tvbo.run.study.run.run_tree` ran it (:func:`tvbo.run.study.run.nested_places`): below the root *results* belongs to, or, where it holds no results of any of them, as under ``tvbo run -o``, which moves *owner*'s own results alone, each in its own directory."""
    from tvbo.run.study.options import results_root
    from tvbo.run.study.run import nested_places
    from tvbo.specify.sources.study_layout import role_root

    base = role_root("results", Path(results).resolve()) if results is not None else None
    nested = [(source, root) for *_, source, root in nested_places(owner, str(spec), base)] if study else []
    if not any(results_root(source, None, base=root).is_dir() for source, root in nested):
        nested = [(source, None) for source, _ in nested]
    places = [(results_root(str(spec), results), spec)]
    places += [(results_root(source, None, base=root), Path(source).resolve()) for source, root in nested]
    return list(dict.fromkeys(places))


def _recorded_as(experiment):
    """Whether a run IRI names *experiment*, as a predicate on the IRI: the experiment's own IRI (:func:`tvbo.run.study.recording.experiment_iri`) for one taken from a study, and for one in a file of its own that IRI under any study name, since a workflow kit written anew may state another name than the runs it already holds are recorded under."""
    from tvbo.run.study.recording import experiment_iri

    if study := getattr(experiment, "_study_id", None):
        own = experiment_iri(study, experiment)
        return lambda iri: iri == own
    before, after = experiment_iri("\0", experiment).split("\0")
    return lambda iri: iri is not None and iri.startswith(before) and iri.endswith(after)


def _own_run(experiment, spec: Path) -> Path | None:
    """The document the run that wrote a container followed, when *spec*, which *experiment* was loaded from, is the sidecar of that container; ``None`` for any other file.

    Raises:
        ValueError: The record names no document its run followed, as records written before runs named one do not.
    """
    from tvbo.run.provenance import recorded_root

    record = experiment.provenance if spec.with_suffix(".h5").is_file() else None
    if record is None or not record.activities or not record.activities[0].iri:
        return None
    activity = record.activities[0]
    if not (activity.plan and record.root):
        raise ValueError(
            f"the record in {spec.name} names no document its run followed, as records written before runs named one do not: rerun the study or experiment file it ran, and export that."
        )
    return _located(activity.plan, recorded_root(spec, record.root))


def _runs(sources: list, is_own, what: str, spec: Path) -> list[_Run]:
    """The recorded runs of *sources* (:func:`_sources`): the records whose plan is a document of their place, narrowed to those whose run IRI the predicate *is_own* holds for where it is given. Without *is_own*, a study's, what is there and cannot be told to be its run is logged as left out: a record naming no document, and a container holding no record, as one gathered (``tvbo workflow finalize``) from parts without a record holds none.

    Raises:
        FileNotFoundError: A document is not where its records name it.
        ValueError: No run was recorded; the message names what the records there followed instead, and where runs sampled with ``--limit`` went.
    """
    from tvbo.run.provenance import read_records
    from tvbo.run.study.options import sampled_roots
    from tvbo.specify.sources.files import placed

    runs, others, unplanned, unrecorded = [], set(), set(), set()
    documents: dict[Path, set[Path]] = {}
    for results_dir, document in sources:
        if not document.is_file():
            raise FileNotFoundError(f"the runs of {what} followed {document}, which is not there.")
        documents.setdefault(results_dir, set()).add(document)
    for results_dir, followed in documents.items():
        found = [_Run.of(label, record) for label, record in read_records(results_dir, results_dir).items()]
        unrecorded |= {placed(path) for path in results_dir.glob("*_result.h5")} - {run.container for run in found}
        for run in found:
            if run.plan in followed and (is_own is None or is_own(run.record["ent"]["produced_by"])):
                runs.append(run)
            elif run.plan is None:
                unplanned.add(run.sidecar)
            elif run.plan not in followed:
                others.add(str(run.plan))
    unattributed = []
    if unplanned:
        unattributed.append(
            f"{len(unplanned)} record(s) there name no document their run followed, as records written before runs named one do not: rerun them."
        )
    if unrecorded:
        unattributed.append(
            f"{', '.join(sorted(path.name for path in unrecorded))} there hold no record of a run, as a container gathered without a spec or from parts without a record holds none."
        )
    if runs:
        if is_own is None and unattributed:
            logger.warning(
                f"the openMINDS graph of {what} leaves out results it cannot attribute to a run. {' '.join(unattributed)}"
            )
        return runs
    searched = sorted(documents)
    sampled = [str(found) for where in searched for found in sampled_roots(where)]
    notes = [
        f"no recorded run of {what} under {', '.join(map(str, searched))}: an openMINDS graph describes what was run, so run it first with `tvbo run {spec}`, and name the directory a redirected run wrote into as `results=`."
    ]
    absent = sorted(path for path in others if not Path(path).is_file())
    if held := sorted(others.difference(absent)):
        notes.append(f"Runs recorded there followed {', '.join(held)}: export that document.")
    if absent:
        notes.append(
            f"Runs recorded there followed {', '.join(absent)}, which is not there, as when the results of a workflow kit were copied without the kit: export them from the kit."
        )
    notes += unattributed
    if sampled:
        notes.append(
            f"{', '.join(sampled)} holds runs sampled with `--limit`, which ran part of the experiment and are not runs of it."
        )
    raise ValueError(" ".join(notes))


def _verify(runs: list[_Run], spec: Path) -> dict[Path, _Declared]:
    """What each of *runs* ran, by the container it wrote, as its document declares it (:class:`_Declared`), refusing runs whose document no longer declares what they ran: an experiment's run by the digest its record holds of the experiment as it ran (:func:`tvbo.run.provenance.digests_of_a_run`), an analysis's by whether its container is still declared and by the digest of its declaration the container's sidecar holds (:func:`tvbo.run.study.manifest.container_problems`).

    Raises:
        ValueError: A run's document declares something else now, or an experiment's record holds no digest of what it ran.
    """
    from tvbo.run.provenance import digests_of_a_run
    from tvbo.run.study.manifest import container_problems
    from tvbo.specify.sources.references import iri_scope

    documents: dict[Path, Any] = {}
    containers: dict[tuple, dict[str, str | None]] = {}
    experiments: dict[tuple, tuple[set[str], _Declared]] = {}
    declared: dict[Path, _Declared] = {}
    changed: list[str] = []
    for run in runs:
        kind, study, name = iri_scope(run.record["act"]["iri"])
        if run.plan not in documents:
            documents[run.plan] = _load(run.plan)
        held = documents[run.plan]
        recorded = run.record["ent"].get("experiment_yaml_hash")
        if kind == "ana":
            place = (run.plan, study, run.container.parent)
            owner = _declaring_study(held, run.plan, study)
            if place not in containers:
                containers[place] = container_problems(owner, run.container.parent, run.plan)
            problem = containers[place].get(name, f"{run.plan} declares no analysis {name!r} any more")
            if problem is not None:
                changed.append(f"{run.label}: {problem}")
            else:
                declared[run.container] = _Declared.analysis(owner, name, run.plan)
        elif recorded is None:
            changed.append(
                f"{run.label}: its record holds no digest of an experiment, as a run of part of one (`--limit`, `--shard`, `--pin`, `--max-iterations`) or of a rendered script (`--rendered`) holds none"
            )
        else:
            if (run.plan, study, name) not in experiments:
                experiment = _declared_experiment(held, run.plan, study, name)
                experiments[run.plan, study, name] = digests_of_a_run(experiment), _Declared.experiment(experiment)
            digests, reads = experiments[run.plan, study, name]
            if recorded not in digests:
                changed.append(f"{run.label}: the experiment {run.plan} declares is not the one this run ran")
            else:
                declared[run.container] = reads
    if changed:
        raise ValueError(
            f"the graph would describe runs their document no longer declares: {'; '.join(changed)}. Rerun them with `tvbo run {spec}` and export again."
        )
    return declared


@dataclass(frozen=True)
class _Declared:
    """What the document of a run declares it read: the ``used:`` references, each dataset target's owner and query, the datasets a ``cohort`` is declared in, and the directory their relative paths are read from."""

    references: list
    targets: list
    datasets: list
    source_dir: Path | None

    @classmethod
    def experiment(cls, experiment) -> _Declared:
        """What *experiment* reads, dataset targets (``source: [dataset.subject.<measure>]``) included."""
        context = experiment.reference_context()
        targets = [
            (experiment.dataset, getattr(experiment.observations[name], "query", None))
            for name in experiment.dataset_observation_targets
        ]
        return cls(experiment.declared_references(), targets, context["datasets"], context["source_dir"])

    @classmethod
    def analysis(cls, study, name: str, plan: Path) -> _Declared:
        """What the analysis *name* of *study*, held by the document *plan*, reads."""
        from tvbo.specify.elaboration.analyses import analysis_name, analysis_refs, study_analyses
        from tvbo.specify.records import as_list

        found = next(a for a in study_analyses(study) if analysis_name(a) == name)
        source_dir = Path(getattr(study, "_source_file", None) or plan).parent
        return cls(analysis_refs(found, study.targets), [], as_list(study.datasets), source_dir)

    @cached_property
    def cohort_references(self) -> list:
        """The references that name a ``cohort``, those of the networks *references* names by ``iri`` included, since what such a network reads, its reader reads."""
        from tvbo.run.analysis.digests import networks_named

        networks = networks_named(self.references, self.source_dir).values()
        refs = self.references + [ref for _, network in networks for ref in network.declared_references()]
        return [ref for ref in refs if getattr(ref, "cohort", None)]


@dataclass(frozen=True)
class _Read:
    """What a run read of one dataset: the file *query* finds of one *subject*, of its *session* where the run was of one or the query fixes one, or, where *subject* is ``None``, that of every member of *cohort*. *source_dir* is where the dataset's relative paths are read from."""

    dataset: Any
    cohort: Any
    query: Any
    source_dir: Path | None
    subject: str | None = None
    session: str | None = None

    @property
    def key(self) -> tuple[str, str | None]:
        """The dataset's identifier and the directory its files are under, which one dataset reached through a study and through its experiment shares, and datasets of one name in two studies of a tree do not."""
        from tvbo.specify.sources.cohort import dataset_root

        root = os.path.normpath(dataset_root(self.dataset, self.source_dir)) if self.dataset.bids_root else None
        return str(self.dataset.dataset_id), root

    @property
    def label(self) -> str:
        """Whose files these are, by BIDS entities."""
        return f"cohort-{self.cohort.cohort_id}" if self.subject is None else _state_label(self.subject, self.session)

    def files(self) -> list[Path]:
        """The files of the one subject, its sidecar and the arrays that names. A whole cohort's are left to its bundle: their names would state the member list, which a study may keep in a file of its own.

        Raises:
            FileNotFoundError: The subject's file is not here.
        """
        from tvbo.specify.sources import cohort as cohorts

        if self.subject is None:
            return []
        root = cohorts.dataset_root(self.dataset, self.source_dir)
        sidecar = cohorts.subject_file(root, self.subject, *cohorts.query_entities(self.query), session=self.session)
        return [sidecar, *cohorts.sidecar_companions(sidecar)]

    def tables(self) -> list[Path]:
        """The phenotype tables a cohort admitted by a rule takes its members from (:func:`tvbo.specify.sources.cohort.phenotype_tables`)."""
        from tvbo.specify.sources.cohort import phenotype_tables

        return [] if self.cohort is None else phenotype_tables(self.dataset, self.cohort, self.source_dir)


def _reads(run: _Run, declared: _Declared) -> list[_Read]:
    """What *run* read of the datasets *declared* names, by the rules it read them with: the subject and session its container is named for, a session the query fixes in place of the run's, and for a reference to a cohort the members it pins or follows (:func:`tvbo.specify.sources.cohort.members_read`)."""
    from tvbo.explore.database import stem_entities
    from tvbo.specify.sources import cohort as cohorts

    entities, source_dir = stem_entities(run.container.stem), declared.source_dir
    subject, session = entities.get("sub"), entities.get("ses")

    def session_read(query, running):
        return cohorts.query_entities(query)[0].get("ses", running)

    found = [
        _Read(dataset, None, query, source_dir, subject, session_read(query, session))
        for dataset, query in declared.targets
        if subject is not None
    ]
    for ref in declared.cohort_references:
        dataset, cohort = cohorts.find_cohort(declared.datasets, ref.cohort)
        follows = cohorts.follows_run(ref)
        if follows and subject is None:
            members = [None]
        else:
            members, _ = cohorts.members_read(ref, declared.datasets, subject, source_dir)
        read_of = session_read(ref.query, session if follows else None)
        found += [_Read(dataset, cohort, ref.query, source_dir, m, None if m is None else read_of) for m in members]
    return found


class _Undescribed(ValueError):
    """The study document does not state something openMINDS requires of a subject, a cohort or its files."""


class _Participants:
    """The openMINDS records of the subjects and cohorts of *reads*, what a graph's runs read, each made once.

    ``Simulation`` and ``DataAnalysis`` take files as input and no subjects, so a run is linked to its subjects through a ``FileBundle`` grouped by them, part of the repository their dataset names. A record that states an ``iri`` is openMINDS' own and is referred to by it, never described a second time. Any other subject is described from its ``Subject`` entry, by its identifier alone where the dataset lists none, with one ``SubjectState`` per session, and a cohort from its members' entries and its ``diagnosis``. Sex, age and diagnosis are taken only with *subject_details*.
    """

    def __init__(self, reads: list[_Read], subject_details: bool = False):
        self.subject_details = subject_details
        self.sessions: dict[tuple, dict[str, None]] = {}
        for read in reads:
            if read.session is not None:
                self.sessions.setdefault((read.key, read.subject), {})[read.session] = None
        self.made: dict[tuple, Any] = {}
        self.listed: dict[int, dict] = {}
        self.groups: dict[int, Any] = {}

    def entries(self, read: _Read) -> dict:
        """The subjects the dataset of *read* lists, read once: whole with ``subject_details``, else by what a graph may always say of them, and of a subject kept in a ``subjects_file`` only its identifier and ``species``, since the record an ``iri`` leads to may state the rest."""
        from tvbo.specify.datamodel import Subject
        from tvbo.specify.sources.cohort import PUBLISHABLE, dataset_subjects

        if id(read.dataset) not in self.listed:
            listed = dataset_subjects(read.dataset, read.source_dir)
            if not self.subject_details:
                slots = ("species",) if read.dataset.subjects_file else PUBLISHABLE
                listed = {
                    subject: Subject(
                        subject_id=subject, **{slot: held for slot in slots if (held := getattr(entry, slot, None))}
                    )
                    for subject, entry in listed.items()
                }
            self.listed[id(read.dataset)] = listed
        return self.listed[id(read.dataset)]

    def bundle(self, read: _Read):
        """The ``FileBundle`` of what *read* names, one per cohort or per subject and session, a session's grouped by the subject's state in it too.

        Raises:
            _Undescribed: The dataset names no ``repository``, or its subjects state no ``age_category``.
        """
        core, terms = _openminds().v5.core, _openminds().v5.controlled_terms
        if not read.dataset.repository:
            raise _Undescribed(
                f"dataset {str(read.dataset.dataset_id)!r} states no `repository`, which openMINDS requires of its files"
            )
        if read.subject is None:
            owners = [self.group(read)]
        else:
            owners = [subject := self.subject(read)]
            if isinstance(subject, core.Subject) and read.session is not None:
                owners += [state for state in subject.studied_states if state.lookup_label == read.label]
        key = ("bundle", read.key, read.label, *map(id, owners))
        if key not in self.made:
            self.made[key] = core.FileBundle(
                name=read.label,
                is_part_of=_record(read.dataset.repository, core.FileRepository),
                grouped_by=owners,
                grouping_types=[terms.FileBundleGrouping.by_name("subject group" if read.subject is None else "subject")],
            )
        return self.made[key]

    def join(self, read: _Read) -> None:
        """State on the subject of *read* that it is part of the cohort it was read as a member of; one referred to by ``iri`` states that in its own record. A cohort whose members the study keeps in a file or admits by a rule (:func:`tvbo.specify.sources.cohort.lists_from_file`) is not named, since the subjects naming it would spell out that list. Without ``subject_details`` none is, since even its identifier can name the condition its members share.

        Raises:
            _Undescribed: The cohort cannot be described (:meth:`group`).
        """
        from tvbo.specify.sources.cohort import lists_from_file

        if not self.subject_details or read.subject is None or read.cohort is None or lists_from_file(read.cohort):
            return
        subject = self.subject(read)
        if not isinstance(subject, _openminds().v5.core.Subject):
            return
        group = self.group(read)
        held = subject.is_part_of or []
        if not any(group is other for other in held):
            subject.is_part_of = [*held, group]

    def subject(self, read: _Read):
        """The ``Subject`` *read* is of, or a reference to the record its entry names by ``iri``.

        Raises:
            _Undescribed: Neither its entry nor the dataset states an ``age_category``.
        """
        key = ("subject", read.key, read.subject)
        if key not in self.made:
            entry = self.entries(read).get(read.subject)
            iri = getattr(entry, "iri", None)
            core = _openminds().v5.core
            self.made[key] = _record(iri, core.Subject) if iri else self._described(read, entry)
        return self.made[key]

    def _described(self, read: _Read, entry):
        """The ``Subject`` *read* is of as its *entry* describes it, its age and diagnosis in the state of each session it declares or was run for, since openMINDS records both there."""
        from tvbo.specify.records import keyed_items

        core, terms = _openminds().v5.core, _openminds().v5.controlled_terms
        age = getattr(entry, "age", None)
        if age is not None:
            years = core.QuantitativeValue(value=float(age), unit=terms.UnitOfMeasurement.by_name("year"))
            age = core.SpecimenAge(age=years, reference=terms.AgeReference.by_name("birth"))
        declared = keyed_items(getattr(entry, "sessions", None), "sessions")
        sessions = {str(getattr(s, "session_id", None) or key).removeprefix("ses-"): None for key, s in declared}
        sessions |= self.sessions.get((read.key, read.subject), {})
        return core.Subject(
            lookup_label=_state_label(read.subject),
            internal_identifier=read.subject,
            biological_sex=_sex(entry),
            species=_species(read.dataset, entry),
            studied_states=[
                core.SubjectState(
                    lookup_label=_state_label(read.subject, session),
                    age_category=_age_category(read.dataset, entry),
                    age=age,
                    pathologies=_diseases(entry),
                )
                for session in sessions or [None]
            ],
        )

    def group(self, read: _Read):
        """The ``SubjectGroup`` of the cohort of *read* (:meth:`_group`), its members resolved once."""
        if id(read.cohort) not in self.groups:
            self.groups[id(read.cohort)] = self._group(read)
        return self.groups[id(read.cohort)]

    def _group(self, read: _Read):
        """The ``SubjectGroup`` of the cohort of *read*, one for every copy of a cohort with the same members, or a reference to the record it names by ``iri``: how many members it has, the species and age categories among them, and, with ``subject_details``, their sexes and the ``diagnosis`` it states of every one. Without them it goes by its identifier alone, since its label and description may name the condition in words. No member is named.

        Raises:
            _Undescribed: Neither a member's entry nor the dataset states an ``age_category``.
        """
        from tvbo.specify.sources.cohort import by_identifier, cohort_members

        core, dataset = _openminds().v5.core, read.dataset
        cohort = read.cohort if self.subject_details else by_identifier(read.cohort)
        if cohort.iri:
            return self.made.setdefault(("cohort", cohort.iri), _record(cohort.iri, core.SubjectGroup))
        admitted = cohort_members(dataset, cohort, read.source_dir)
        key = ("cohort", read.key, str(cohort.cohort_id), *admitted)
        if key in self.made:
            return self.made[key]
        members = [self.entries(read).get(member) for member in admitted]
        name = str(cohort.label or cohort.cohort_id)
        self.made[key] = core.SubjectGroup(
            lookup_label=name,
            internal_identifier=str(cohort.cohort_id),
            additional_remarks=cohort.description,
            number_of_subjects=len(members),
            biological_sexes=_distinct(_sex(member) for member in members) or None,
            species=_distinct(_species(dataset, member) for member in members),
            studied_states=[
                core.SubjectGroupState(
                    lookup_label=name,
                    age_categories=_distinct(_age_category(dataset, member) for member in members),
                    pathologies=_diseases(cohort),
                )
            ],
        )
        return self.made[key]


def _state_label(subject: str, session: str | None = None) -> str:
    """A subject, or one session of it, by its BIDS entities."""
    return f"sub-{subject}" if session is None else f"sub-{subject}_ses-{session}"


def _record(iri: str, kind: type):
    """A reference to the openMINDS record of *kind* that *iri*, a CURIE or a URL, names, for a graph that does not hold it."""
    from openminds.base import Link

    from tvbo.specify.datamodel.dialect import expand_curie

    return Link(expand_curie(iri), allowed_types=[kind])


def _distinct(terms) -> list:
    """*terms* by name, each once, in the order they are first met, ``None`` left out."""
    return list({term.name: term for term in terms if term is not None}.values())


def _sex(entry):
    """The ``BiologicalSex`` a subject's *entry* states, or ``None`` where it states none or ``other``, which openMINDS has no term for."""
    sex = str(getattr(entry, "sex", None) or "")
    return _openminds().v5.controlled_terms.BiologicalSex.by_name(sex) if sex in ("male", "female") else None


def _species(dataset, entry):
    """The ``Species`` of a subject: what its *entry* states, else *dataset*, else ``Homo sapiens``, as BIDS reads a participant without one."""
    name = str(getattr(entry, "species", None) or dataset.species or "homo sapiens")
    kind = _openminds().v5.controlled_terms.Species
    return kind.by_name(name, case_sensitive=False) or kind(name=name)


def _age_category(dataset, entry):
    """The ``AgeCategory`` of a subject: what its *entry* states, else *dataset*.

    Raises:
        _Undescribed: Neither states one.
    """
    stated = getattr(entry, "age_category", None) or dataset.age_category
    if not stated:
        raise _Undescribed(
            f"dataset {str(dataset.dataset_id)!r} states no `age_category`, for all its subjects or on each, which openMINDS requires"
            + (", and one in its `subjects_file` is taken only with `subject_details`" if dataset.subjects_file else "")
        )
    return _openminds().v5.controlled_terms.AgeCategory.by_name(str(stated).replace("_", " "))


def _diseases(record) -> list | None:
    """The ``Disease`` of each ``diagnosis`` term of *record*, a subject's entry or a cohort: the library's own where its ontology identifier is the term's, else one named by the term and identified by its IRI."""
    from tvbo.specify.datamodel.dialect import compact_curie, expand_curie

    kind, iri_type = _openminds().v5.controlled_terms.Disease, _openminds().IRI
    known = {
        str(getattr(term.preferred_ontology_identifier, "value", term.preferred_ontology_identifier)): term
        for term in kind.instances()
    }
    found = []
    for code in getattr(record, "diagnosis", None) or ():
        iri = expand_curie(code)
        found.append(known.get(iri) or kind(name=compact_curie(iri), preferred_ontology_identifier=iri_type(iri)))
    return found or None


def _located(name: str, root: Path) -> Path:
    """The file a record names *name*: relative to the dataset *root*, or absolute (:func:`tvbo.run.provenance.entity_name`)."""
    from tvbo.specify.sources.files import placed

    return placed(root / name)


def _relative(path: Path, frame: Path) -> str:
    """*path* as a graph names it: relative to *frame*, the directory the graph is written to, in POSIX form."""
    return Path(os.path.relpath(path, frame)).as_posix()


def _computations(
    runs: list[_Run], declared: dict[Path, _Declared], frame: Path, what: str, subject_details: bool = False
) -> list:
    """One ``Simulation`` or ``DataAnalysis`` per run of *runs*, its inputs the TVB-O document it followed, always the first (:func:`_followed`), the containers it read, and what it read of the datasets its declaration in *declared* names (:func:`_subject_inputs`), every file named relative to *frame*.

    Each is identified by the IRI of its run, the run's container stem appended where one run wrote several. A file several runs read or write is one ``LocalFile``, so the container one run wrote is the very node the next run read, and a document carries its checksum, so an importer can tell it is still the file the graph describes, unless it states details of its subjects (:func:`_states_details`). openMINDS lets a computation be ``wasInformedBy`` one other, so a run that read the container of exactly one other run names it there; a run that read several is linked to them through those shared input files alone.

    Raises:
        ValueError: Two runs have one IRI, as those of two studies of a tree that go by the same name do, so the graph would hold only one of them.
    """
    from tvbo.run.provenance import digest_of
    from tvbo.specify.sources.references import iri_scope

    computation = _openminds().v5.computation
    environments: dict[tuple, Any] = {}
    files: dict[Path, Any] = {}

    def file(path: Path, formats: dict[str, str] = _FORMATS):
        if path not in files:
            files[path] = _file(_relative(path, frame), formats)
        return files[path]

    subject_inputs = _subject_inputs(runs, declared, file, what, subject_details)
    for document in {run.plan for run in runs}:
        if subject_details or not _states_details(document):
            checksum = digest_of(document)
            file(document).hash = _hash(checksum.algorithm, checksum.value)
    made: dict[Path, Any] = {}
    for run in sorted(runs, key=lambda run: (run.label, str(run.container))):
        act, ent = run.record["act"], run.record["ent"]
        result = file(run.container)
        result.hash = _hash(*next(iter(ent["digest"].items()))) if ent.get("digest") else None
        kind = computation.DataAnalysis if iri_scope(act.get("iri"))[0] == "ana" else computation.Simulation
        made[run.container] = kind(
            id=_run_id(act["iri"], run.label),
            lookup_label=run.label,
            description=f"Run as `{act['command']}`." if act.get("command") else None,
            start_time=_instant(act.get("started_at")),
            end_time=_instant(act.get("ended_at")),
            environment=_environment(run.record["env"], run.record["soft"], environments),
            inputs=[file(run.plan), *map(file, run.used), *subject_inputs[run.container]],
            outputs=[result, file(run.sidecar)],
        )
    identified: dict[str, Path] = {}
    for container, made_by in made.items():
        if (other := identified.setdefault(made_by.id, container)) != container:
            raise ValueError(
                f"the runs that wrote {other} and {container} are both recorded as {made_by.id}, so a graph would hold only one of them: give each study a `citekey` of its own and rerun them."
            )
    for run in runs:
        informed = [made[used] for used in run.used if used in made]
        if len(informed) == 1:
            made[run.container].was_informed_by = informed[0]
    return list(made.values())


def _subject_inputs(
    runs: list[_Run], declared: dict[Path, _Declared], file, what: str, subject_details: bool
) -> dict[Path, list]:
    """The inputs each of *runs* has from the datasets it read, by the container it wrote: the files of the subjects it read and the phenotype tables that admitted them, made by *file*, by name and place alone, and the ``FileBundle`` that says whose they are (:class:`_Participants`).

    What cannot be told is left out of the graph of *what*, with one warning that says why: a dataset that does not state what openMINDS requires, and files or member lists that are not here, as when the results alone were copied from a cluster.
    """
    untold: dict[str, None] = {}

    def told(make, otherwise):
        try:
            return make()
        except (LookupError, OSError, ValueError) as e:
            untold[str(e)] = None
            return otherwise

    reads = {run.container: told(lambda run=run: _reads(run, declared[run.container]), []) for run in runs}
    participants = _Participants([read for found in reads.values() for read in found], subject_details)
    inputs: dict[Path, list] = {}
    for container, found in reads.items():
        paths = [path for read in found for find in (read.files, read.tables) for path in told(find, [])]
        nodes = [file(path, _NETWORK_FORMATS) for path in paths]
        for read in found:
            if bundle := told(lambda read=read: participants.bundle(read), None):
                nodes.append(bundle)
                told(lambda read=read: participants.join(read), None)
        inputs[container] = list({id(node): node for node in nodes}.values())
    if untold:
        logger.warning(
            f"the openMINDS graph of {what} does not say whose data its runs read, or not all of it: {'; '.join(untold)}."
        )
    return inputs


def _run_id(iri: str, label: str) -> str:
    """The node IRI of the run *iri* names, a ``tvbo:`` CURIE written out and encoded (:func:`tvbo.explore.database.encoded_iri`), with the container stem appended when *label* keys one container of several (``<label>/<stem>``)."""
    from tvbo.explore.database import encoded_iri
    from tvbo.specify.datamodel.dialect import expand_curie

    _, _, stem = label.partition("/")
    return encoded_iri(expand_curie(f"{iri}/{stem}" if stem else iri))


def _file(path: str, formats: dict[str, str]):
    """The ``LocalFile`` at *path*, relative to the directory the graph is written to, with the content type *formats* gives its suffix."""
    core = _openminds().v5.core
    content = formats.get(Path(path).suffix.lower())
    return core.LocalFile(name=Path(path).name, path=path, format=getattr(core.ContentType, content) if content else None)


def _hash(algorithm: str, value: str):
    """The ``Hash`` of a checksum, by its function name and hex digest."""
    return _openminds().v5.core.Hash(algorithm=algorithm, digest=value)


def _environment(env: dict, soft: dict, made: dict):
    """The ``Environment`` a record names, once per distinct environment: its machine as the ``HardwareSystem``, its interpreter and package versions as a JSON ``Configuration``."""
    from tvbo.run.provenance import package_versions

    v5 = _openminds().v5
    settings = {
        "python": env.get("version"),
        "environment_type": env.get("environment_type"),
        "packages": package_versions(soft),
    }
    configuration = json.dumps(settings, sort_keys=True)
    key = (env.get("name"), env.get("platform"), env.get("description"), configuration)
    if key not in made:
        made[key] = v5.computation.Environment(
            name=env.get("name"),
            description=env.get("description"),
            hardware=v5.computation.HardwareSystem(name=env.get("platform")),
            configuration=v5.core.Configuration(configuration=configuration, format=v5.core.ContentType.application_json),
        )
    return made[key]


def _instant(stamp: str | None) -> datetime | None:
    """A recorded ISO 8601 time, or ``None`` when the record states none, which validation then names."""
    return datetime.fromisoformat(stamp) if stamp else None


def _read(source, root: Path | str | None) -> tuple[list, Path | str | None]:
    """The nodes of a graph given as a path or as JSON-LD, and the directory its paths are relative to: *root*, else the directory of the graph file, a link's own where git-annex holds the file."""
    from tvbo.specify.sources.files import placed

    collection = _openminds().Collection()
    if isinstance(source, dict):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "graph.jsonld"
            path.write_text(json.dumps(source), encoding="utf-8")
            collection.load(str(path), version="v5")
        return list(collection), root
    collection.load(str(source), version="v5")
    return list(collection), root if root is not None else placed(source).parent


def _found(path: str, root: Path | str | None) -> Path:
    """The file the graph names at *path*, relative to *root*.

    Raises:
        ValueError: The graph was given as JSON-LD and *root* is ``None``.
        FileNotFoundError: No file is at *path* under *root*.
    """
    if root is None:
        raise ValueError(
            f"the graph names {path} relative to where it was written, and a graph given as JSON-LD has no location to read it from: pass `root=`."
        )
    found = Path(root) / path
    if not found.is_file():
        raise FileNotFoundError(
            f"the graph names {path}, which is not at {found}: pass the directory the graph was written to as `root=`."
        )
    return found


def _changed(found: Path) -> ValueError:
    """The error for a TVB-O document *found* that is no longer the file the graph was written from."""
    return ValueError(
        f"{found} has changed since the graph was written from it, so the graph no longer describes it: export the graph again from the file as it is now."
    )


def _document(file, root: Path | str | None) -> Path:
    """The TVB-O document the ``LocalFile`` *file* names, once its checksum, where the graph holds one, shows it is the file the graph was written from."""
    from tvbo.run.provenance import digest_of

    found = _found(file.path, root)
    checksum = digest_of(found)
    if file.hash is not None and (checksum.algorithm, checksum.value) != (file.hash.algorithm, file.hash.digest):
        raise _changed(found)
    return found


def _yaml_files(files) -> list:
    """The YAML files among *files*, a computation's outputs: the record its run left."""
    return [f for f in files or () if Path(f.path).suffix.lower() in (".yaml", ".yml")]


def _followed(computation) -> list:
    """The TVB-O document the run of *computation* followed, the first of its inputs, or nothing where that is no YAML file; a subject's file further on may be one too."""
    first = (computation.inputs or [None])[0]
    return _yaml_files([first]) if isinstance(first, _openminds().v5.core.LocalFile) else []


def _study(nodes: list, root):
    """The ``SimulationStudy`` the graph's ``WorkflowExecution`` was configured by, once it and every document its runs followed are the files the graph was written from."""
    from tvbo.specify.datamodel import SimulationStudy

    computation = _openminds().v5.computation
    executions = [node for node in nodes if isinstance(node, computation.WorkflowExecution)]
    if len(executions) != 1 or executions[0].configuration is None:
        raise ValueError(
            "a study's graph holds one WorkflowExecution configured by the study document; this one holds "
            + (f"{len(executions)}." if len(executions) != 1 else "one without a configuration.")
        )
    ran = {
        f.path: f
        for node in nodes
        if isinstance(node, (computation.Simulation, computation.DataAnalysis))
        for f in _followed(node)
    }
    for file in ran.values():
        _document(file, root)
    configuration = executions[0].configuration
    found = _found(configuration.lookup_label, root)
    if configuration.configuration not in (found.read_text(encoding="utf-8"), _without_details(found)):
        raise _changed(found)
    return SimulationStudy.from_file(str(found))


def _experiment(nodes: list, root, run: str | None):
    """The ``SimulationExperiment`` the ``Simulation`` labelled *run* among *nodes* ran, or that every one ran when *run* is ``None``: the experiment its run IRI names, as the document it followed declares it, once the digest each run recorded shows it is the experiment that ran (:func:`tvbo.run.provenance.digests_of_a_run`)."""
    from tvbo.run.provenance import digests_of_a_run
    from tvbo.specify.sources.references import iri_scope
    from tvbo.specify.sources.result_records import result_record

    simulations = [node for node in nodes if isinstance(node, _openminds().v5.computation.Simulation)]
    chosen = [node for node in simulations if run is None or node.lookup_label == run]
    labels = sorted(str(node.lookup_label) for node in simulations)
    if run is not None and not chosen:
        raise ValueError(f"the graph holds no simulation {run!r}, only {labels}.")
    ran = {(f.path, iri_scope(unquote(node.id))[1:]): f for node in chosen for f in _followed(node)}
    if len(ran) != 1:
        raise ValueError(
            f"the simulation {run!r} names no TVB-O document it followed."
            if run is not None and not ran
            else f"the graph holds simulations of {len(ran)} experiments, {labels}; name one with `run=`."
        )
    (((path, (study, experiment)), file),) = ran.items()
    found = _document(file, root)
    declared = _declared_experiment(_load(found), found, study, experiment)
    digests = digests_of_a_run(declared)
    for node in chosen:
        for sidecar in _yaml_files(node.outputs):
            written = Path(root) / sidecar.path
            if not written.is_file():
                raise FileNotFoundError(
                    f"the record of simulation {node.lookup_label} is not at {written}, so whether {path} still declares the experiment it ran cannot be told: pass the directory the graph was written to as `root=`."
                )
            record = result_record(written.with_suffix(".h5")).get("provenance") or {}
            if record.get("experiment_yaml_hash") not in digests:
                raise ValueError(
                    f"{path} no longer declares the experiment simulation {node.lookup_label} ran, as its record {sidecar.path} states it: rerun it and export the graph again."
                )
    return declared


def _load(path: Path):
    """The study or experiment the document at *path* holds."""
    from tvbo.specify.datamodel import SimulationExperiment, SimulationStudy
    from tvbo.specify.sources.yaml_loader import declares_study

    held = SimulationStudy if declares_study(path.read_text(encoding="utf-8")) else SimulationExperiment
    return held.from_file(str(path))


def _declaring_study(held, path: Path, study: str):
    """The study of the tree *held*, loaded from *path*, that run IRIs call *study* (:func:`tvbo.run.study.recording.study_id`)."""
    from tvbo.run.study.recording import study_id

    tree = held.walk_studies() if hasattr(held, "walk_studies") else []
    owner = next(
        (member for _, member in tree if study_id(member, str(getattr(member, "_source_file", None) or path)) == study), None
    )
    if owner is None:
        raise ValueError(f"{path} holds no study {study!r}, the one the graph's runs are recorded under.")
    return owner


def _declared_experiment(held, path: Path, study: str, experiment: str):
    """Experiment *experiment* (``exp-<id>``) of the study run IRIs call *study*, as *held*, loaded from *path*, declares it: *held* itself when it is an experiment, else that study's experiment."""
    from tvbo.specify.sources.references import experiment_id

    if not hasattr(held, "walk_studies"):
        return held
    owner = _declaring_study(held, path, study)
    try:
        return owner.get_experiment(int(experiment_id(experiment)))
    except (KeyError, TypeError, ValueError) as e:
        raise ValueError(
            f"{path} declares no experiment {experiment!r} in study {study!r}, the one the graph's runs are recorded under."
        ) from e


def study_from_openminds(source, root: Path | str | None = None):
    """The ``SimulationStudy`` whose runs a graph records: the document its ``WorkflowExecution`` was configured by.

    *root* is the directory the graph's paths are relative to, by default the directory of the graph file.
    """
    return _study(*_read(source, root))


def experiment_from_openminds(source, root: Path | str | None = None, run: str | None = None):
    """The ``SimulationExperiment`` a graph's simulations ran, as the document they followed declares it.

    *run* is a simulation's lookup label, needed when the graph holds simulations of several experiments; *root* is the directory the graph's paths are relative to, by default the directory of the graph file.
    """
    return _experiment(*_read(source, root), run)


def load_openminds(path: str | os.PathLike):
    """The TVB-O object a graph file records: the study for a study's graph, which holds a ``WorkflowExecution``, else the experiment its simulations ran."""
    nodes, root = _read(path, None)
    if any(isinstance(node, _openminds().v5.computation.WorkflowExecution) for node in nodes):
        return _study(nodes, root)
    return _experiment(nodes, root, None)
