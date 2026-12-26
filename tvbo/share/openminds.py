# Copyright © 2024 Charité Universitätsmedizin Berlin.
# SPDX-License-Identifier: EUPL-1.2

"""openMINDS v5.0 for TVBO: the runs a study dataset recorded, as an openMINDS graph, and the TVB-O document such a graph names.

openMINDS describes what was done. Each recorded run becomes a ``Simulation`` (a run of an experiment) or a ``DataAnalysis`` (a run of an analysis), with the ``Environment`` it ran in, the files it read and the files it wrote, and a run that read the container of one other run is ``wasInformedBy`` it; a study's runs are the stages of one ``WorkflowExecution`` configured by the study document. All of it is read off the provenance record a run leaves in the sidecar of the container it wrote (:mod:`tvbo.run.provenance`), so nothing in the graph is invented, and a study or experiment that was never run has no graph. Files are ``LocalFile`` nodes whose paths are relative to the directory the graph is written to.

What openMINDS has no place for, the model, network, integrator and everything else a run needs to be repeated, stays in the TVB-O document the graph names: the study or experiment file a run followed, its YAML input, which carries its checksum. A graph is written only while each run's document still declares what that run ran, by the digest its record holds, and importing loads the study, or the experiment as that document declares it, only while the document is the file the graph was written from and the experiment the one its runs ran, so the round trip loses nothing.

The graph is built and validated with openMINDS' own library, ``openminds`` (the ``openminds`` extra), and a graph that does not validate is never written. No ``DatasetVersion``, ``ModelVersion`` or ``WorkflowRecipeVersion`` is written: openMINDS requires contributors, release dates and, for a dataset, an ethics jurisdiction, which TVB-O does not record.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
from dataclasses import dataclass
from datetime import datetime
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
}
"""The openMINDS content type of a file a run reads or writes, by suffix; a result container is netCDF-4 in HDF5."""


def _openminds():
    """The ``openminds`` library with its v5.0 modules, imported when a graph is built or read, since it is an optional dependency."""
    try:
        import openminds
        import openminds.v5
    except ImportError as e:
        raise ImportError("openMINDS export and import need the `openminds` package: pip install 'tvbo[openminds]'") from e
    return openminds


def to_openminds(owner, filepath: str | os.PathLike | None = None, results: str | os.PathLike | None = None) -> dict:
    """The openMINDS graph of the runs *owner* recorded, as JSON-LD, also written to *filepath* when given.

    *owner* is a ``SimulationStudy``, whose graph holds the runs of every study of its tree and one ``WorkflowExecution`` with them all as stages, configured by the study document, or a ``SimulationExperiment``, whose graph holds its own runs: of the experiment as its file declares it, or, for one loaded from the sidecar of a container, of the run that wrote it. Each study's runs are read where ``tvbo run`` puts them (:func:`tvbo.run.study.run.run_tree`); *results* is the directory the runs wrote into when they were redirected, as ``tvbo run -o`` or the results directory of ``SimulationStudy.run(root=...)``. Paths in the graph are relative to the directory of *filepath*, or of the document the runs followed when the graph is not written, so a graph file is read back from wherever it was written.

    Raises:
        ValueError: *owner* was not loaded from a file, has no recorded run, its document no longer declares what a run ran, or its graph does not validate against openMINDS.
        FileNotFoundError: The document the runs followed is not where their records name it.
    """
    from tvbo.run.provenance import placed
    from tvbo.specify.datamodel import SimulationStudy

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
    _verify(runs, spec)
    frame = placed(filepath).parent if filepath is not None else sources[0][1].parent
    computations = _computations(runs, frame)
    if study:
        configuration = om.v5.core.Configuration(
            configuration=spec.read_text(encoding="utf-8"),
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
    from tvbo.run.provenance import placed, read_records
    from tvbo.run.study.options import sampled_roots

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


def _verify(runs: list[_Run], spec: Path) -> None:
    """Refuse *runs* whose document no longer declares what they ran: an experiment's run by the digest its record holds of the experiment as it ran (:func:`tvbo.run.provenance.experiment_digest`), an analysis's by whether its container is still declared and by the digest of its declaration the container's sidecar holds (:func:`tvbo.run.study_manifest.container_problems`).

    Raises:
        ValueError: A run's document declares something else now, or an experiment's record holds no digest of what it ran.
    """
    from tvbo.run.provenance import experiment_digest
    from tvbo.run.study_manifest import container_problems
    from tvbo.specify.sources.references import iri_scope

    documents: dict[Path, Any] = {}
    containers: dict[tuple, dict[str, str | None]] = {}
    digests: dict[tuple, str] = {}
    changed: list[str] = []
    for run in runs:
        kind, study, name = iri_scope(run.record["act"]["iri"])
        if run.plan not in documents:
            documents[run.plan] = _load(run.plan)
        held = documents[run.plan]
        recorded = run.record["ent"].get("experiment_yaml_hash")
        if kind == "ana":
            place = (run.plan, study, run.container.parent)
            if place not in containers:
                containers[place] = container_problems(_declaring_study(held, run.plan, study), run.container.parent, run.plan)
            problem = containers[place].get(name, f"{run.plan} declares no analysis {name!r} any more")
            if problem is not None:
                changed.append(f"{run.label}: {problem}")
        elif recorded is None:
            changed.append(
                f"{run.label}: its record holds no digest of an experiment, as a run of part of one (`--limit`, `--shard`, `--pin`, `--max-iterations`) or of a rendered script (`--rendered`) holds none"
            )
        else:
            if (run.plan, study, name) not in digests:
                digests[run.plan, study, name] = experiment_digest(_declared_experiment(held, run.plan, study, name))
            if recorded != digests[run.plan, study, name]:
                changed.append(f"{run.label}: the experiment {run.plan} declares is not the one this run ran")
    if changed:
        raise ValueError(
            f"the graph would describe runs their document no longer declares: {'; '.join(changed)}. Rerun them with `tvbo run {spec}` and export again."
        )


def _located(name: str, root: Path) -> Path:
    """The file a record names *name*: relative to the dataset *root*, or absolute (:func:`tvbo.run.provenance.entity_name`)."""
    from tvbo.run.provenance import placed

    return placed(root / name)


def _relative(path: Path, frame: Path) -> str:
    """*path* as a graph names it: relative to *frame*, the directory the graph is written to, in POSIX form."""
    return Path(os.path.relpath(path, frame)).as_posix()


def _computations(runs: list[_Run], frame: Path) -> list:
    """One ``Simulation`` or ``DataAnalysis`` per run of *runs*, its inputs the TVB-O document it followed and the containers it read, every file named relative to *frame*.

    Each is identified by the IRI of its run, the run's container stem appended where one run wrote several. A file several runs read or write is one ``LocalFile``, so the container one run wrote is the very node the next run read, and a document carries its checksum, so an importer can tell it is still the file the graph describes. openMINDS lets a computation be ``wasInformedBy`` one other, so a run that read the container of exactly one other run names it there; a run that read several is linked to them through those shared input files alone.

    Raises:
        ValueError: Two runs have one IRI, as those of two studies of a tree that go by the same name do, so the graph would hold only one of them.
    """
    from tvbo.run.provenance import digest_of
    from tvbo.specify.sources.references import iri_scope

    computation = _openminds().v5.computation
    environments: dict[tuple, Any] = {}
    files: dict[Path, Any] = {}

    def file(path: Path):
        if path not in files:
            files[path] = _file(_relative(path, frame))
        return files[path]

    made: dict[Path, Any] = {}
    for run in sorted(runs, key=lambda run: (run.label, str(run.container))):
        act, ent = run.record["act"], run.record["ent"]
        document = file(run.plan)
        if document.hash is None:
            checksum = digest_of(run.plan)
            document.hash = _hash(checksum.algorithm, checksum.value)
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
            inputs=[document, *map(file, run.used)],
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


def _run_id(iri: str, label: str) -> str:
    """The node IRI of the run *iri* names, a ``tvbo:`` CURIE written out and encoded (:func:`tvbo.explore.database.encoded_iri`), with the container stem appended when *label* keys one container of several (``<label>/<stem>``)."""
    from tvbo.explore.database import encoded_iri
    from tvbo.specify.datamodel.dialect import expand_curie

    _, _, stem = label.partition("/")
    return encoded_iri(expand_curie(f"{iri}/{stem}" if stem else iri))


def _file(path: str):
    """The ``LocalFile`` at *path*, relative to the directory the graph is written to, with its content type."""
    core = _openminds().v5.core
    content = _FORMATS.get(Path(path).suffix.lower())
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
    from tvbo.run.provenance import placed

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
    """The TVB-O document the ``LocalFile`` *file* names, once its checksum shows it is the file the graph was written from."""
    from tvbo.run.provenance import digest_of

    found = _found(file.path, root)
    checksum = digest_of(found)
    if file.hash is not None and (checksum.algorithm, checksum.value) != (file.hash.algorithm, file.hash.digest):
        raise _changed(found)
    return found


def _yaml_files(files) -> list:
    """The YAML files among *files*: of a computation's inputs the TVB-O document its run followed, of its outputs the record the run left."""
    return [f for f in files or () if Path(f.path).suffix.lower() in (".yaml", ".yml")]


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
        for f in _yaml_files(node.inputs)
    }
    for file in ran.values():
        _document(file, root)
    configuration = executions[0].configuration
    found = _found(configuration.lookup_label, root)
    if found.read_text(encoding="utf-8") != configuration.configuration:
        raise _changed(found)
    return SimulationStudy.from_file(str(found))


def _experiment(nodes: list, root, run: str | None):
    """The ``SimulationExperiment`` the ``Simulation`` labelled *run* among *nodes* ran, or that every one ran when *run* is ``None``: the experiment its run IRI names, as the document it followed declares it, once the digest each run recorded shows it is the experiment that ran (:func:`tvbo.run.provenance.experiment_digest`)."""
    from tvbo.run.provenance import experiment_digest
    from tvbo.specify.sources.references import iri_scope
    from tvbo.specify.sources.result_records import result_record

    simulations = [node for node in nodes if isinstance(node, _openminds().v5.computation.Simulation)]
    chosen = [node for node in simulations if run is None or node.lookup_label == run]
    labels = sorted(str(node.lookup_label) for node in simulations)
    if run is not None and not chosen:
        raise ValueError(f"the graph holds no simulation {run!r}, only {labels}.")
    ran = {(f.path, iri_scope(unquote(node.id))[1:]): f for node in chosen for f in _yaml_files(node.inputs)}
    if len(ran) != 1:
        raise ValueError(
            f"the simulation {run!r} names no TVB-O document it followed."
            if run is not None and not ran
            else f"the graph holds simulations of {len(ran)} experiments, {labels}; name one with `run=`."
        )
    (((path, (study, experiment)), file),) = ran.items()
    found = _document(file, root)
    declared = _declared_experiment(_load(found), found, study, experiment)
    digest = experiment_digest(declared)
    for node in chosen:
        for sidecar in _yaml_files(node.outputs):
            written = Path(root) / sidecar.path
            if not written.is_file():
                raise FileNotFoundError(
                    f"the record of simulation {node.lookup_label} is not at {written}, so whether {path} still declares the experiment it ran cannot be told: pass the directory the graph was written to as `root=`."
                )
            record = result_record(written.with_suffix(".h5")).get("provenance") or {}
            if record.get("experiment_yaml_hash") != digest:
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
