# Copyright © 2024 Charité Universitätsmedizin Berlin.
# SPDX-License-Identifier: EUPL-1.2

"""openMINDS v5.0 for TVBO: the runs a study dataset recorded, as an openMINDS graph, and the TVB-O document such a graph names.

openMINDS describes what was done. Each recorded run becomes a ``Simulation`` (a run of an experiment) or a ``DataAnalysis`` (a run of an analysis), with the ``Environment`` it ran in, the files it read and the files it wrote, and a run that read the container of one other run is ``wasInformedBy`` it. All of it is read off the provenance record a run leaves in the sidecar of the container it wrote (:mod:`tvbo.data.provenance`), so nothing in the graph is invented, and a study or experiment that was never run has no graph. Files are ``LocalFile`` nodes whose paths are relative to the root of the study dataset, the frame the provenance records name containers in.

What openMINDS has no place for, the model, network, integrator and everything else a run needs to be repeated, stays in the TVB-O documents the graph names: the study or experiment file every computation read, its YAML input, and the frozen spec each run wrote beside its container, its YAML output. Importing loads one of those, so the round trip loses nothing.

The graph is built and validated with openMINDS' own library, ``openminds`` (the ``openminds`` extra), and a graph that does not validate is never written. No ``DatasetVersion``, ``ModelVersion`` or ``WorkflowRecipeVersion`` is written: openMINDS requires contributors, release dates and, for a dataset, an ethics jurisdiction, which TVB-O does not record.
"""

from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any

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


def to_openminds(owner, filepath: str | os.PathLike | None = None) -> dict:
    """The openMINDS graph of the runs *owner* recorded, as JSON-LD, also written to *filepath* when given.

    *owner* is a ``SimulationStudy``, whose graph holds every run recorded in its dataset and one ``WorkflowExecution`` with them all as stages, or a ``SimulationExperiment``, whose graph holds its own runs. Paths in the graph are relative to the dataset root (:func:`tvbo.run.study.provenance_root`), so a graph written there is read back without naming the root.

    Raises:
        ValueError: *owner* was not loaded from a file, has no recorded run, or its graph does not validate against openMINDS.
    """
    from tvbo.classes.study import SimulationStudy
    from tvbo.data.provenance import read_records
    from tvbo.run.study import experiment_iri, provenance_root, study_id

    om = _openminds()
    study = isinstance(owner, SimulationStudy)
    name = getattr(owner, "citekey", None) or getattr(owner, "key", None) or getattr(owner, "id", None)
    what = f"{type(owner).__name__} {'' if name is None else name}".strip()
    spec = getattr(owner, "_source_file", None)
    if spec is None:
        raise ValueError(
            f"{what} was not loaded from a file, so it has no recorded run: save it, run it with `tvbo run <file>`, and export it from that file."
        )
    root = provenance_root(str(spec), None)
    records = read_records(root)
    if not study:
        produced_by = experiment_iri(getattr(owner, "_study_id", None) or study_id(owner, str(spec)), owner)
        records = {label: record for label, record in records.items() if record["ent"]["produced_by"] == produced_by}
    if not records:
        recorded = next(iter(getattr(getattr(owner, "provenance", None), "activities", None) or ()), None)
        raise ValueError(
            f"{spec} is the frozen spec run {recorded.iri} wrote beside its container, which does not name the document that run read: export the study or experiment file that was run, whose graph holds this run."
            if recorded is not None and not study
            else f"no recorded run of {what} under {root}: an openMINDS graph describes what was run, so run it first with `tvbo run {spec}`."
        )
    computations = _computations(records, document=Path(os.path.relpath(Path(spec).resolve(), root)).as_posix())
    collection = (
        om.Collection(om.v5.computation.WorkflowExecution(stages=computations)) if study else om.Collection(*computations)
    )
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


def _computations(records: dict, document: str) -> list:
    """One ``Simulation`` or ``DataAnalysis`` per record, each reading *document*, the TVB-O file that was run.

    A file several runs read or write is one ``LocalFile``, so the container one run wrote is the very node the next run read. openMINDS lets a computation be ``wasInformedBy`` one other, so a run that read the container of exactly one other run names it there; a run that read several is linked to them through those shared input files alone.
    """
    from tvbo.data.dataref import iri_scope

    computation = _openminds().v5.computation
    environments: dict[tuple, Any] = {}
    files: dict[str, Any] = {}

    def file(path: str):
        if path not in files:
            files[path] = _file(path)
        return files[path]

    made: dict[str, Any] = {}
    for label, record in sorted(records.items()):
        act, ent = record["act"], record["ent"]
        kind = computation.DataAnalysis if iri_scope(act.get("iri"))[0] == "ana" else computation.Simulation
        result = file(ent["container"])
        result.hash = _hash(ent.get("digest"))
        made[ent["container"]] = kind(
            lookup_label=label,
            description=f"Run as `{act['command']}`." if act.get("command") else None,
            start_time=_instant(act.get("started_at")),
            end_time=_instant(act.get("ended_at")),
            environment=_environment(record["env"], record["soft"], environments),
            inputs=[file(document), *(file(used) for used in act.get("used") or ())],
            outputs=[result, file(ent["sidecar"])],
        )
    for record in records.values():
        informed = [made[used] for used in record["act"].get("used") or () if used in made]
        if len(informed) == 1:
            made[record["ent"]["container"]].was_informed_by = informed[0]
    return list(made.values())


def _file(path: str):
    """The ``LocalFile`` at *path*, relative to the dataset root, with its content type."""
    core = _openminds().v5.core
    content = _FORMATS.get(Path(path).suffix.lower())
    return core.LocalFile(name=Path(path).name, path=path, format=getattr(core.ContentType, content) if content else None)


def _hash(digest: dict | None):
    """The ``Hash`` of the first checksum a record states, ``{function: hex digest}`` as :func:`tvbo.data.provenance.read_records` gives it, or ``None``."""
    if not digest:
        return None
    algorithm, value = next(iter(digest.items()))
    return _openminds().v5.core.Hash(algorithm=algorithm, digest=value)


def _environment(env: dict, soft: dict, made: dict):
    """The ``Environment`` a record names, once per distinct environment: its machine as the ``HardwareSystem``, its interpreter and package versions as a JSON ``Configuration``."""
    from tvbo.data.provenance import package_versions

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
    """The nodes of a graph given as a path or as JSON-LD, and the dataset root its paths are relative to: *root*, else the directory of the graph file."""
    collection = _openminds().Collection()
    if isinstance(source, dict):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "graph.jsonld"
            path.write_text(json.dumps(source), encoding="utf-8")
            collection.load(str(path), version="v5")
        return list(collection), root
    collection.load(str(source), version="v5")
    return list(collection), root if root is not None else Path(source).resolve().parent


def _document(path: str, root: Path | str | None) -> str:
    """The TVB-O document at *path*, a graph path relative to the dataset *root*."""
    if root is None:
        raise ValueError(
            f"the graph names {path} relative to its dataset's root, and a graph given as JSON-LD has no location to read it from: pass `root=`."
        )
    found = Path(root) / path
    if not found.is_file():
        raise FileNotFoundError(
            f"the graph names the TVB-O document {path}, which is not at {found}: pass the dataset's root as `root=`."
        )
    return str(found)


def _yaml(files) -> list[str]:
    """The paths of the YAML files among *files*: the TVB-O documents a computation read or wrote."""
    return [f.path for f in files or () if Path(f.path).suffix.lower() in (".yaml", ".yml")]


def _study(nodes: list, root):
    """The ``SimulationStudy`` at the one YAML document every computation among *nodes* read."""
    from tvbo.classes.study import SimulationStudy

    computation = _openminds().v5.computation
    documents = {
        path
        for node in nodes
        if isinstance(node, (computation.Simulation, computation.DataAnalysis))
        for path in _yaml(node.inputs)
    }
    if len(documents) != 1:
        raise ValueError(
            f"a study's graph names one TVB-O document that every run read; this one names {len(documents)}: {sorted(documents)}"
        )
    return SimulationStudy.from_file(_document(documents.pop(), root))


def _experiment(nodes: list, root, run: str | None):
    """The ``SimulationExperiment`` at the frozen spec the ``Simulation`` labelled *run* among *nodes* wrote, or the only one's when *run* is ``None``."""
    from tvbo.classes.experiment import SimulationExperiment

    simulations = [node for node in nodes if isinstance(node, _openminds().v5.computation.Simulation)]
    chosen = [node for node in simulations if run is None or node.lookup_label == run]
    if len(chosen) != 1:
        labels = sorted(str(node.lookup_label) for node in simulations)
        raise ValueError(
            f"the graph holds the simulations {labels}; name one with `run=`."
            if run is None
            else f"the graph holds no simulation {run!r}, only {labels}."
        )
    frozen = _yaml(chosen[0].outputs)
    if len(frozen) != 1:
        raise ValueError(
            f"simulation {chosen[0].lookup_label!r} writes {len(frozen)} TVB-O documents, not the one frozen spec: {frozen}"
        )
    return SimulationExperiment.from_file(_document(frozen[0], root))


def study_from_openminds(source, root: Path | str | None = None):
    """The ``SimulationStudy`` whose runs a graph records: the one YAML document every computation of the graph read.

    *root* is the dataset root the graph's paths are relative to, by default the directory of the graph file.
    """
    return _study(*_read(source, root))


def experiment_from_openminds(source, root: Path | str | None = None, run: str | None = None):
    """The ``SimulationExperiment`` a recorded run ran: the frozen spec its ``Simulation`` wrote, its YAML output.

    *run* is the run's lookup label, needed when the graph holds several simulations; *root* is the dataset root the graph's paths are relative to, by default the directory of the graph file.
    """
    return _experiment(*_read(source, root), run)


def load_openminds(path: str | os.PathLike):
    """The TVB-O object a graph file records: the study for a study's graph, which holds a ``WorkflowExecution``, else the experiment of its one simulation."""
    nodes, root = _read(path, None)
    if any(isinstance(node, _openminds().v5.computation.WorkflowExecution) for node in nodes):
        return _study(nodes, root)
    return _experiment(nodes, root, None)
