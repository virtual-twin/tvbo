"""openMINDS v5.0: the schema's openMINDS mappings name real openMINDS terms, and a recorded run goes to an openMINDS graph and back.

The graph is read off the provenance a run leaves beside its container, so these run the provenance smoke study once and export what it recorded. Importing the graph loads the TVB-O documents it names, so the experiment it gives back reruns to the same container.
"""

from __future__ import annotations

import importlib
import pkgutil
from pathlib import Path

import pytest
import xarray as xr
import yaml
from typer.testing import CliRunner

import tvbo
from tests.test_study_run_library import _write_demo
from tvbo.cli import app
from tvbo.data.dataref import sidecar_path
from tvbo.export import load
from tvbo.run.study import run_experiment
from tvbo.utils.study_layout import study_path

SCHEMA = Path(__file__).resolve().parents[1] / "schema"
MAPPINGS = ("exact_mappings", "close_mappings", "related_mappings", "narrow_mappings", "broad_mappings")
OM = "https://openminds.om-i.org/"


def _iri(curie: str, prefixes: dict) -> str:
    """*curie* expanded with the prefixes its schema file declares."""
    prefix, _, local = curie.partition(":")
    declared = prefixes.get(prefix)
    if declared is None:
        return curie
    return (declared if isinstance(declared, str) else declared["prefix_reference"]) + local


def _mapped(node, prefixes: dict, owner: str = ""):
    """``(element, IRI)`` for every mapping and permissible-value meaning under *node*."""
    if isinstance(node, dict):
        for key, value in node.items():
            if key in MAPPINGS:
                yield from ((owner, _iri(curie, prefixes)) for curie in value)
            elif key == "meaning":
                yield owner, _iri(value, prefixes)
            else:
                yield from _mapped(value, prefixes, key if isinstance(value, dict) else owner)


@pytest.fixture(scope="module")
def schema_mappings() -> dict[str, set[str]]:
    """The openMINDS IRIs every schema element is mapped to, by element name."""
    found: dict[str, set[str]] = {}
    for path in sorted(SCHEMA.glob("*.yaml")):
        document = yaml.safe_load(path.read_text(encoding="utf-8"))
        for element, iri in _mapped(document, document.get("prefixes") or {}):
            if iri.startswith(OM):
                found.setdefault(element, set()).add(iri)
    return found


@pytest.fixture(scope="module")
def openminds_terms() -> set[str]:
    """Every type IRI and instance IRI the openMINDS v5.0 library defines."""
    v5 = pytest.importorskip("openminds.v5")
    terms = set()
    for info in pkgutil.iter_modules(v5.__path__):
        for cls in vars(importlib.import_module(f"openminds.v5.{info.name}")).values():
            if isinstance(cls, type) and hasattr(cls, "type_"):
                terms.add(cls.type_)
                terms.update(term.id for term in getattr(cls, "instances", list)())
    return terms


def test_every_openminds_mapping_names_an_openminds_term(schema_mappings, openminds_terms):
    assert schema_mappings, "the schema maps nothing to openMINDS"
    unknown = {element: sorted(iris - openminds_terms) for element, iris in schema_mappings.items() if iris - openminds_terms}
    assert not unknown, f"mappings to IRIs openMINDS v5.0 does not define: {unknown}"


@pytest.fixture(scope="module")
def demo(tmp_path_factory) -> Path:
    """The provenance smoke study, run once; its recipe path."""
    pytest.importorskip("openminds")
    pytest.importorskip("tvboptim")
    spec = _write_demo(tmp_path_factory.mktemp("openminds") / "demo")
    tvbo.SimulationStudy.from_file(str(spec)).run()
    return spec


@pytest.fixture(scope="module")
def study_graph(demo) -> tuple[Path, dict]:
    """The smoke study's graph, exported once beside the study: its path and its JSON-LD."""
    path = demo.parent / "Demo.jsonld"
    return path, tvbo.SimulationStudy.from_file(str(demo)).to_openminds(path)


def _types(graph: dict) -> set[str]:
    """Every ``@type`` in *graph*, nested nodes included."""
    found = set()

    def walk(node):
        if isinstance(node, dict):
            if "@type" in node:
                found.add(node["@type"])
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(graph)
    return found


def _nodes(graph: dict, kind: str) -> list[dict]:
    return [node for node in graph["@graph"] if node["@type"] == OM + "types/" + kind]


def test_a_study_graph_names_its_run_its_files_and_its_workflow(demo, study_graph):
    _, graph = study_graph
    (simulation,) = _nodes(graph, "Simulation")
    (workflow,) = _nodes(graph, "WorkflowExecution")
    assert workflow["stage"] == [{"@id": simulation["@id"]}]
    files = {node["@id"]: node for node in _nodes(graph, "LocalFile")}
    inputs = [files[ref["@id"]]["path"] for ref in simulation["input"]]
    outputs = {files[ref["@id"]]["path"]: files[ref["@id"]] for ref in simulation["output"]}
    assert inputs == ["Demo.yaml"]
    container = next(path for path in outputs if path.endswith("_result.h5"))
    assert (demo.parent / container).is_file()
    assert outputs[container]["hash"]["algorithm"] == "sha256"
    assert sidecar_path(container).as_posix() in outputs


def test_the_graph_uses_the_types_the_schema_maps_to(study_graph, schema_mappings):
    """A run, its files, their checksums and its environment are written as the openMINDS types the schema maps ``Activity``, ``File``, ``Digest`` and ``SoftwareEnvironment`` to."""
    written = _types(study_graph[1])
    for element in ("Activity", "File", "Digest", "SoftwareEnvironment"):
        assert schema_mappings[element] & written, (
            f"the graph writes none of the types {element} maps to: {sorted(schema_mappings[element])}"
        )


def test_a_study_comes_back_from_its_graph(demo, study_graph):
    graph, _ = study_graph
    assert tvbo.SimulationStudy.from_openminds(graph).model_dump() == tvbo.SimulationStudy.from_file(str(demo)).model_dump()
    assert type(load("openminds", graph)).__name__ == "SimulationStudy"


def test_an_experiment_comes_back_from_its_graph_and_reruns_to_the_same_container(demo, tmp_path):
    experiment = tvbo.SimulationStudy.from_file(str(demo)).get_experiment(3)
    graph = experiment.to_openminds(demo.parent / "exp-3.jsonld")
    assert len(_nodes(graph, "Simulation")) == 1
    assert not _nodes(graph, "WorkflowExecution")
    back = tvbo.SimulationExperiment.from_openminds(demo.parent / "exp-3.jsonld")
    assert back.id == 3
    run_experiment(back, back._source_file, out_dir=tmp_path)
    (original,) = study_path("results", root=demo.parent).glob("*_result.h5")
    (rerun,) = tmp_path.glob("*_result.h5")
    with xr.open_dataset(original) as a, xr.open_dataset(rerun) as b:
        assert a.identical(b)


def test_an_experiment_read_back_from_its_graph_names_the_file_to_export(demo):
    path = demo.parent / "exp-3.jsonld"
    tvbo.SimulationStudy.from_file(str(demo)).get_experiment(3).to_openminds(path)
    back = tvbo.SimulationExperiment.from_openminds(path)
    with pytest.raises(ValueError, match="export the study or experiment file that was run"):
        back.to_openminds()


def test_a_graph_given_as_json_ld_needs_the_dataset_root(demo, study_graph):
    _, graph = study_graph
    with pytest.raises(ValueError, match="root="):
        tvbo.SimulationStudy.from_openminds(graph)
    assert tvbo.SimulationStudy.from_openminds(graph, root=demo.parent).citekey == "Demo"


def test_a_run_the_graph_does_not_hold_is_refused(demo, study_graph):
    _, graph = study_graph
    with pytest.raises(ValueError, match="no simulation 'exp-9'"):
        tvbo.SimulationExperiment.from_openminds(graph, root=demo.parent, run="exp-9")


def test_a_study_never_run_has_no_graph(tmp_path):
    pytest.importorskip("openminds")
    unrun = _write_demo(tmp_path / "unrun")
    with pytest.raises(ValueError, match="no recorded run"):
        tvbo.SimulationStudy.from_file(str(unrun)).to_openminds()


def test_an_experiment_from_no_file_has_no_graph():
    pytest.importorskip("openminds")
    with pytest.raises(ValueError, match="not loaded from a file"):
        tvbo.SimulationExperiment().to_openminds()


def test_tvbo_import_reads_a_study_graph(demo, study_graph):
    graph, _ = study_graph
    result = CliRunner().invoke(app, ["import", str(graph)])
    assert result.exit_code == 0, result.output
    refused = CliRunner().invoke(app, ["import", str(graph), "-o", str(demo.parent / "copy.yaml")])
    assert refused.exit_code != 0
    assert "without --output" in refused.output


def test_save_refuses_a_suffix_it_infers_no_format_from(tmp_path):
    with pytest.raises(ValueError, match="No export format registered for suffix '.json'"):
        tvbo.SimulationExperiment().save(str(tmp_path / "experiment.json"))


def _record(iri: str, container: str, used=(), digest=None, platform="linux") -> dict:
    """A run record in the shape :func:`tvbo.data.provenance.read_records` gives it."""
    return {
        "act": {
            "iri": iri,
            "used": list(used),
            "started_at": "2026-12-11T10:00:00+00:00",
            "ended_at": "2026-12-11T10:00:01+00:00",
        },
        "ent": {"container": container, "sidecar": sidecar_path(container).as_posix(), "digest": digest},
        "env": {"name": "exp3-env", "platform": platform, "version": "3.12"},
        "soft": {"packages": [{"name": "tvbo", "version": "0.9"}]},
    }


def test_a_chain_of_runs_validates_and_shares_the_files_it_passes_on():
    """An analysis that read an experiment's container is informed by that run and reads the very ``LocalFile`` it wrote, which carries the run's checksum."""
    openminds = pytest.importorskip("openminds")
    from tvbo.adapters.openminds import _computations

    container = "derivatives/tvbo/exp-3_result.h5"
    records = {
        "exp3": _record("tvbo:exp/Demo/exp-3", container, digest={"sha256": "ab12"}),
        "ana_fc": _record("tvbo:ana/Demo/fc", "derivatives/tvbo/fc_result.h5", used=[container]),
    }
    nodes = _computations(records, document="Demo.yaml")
    assert not openminds.Collection(*nodes).validate()
    simulation, analysis = sorted(nodes, key=lambda node: node.lookup_label != "exp3")
    assert analysis.was_informed_by is simulation
    assert analysis.inputs[1] is simulation.outputs[0]
    assert analysis.inputs[0] is simulation.inputs[0]
    assert (simulation.outputs[0].hash.algorithm, simulation.outputs[0].hash.digest) == ("sha256", "ab12")


def test_runs_on_different_machines_keep_their_own_environment():
    pytest.importorskip("openminds")
    from tvbo.adapters.openminds import _computations

    records = {
        "exp3/a": _record("tvbo:exp/Demo/exp-3", "derivatives/tvbo/a_result.h5", platform="node-1"),
        "exp3/b": _record("tvbo:exp/Demo/exp-3", "derivatives/tvbo/b_result.h5", platform="node-2"),
    }
    first, second = _computations(records, document="Demo.yaml")
    assert (first.environment.hardware.name, second.environment.hardware.name) == ("node-1", "node-2")
