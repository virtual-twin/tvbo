"""openMINDS v5.0: the schema's openMINDS mappings name real openMINDS terms, and every recorded run goes to an openMINDS graph and back without loss.

The graph is read off the provenance a run leaves beside its container, so these run real studies once and export what they recorded: a study, an experiment of it, a lone experiment redirected with ``-o``, a study of studies with an inline sub-study and an analysis, a study that holds a study file by ``!include`` and runs nothing itself, run in place and redirected, and a cohort experiment run per subject. Each is proven by its round trips: the object a graph gives back equals the one exported, the graph it exports again is the same graph, and the experiment reruns to the same container. A document that no longer declares what its runs ran, edited directly or through a fragment it includes, is refused both ways.
"""

from __future__ import annotations

import importlib
import json
import pkgutil
import textwrap
from pathlib import Path

import pytest
import xarray as xr
import yaml
from typer.testing import CliRunner

import tvbo
from tests.test_cohort_references import MEMBERS, OUTSIDER, SHUFFLED, _study_file, _write_subject
from tests.test_provenance_records import STUDY
from tests.test_study_run_library import _write_demo
from tvbo.cli import app
from tvbo.generate.formats import load
from tvbo.run.study.experiment import run_experiment
from tvbo.run.study.options import results_root, sampled_roots
from tvbo.specify.sources.result_records import sidecar_path
from tvbo.specify.sources.study_layout import study_path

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
    """``(element, IRI)`` for every mapping under *node*, permissible values included."""
    if isinstance(node, dict):
        for key, value in node.items():
            if key in MAPPINGS:
                yield from ((owner, _iri(curie, prefixes)) for curie in value)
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


def _cli(*args) -> str:
    """Run ``tvbo`` with *args*, asserting it succeeds; its output."""
    result = CliRunner().invoke(app, [str(a) for a in args])
    assert result.exit_code == 0, result.output
    return result.output


def _same(first: Path, second: Path) -> bool:
    """Whether two graph files hold the same JSON-LD."""
    return json.loads(first.read_text(encoding="utf-8")) == json.loads(second.read_text(encoding="utf-8"))


def _needs_runs() -> None:
    """Skip unless ``openminds`` and ``tvboptim``, the backend the runs use, are installed."""
    pytest.importorskip("openminds")
    pytest.importorskip("tvboptim")


def _round_trips(owner, graph: Path, **options):
    """Assert that the graph file *graph* of *owner* loads back as *owner*, and that what it loads exports the same graph again (beside it, with *options*); what it loads."""
    back = type(owner).from_openminds(graph)
    assert back.model_dump() == owner.model_dump()
    again = graph.with_stem(graph.stem + "-again")
    back.to_openminds(again, **options)
    assert _same(graph, again)
    return back


_EXPERIMENT = STUDY.split("experiments:\n", 1)[1]
"""The smoke study's experiment 3, as its ``experiments:`` list writes it."""

LONE = "tvbo_class: tvbo:SimulationExperiment\nid: 7\n" + textwrap.dedent(_EXPERIMENT.split("  - id: 3\n", 1)[1])
"""The smoke study's experiment as a document of its own, with id 7."""


def _write_nested(folder: Path) -> Path:
    """``Outer.yaml``, a study that runs nothing of its own and holds ``inner/Inner.yaml`` by ``!include``, whose experiment 3 takes its dynamics from the fragment ``inner/kuramoto.yaml``. Its path."""
    head, rest = _EXPERIMENT.split("    dynamics:\n", 1)
    dynamics, tail = rest.split("    network:\n", 1)
    (folder / "inner").mkdir(parents=True)
    (folder / "inner" / "kuramoto.yaml").write_text(textwrap.dedent(dynamics), encoding="utf-8")
    (folder / "inner" / "Inner.yaml").write_text(
        "tvbo_class: tvbo:SimulationStudy\ncitekey: Inner\ntitle: A study in a file of its own\nexperiments:\n"
        + head
        + "    dynamics: !include kuramoto.yaml\n    network:\n"
        + tail,
        encoding="utf-8",
    )
    outer = folder / "Outer.yaml"
    outer.write_text(
        "tvbo_class: tvbo:SimulationStudy\ncitekey: Outer\ntitle: A study of a study\nstudies:\n  - !include inner/Inner.yaml\n",
        encoding="utf-8",
    )
    return outer


@pytest.fixture(scope="module")
def demo(tmp_path_factory) -> Path:
    """The provenance smoke study, run once; its recipe path."""
    _needs_runs()
    spec = _write_demo(tmp_path_factory.mktemp("openminds") / "demo")
    tvbo.SimulationStudy.from_file(str(spec)).run()
    return spec


@pytest.fixture(scope="module")
def study_graph(demo) -> tuple[Path, dict]:
    """The smoke study's graph, exported once beside the study: its path and its JSON-LD."""
    path = demo.parent / "Demo.jsonld"
    return path, tvbo.SimulationStudy.from_file(str(demo)).to_openminds(path)


@pytest.fixture(scope="module")
def redirected(tmp_path_factory) -> tuple[Path, Path]:
    """A lone experiment run with ``tvbo run -o`` into a directory outside its own: its recipe and that directory."""
    _needs_runs()
    folder = tmp_path_factory.mktemp("redirected")
    spec, out = folder / "recipe" / "Lone.yaml", folder / "elsewhere"
    spec.parent.mkdir()
    spec.write_text(LONE, encoding="utf-8")
    _cli("run", spec, "-o", out)
    return spec, out


_ANALYSIS = (
    "analyses:\n  - name: meantheta\n    equation: {rhs: 'mean(theta)'}\n    execution: {backend: tvboptim}\n"
    "    arguments:\n      theta: {used: {experiment: 5, output: integration__trajectory}}\n"
)
"""The ``analyses:`` block of the study of studies (:func:`_write_tree`): one analysis reading experiment 5."""


def _write_tree(folder: Path) -> Path:
    """``Tree.yaml``, a study of studies: an inline sub-study ``Sub`` holding experiment 3, its own experiment 5, and the analysis of :data:`_ANALYSIS`. Its path."""
    spec = folder / "Tree.yaml"
    spec.write_text(
        "tvbo_class: tvbo:SimulationStudy\ncitekey: Tree\ntitle: A study of studies\n"
        "studies:\n  - citekey: Sub\n    title: An inline sub-study\n"
        + textwrap.indent("experiments:\n" + _EXPERIMENT, "    ")
        + "experiments:\n"
        + _EXPERIMENT.replace("  - id: 3\n", "  - id: 5\n")
        + _ANALYSIS,
        encoding="utf-8",
    )
    return spec


@pytest.fixture(scope="module")
def tree(tmp_path_factory) -> Path:
    """The study of studies (:func:`_write_tree`), run with ``tvbo run``; its recipe path."""
    _needs_runs()
    spec = _write_tree(tmp_path_factory.mktemp("tree"))
    _cli("run", spec)
    return spec


@pytest.fixture(scope="module")
def nested(tmp_path_factory) -> Path:
    """The study of a study file (:func:`_write_nested`), run with ``tvbo run``; its recipe path."""
    _needs_runs()
    outer = _write_nested(tmp_path_factory.mktemp("nested"))
    _cli("run", outer)
    return outer


@pytest.fixture(scope="module")
def cohort(tmp_path_factory) -> Path:
    """A study whose experiment 1 reads each subject's own connectome, run with ``tvbo run --subject`` for subjects 01 and 02. Its recipe path."""
    _needs_runs()
    folder = tmp_path_factory.mktemp("cohort")
    for subject in [*MEMBERS, OUTSIDER]:
        _write_subject(folder / "connectomes", subject, order=[2, 0, 3, 1] if subject == SHUFFLED else None)
    (folder / "study").mkdir()
    subjects = {"dataset_id": "toy", "subjects": [{"subject_id": "01"}, {"subject_id": "02"}]}
    spec = _study_file(folder / "connectomes", folder / "study", transforms=[], dataset=subjects)
    spec.write_text("tvbo_class: tvbo:SimulationStudy\n" + spec.read_text(encoding="utf-8"), encoding="utf-8")
    for subject in ("01", "02"):
        _cli("run", spec, "--subject", subject)
    return spec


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


def _configuration(graph: dict) -> dict:
    """The ``Configuration`` the graph's ``WorkflowExecution`` names: the study document it ran."""
    (workflow,) = _nodes(graph, "WorkflowExecution")
    return next(node for node in _nodes(graph, "Configuration") if node["@id"] == workflow["configuration"]["@id"])


def _paths(graph: dict, node: dict, edge: str) -> list[str]:
    """The paths of the files *node* names under *edge* (``input`` or ``output``)."""
    files = {file["@id"]: file for file in _nodes(graph, "LocalFile")}
    return [files[ref["@id"]]["path"] for ref in node[edge]]


def test_a_study_graph_names_its_run_its_files_and_its_workflow(demo, study_graph):
    _, graph = study_graph
    (simulation,) = _nodes(graph, "Simulation")
    (workflow,) = _nodes(graph, "WorkflowExecution")
    assert simulation["@id"] == "https://w3id.org/tvbo/exp/Demo/exp-3"
    assert workflow["stage"] == [{"@id": simulation["@id"]}]
    assert _paths(graph, simulation, "input") == ["Demo.yaml"]
    container, sidecar = _paths(graph, simulation, "output")
    assert (demo.parent / container).is_file() and sidecar == sidecar_path(container).as_posix()
    hashes = {file["path"]: file.get("hash") for file in _nodes(graph, "LocalFile")}
    assert hashes[container]["algorithm"] == hashes["Demo.yaml"]["algorithm"] == "sha256"
    configuration = _configuration(graph)
    assert (configuration["lookupLabel"], configuration["configuration"]) == ("Demo.yaml", demo.read_text(encoding="utf-8"))


def test_the_graph_uses_the_types_the_schema_maps_to(study_graph, schema_mappings):
    """A run, its files, their checksums and its environment are written as the openMINDS types the schema maps ``Activity``, ``File``, ``Digest`` and ``SoftwareEnvironment`` to."""
    written = _types(study_graph[1])
    for element in ("Activity", "File", "Digest", "SoftwareEnvironment"):
        assert schema_mappings[element] & written, (
            f"the graph writes none of the types {element} maps to: {sorted(schema_mappings[element])}"
        )


def test_a_study_round_trips(demo, study_graph):
    graph, _ = study_graph
    _round_trips(tvbo.SimulationStudy.from_file(str(demo)), graph)
    assert type(load("openminds", graph)).__name__ == "SimulationStudy"


def test_an_experiment_round_trips_and_reruns_to_the_same_container(demo, tmp_path):
    experiment = tvbo.SimulationStudy.from_file(str(demo)).get_experiment(3)
    graph = experiment.to_openminds(demo.parent / "exp-3.jsonld")
    assert len(_nodes(graph, "Simulation")) == 1 and not _nodes(graph, "WorkflowExecution")
    back = _round_trips(experiment, demo.parent / "exp-3.jsonld")
    run_experiment(back, back._source_file, out_dir=tmp_path)
    (original,) = study_path("results", root=demo.parent).glob("*_result.h5")
    (rerun,) = tmp_path.glob("*_result.h5")
    with xr.open_dataset(original) as a, xr.open_dataset(rerun) as b:
        assert a.identical(b)


def test_a_run_exported_from_its_sidecar_has_its_experiments_graph(demo):
    """An experiment loaded from the frozen spec beside a container exports the run that wrote it, as the experiment its document declares exports it."""
    (container,) = study_path("results", root=demo.parent).glob("*_result.h5")
    tvbo.SimulationExperiment.from_file(str(container.with_suffix(".yaml"))).to_openminds(demo.parent / "sidecar.jsonld")
    tvbo.SimulationStudy.from_file(str(demo)).get_experiment(3).to_openminds(demo.parent / "exp-3-document.jsonld")
    assert _same(demo.parent / "sidecar.jsonld", demo.parent / "exp-3-document.jsonld")


def test_the_cli_reads_a_graph_back_from_wherever_it_wrote_it(demo):
    graph = demo.parent / "graphs" / "Demo.jsonld"
    _cli("export", "openminds", demo, "-o", graph)
    assert "../Demo.yaml" in {file["path"] for file in _nodes(json.loads(graph.read_text()), "LocalFile")}
    assert "loaded SimulationStudy" in _cli("import", graph)
    _cli("export", "openminds", demo, "-o", demo.parent / "graphs" / "Demo-again.jsonld")
    assert _same(graph, demo.parent / "graphs" / "Demo-again.jsonld")


@pytest.mark.parametrize("engine", ["snakemake", "slurm", "nextflow"])
def test_a_kit_of_a_graph_is_emitted_beside_the_document_it_names(demo, engine):
    graph = demo.parent / "graphs" / "Demo-kit.jsonld"
    _cli("export", "openminds", demo, "-o", graph)
    _cli("workflow", engine, graph)
    assert list((demo.parent / ".tvbo" / "kits" / "Demo").rglob(engine))
    assert not (graph.parent / ".tvbo").exists()


def test_a_kit_of_the_graph_of_one_experiment_runs_that_experiment(demo):
    from tvbo.cli.workflow import _build_plan

    graph = demo.parent / "graphs" / "exp-3-kit.jsonld"
    tvbo.SimulationStudy.from_file(str(demo)).get_experiment(3).to_openminds(graph)
    plan, _ = _build_plan(str(graph), engine="slurm", backend="tvboptim", experiment=None, overrides=[])
    assert (Path(plan.source_spec), plan.experiment_selector) == (demo.resolve(), "3")


def test_a_run_of_a_graph_is_a_run_of_the_document_it_names(tmp_path):
    """``tvbo run <graph>`` runs the document the graph names, so its record names that document and the runs export again."""
    _needs_runs()
    spec = _write_demo(tmp_path / "demo")
    _cli("run", spec)
    for owner, graph in (
        (tvbo.SimulationStudy.from_file(str(spec)), tmp_path / "Demo.jsonld"),
        (tvbo.SimulationStudy.from_file(str(spec)).get_experiment(3), tmp_path / "exp-3.jsonld"),
    ):
        written = owner.to_openminds(graph)
        _cli("run", graph)
        assert [node["@id"] for node in _nodes(owner.to_openminds(graph), "Simulation")] == [
            node["@id"] for node in _nodes(written, "Simulation")
        ]


def test_a_graph_git_annex_holds_names_its_files_from_the_dataset(tmp_path):
    """Saved in a DataLad dataset the graph file is a link into the annex, and its paths stay relative to the folder the link is in."""
    _needs_runs()
    spec = _write_demo(tmp_path / "demo")
    _cli("run", spec)
    graph = spec.parent / "Demo.jsonld"
    tvbo.SimulationStudy.from_file(str(spec)).to_openminds(graph)
    annexed = spec.parent / ".git" / "annex" / "SHA256E.jsonld"
    annexed.parent.mkdir(parents=True)
    graph.rename(annexed)
    graph.symlink_to(annexed)
    assert tvbo.SimulationStudy.from_openminds(graph).citekey == "Demo"


def test_a_study_name_with_a_space_is_encoded_in_the_iri_of_its_run(tmp_path):
    _needs_runs()
    spec = _write_demo(tmp_path / "demo")
    spec.write_text(spec.read_text(encoding="utf-8").replace("citekey: Demo", "citekey: My Study"), encoding="utf-8")
    _cli("run", spec)
    experiment = tvbo.SimulationStudy.from_file(str(spec)).get_experiment(3)
    (simulation,) = _nodes(experiment.to_openminds(tmp_path / "exp-3.jsonld"), "Simulation")
    assert simulation["@id"] == "https://w3id.org/tvbo/exp/My%20Study/exp-3"
    _round_trips(experiment, tmp_path / "exp-3.jsonld")


def test_two_studies_recorded_under_one_name_are_refused_rather_than_merged(tmp_path):
    """Two study files of one name and no ``citekey`` record their runs under one IRI, of which a graph can hold one."""
    _needs_runs()
    for folder in ("a", "b"):
        spec = _write_demo(tmp_path / folder)
        spec.with_name("study.yaml").write_text(
            spec.read_text(encoding="utf-8").replace("citekey: Demo\n", ""), encoding="utf-8"
        )
    outer = tmp_path / "Outer.yaml"
    outer.write_text(
        "tvbo_class: tvbo:SimulationStudy\ncitekey: Outer\ntitle: Outer\nstudies:\n  - !include a/study.yaml\n  - !include b/study.yaml\n",
        encoding="utf-8",
    )
    _cli("run", outer)
    with pytest.raises(ValueError, match="are both recorded as https://w3id.org/tvbo/exp/study/exp-3"):
        tvbo.SimulationStudy.from_file(str(outer)).to_openminds()


def test_an_export_without_the_openminds_package_says_what_to_install(demo, monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "openminds", None)
    refused = CliRunner().invoke(app, ["export", "openminds", str(demo)])
    assert refused.exit_code != 0
    assert "tvbo[openminds]" in refused.output


def test_a_run_redirected_with_o_round_trips_given_its_results(redirected):
    spec, out = redirected
    experiment = tvbo.SimulationExperiment.from_file(str(spec))
    with pytest.raises(ValueError, match="results="):
        experiment.to_openminds()
    _cli("export", "openminds", spec, "-o", out / "Lone.jsonld", "--results", out)
    _round_trips(experiment, out / "Lone.jsonld", results=out)
    (container,) = out.glob("*_result.h5")
    tvbo.SimulationExperiment.from_file(str(container.with_suffix(".yaml"))).to_openminds(out / "Lone-sidecar.jsonld")
    assert _same(out / "Lone.jsonld", out / "Lone-sidecar.jsonld")


def test_a_study_of_studies_round_trips_with_its_analysis_and_its_inline_sub_study(tree):
    study = tvbo.SimulationStudy.from_file(str(tree))
    graph = study.to_openminds(tree.parent / "Tree.jsonld")
    runs = {node["@id"].split("/tvbo/", 1)[1]: node for kind in ("Simulation", "DataAnalysis") for node in _nodes(graph, kind)}
    assert sorted(runs) == ["ana/Tree/meantheta", "exp/Sub/exp-3", "exp/Tree/exp-5"]
    assert runs["ana/Tree/meantheta"]["wasInformedBy"] == {"@id": runs["exp/Tree/exp-5"]["@id"]}
    assert _paths(graph, runs["exp/Tree/exp-5"], "output")[0] in _paths(graph, runs["ana/Tree/meantheta"], "input")
    _round_trips(study, tree.parent / "Tree.jsonld")
    sub = next(member for _, member in study.walk_studies() if member.citekey == "Sub")
    sub.get_experiment(3).to_openminds(tree.parent / "Sub-3.jsonld")
    _round_trips(sub.get_experiment(3), tree.parent / "Sub-3.jsonld")


def test_a_study_that_holds_a_study_file_round_trips_with_its_runs(nested):
    """``Outer`` runs nothing of its own and ``Inner``, which it holds by ``!include``, ran in its own directory: the graph holds Inner's run and is configured by Outer's document, so both come back."""
    study = tvbo.SimulationStudy.from_file(str(nested))
    graph = study.to_openminds(nested.parent / "Outer.jsonld")
    (simulation,) = _nodes(graph, "Simulation")
    assert simulation["@id"] == "https://w3id.org/tvbo/exp/Inner/exp-3"
    assert _paths(graph, simulation, "input") == ["inner/Inner.yaml"]
    assert _configuration(graph)["lookupLabel"] == "Outer.yaml"
    _round_trips(study, nested.parent / "Outer.jsonld")
    inner = next(member for _, member in study.walk_studies() if member.citekey == "Inner")
    inner.get_experiment(3).to_openminds(nested.parent / "Inner-3.jsonld")
    _round_trips(inner.get_experiment(3), nested.parent / "Inner-3.jsonld")


def test_a_study_of_studies_run_elsewhere_round_trips_given_its_results(tmp_path):
    """``run(root=...)`` puts each held study under a directory of its own beneath the root, and the graph reads them all from there once told the root's results directory."""
    _needs_runs()
    outer, elsewhere = _write_nested(tmp_path / "recipe"), tmp_path / "elsewhere"
    tvbo.SimulationStudy.from_file(str(outer)).run(root=elsewhere)
    study = tvbo.SimulationStudy.from_file(str(outer))
    with pytest.raises(ValueError, match="no recorded run"):
        study.to_openminds()
    results = study_path("results", root=elsewhere)
    graph = study.to_openminds(elsewhere / "Outer.jsonld", results=results)
    assert [node["@id"] for node in _nodes(graph, "Simulation")] == ["https://w3id.org/tvbo/exp/Inner/exp-3"]
    _round_trips(study, elsewhere / "Outer.jsonld", results=results)


def test_a_study_of_studies_redirected_with_o_keeps_its_sub_study_whatever_the_folder_is_called(tmp_path):
    """``-o`` moves the holder's own results alone, so its sub-study's are read from their own directory even where the folder named is spelled as the results directory of another root."""
    _needs_runs()
    (tmp_path / "recipe").mkdir()
    spec, out = _write_tree(tmp_path / "recipe"), study_path("results", root=tmp_path / "elsewhere")
    _cli("run", spec, "-o", out)
    graph = tvbo.SimulationStudy.from_file(str(spec)).to_openminds(tmp_path / "Tree.jsonld", results=out)
    assert sorted(node["@id"].rsplit("/", 2)[1] for node in _nodes(graph, "Simulation")) == ["Sub", "Tree"]


def test_an_experiment_that_reads_another_experiments_result_is_informed_by_its_run(tmp_path):
    _needs_runs()
    spec = _write_tree(tmp_path)
    reader = _EXPERIMENT.replace("  - id: 3\n", "  - id: 6\n").replace(
        "a: {value: 0.01}",
        "a: {used: {experiment: 5, output: integration__trajectory, sel: {time: 1.0, node: r0, variable: theta}}}",
    )
    spec.write_text(spec.read_text(encoding="utf-8").replace("analyses:\n", reader + "analyses:\n"), encoding="utf-8")
    _cli("run", spec)
    study = tvbo.SimulationStudy.from_file(str(spec))
    graph = study.to_openminds(tmp_path / "Tree.jsonld")
    runs = {node["@id"].rsplit("/", 1)[1]: node for node in _nodes(graph, "Simulation")}
    assert runs["exp-6"]["wasInformedBy"] == {"@id": runs["exp-5"]["@id"]}
    assert _paths(graph, runs["exp-5"], "output")[0] in _paths(graph, runs["exp-6"], "input")
    _round_trips(study, tmp_path / "Tree.jsonld")


def test_a_container_git_annex_holds_keeps_its_name_in_the_dataset(tmp_path):
    """git-annex replaces a saved container by a link into its store, and the graph still names the file of the dataset."""
    _needs_runs()
    spec = _write_tree(tmp_path)
    _cli("run", spec)
    study = tvbo.SimulationStudy.from_file(str(spec))
    study.to_openminds(tmp_path / "before.jsonld")
    store = tmp_path / ".git" / "annex" / "objects"
    store.mkdir(parents=True)
    for container in study_path("results", root=tmp_path).glob("*_result.h5"):
        container.rename(store / f"MD5E-{container.name}")
        container.symlink_to(store / f"MD5E-{container.name}")
    study.to_openminds(tmp_path / "after.jsonld")
    assert _same(tmp_path / "before.jsonld", tmp_path / "after.jsonld")


def test_a_container_without_a_record_is_named_as_left_out_of_the_graph(tmp_path, caplog):
    """A container gathered from parts that hold no record has none either, so a study's graph cannot hold it and says which it is."""
    _needs_runs()
    spec = _write_tree(tmp_path)
    _cli("run", spec)
    (sidecar,) = study_path("results", root=tmp_path).glob("*exp-5*_result.yaml")
    recipe = yaml.safe_load(sidecar.read_text(encoding="utf-8"))
    del recipe["provenance"]
    sidecar.write_text(yaml.safe_dump(recipe, sort_keys=False), encoding="utf-8")
    graph = tvbo.SimulationStudy.from_file(str(spec)).to_openminds(tmp_path / "Tree.jsonld")
    assert [node["@id"].rsplit("/", 2)[1] for node in _nodes(graph, "Simulation")] == ["Sub"]
    assert f"{sidecar.stem}.h5 there hold no record of a run" in caplog.text


def test_a_document_that_no_longer_declares_what_ran_is_refused_both_ways(tmp_path):
    """Changing the fragment experiment 3 takes its dynamics from changes the experiment without touching its document: the run is no longer exported, and the experiment read from a graph written before is refused until the fragment is back."""
    _needs_runs()
    outer = _write_nested(tmp_path)
    _cli("run", outer)
    experiment = tvbo.SimulationStudy.from_file(str(tmp_path / "inner" / "Inner.yaml")).get_experiment(3)
    experiment.to_openminds(tmp_path / "Inner-3.jsonld")
    fragment = tmp_path / "inner" / "kuramoto.yaml"
    original = fragment.read_text(encoding="utf-8")
    fragment.write_text(original.replace("0.0628", "0.1"), encoding="utf-8")
    with pytest.raises(ValueError, match="no longer declares"):
        tvbo.SimulationExperiment.from_openminds(tmp_path / "Inner-3.jsonld")
    with pytest.raises(ValueError, match="no longer declares"):
        tvbo.SimulationStudy.from_file(str(outer)).to_openminds()
    fragment.write_text(original, encoding="utf-8")
    assert tvbo.SimulationExperiment.from_openminds(tmp_path / "Inner-3.jsonld").model_dump() == experiment.model_dump()


def test_the_run_of_an_analysis_its_document_no_longer_declares_is_refused(tmp_path):
    _needs_runs()
    spec = _write_tree(tmp_path)
    _cli("run", spec)
    spec.write_text(spec.read_text(encoding="utf-8").replace(_ANALYSIS, ""), encoding="utf-8")
    with pytest.raises(ValueError, match="declares no analysis 'meantheta'"):
        tvbo.SimulationStudy.from_file(str(spec)).to_openminds()


def test_a_run_given_another_duration_is_not_the_experiment_its_document_declares(tmp_path):
    _needs_runs()
    spec = tmp_path / "Lone.yaml"
    spec.write_text(LONE, encoding="utf-8")
    _cli("run", spec, "--duration", "3")
    with pytest.raises(ValueError, match="not the one this run ran"):
        tvbo.SimulationExperiment.from_file(str(spec)).to_openminds()


_SWEPT_ANALYSIS = (
    "tvbo_class: tvbo:SimulationStudy\ncitekey: Swept\ntitle: A swept analysis\nexperiments: []\n"
    "analyses:\n  - name: square\n    equation: {rhs: 'x**2'}\n    execution: {backend: tvboptim}\n"
    "    arguments:\n      x: {value: 1.0}\n"
    "    explorations:\n      steps:\n        space:\n          arguments.x: {parameter: arguments.x, explored_values: [1.0, 2.0]}\n"
)
"""A study of one analysis, swept over two values of its argument."""


def test_a_cell_of_a_swept_analysis_is_not_a_run_of_it(tmp_path):
    """``--pin`` computes one cell of the sweep, which the export refuses as the analysis; the whole sweep is exported."""
    _needs_runs()
    spec, cell = tmp_path / "Swept.yaml", tmp_path / "cell"
    spec.write_text(_SWEPT_ANALYSIS, encoding="utf-8")
    study = tvbo.SimulationStudy.from_file(str(spec))
    _cli("run", spec, "--analysis", "square", "--pin", "arguments.x=2.0", "-o", cell)
    with pytest.raises(ValueError, match=r"holds one cell of its sweep, pinned at arguments\.x = 2\.0"):
        study.to_openminds(tmp_path / "Swept.jsonld", results=cell)
    _cli("run", spec, "--analysis", "square")
    assert len(_nodes(study.to_openminds(tmp_path / "Swept.jsonld"), "DataAnalysis")) == 1


def test_a_run_of_part_of_an_experiment_is_not_a_run_of_it(tmp_path):
    """A run sampled with ``--limit`` writes beside the results and records no digest of the experiment, so the export names where it went; a record without that digest is refused as no run of the declared experiment."""
    _needs_runs()
    spec = tmp_path / "Lone.yaml"
    spec.write_text(LONE, encoding="utf-8")
    _cli("run", spec, "--limit", "1")
    (sampled_dir,) = sampled_roots(results_root(str(spec), None))
    (sampled,) = sampled_dir.glob("*_result.yaml")
    assert "experiment_yaml_hash" not in yaml.safe_load(sampled.read_text(encoding="utf-8"))["provenance"]
    experiment = tvbo.SimulationExperiment.from_file(str(spec))
    with pytest.raises(ValueError, match="sampled with `--limit`"):
        experiment.to_openminds()
    _cli("run", spec)
    (sidecar,) = study_path("results", root=tmp_path).glob("*_result.yaml")
    record = yaml.safe_load(sidecar.read_text(encoding="utf-8"))
    del record["provenance"]["experiment_yaml_hash"]
    sidecar.write_text(yaml.safe_dump(record, sort_keys=False), encoding="utf-8")
    with pytest.raises(ValueError, match="holds no digest of an experiment"):
        experiment.to_openminds()


def test_an_experiment_in_no_study_and_the_results_below_it_are_exported_where_they_were_moved(tmp_path):
    _needs_runs()
    spec = tmp_path / "here" / "Lone.yaml"
    spec.parent.mkdir()
    spec.write_text(LONE, encoding="utf-8")
    _cli("run", spec, "-o", spec.parent / "runs")
    moved = spec.parent.rename(tmp_path / "there")
    experiment = tvbo.SimulationExperiment.from_file(str(moved / "Lone.yaml"))
    graph = experiment.to_openminds(moved / "runs" / "Lone.jsonld", results=moved / "runs")
    assert "../Lone.yaml" in {node["path"] for node in _nodes(graph, "LocalFile")}
    _round_trips(experiment, moved / "runs" / "Lone.jsonld", results=moved / "runs")


_CELLS = LONE + (
    "explorations:\n  steps:\n    each_cell: run\n    space:\n"
    "      integration.step_size: {parameter: integration.step_size, explored_values: [0.1, 0.2]}\n"
)
"""The lone experiment swept over two step sizes, every cell a whole run."""


def test_an_experiment_whose_cells_are_whole_runs_round_trips(tmp_path):
    """Its cells are gathered into one container, recorded as the one run of the experiment the document declares."""
    _needs_runs()
    spec = tmp_path / "Lone.yaml"
    spec.write_text(_CELLS, encoding="utf-8")
    _cli("run", spec)
    experiment = tvbo.SimulationExperiment.from_file(str(spec))
    assert len(_nodes(experiment.to_openminds(tmp_path / "Lone.jsonld"), "Simulation")) == 1
    _round_trips(experiment, tmp_path / "Lone.jsonld")


@pytest.mark.parametrize("part", [("--pin", "integration.step_size=0.1"), ("--max-iterations", "1")])
def test_a_pinned_or_capped_run_is_not_a_run_of_the_experiment(tmp_path, part):
    _needs_runs()
    spec = tmp_path / "Lone.yaml"
    spec.write_text(_CELLS, encoding="utf-8")
    _cli("run", spec, *part)
    with pytest.raises(ValueError, match="holds no digest of an experiment"):
        tvbo.SimulationExperiment.from_file(str(spec)).to_openminds()


def test_a_cohort_experiment_run_per_subject_comes_back_as_one_experiment(cohort):
    experiment = tvbo.SimulationStudy.from_file(str(cohort)).get_experiment(1)
    graph = experiment.to_openminds(cohort.parent / "exp-1.jsonld")
    assert sorted(node["@id"].rsplit("/", 1)[1] for node in _nodes(graph, "Simulation")) == [
        "sub-01_exp-1_model-Relaxation_result",
        "sub-02_exp-1_model-Relaxation_result",
    ]
    _round_trips(experiment, cohort.parent / "exp-1.jsonld")
    (sidecar,) = study_path("results", root=cohort.parent).glob("sub-01_*_result.yaml")
    (own,) = _nodes(tvbo.SimulationExperiment.from_file(str(sidecar)).to_openminds(), "Simulation")
    assert own["@id"].endswith("/sub-01_exp-1_model-Relaxation_result")
    assert "loaded SimulationExperiment" in _cli("import", cohort.parent / "exp-1.jsonld")


def test_runs_are_found_after_their_folder_moved_and_became_a_dataset(tmp_path):
    """A record states the root its files are named relative to, as a path from its own folder, so neither moving the folder nor a ``dataset_description.json`` written later loses the runs."""
    _needs_runs()
    spec = _write_demo(tmp_path / "before" / "code")
    _cli("run", spec)
    (tmp_path / "before").rename(tmp_path / "after")
    (tmp_path / "after" / "dataset_description.json").write_text('{"Name": "Demo", "BIDSVersion": "1.10.0"}', encoding="utf-8")
    moved = tmp_path / "after" / "code" / spec.name
    study = tvbo.SimulationStudy.from_file(str(moved))
    study.to_openminds(moved.parent / "Demo.jsonld")
    _round_trips(study, moved.parent / "Demo.jsonld")
    (sidecar,) = study_path("results", root=moved.parent).glob("*_result.yaml")
    graph = tvbo.SimulationExperiment.from_file(str(sidecar)).to_openminds()
    assert "Demo.yaml" in {file["path"] for file in _nodes(graph, "LocalFile")}


def test_a_study_graph_holds_only_the_runs_of_its_own_file(tmp_path):
    """A lone experiment run in a study's dataset read its own file, so the study's graph leaves it out and its own graph holds it."""
    _needs_runs()
    spec = _write_demo(tmp_path / "demo")
    tvbo.SimulationStudy.from_file(str(spec)).run()
    (spec.parent / "Lone.yaml").write_text(LONE, encoding="utf-8")
    _cli("run", spec.parent / "Lone.yaml")
    study = tvbo.SimulationStudy.from_file(str(spec)).to_openminds(spec.parent / "Demo.jsonld")
    lone = tvbo.SimulationExperiment.from_file(str(spec.parent / "Lone.yaml")).to_openminds()
    assert [node["@id"] for node in _nodes(study, "Simulation")] == ["https://w3id.org/tvbo/exp/Demo/exp-3"]
    assert [node["@id"] for node in _nodes(lone, "Simulation")] == ["https://w3id.org/tvbo/exp/Lone/exp-7"]
    assert tvbo.SimulationStudy.from_openminds(spec.parent / "Demo.jsonld").citekey == "Demo"


def test_a_document_changed_since_its_graph_was_written_is_refused(tmp_path):
    _needs_runs()
    spec = _write_demo(tmp_path / "demo")
    tvbo.SimulationStudy.from_file(str(spec)).run()
    tvbo.SimulationStudy.from_file(str(spec)).to_openminds(spec.parent / "Demo.jsonld")
    spec.write_text(spec.read_text(encoding="utf-8") + "# edited\n", encoding="utf-8")
    with pytest.raises(ValueError, match="has changed since the graph was written"):
        tvbo.SimulationStudy.from_openminds(spec.parent / "Demo.jsonld")
    tvbo.SimulationStudy.from_file(str(spec)).to_openminds(spec.parent / "Demo.jsonld")
    assert tvbo.SimulationStudy.from_openminds(spec.parent / "Demo.jsonld").citekey == "Demo"
    spec.write_text(spec.read_text(encoding="utf-8").replace("0.0628", "0.1"), encoding="utf-8")
    with pytest.raises(ValueError, match="no longer declares"):
        tvbo.SimulationStudy.from_file(str(spec)).to_openminds()


def test_records_that_name_no_document_are_named_as_such(tmp_path):
    """A record written before runs named the document they followed belongs to no document, and the refusal says so rather than asking for a run that happened."""
    _needs_runs()
    spec = _write_demo(tmp_path / "demo")
    tvbo.SimulationStudy.from_file(str(spec)).run()
    (sidecar,) = study_path("results", root=spec.parent).glob("*_result.yaml")
    document = yaml.safe_load(sidecar.read_text(encoding="utf-8"))
    del document["provenance"]["activities"][0]["plan"]
    sidecar.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")
    with pytest.raises(ValueError, match="1 record\\(s\\) there name no document"):
        tvbo.SimulationStudy.from_file(str(spec)).to_openminds()
    with pytest.raises(ValueError, match="names no document its run followed"):
        tvbo.SimulationExperiment.from_file(str(sidecar)).to_openminds()


def test_a_graph_given_as_json_ld_needs_the_dataset_root(demo, study_graph):
    _, graph = study_graph
    with pytest.raises(ValueError, match="root="):
        tvbo.SimulationStudy.from_openminds(graph)
    assert tvbo.SimulationStudy.from_openminds(graph, root=demo.parent).citekey == "Demo"


def test_a_run_the_graph_does_not_hold_is_refused(demo, study_graph):
    _, graph = study_graph
    with pytest.raises(ValueError, match="no simulation 'exp-9'"):
        tvbo.SimulationExperiment.from_openminds(graph, root=demo.parent, run="exp-9")


def test_a_graph_naming_an_experiment_its_document_does_not_declare_is_refused(demo, study_graph):
    _, graph = study_graph
    edited = json.loads(json.dumps(graph).replace("/exp/Demo/exp-3", "/exp/Demo/exp-9"))
    with pytest.raises(ValueError, match="declares no experiment 'exp-9'"):
        tvbo.SimulationExperiment.from_openminds(edited, root=demo.parent)


def test_results_is_refused_for_a_format_that_reads_no_runs(demo):
    refused = CliRunner().invoke(app, ["export", "yaml", str(demo), "--results", str(demo.parent)])
    assert refused.exit_code != 0
    assert "'yaml' format reads no --results; `openminds` does" in refused.output


def test_a_study_never_run_has_no_graph(tmp_path):
    pytest.importorskip("openminds")
    unrun = _write_demo(tmp_path / "unrun")
    with pytest.raises(ValueError, match="no recorded run"):
        tvbo.SimulationStudy.from_file(str(unrun)).to_openminds()


def test_an_experiment_from_no_file_has_no_graph():
    pytest.importorskip("openminds")
    with pytest.raises(ValueError, match="not loaded from a file"):
        tvbo.SimulationExperiment().to_openminds()


def test_tvbo_import_refuses_to_write_a_study_as_yaml(demo, study_graph):
    graph, _ = study_graph
    refused = CliRunner().invoke(app, ["import", str(graph), "-o", str(demo.parent / "copy.yaml")])
    assert refused.exit_code != 0
    assert "without --output" in refused.output


def test_save_refuses_a_suffix_it_infers_no_format_from(tmp_path):
    with pytest.raises(ValueError, match="No export format registered for suffix '.json'"):
        tvbo.SimulationExperiment().save(str(tmp_path / "experiment.json"))


def test_a_file_named_after_the_model_holds_only_bids_entity_values(demo):
    """An experiment saved into a directory is named ``ses-<id>_desc-<model>``, each value reduced to its alphanumeric characters, so no label puts a space or a hyphen into the name."""
    experiment = tvbo.SimulationStudy.from_file(str(demo)).get_experiment(3)
    experiment.dynamics.label = "Kuramoto (phase) model"
    assert experiment.get_experiment_file_prefix() == "ses-3_desc-Kuramotophasemodel"


def test_runs_on_different_machines_keep_their_own_environment(tmp_path):
    pytest.importorskip("openminds")
    from tvbo.share.openminds import _computations, _Declared, _Run

    (tmp_path / "Demo.yaml").write_text(STUDY, encoding="utf-8")

    def record(container: str, platform: str) -> dict:
        return {
            "act": {"iri": "tvbo:exp/Demo/exp-3", "plan": "Demo.yaml", "started_at": "2026-12-11T10:00:00+00:00"},
            "ent": {
                "root": str(tmp_path),
                "container": container,
                "sidecar": sidecar_path(container).as_posix(),
                "digest": {},
            },
            "env": {"name": "exp3-env", "platform": platform, "version": "3.12"},
            "soft": {"packages": [{"name": "tvbo", "version": "0.9"}]},
        }

    runs = [
        _Run.of("exp3/a", record("derivatives/tvbo/a_result.h5", "node-1")),
        _Run.of("exp3/b", record("derivatives/tvbo/b_result.h5", "node-2")),
    ]
    nothing_read = {run.container: _Declared([], [], [], None) for run in runs}
    first, second = _computations(runs, nothing_read, tmp_path, "Demo")
    assert (first.environment.hardware.name, second.environment.hardware.name) == ("node-1", "node-2")
