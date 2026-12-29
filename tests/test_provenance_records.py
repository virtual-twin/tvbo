"""A run records what it did, beside the container it produced.

The frozen spec beside a container is the recipe; this record is the run — the command, the clock, the machine, the package versions and the checksum of what came out. None of that is derivable from a recipe, which is why it is kept. It lives under ``provenance:`` in the container's own sidecar rather than in a parallel ``prov/`` tree, so the two halves of the story sit in one file and cannot fall out of step. These pin that the record is written without being asked for, that every field in it is a pointer or read off the artifact, and that it never overwrites what the sidecar already said.
"""

import importlib.metadata
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr
import yaml
from rdflib import Graph, URIRef
from rdflib.compare import isomorphic
from rdflib.namespace import PROV, RDF, RDFS

import tvbo
from tvbo.run import provenance
from tvbo.specify import datamodel
from tvbo.specify.sources.study_layout import is_tracked, load_layout, relpath, study_path


@pytest.fixture
def study(tmp_path):
    """A study root holding one written container and the frozen spec beside it, as a run would leave it."""
    results = study_path("results", root=tmp_path)
    results.mkdir(parents=True)
    container = results / "exp-3_model-Kuramoto_result.h5"
    xr.Dataset(
        {
            "theta": xr.DataArray(np.zeros(4), dims=["time"]),
            "psd": xr.DataArray(np.ones(2), dims=["freq"]),
        }
    ).to_netcdf(container, engine="h5netcdf")
    provenance_sidecar = container.with_suffix(".yaml")
    provenance_sidecar.write_text(yaml.safe_dump({"id": 3, "label": "the frozen spec"}, sort_keys=False))
    return tmp_path, container


def _record(study, **kw):
    """Emit for the fixture's container and hand back the study root and the provenance block written."""
    root, container = study
    path = provenance.emit(container=container, produced_by="tvbo:exp/Demo/exp-3", outputs=["theta", "psd"], **kw)
    return root, yaml.safe_load(path.read_text())


def test_a_run_records_itself_in_the_containers_own_sidecar(study):
    """One file carries the recipe and the run; a reader who opened one has the other."""
    _root, container = study
    assert provenance.emit(container=container, produced_by="tvbo:exp/Demo/exp-3") == container.with_suffix(".yaml")


def test_no_parallel_provenance_tree_is_written(study):
    """The record travels with its container, so there is no second directory to keep in step."""
    root, _ = _record(study)
    assert not list(root.rglob("prov-*"))
    with pytest.raises(KeyError):
        relpath("provenance", load_layout())


def test_the_frozen_spec_beside_the_container_survives_the_record(study):
    """The sidecar is the recipe first; recording a run must add to that document, never replace it."""
    _root, document = _record(study)
    assert document["id"] == 3
    assert document["label"] == "the frozen spec"
    assert "provenance" in document


def test_an_assertion_this_run_does_not_make_is_left_alone(study):
    """The input fingerprints the cross-experiment cache reads are not the run's to make, so a re-run keeps them; the digest of the experiment that ran is, so a re-run that took none leaves none rather than a digest of another run."""
    _root, container = study
    sidecar = container.with_suffix(".yaml")
    sidecar.write_text(yaml.safe_dump({"id": 3, "provenance": {"experiment_yaml_hash": "abc123", "inputs": [{"iri": "x"}]}}))
    provenance.emit(container=container, produced_by="tvbo:exp/Demo/exp-3")
    record = yaml.safe_load(sidecar.read_text())["provenance"]
    assert "experiment_yaml_hash" not in record
    assert record["inputs"] == [{"iri": "x"}]
    assert record["activities"], "and the run's own account is there too"


def test_the_record_carries_the_containers_own_checksum(study):
    """Read off the artifact, so a record cannot claim a digest the file does not have."""
    import hashlib

    root, document = _record(study)
    _root, container = study
    expected = hashlib.sha256(container.read_bytes()).hexdigest()
    assert document["provenance"]["digest"]["sha256"]["value"] == expected


def test_a_claim_this_run_cannot_make_is_dropped_rather_than_inherited(study):
    """A digest is a claim about bytes: a re-run that wrote no container must leave none, not the one that last matched."""
    _root, container = study
    first = _record(study)[1]["provenance"]
    assert first["digest"] and first["outputs"]
    container.unlink()
    provenance.emit(container=container, produced_by="tvbo:exp/Demo/exp-3")
    record = yaml.safe_load(container.with_suffix(".yaml").read_text())["provenance"]
    assert "digest" not in record and "outputs" not in record


def test_the_record_lists_what_the_container_holds(study):
    """Read from the container rather than predicted from the spec: a run that recorded less than it declared is visible."""
    _root, document = _record(study)
    assert sorted(document["provenance"]["outputs"]) == ["psd", "theta"]


def test_the_recorded_command_carries_no_machine_path(study, monkeypatch):
    """Two runs are compared through these records; an interpreter path would differ while saying nothing about what ran."""
    monkeypatch.setattr(sys, "argv", ["/opt/homebrew/Caskroom/miniforge/base/bin/tvbo", "run", "Demo.yaml"])
    _root, document = _record(study)
    assert document["provenance"]["activities"][0]["command"] == "tvbo run Demo.yaml"


def test_the_recorded_command_carries_no_credentials(study, monkeypatch):
    """A record is published with its results, and a private study's address holds the token that opens it."""
    monkeypatch.setattr(sys, "argv", ["tvbo", "run", "https://me:pw@host/a@b/Demo.yaml?token=SECRET#x", "--no-figures"])
    _root, document = _record(study)
    assert document["provenance"]["activities"][0]["command"] == "tvbo run https://host/a@b/Demo.yaml --no-figures"


def test_the_activity_records_the_clock_and_what_produced_the_container(study):
    _root, document = _record(study, started_at="2026-01-01T00:00:00+00:00")
    activity = document["provenance"]["activities"][0]
    assert activity["started_at"] == "2026-01-01T00:00:00+00:00"
    assert activity["ended_at"] and activity["ended_at"] >= activity["started_at"]
    assert activity["iri"] == "tvbo:exp/Demo/exp-3"


def test_the_environment_reports_versions_that_actually_ran(study):
    """A pinned requirement is what was asked for; what ran is what the loaded code states, which the metadata of an editable install does not follow."""
    _root, document = _record(study)
    found = {r["name"]: r["version"] for r in document["provenance"]["environment"]["requirements"]}
    assert found["tvbo"] == tvbo.__version__
    assert "numpy" in found


def test_a_package_the_study_declared_is_recorded_with_what_ran(study):
    """So a package a study declares in an ``environment`` can be compared against the version that was installed."""
    _root, document = _record(study, declared=("pytest",))
    found = {r["name"] for r in document["provenance"]["environment"]["requirements"]}
    assert "pytest" in found


def test_the_environment_names_the_machine(study):
    _root, document = _record(study)
    environment = document["provenance"]["environment"]
    assert environment["platform"] and environment["version"]


def test_the_environment_names_the_processor(study):
    """Two machines that run the same versions can still round the last digit of a result differently."""
    from tvbo.common.machine import cpu_model

    _root, document = _record(study)
    assert document["provenance"]["environment"]["cpu_model"] == cpu_model() != ""


@pytest.fixture
def versioned(tmp_path):
    """A study committed to a repository of its own, whose recipe names a fragment, a function that runs git in it and one that commits all it holds."""

    def git(*arguments):
        identity = ("-c", "user.name=t", "-c", "user.email=t@example.org", "-c", "commit.gpgsign=false")
        done = subprocess.run(["git", "-C", tmp_path, *identity, *arguments], check=True, capture_output=True, text=True)
        return done.stdout.strip()

    def commit():
        git("add", ".")
        git("commit", "-q", "-m", "a version")

    (tmp_path / "Demo.yaml").write_text("dynamics: !include model.yaml\n")
    (tmp_path / "model.yaml").write_text("name: P\n")
    (tmp_path / "notes.md").write_text("notes\n")
    (tmp_path / ".gitignore").write_text("work/\n")
    git("init", "-q")
    commit()
    return tmp_path, git, commit


def test_auto_07p_is_recorded_by_the_commit_of_its_tree(versioned, monkeypatch):
    """AUTO-07p is a source tree and states no version, so its commit is what tells two runs of a continuation apart."""
    tree, git, _commit = versioned
    monkeypatch.setenv("AUTO_DIR", str(tree))
    assert provenance.auto_revision() == git("rev-parse", "HEAD")
    (tree / "notes.md").write_text("changed\n")
    assert provenance.auto_revision() == f"{git('rev-parse', 'HEAD')}-dirty"
    (tree / provenance.AUTO_REVISION_FILE).write_text("a1b2\n")
    assert provenance.auto_revision() == "a1b2"


def test_a_tree_inside_another_repository_has_no_revision(versioned, monkeypatch):
    """The commit of a repository that merely holds the tree says nothing about AUTO-07p."""
    (versioned[0] / "auto-07p").mkdir()
    monkeypatch.setenv("AUTO_DIR", str(versioned[0] / "auto-07p"))
    assert provenance.auto_revision() is None
    monkeypatch.delenv("AUTO_DIR")
    assert provenance.auto_revision() is None


@pytest.mark.parametrize("loaded", [False, True])
def test_the_record_names_auto_07p_where_the_run_loaded_it(versioned, monkeypatch, loaded):
    monkeypatch.setenv("AUTO_DIR", str(versioned[0]))
    if loaded:
        monkeypatch.setitem(sys.modules, "auto", SimpleNamespace())
    else:
        monkeypatch.delitem(sys.modules, "auto", raising=False)
    assert ("AUTO-07p" in {r.name for r in provenance._requirements()}) is loaded


def test_the_revision_of_a_plan_is_the_commit_it_was_run_at(versioned):
    root, git, _commit = versioned
    assert provenance.plan_revision(root / "Demo.yaml", root) == git("rev-parse", "HEAD")


@pytest.mark.parametrize("changed", ["Demo.yaml", "model.yaml", "code/helper.py"])
def test_a_change_no_commit_has_marks_the_revision(versioned, changed):
    """The recipe, a file it names and the study's code decide what ran, a new file of the code included."""
    root, git, _commit = versioned
    (root / changed).parent.mkdir(exist_ok=True)
    with (root / changed).open("a") as document:
        document.write("# changed\n")
    assert provenance.plan_revision(root / "Demo.yaml", root) == f"{git('rev-parse', 'HEAD')}-dirty"


def test_a_change_in_the_code_a_recipe_uses_marks_the_revision_wherever_that_code_is(versioned, tmp_path):
    """The directory a `code_source` names and the one beside the recipe count, whichever root the results go to."""
    root, git, commit = versioned
    (root / "lib").mkdir()
    (root / "code").mkdir()
    for folder in ("lib", "code"):
        (root / folder / "helper.py").write_text("a = 1\n")
    (root / "Demo.yaml").write_text("code_source: {path: lib}\n")
    commit()
    for folder in ("lib", "code"):
        (root / folder / "helper.py").write_text("a = 2\n")
        assert provenance.plan_revision(root / "Demo.yaml", tmp_path / "out") == f"{git('rev-parse', 'HEAD')}-dirty"
        git("checkout", "-q", folder)


def test_a_repointed_link_marks_the_revision_and_a_cache_does_not(versioned):
    """git-annex holds a file as a link into its store, and Python writes a cache beside the code it imports."""
    root, git, commit = versioned
    (root / "one").write_text("1")
    (root / "two").write_text("2")
    (root / "data.h5").symlink_to("one")
    (root / "Demo.yaml").write_text("data: data.h5\n")
    commit()
    (root / "code" / "__pycache__").mkdir(parents=True)
    (root / "code" / "__pycache__" / "helper.pyc").write_text("cache")
    assert provenance.plan_revision(root / "Demo.yaml", root) == git("rev-parse", "HEAD")
    (root / "data.h5").unlink()
    (root / "data.h5").symlink_to("two")
    assert provenance.plan_revision(root / "Demo.yaml", root) == f"{git('rev-parse', 'HEAD')}-dirty"


def test_a_commit_made_during_a_run_is_not_recorded_for_it(versioned):
    """A study run as part of a tree keeps what the tree began with."""
    from tvbo.run.study.recording import followed_revision, one_revision

    root, git, _commit = versioned
    began = git("rev-parse", "HEAD")
    with one_revision([(str(root / "Demo.yaml"), root)]):
        git("commit", "-q", "--allow-empty", "-m", "later")
        with one_revision():
            assert followed_revision(root / "Demo.yaml", root) == began != git("rev-parse", "HEAD")
    assert followed_revision(root / "Demo.yaml", root) == git("rev-parse", "HEAD")


def test_a_platform_jax_cannot_start_leaves_the_record_without_an_accelerator(study, monkeypatch):
    """A machine without the accelerator `JAX_PLATFORMS` names still records what ran on it."""
    import jax

    def unavailable():
        raise RuntimeError("Unable to initialize backend 'cuda'")

    monkeypatch.setattr(jax, "local_devices", unavailable)
    _root, document = _record(study)
    assert "gpu_model" not in document["provenance"]["environment"]


def test_a_change_the_run_does_not_read_leaves_the_revision_clean(versioned):
    root, git, _commit = versioned
    (root / "notes.md").write_text("other notes\n")
    assert provenance.plan_revision(root / "Demo.yaml", root) == git("rev-parse", "HEAD")


def test_a_plan_git_does_not_hold_has_no_revision(versioned, tmp_path_factory):
    """The commit of the repository around an ignored plan says nothing about that plan."""
    root, _git, _commit = versioned
    (root / "work").mkdir()
    elsewhere = tmp_path_factory.mktemp("elsewhere")
    for folder in (root / "work", elsewhere):
        (folder / "Demo.yaml").write_text("name: P\n")
        assert provenance.plan_revision(folder / "Demo.yaml", folder) is None


def test_a_kit_states_the_revision_of_the_plan_it_was_written_from(versioned):
    from tvbo.run.workflow.kit.written import _write_plan_revision

    root, git, _commit = versioned
    kit = root / "work" / "kit"
    (kit / "spec").mkdir(parents=True)
    _write_plan_revision(kit, root / "Demo.yaml")
    assert provenance.plan_revision(kit / "spec" / "exp-1.yaml", kit) == git("rev-parse", "HEAD")


def test_a_gathered_run_names_what_each_of_its_parts_ran_with(study):
    """The process that gathers the parts may run on another machine and at another commit."""
    root, container = study
    parts = []
    for part, (processor, revision) in enumerate([("one", "a1"), ("two", "a1"), ("one", None)]):
        parts.append(container.with_name(f"part-{part}_result.h5"))
        environment = datamodel.SoftwareEnvironment(name="e", cpu_model=processor)
        provenance.emit(container=parts[-1], produced_by="tvbo:exp/D/exp-3", environment=environment, plan_revision=revision)
    run = provenance.run_of_parts(parts, root)
    assert (run["environment"].cpu_model, run["environment"].gpu_model, run["plan_revision"]) == ("one, two", None, "a1")


@pytest.mark.parametrize(
    ("commands", "stated"),
    [
        (["run a.yaml --shard=0/2 -o out", "run a.yaml --shard=1/2 -o out"], "run a.yaml --shard=… -o out"),
        (["run a.yaml --pin=M.g=0.5 -o g1", "run a.yaml --pin=M.g=1.0 -o g2"], "run a.yaml --pin=M.g=… -o …"),
        (
            ["run a.yaml --pin=a=1 --pin=b=1 -o r/a=1/b=1", "run a.yaml --pin=a=2 --pin=b=1 -o r/a=2/b=1"],
            "run a.yaml --pin=a=… --pin=b=1 -o …",
        ),
        (["run a.yaml --shard=0/2", "run a.yaml --smoke"], "run a.yaml --shard=0/2 && run a.yaml --smoke"),
        ([], ""),
    ],
)
def test_the_commands_of_the_parts_are_stated_once(commands, stated):
    assert provenance._shared_command(commands) == stated


def test_the_environment_travels_in_full_rather_than_by_name(study):
    """This record is one container's sidecar, so a reference to an environment defined elsewhere would point outside the only file a reader has."""
    _root, document = _record(study)
    assert isinstance(document["provenance"]["environment"], dict)


def test_the_label_comes_from_the_producers_own_scope():
    assert provenance.prov_label("tvbo:exp/Demo/exp-3") == "exp3"
    assert provenance.prov_label("tvbo:ana/Demo/fcGradient") == "anafcGradient"


def test_a_missing_container_is_recorded_without_a_checksum(tmp_path):
    """A run that failed to write its container still says it ran; refusing to record that loses the only evidence."""
    results = study_path("results", root=tmp_path)
    results.mkdir(parents=True)
    path = provenance.emit(container=results / "exp-9_model-X_result.h5", produced_by="tvbo:exp/Demo/exp-9")
    record = yaml.safe_load(path.read_text())["provenance"]
    assert "digest" not in record
    assert record["activities"]


# ------------------------------------------------------- driven through `tvbo run`

STUDY = """tvbo_class: tvbo:SimulationStudy
citekey: Demo
title: "Provenance smoke study"
# WORKFLOW
experiments:
  - id: 3
    dynamics:
      name: Kuramoto
      label: Kuramoto
      parameters:
        omega: {name: omega, value: 0.0628, unit: rad_per_ms}
      coupling_inputs:
        c: {name: c, description: "coupling"}
      state_variables:
        theta:
          name: theta
          unit: rad
          equation: {lhs: "Derivative(theta, t)", rhs: "omega + c"}
          variable_of_interest: true
          coupling_variable: true
      output: [theta]
      number_of_modes: 1
    network:
      number_of_nodes: 2
      nodes:
        - {id: 0, label: r0}
        - {id: 1, label: r1}
      edges:
        - {source: 0, target: 1, weight: 0.5}
        - {source: 1, target: 0, weight: 0.5}
      coupling:
        KuramotoCoupling:
          label: KuramotoCoupling
          parameters:
            a: {value: 0.01}
            N: {value: 1.0}
          pre_expression: {rhs: "sin(theta_j - theta_i)"}
          post_expression: {rhs: "a * gx / N"}
          incoming_states: [theta]
          local_states: [theta]
    integration:
      method: RungeKutta4thOrder
      duration: 20.0
      step_size: 1.0
      transient_time: 0.0
"""


@pytest.fixture
def ran(tmp_path):
    """A study actually run by the CLI, which is the only thing that proves the wiring."""
    pytest.importorskip("tvboptim")
    from typer.testing import CliRunner

    from tvbo.cli import app

    def _run(extra=""):
        root = tmp_path / f"study{len(list(tmp_path.iterdir()))}"
        root.mkdir()
        (root / "Demo.yaml").write_text(STUDY.replace("# WORKFLOW\n", extra), encoding="utf-8")
        result = CliRunner().invoke(app, ["run", str(root / "Demo.yaml")])
        assert result.exit_code == 0, result.output
        return root

    return _run


def test_a_run_records_itself_without_being_asked(ran):
    """The sidecar is a product of the run and never tracked, so there is nothing for a study to switch off."""
    root = ran()
    sidecars = list(study_path("results", root=root).glob("*_result.yaml"))
    assert sidecars, "the run wrote no sidecar at all"
    assert any(yaml.safe_load(p.read_text()).get("provenance", {}).get("activities") for p in sidecars)


def test_the_recorded_container_is_the_one_the_run_wrote(ran):
    root = ran()
    sets = provenance.read_records(root)
    assert sets, "the run recorded nothing"
    container = next(iter(sets.values()))["ent"]["container"]
    assert (root / container).exists()


def test_the_outputs_are_read_from_the_container_not_the_spec(ran):
    """A run that recorded less than it declared must be visible in the record."""
    root = ran()
    entity = next(iter(provenance.read_records(root).values()))["ent"]
    with xr.open_dataset(root / entity["container"], engine="h5netcdf") as ds:
        assert entity["outputs"] == sorted(str(v) for v in ds.data_vars)


def test_provenance_is_a_product_of_the_run_and_never_tracked():
    """It records one machine at one moment, so committing it would assert a fact the next person's run contradicts."""
    record = load_layout()
    assert not is_tracked(relpath("results", record), record, ())


# ------------------------------------------------------------------ reading back


def test_a_record_is_read_back_under_its_own_label(study):
    """The label is what joins a run to its container, so reading keys on it and not on the filename."""
    root, _ = _record(study)
    sets = provenance.read_records(root)
    assert sorted(sets) == ["exp3"]
    assert sorted(sets["exp3"]) == ["act", "ent", "env", "soft"]


def test_a_sidecar_that_records_no_run_is_skipped_not_faulted(study):
    """It describes a container written before the run recorded itself; faulting would lose every record that is there."""
    root, container = study
    other = container.parent / "exp-4_model-Kuramoto_result.yaml"
    other.write_text(yaml.safe_dump({"id": 4}))
    _record(study)
    assert sorted(provenance.read_records(root)) == ["exp3"]


def test_two_containers_from_one_producer_are_both_read(study):
    """A cohort experiment fans into one container per subject; keying them all on the shared label would report the last one read as the whole run."""
    root, container = study
    other = container.parent / "exp-3_model-Kuramoto_sub-02_result.h5"
    other.write_bytes(container.read_bytes())
    _record(study)
    provenance.emit(container=other, produced_by="tvbo:exp/Demo/exp-3")
    sets = provenance.read_records(root)
    assert len(sets) == 2
    assert {r["ent"]["container"].rsplit("/", 1)[1] for r in sets.values()} == {container.name, other.name}


def test_a_record_states_the_root_its_files_are_named_from(study):
    """The root is a path from the sidecar's folder, and a reader names the container from it whatever directory it is given."""
    root, container = study
    _root, document = _record(study, root=root)
    assert not Path(document["provenance"]["root"]).is_absolute()
    entity = provenance.read_records(container.parent, container.parent)["exp3"]["ent"]
    assert entity["root"] == str(root.resolve())
    assert entity["container"] == provenance.entity_name(container, root)


def test_an_absent_results_directory_reads_as_no_records(tmp_path):
    assert provenance.read_records(tmp_path / "nowhere") == {}


# ------------------------------------------------------------------------ graph


def test_every_node_carries_its_prov_o_type(study):
    """A consumer draws or queries by what a node IS, never by where a filename put it."""
    root, _ = _record(study)
    graph = provenance.provenance_graph(root)
    assert {n["type"] for n in graph["nodes"]} <= {provenance.PROV_ACTIVITY, provenance.PROV_ENTITY, provenance.PROV_AGENT}
    assert any(n["type"] == provenance.PROV_ACTIVITY for n in graph["nodes"])


def test_the_entity_was_generated_by_the_activity_of_its_own_label(study):
    root, _ = _record(study)
    graph = provenance.provenance_graph(root)
    generated = [e for e in graph["edges"] if e["relation"] == "prov:wasGeneratedBy"]
    assert len(generated) == 1
    assert generated[0]["target"] == "activity:exp3"


def test_the_activity_is_attributed_to_the_packages_that_carried_it_out(study):
    root, _ = _record(study)
    graph = provenance.provenance_graph(root)
    agents = {n["label"]: n.get("version") for n in graph["nodes"] if n["type"] == provenance.PROV_AGENT}
    assert "tvbo" in agents and agents["tvbo"]


def test_runs_on_different_releases_are_different_agents(study, monkeypatch):
    """One agent per package at the version that ran, so a run is never credited to a release it did not use."""
    root, container = study
    other = container.parent / "exp-4_model-Kuramoto_result.h5"
    other.write_bytes(container.read_bytes())
    _record(study)
    here = tvbo.__version__
    monkeypatch.setattr(tvbo, "__version__", "0.0.1")
    provenance.emit(container=other, produced_by="tvbo:exp/Demo/exp-4")
    graph = provenance.provenance_graph(root)
    versions = {n["id"]: n["version"] for n in graph["nodes"] if n["label"] == "tvbo"}
    assert versions == {"agent:tvbo@0.0.1": "0.0.1", f"agent:tvbo@{here}": here}
    plans = {e["target"]: e["plan"] for e in graph["edges"] if "plan" in e}
    assert plans["agent:tvbo@0.0.1"] == "tvbo:exp/Demo/exp-4"


def test_a_run_of_an_uninstalled_tvbo_still_names_its_plan(study, monkeypatch):
    """A source tree on the path is not installed, and the run it made is credited to the version it states and followed a recipe all the same."""

    def not_installed(name):
        raise importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(importlib.metadata, "version", not_installed)
    root, _ = _record(study)
    plans = {e["target"]: e["plan"] for e in provenance.provenance_graph(root)["edges"] if "plan" in e}
    assert plans == {f"agent:tvbo@{tvbo.__version__}": "tvbo:exp/Demo/exp-3"}


def test_a_container_that_is_a_link_keeps_its_name_in_the_study(study):
    """DataLad moves a file's bytes into ``.git/annex`` and leaves a link, and the file is still the one the dataset names."""
    root, container = study
    _record(study)
    annexed = root / ".git" / "annex" / "SHA256E.h5"
    annexed.parent.mkdir(parents=True)
    container.rename(annexed)
    container.symlink_to(annexed)
    entity = provenance.read_records(root)["exp3"]["ent"]["container"]
    assert entity == container.relative_to(root).as_posix()


def test_a_used_reference_becomes_a_derivation_edge(study):
    """What makes a set of runs one derivation rather than a pile of independent ones."""
    root, _ = _record(study, used=["derivatives/tvbo/exp-1_model-X_result.h5"])
    graph = provenance.provenance_graph(root)
    used = [e for e in graph["edges"] if e["relation"] == "prov:used"]
    assert [e["target"] for e in used] == ["entity:derivatives/tvbo/exp-1_model-X_result.h5"]


def test_both_ends_of_a_used_edge_spell_the_container_the_same_way(study):
    """The entity a run produced and the reference a later run makes to it have to be one node, not two."""
    root, container = study
    produced = provenance.input_containers(
        [SimpleNamespace(experiment="3", analysis=None, iri=None)],
        results_root=container.parent,
        study_root=root,
    )
    _record(study)
    entity = provenance.read_records(root)["exp3"]["ent"]["container"]
    assert produced == [entity]


def test_a_graph_names_files_from_the_study_it_is_read_from(study, tmp_path):
    """A run redirected out of the study its recipe is in (``SimulationStudy.run(root=...)``) names its files from that study, and the graph of the folder it wrote into names them from that folder."""
    root, container = study
    used = container.parent / "exp-1_model-X_result.h5"
    _record(study, root=tmp_path / "elsewhere", used=[str(used)])
    graph = provenance.provenance_graph(root)
    files = {node["label"] for node in graph["nodes"] if node["type"] == provenance.PROV_ENTITY}
    assert files == {path.relative_to(root).as_posix() for path in (container, used)}


def test_a_run_of_one_session_names_the_shard_of_that_session(tmp_path):
    """A subject run by session has one shard per session, and the record names the one the run read."""
    from tvbo.run.study.options import RunOptions
    from tvbo.run.study.recording import experiment_inputs

    for session in ("pre", "post"):
        (tmp_path / f"sub-01_ses-{session}_exp-7_model-X_result.h5").touch()
    reader = SimpleNamespace(id=8, declared_references=lambda: [SimpleNamespace(experiment="7", analysis=None, iri=None)])
    options = RunOptions(subject="01", session="ses-post")
    used = experiment_inputs(reader, str(tmp_path / "study.yaml"), tmp_path, {"study_root": tmp_path}, options)
    assert used == ["sub-01_ses-post_exp-7_model-X_result.h5"]


def test_an_input_this_study_never_produced_is_still_a_node(study):
    """A reference to something this study did not compute is exactly what an external input looks like."""
    root, _ = _record(study, used=["sourcedata/empirical_fc.h5"])
    graph = provenance.provenance_graph(root)
    labels = {n["label"] for n in graph["nodes"] if n["type"] == provenance.PROV_ENTITY}
    assert "sourcedata/empirical_fc.h5" in labels


def test_an_unresolvable_used_binding_is_a_missing_edge_not_a_failed_run(tmp_path):
    """Provenance describes a run that already succeeded; a binding it never had to read is not a reason to fail it."""
    refs = [SimpleNamespace(experiment="404", analysis=None, iri=None)]
    assert provenance.input_containers(refs, results_root=tmp_path, study_root=tmp_path) == []


# -------------------------------------------------------------------------- rdf


def test_the_graph_exports_as_prov_o_rdf(study):
    """The same graph as W3C PROV-O triples, so a NIDM or BIDS-Prov consumer reads it without a tvbo reader."""
    root, _ = _record(study)
    rdf = provenance.provenance_rdf(root)
    assert {PROV.Activity, PROV.Entity, PROV.Agent, PROV.SoftwareAgent, PROV.Plan} <= set(rdf.objects(None, RDF.type))
    ((entity, activity),) = rdf.subject_objects(PROV.wasGeneratedBy)
    assert (activity, RDF.type, PROV.Activity) in rdf


def test_each_activity_names_the_plan_it_carried_out(study):
    """The one edge that says which recipe a result followed: tvbo ran the experiment's own IRI as its plan."""
    root, _ = _record(study)
    rdf = provenance.provenance_rdf(root)
    (association,) = rdf.objects(None, PROV.qualifiedAssociation)
    assert rdf.value(association, PROV.hadPlan) == URIRef("https://w3id.org/tvbo/exp/Demo/exp-3")
    assert str(rdf.value(rdf.value(association, PROV.agent), RDFS.label)) == "tvbo"


def test_a_plan_recorded_without_a_scheme_is_named_inside_the_dataset(study):
    """A relative IRI would resolve against each reader's own base, so the plan read back would not be the plan written."""
    root, container = study
    provenance.emit(container=container, produced_by="exp-3")
    assert set(provenance.provenance_rdf(root).objects(None, PROV.hadPlan)) == {URIRef("bids::prov#plan-exp-3")}


def test_files_are_named_by_their_bids_uri(study):
    """``bids::<path>`` as BEP028 names a file, so the graph still holds once the dataset has moved."""
    root, _ = _record(study, used=["sourcedata/empirical fc.h5"])
    rdf = provenance.provenance_rdf(root)
    files = set(rdf.subjects(RDF.type, PROV.Entity)) - set(rdf.subjects(RDF.type, PROV.Plan))
    assert {str(e) for e in files} == {
        "bids::derivatives/tvbo/exp-3_model-Kuramoto_result.h5",
        "bids::sourcedata/empirical%20fc.h5",
    }


@pytest.mark.parametrize("produced_by", ["tvbo:exp/Demo/exp-3", "tvbo:exp/My Study/exp-3", "exp-3"])
@pytest.mark.parametrize("fmt", ["turtle", "json-ld"])
def test_the_graph_read_back_is_the_graph_written(study, produced_by, fmt):
    root, container = study
    provenance.emit(container=container, produced_by=produced_by)
    rdf = provenance.provenance_rdf(root)
    assert isomorphic(Graph().parse(data=rdf.serialize(format=fmt), format=fmt), rdf)


def test_the_cli_prints_the_graph_and_refuses_an_unknown_format(study):
    from typer.testing import CliRunner

    from tvbo.cli import app

    root, _ = _record(study)
    printed = CliRunner().invoke(app, ["study", "prov", str(root)])
    assert printed.exit_code == 0, printed.output
    assert isomorphic(Graph().parse(data=printed.output, format="turtle"), provenance.provenance_rdf(root))
    for unwritable in ("nope", "nquads", "patch"):
        assert CliRunner().invoke(app, ["study", "prov", str(root), "--format", unwritable]).exit_code == 2


def test_the_cli_says_so_when_a_directory_holds_no_recorded_run(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from tvbo.cli import app

    warned = []
    monkeypatch.setattr("tvbo.cli._common.warn", warned.append)
    assert CliRunner().invoke(app, ["study", "prov", str(tmp_path)]).exit_code == 0
    assert "no recorded run" in "".join(warned)
