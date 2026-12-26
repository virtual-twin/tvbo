"""What the runs of a workflow kit record holds wherever the kit is: files are named from the kit's root and runs under the study the kit was written from, so a kit copied back from a cluster is exported to openMINDS as it is.

Each kit is emitted by the command line and its jobs run in this process, by the commands its launcher starts and from the directory it starts them in.
"""

from __future__ import annotations

import os
import re
import shlex
import shutil
import textwrap
from pathlib import Path

import pytest
import yaml

from tests.test_workflow_gather import AXES, FANNED, OMEGAS, STEM, _tvbo
from tvbo.classes.experiment import SimulationExperiment
from tvbo.classes.study import SimulationStudy
from tvbo.data.provenance import read_records

pytest.importorskip("tvboptim")

STUDY = (
    "tvbo_class: tvbo:SimulationStudy\ncitekey: Sweep2026\ntitle: A swept study\nexperiments:\n  - "
    + textwrap.indent(FANNED.strip() + "\n", "    ")[4:]
)
RESULTS = Path("derivatives/tvbo/200")
OMEGA = next(iter(AXES))


def _record(sidecar: Path) -> tuple[dict, dict]:
    """The provenance *sidecar* holds and its one activity."""
    held = yaml.safe_load(sidecar.read_text())["provenance"]
    return held, held["activities"][0]


def _emitted(folder: Path, engine: str, text: str = STUDY, name: str = "recipe") -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    recipe = folder / f"{name}.yaml"
    recipe.write_text(text)
    _tvbo("workflow", engine, recipe, "--backend", "tvboptim", "-o", folder / "kit")
    return folder / "kit"


def _run_snakemake_jobs(kit: Path, monkeypatch) -> None:
    """Run the cells of *kit* and gather them, from its root."""
    monkeypatch.chdir(kit)
    spec = "spec/200/experiment.yaml"
    for omega in OMEGAS:
        _tvbo("run", spec, f"--pin={OMEGA}={omega}", "--results-root", "derivatives/tvbo", "-o", RESULTS / f"omega={omega}")
    cells = [RESULTS / f"omega={omega}" / f"{STEM}.h5" for omega in OMEGAS]
    _tvbo("workflow", "finalize", *cells, "-o", RESULTS, "--stem", STEM, "--spec", spec)


@pytest.fixture(scope="module")
def ran(tmp_path_factory) -> Path:
    """A Snakemake kit of the swept study that ran in one place and lies in another."""
    kit = _emitted(tmp_path_factory.mktemp("cluster"), "snakemake")
    with pytest.MonkeyPatch.context() as monkeypatch:
        _run_snakemake_jobs(kit, monkeypatch)
    home = tmp_path_factory.mktemp("home") / "copied"
    shutil.move(kit, home)
    return home


def test_a_kit_s_records_name_its_files_from_its_root_and_its_runs_by_its_study(ran):
    for sidecar in [ran / RESULTS / f"{STEM}.yaml", *(ran / RESULTS).glob(f"omega=*/{STEM}.yaml")]:
        held, activity = _record(sidecar)
        assert (sidecar.parent / held["root"]).resolve() == ran.resolve()
        assert activity["plan"] == "spec/200/experiment.yaml"
        assert activity["iri"] == "tvbo:exp/Sweep2026/exp-200"


def test_a_result_of_a_kit_whose_network_is_inline_loads_from_its_sidecar(ran):
    declared = SimulationExperiment.from_file(str(ran / "spec" / "200" / "experiment.yaml"))
    for sidecar in (ran / RESULTS / f"{STEM}.yaml", ran / RESULTS / f"omega={OMEGAS[0]}" / f"{STEM}.yaml"):
        held = SimulationExperiment.from_file(str(sidecar))
        assert (held.network.matrix("weight", format="dense") == declared.network.matrix("weight", format="dense")).all()


@pytest.mark.parametrize("exported", ["spec", "sidecar"])
def test_a_kit_moved_after_its_runs_round_trips_through_openminds(ran, tmp_path, exported):
    pytest.importorskip("openminds")
    declared = SimulationExperiment.from_file(str(ran / "spec" / "200" / "experiment.yaml"))
    owner = declared if exported == "spec" else SimulationExperiment.from_file(str(ran / RESULTS / f"{STEM}.yaml"))
    graph = tmp_path / "graph.jsonld"
    owner.to_openminds(graph, **({"results": ran / RESULTS} if exported == "spec" else {}))
    assert SimulationExperiment.from_openminds(graph).model_dump() == declared.model_dump()


@pytest.mark.parametrize("stated", [None, "Sweep2025", "Sweep:2025/a#3"], ids=["no-name", "former-name", "separators"])
def test_the_runs_a_kit_holds_are_exported_once_it_is_written_anew_under_another_name(tmp_path, monkeypatch, stated):
    pytest.importorskip("openminds")
    kit = _emitted(tmp_path, "snakemake", STUDY.replace("Sweep2026", stated or "Sweep2026"))
    if stated is None:
        (kit / "plan_study.txt").unlink()
    _run_snakemake_jobs(kit, monkeypatch)
    assert _record(kit / RESULTS / f"{STEM}.yaml")[1]["iri"] == f"tvbo:exp/{stated or 'experiment'}/exp-200"
    _emitted(tmp_path, "snakemake")
    declared = SimulationExperiment.from_file(str(kit / "spec" / "200" / "experiment.yaml"))
    graph = tmp_path / "graph.jsonld"
    declared.to_openminds(graph, results=kit / RESULTS)
    assert SimulationExperiment.from_openminds(graph).model_dump() == declared.model_dump()


@pytest.mark.parametrize("engine", ["snakemake", "slurm", "nextflow"])
@pytest.mark.parametrize(("text", "name"), [(STUDY, "Sweep2026"), (FANNED, "Lone")], ids=["study", "experiment"])
def test_a_kit_states_the_name_a_run_of_its_document_is_recorded_under(tmp_path, engine, text, name):
    """The study's own, or for an experiment in a file of its own that file's; a kit that states none keeps the name its runs had, that of the frozen file."""
    from tvbo.run.study import study_id

    if engine == "slurm":
        text = text.replace("workflow: [Kuramoto.omega]", "chunk: 2")
    kit = _emitted(tmp_path, engine, text, "Lone")
    spec = next(p for p in (kit / "spec").rglob("*.yaml") if p.stem in ("200", "experiment"))
    frozen = SimulationExperiment.from_file(str(spec))
    assert study_id(frozen, str(spec)) == name
    (kit / "plan_study.txt").unlink()
    assert study_id(frozen, str(spec)) == spec.stem


@pytest.mark.parametrize("stage", ["symlink", "copy"])
def test_a_nextflow_task_records_the_kit_from_where_its_result_is_published(tmp_path, monkeypatch, stage):
    """The task runs on the kit's files staged into its work directory, linked or copied, and its result is copied into the kit when it ends."""
    kit = _emitted(tmp_path, "nextflow")
    pipeline = (kit / "main.nf").read_text()
    script = pipeline.split('script:\n    """\n', 1)[1].split('"""', 1)[0]
    for name, value in (("projectDir", kit), ("omega", OMEGAS[0])):
        script = script.replace(f"${{{name}}}", str(value))
    script = script.replace("\\\\", "\\").replace("\\\n", " ")
    task = tmp_path / "work" / "ab" / "cdef"
    (task / "kit").mkdir(parents=True)
    for name in re.search(r"channel\.value\(\[(.*?)\]", pipeline).group(1).replace("'", "").split(", "):
        source = kit / name
        if source.exists() and stage == "symlink":
            (task / "kit" / name).symlink_to(source)
        elif source.is_dir():
            shutil.copytree(source, task / "kit" / name)
        elif source.exists():
            shutil.copy(source, task / "kit" / name)
    monkeypatch.chdir(task / "kit")
    lines = [shlex.split(line.strip(), comments=True) for line in script.splitlines()]
    for words in lines:
        if words[:1] == ["export"]:
            variable, _, value = words[1].partition("=")
            monkeypatch.setenv(variable, os.path.expandvars(value))
    _tvbo(*next(words for words in lines if words[:1] == ["tvbo"])[1:])
    shutil.copytree(task / "out", kit / RESULTS, dirs_exist_ok=True)
    sidecar = kit / RESULTS / f"omega={OMEGAS[0]}" / f"{STEM}.yaml"
    held, activity = _record(sidecar)
    assert (sidecar.parent / held["root"]).resolve() == kit.resolve()
    assert activity["plan"] == "spec/200.yaml"
    assert activity["iri"] == "tvbo:exp/Sweep2026/exp-200"


@pytest.mark.parametrize("staged", [False, True], ids=["in-place", "staged-copy"])
def test_a_kit_run_names_the_results_it_read_from_the_kit(tmp_path, monkeypatch, staged):
    from tvbo.data.provenance import input_containers
    from tvbo.datamodel import DataRef
    from tvbo.run.study import provenance_root

    kit = _emitted(tmp_path, "nextflow")
    read = kit / "derivatives" / "tvbo" / "exp-7_result.h5"
    read.parent.mkdir(parents=True)
    read.touch()
    spec = kit / "spec" / "200.yaml"
    if staged:
        shutil.copytree(kit, tmp_path / "work" / "kit")
        spec = tmp_path / "work" / "kit" / "spec" / "200.yaml"
        monkeypatch.setenv("TVBO_KIT_ROOT", str(kit))
    root = provenance_root(str(spec), tmp_path / "work" / "out")
    assert input_containers([DataRef(experiment=7)], results_root=read.parent, study_root=root) == [
        "derivatives/tvbo/exp-7_result.h5"
    ]


def test_results_copied_home_without_their_kit_are_refused_for_the_missing_document(ran, tmp_path):
    """The results lie in the study as its own run would have left them, but the document they followed is the kit's."""
    pytest.importorskip("openminds")
    recipe = tmp_path / "recipe.yaml"
    recipe.write_text(STUDY)
    shutil.copytree(ran / RESULTS, tmp_path / RESULTS)
    with pytest.raises(ValueError, match="spec/200/experiment.yaml, which is not there.*export them from the kit"):
        SimulationStudy.from_file(str(recipe)).to_openminds(results=tmp_path / RESULTS)


def test_cells_copied_home_without_their_kit_are_gathered_as_a_run_of_the_study(ran, tmp_path):
    recipe = tmp_path / "recipe.yaml"
    recipe.write_text(STUDY)
    shutil.copytree(ran / RESULTS, tmp_path / "cells")
    cells = sorted((tmp_path / "cells").glob(f"omega=*/{STEM}.h5"))
    _tvbo("workflow", "finalize", *cells, "-o", tmp_path / "out", "--stem", STEM, "--spec", recipe)
    held, activity = _record(tmp_path / "out" / f"{STEM}.yaml")
    assert activity["iri"] == "tvbo:exp/Sweep2026/exp-200"
    assert (tmp_path / "out" / held["root"] / activity["plan"]).resolve() == recipe.resolve()


def test_an_analysis_of_a_kit_names_the_result_it_read_as_the_run_that_wrote_it_does(tmp_path, monkeypatch):
    from tests.test_study_kit_analyses import STATS, _emit_kit
    from tests.test_study_kit_analyses import STUDY as ANALYSED

    kit = _emit_kit(tmp_path / "study", "KitLines", ANALYSED, STATS)
    monkeypatch.chdir(kit)
    monkeypatch.syspath_prepend(str(kit / "code"))
    results = ("--results-root", "derivatives/tvbo", "-o")
    _tvbo("run", "spec/1/experiment.yaml", *results, "derivatives/tvbo/1")
    _tvbo("run", "spec/study.yaml", "--analysis", "mean", *results, "derivatives/tvbo")
    (written,) = read_records(kit, kit / "derivatives" / "tvbo" / "1").values()
    (analysis,) = read_records(kit, kit / "derivatives" / "tvbo").values()
    assert analysis["act"]["used"] == [written["ent"]["container"]]
    assert analysis["ent"]["root"] == written["ent"]["root"] == str(kit.resolve())
