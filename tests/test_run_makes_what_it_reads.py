"""A run of one experiment of a study first makes the analyses the experiment reads that no earlier run left behind, so an experiment runs from a fresh copy of the study that holds the declarations and no results."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import xarray as xr
from typer.testing import CliRunner

from tvbo import SimulationStudy
from tvbo.cli import app
from tvbo.run.analysis.container import container_path
from tvbo.run.results.io import write_container
from tvbo.run.study.analyses import run_named_analyses
from tvbo.run.study.options import RunOptions
from tvbo.run.study.run import run_study
from tvbo.specify.sources.containers import legacy_analysis_container_path

pytestmark = pytest.mark.backend_jax

WEIGHTS = np.array([[0.0, 1.0, 2.0], [1.0, 0.0, 3.0], [2.0, 3.0, 0.0]])

STUDY = """tvbo_class: tvbo:SimulationStudy
key: FreshCopy
title: An experiment on a published connectome
analyses:
  - name: published
    table:
      source: published.npz
      variables:
        - {name: weights, sheet: weights, dims: [node_i, node_j], index: {node_i: {sheet: regions}, node_j: {sheet: regions}}}
  - name: halved
    equation: {rhs: "w / 2"}
    execution: {backend: tvboptim}
    arguments: {w: {used: {analysis: published, output: weights}}}
    dims: [node_i, node_j]
  - name: unread
    equation: {rhs: "w * 2"}
    execution: {backend: tvboptim}
    arguments: {w: {used: {analysis: published, output: weights}}}
    dims: [node_i, node_j]
experiments:
  - id: 1
    dynamics:
      name: Decay
      state_variables:
        x: {equation: {rhs: "-k * x"}, initial_value: 1.0}
      parameters:
        k: {value: 2.0}
    network:
      nodes: [{id: 0, label: A}, {id: 1, label: B}, {id: 2, label: C}]
      edges: [{label: weight, format: dense, used: {analysis: halved, output: halved}}]
    integration: {method: euler, duration: 1.0, step_size: 0.1}
"""
"""An experiment whose network reads its weights from `halved`, which reads the converted file, beside an analysis nothing reads."""


@pytest.fixture
def recipe(tmp_path) -> Path:
    np.savez(tmp_path / "published.npz", weights=WEIGHTS, regions=np.array(["A", "B", "C"]))
    path = tmp_path / "FreshCopy.yaml"
    path.write_text(STUDY, encoding="utf-8")
    return path


def _run(recipe: Path, out_dir: Path | None = None, **options) -> set[str]:
    """Run experiment 1 of *recipe* alone; the analyses whose containers then exist where it wrote."""
    run_study(SimulationStudy.from_file(str(recipe)), str(recipe), out_dir, options=RunOptions(**options), experiment="1")
    return {name for name in ("published", "halved", "unread") if _container(recipe, name, out_dir).exists()}


def _container(recipe: Path, name: str, results: Path | None = None) -> Path:
    return container_path(name, results or recipe.parent / "derivatives" / "tvbo")


def test_one_experiment_makes_the_analyses_its_network_reads_and_no_other(recipe):
    assert _run(recipe) == {"published", "halved"}
    results = recipe.parent / "derivatives" / "tvbo"
    with xr.open_dataset(_container(recipe, "halved"), engine="h5netcdf") as ds:
        np.testing.assert_array_equal(ds["observation__halved"].values, WEIGHTS / 2)
    assert list(results.glob("exp-1*_result.h5"))


def test_a_container_that_exists_is_read_as_it_is(recipe):
    """Only what is missing is made: the container on disk is kept, and what it reads is not made either."""
    _run(recipe)
    _container(recipe, "published").unlink()
    kept = _container(recipe, "halved").stat().st_mtime_ns
    assert _run(recipe) == {"halved"}
    assert _container(recipe, "halved").stat().st_mtime_ns == kept


def test_a_container_of_the_older_layout_is_read_as_it_is(recipe):
    _run(recipe)
    older = legacy_analysis_container_path(recipe.parent / "derivatives" / "tvbo", "halved")
    older.parent.mkdir(parents=True)
    _container(recipe, "halved").rename(older)
    assert _run(recipe) == {"published"}


def test_a_run_reading_another_directory_makes_nothing_beside_it(recipe, tmp_path):
    """Under `--results-root` the inputs come from there: what it holds is read, and what it lacks is refused rather than made where nothing reads it."""
    _run(recipe)
    whole, out = recipe.parent / "derivatives" / "tvbo", tmp_path / "out"
    assert _run(recipe, out, results_root=whole) == set()
    _container(recipe, "halved").unlink()
    with pytest.raises(Exception, match="no saved result for analysis 'halved'"):
        _run(recipe, out, results_root=whole)
    assert not _container(recipe, "halved", out).exists()


def test_a_sampled_run_makes_what_the_whole_run_lacks_each_time_and_reads_what_it_holds(recipe):
    """A sample keeps its containers in a directory of its own and reads what it does not make from the whole run's."""
    sample = recipe.parent / "derivatives" / "tvbo-limit-2"
    for _ in range(2):
        assert _run(recipe, limit=2) == set()
        assert _container(recipe, "halved", sample).exists()
    _run(recipe)
    _container(recipe, "halved", sample).unlink()
    _run(recipe, limit=2)
    assert not _container(recipe, "halved", sample).exists()


def test_what_was_made_from_an_earlier_version_is_named(recipe, caplog):
    """Making a missing analysis again leaves the results made from the earlier one behind, and the run names them."""
    study = SimulationStudy.from_file(str(recipe))
    run_named_analyses(study, str(recipe), "unread")
    _container(recipe, "published").unlink()
    with caplog.at_level("WARNING"):
        _run(recipe)
    assert any("unread" in record.getMessage() for record in caplog.records)


def test_a_write_that_is_cut_off_leaves_no_container(tmp_path):
    with pytest.raises(ValueError):
        write_container(xr.Dataset({"x": ("k", np.zeros(2, dtype=[("a", float)]))}), tmp_path / "ana-x_result.h5")
    assert not list(tmp_path.iterdir())


def test_a_kit_checks_the_cells_of_an_experiment_whose_network_reads_an_analysis(recipe, tmp_path, tmp_path_factory):
    """A kit compares the network each cell builds with the one its frozen spec builds, which reads its layers from the results of the authoring study wherever the kit is written."""
    recipe.write_text(
        STUDY.replace(
            "    integration:",
            "    explorations: {named: {space: {network.label: {explored_values: [a, b]}}, each_cell: run}}\n    integration:",
        ),
        encoding="utf-8",
    )
    (tmp_path / "dataset_description.json").write_text('{"Name": "FreshCopy", "BIDSVersion": "1.10.0"}', encoding="utf-8")
    run_named_analyses(SimulationStudy.from_file(str(recipe)), str(recipe), "halved")
    said = CliRunner().invoke(
        app, ["workflow", "snakemake", str(recipe), "-o", str(tmp_path_factory.mktemp("elsewhere") / "kit")]
    )
    assert said.exit_code == 0, said.output
