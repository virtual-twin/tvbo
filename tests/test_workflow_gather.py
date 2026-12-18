"""A sweep a Snakemake kit runs as several jobs ends as one result container, the one a run of the whole sweep writes.

A kit splits a sweep two ways: ``distribute.workflow`` fans one ``tvbo run --pin`` job per cell of the named axes, and ``distribute.chunk`` cuts a vectorised sweep into ``tvbo run --shard i/N`` jobs. Either way one gather rule runs ``tvbo workflow finalize``, which places each part by what it holds (a shard its points, a pinned cell its pins as scalar coordinates), and a reference to the experiment reads the gathered container alone.
"""

from __future__ import annotations

import re
import shutil
import sys
import types
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from tvbo.cli import app
from tvbo.data import analysis_io
from tvbo.data.dataref import AmbiguousContainerError, locate_exp_container
from tvbo.data.types import reassemble_experiment_results
from tvbo.datamodel import Analysis

xr = pytest.importorskip("xarray")
pytest.importorskip("tvboptim")

runner = CliRunner()
STEM = "exp-200_model-Kuramoto_result"
OMEGAS, GAINS = (0.05, 0.06, 0.07), (0.5, 1.0)
AXES = {"Kuramoto.omega": OMEGAS, "Kuramoto.gain": GAINS}

RECIPE = """
id: 200
dynamics:
  name: Kuramoto
  label: Kuramoto
  parameters:
    omega: {name: omega, value: 0.0628, unit: rad_per_ms}
    gain: {name: gain, value: 1.0}
  coupling_inputs:
    c: {name: c, description: "coupling"}
  state_variables:
    theta:
      name: theta
      unit: rad
      equation: {lhs: "Derivative(theta, t)", rhs: "omega + gain * c"}
      variable_of_interest: true
      coupling_variable: true
  output: [theta]
  number_of_modes: 1
network:
  number_of_nodes: 2
  nodes: [{id: 0, label: r0}, {id: 1, label: r1}]
  edges: [{source: 0, target: 1, weight: 0.5}, {source: 1, target: 0, weight: 0.5}]
integration: {method: RungeKutta4thOrder, duration: 10.0, step_size: 1.0, transient_time: 0.0}
explorations:
  sweep:
    name: sweep
    mode: product
    space:
      - {parameter: Kuramoto.omega, explored_values: [0.05, 0.06, 0.07]}
      - {parameter: Kuramoto.gain, explored_values: [0.5, 1.0]}
workflow:
  distribute:
    DISTRIBUTE
"""
FANNED = RECIPE.replace("DISTRIBUTE", "workflow: [Kuramoto.omega]")
CHUNKED = RECIPE.replace("DISTRIBUTE", "chunk: 2")
FANNED_EVERYWHERE = RECIPE.replace("DISTRIBUTE", "workflow: [Kuramoto.omega, Kuramoto.gain]")
FANNED_ON_GAIN = RECIPE.replace("DISTRIBUTE", "workflow: [Kuramoto.gain]")


def _said(result) -> str:
    """What a refused command printed, with the panel's borders and line breaks gone, so a phrase the panel wrapped still reads whole."""
    return " ".join(re.sub("[│╭╮╰╯─]", " ", result.output).split())


def _tvbo(*args) -> str:
    result = runner.invoke(app, [str(a) for a in args])
    assert result.exit_code == 0, result.output
    return result.output


def _results(path) -> xr.DataArray:
    """The sweep's recorded trajectories in *path*, on the axis order a whole run writes."""
    with xr.open_dataset(path, engine="h5netcdf") as ds:
        return ds["results"].load().transpose("Kuramoto.omega", "Kuramoto.gain", "time", "node")


@pytest.fixture(scope="module")
def sweep(tmp_path_factory):
    """The fanned recipe, the whole sweep's container, and the three cells pinned on ``omega``, each in a directory whose name says nothing about its point."""
    root = tmp_path_factory.mktemp("gather")
    recipe = root / "fanned.yaml"
    recipe.write_text(FANNED)
    _tvbo("run", recipe, "-o", root / "whole")
    for job, omega in enumerate(OMEGAS):
        _tvbo("run", recipe, f"--pin=Kuramoto.omega={omega}", "-o", root / "cells" / f"job{job}")
    return recipe, root / "whole" / f"{STEM}.h5", root / "cells"


def _cells_copy(sweep, tmp_path) -> Path:
    cells = tmp_path / "cells"
    shutil.copytree(sweep[2], cells)
    return cells


def test_pinned_cells_gather_into_the_container_the_whole_sweep_writes(sweep, tmp_path):
    recipe, whole, _ = sweep
    cells = _cells_copy(sweep, tmp_path)
    _tvbo("workflow", "finalize", cells, "-o", cells, "--stem", STEM, "--spec", recipe)
    gathered = _results(cells / f"{STEM}.h5")
    xr.testing.assert_allclose(gathered, _results(whole))
    assert (cells / f"{STEM}.yaml").exists()
    assert (cells / "dataset_description.json").exists()


def test_the_gather_writes_the_recipe_and_frozen_network_the_whole_sweep_writes(sweep, tmp_path):
    """Analyses read a run's network beside its result; a gathered sweep carries the one a run of the whole sweep writes, and its recipe references it as that run's does."""
    import yaml

    recipe, whole, _ = sweep
    cells = _cells_copy(sweep, tmp_path)
    _tvbo("workflow", "finalize", cells, "-o", cells, "--stem", STEM, "--spec", recipe)
    network = STEM.replace("_result", "_network")
    assert sorted(p.name for p in cells.glob(f"{network}.*")) == sorted(p.name for p in whole.parent.glob(f"{network}.*"))
    assert yaml.safe_load((cells / f"{network}.yaml").read_text()) == yaml.safe_load(
        whole.with_name(f"{network}.yaml").read_text()
    )
    ours, theirs = (yaml.safe_load(p.read_text())["network"] for p in (cells / f"{STEM}.yaml", whole.with_suffix(".yaml")))
    assert ours == theirs


def test_gathering_again_does_not_take_the_gathered_container_for_a_part(sweep, tmp_path):
    recipe, whole, _ = sweep
    cells = _cells_copy(sweep, tmp_path)
    for _ in range(2):
        _tvbo("workflow", "finalize", cells, "-o", cells, "--stem", STEM, "--spec", recipe)
    xr.testing.assert_allclose(_results(cells / f"{STEM}.h5"), _results(whole))


def test_a_reference_reads_the_gathered_container_and_refuses_ungathered_cells(sweep, tmp_path):
    recipe, _, _ = sweep
    cells = _cells_copy(sweep, tmp_path)
    with pytest.raises(AmbiguousContainerError):
        locate_exp_container(cells, 200)
    _tvbo("workflow", "finalize", cells, "-o", cells, "--stem", STEM, "--spec", recipe)
    assert locate_exp_container(cells, 200) == cells / f"{STEM}.h5"


def test_an_analysis_of_the_fanned_experiment_reads_the_gathered_grid(sweep, tmp_path, monkeypatch):
    """An analysis reading the experiment gets the whole grid keyed by value, the same as from a run of the whole sweep, once its cells are gathered. Each analysis writes to a directory of its own, so the module's shared sweep is left as it was."""
    calls = types.ModuleType("_test_gather_calls")
    calls.final = lambda x: {"final": x.isel(time=-1)}
    monkeypatch.setitem(sys.modules, "_test_gather_calls", calls)
    recipe, whole, _ = sweep
    cells = _cells_copy(sweep, tmp_path)
    _tvbo("workflow", "finalize", cells, "-o", cells, "--stem", STEM, "--spec", recipe)

    def final(root, out):
        analysis = Analysis(
            name="final",
            callable={"name": "final", "module": "_test_gather_calls"},
            arguments={"x": {"used": {"experiment": 200, "output": "results"}}},
        )
        with xr.open_dataset(analysis_io.run_analysis(analysis, root, write_root=out), engine="h5netcdf") as ds:
            return ds["observation__final"].load()

    gathered = final(cells, tmp_path / "of-gathered")
    assert {"Kuramoto.omega", "Kuramoto.gain"} <= set(gathered.dims)
    xr.testing.assert_allclose(gathered, final(whole.parent, tmp_path / "of-whole"))


def test_a_run_archived_below_another_is_still_refused_as_a_second_run(sweep, tmp_path):
    """Only a container that says it was gathered makes the ones below it its parts."""
    whole = sweep[1]
    shutil.copytree(whole.parent, tmp_path / "results")
    shutil.copytree(whole.parent, tmp_path / "results" / "old")
    with pytest.raises(AmbiguousContainerError):
        locate_exp_container(tmp_path / "results", 200)


def test_a_sample_named_as_a_split_is_still_found(sweep, tmp_path):
    """A ``--limit`` sample carries the ``split-`` entity a shard does, and with nothing gathered above it, it is the run a reader wants."""
    sample = tmp_path / STEM.replace("_result", "_split-0000_result.h5")
    shutil.copy(sweep[1], sample)
    assert locate_exp_container(tmp_path, 200) == sample


def test_a_missing_cell_is_refused_with_its_point(sweep, tmp_path):
    cells = _cells_copy(sweep, tmp_path)
    shutil.rmtree(cells / "job1")
    with pytest.raises(ValueError, match=r"1 of 3 cells are missing, the first at \{'Kuramoto.omega': 0.06\}"):
        reassemble_experiment_results(cells, tmp_path / "out", stem=STEM, axes=lambda: AXES)


def test_two_cells_at_one_point_are_refused_by_name(sweep, tmp_path):
    cells = _cells_copy(sweep, tmp_path)
    shutil.copytree(cells / "job1", cells / "job1-again")
    with pytest.raises(ValueError, match=r"job1-again.*job1.*both hold the point"):
        reassemble_experiment_results(cells, tmp_path / "out", stem=STEM, axes=lambda: AXES)


def test_a_cell_pinned_off_the_axis_is_refused_by_name(sweep, tmp_path):
    cells = _cells_copy(sweep, tmp_path)
    with pytest.raises(ValueError, match=r"job0.*Kuramoto.omega = 0.05, which is not one of the axis's declared values"):
        reassemble_experiment_results(
            cells, tmp_path / "out", stem=STEM, axes=lambda: {**AXES, "Kuramoto.omega": (0.06, 0.07)}
        )


def test_a_whole_run_among_cells_is_refused_by_name(sweep, tmp_path):
    cells = _cells_copy(sweep, tmp_path)
    shutil.copytree(sweep[1].parent, cells / "whole")
    with pytest.raises(ValueError, match=r"whole.*is pinned on none of the swept axes .* and its sidecar records no --pin"):
        reassemble_experiment_results(cells, tmp_path / "out", stem=STEM, axes=lambda: AXES)


def _record_command(h5: Path, command: str | None) -> None:
    """Make the sidecar of *h5* record *command* as the command line of its run, or none, as a run started from the shell records its own."""
    import yaml

    sidecar = h5.with_suffix(".yaml")
    record = yaml.safe_load(sidecar.read_text())
    record["provenance"]["activities"] = [{"name": "run", "command": command}] if command else []
    sidecar.write_text(yaml.safe_dump(record))


def _without_pinned_axis(cells: Path, command: str | None) -> None:
    """Rewrite every cell under *cells* as a run that recorded no pin in its container wrote it, its sidecar recording *command* with the cell's own value put in, or no command."""
    for h5 in sorted(cells.glob("*/*_result.h5")):
        with xr.open_dataset(h5, engine="h5netcdf") as ds:
            omega = float(ds["Kuramoto.omega"])
            dropped = ds.load().drop_vars("Kuramoto.omega")
        dropped.to_netcdf(h5, engine="h5netcdf", mode="w")
        _record_command(h5, command.format(omega=omega) if command else None)


@pytest.mark.parametrize(
    "command", ["tvbo run spec.yaml --pin=Kuramoto.omega={omega} -o out", "tvbo run spec.yaml --pin Kuramoto.omega={omega}"]
)
def test_a_cell_without_its_pinned_axis_is_placed_by_the_pin_its_run_recorded(sweep, tmp_path, command):
    cells = _cells_copy(sweep, tmp_path)
    _without_pinned_axis(cells, command)
    reassemble_experiment_results(cells, tmp_path / "out", stem=STEM, axes=lambda: AXES)
    xr.testing.assert_allclose(_results(tmp_path / "out" / f"{STEM}.h5"), _results(sweep[1]))


def test_an_axis_with_one_declared_value_does_not_place_a_cell(sweep, tmp_path):
    """A single-valued axis a cell sweeps is a dimension of length one, which is no pin; the recorded pin places the cell."""
    cells = _cells_copy(sweep, tmp_path)
    _without_pinned_axis(cells, "tvbo run spec.yaml --pin=Kuramoto.omega={omega}")
    for h5 in sorted(cells.glob("*/*_result.h5")):
        held = xr.load_dataset(h5, engine="h5netcdf").expand_dims({"network.conduction_speed": [6.0]})
        held.to_netcdf(h5, engine="h5netcdf", mode="w")
    reassemble_experiment_results(
        cells, tmp_path / "out", stem=STEM, axes=lambda: {**AXES, "network.conduction_speed": (6.0,)}
    )
    gathered = xr.load_dataset(tmp_path / "out" / f"{STEM}.h5", engine="h5netcdf")["results"]
    xr.testing.assert_allclose(
        gathered.squeeze("network.conduction_speed", drop=True).transpose(*_results(sweep[1]).dims), _results(sweep[1])
    )


def test_a_cell_with_neither_its_pinned_axis_nor_a_recorded_pin_is_refused_by_name(sweep, tmp_path):
    cells = _cells_copy(sweep, tmp_path)
    _without_pinned_axis(cells, None)
    with pytest.raises(ValueError, match=r"job0.*its sidecar records no --pin, so it is not a cell of this sweep"):
        reassemble_experiment_results(cells, tmp_path / "out", stem=STEM, axes=lambda: AXES)


@pytest.mark.parametrize("gains", [GAINS, (0.5,)], ids=["two-values", "one-value"])
def test_cells_pinned_on_every_swept_axis_are_refused_rather_than_gathered(tmp_path, gains):
    """Such a cell ran its base run alone, so it holds none of the exploration's output a run of the whole sweep writes, however many values its axes declare."""
    recipe = tmp_path / "everywhere.yaml"
    recipe.write_text(FANNED_EVERYWHERE.replace("explored_values: [0.5, 1.0]", f"explored_values: {list(gains)}"))
    _tvbo("run", recipe, "--pin=Kuramoto.omega=0.05", "--pin=Kuramoto.gain=0.5", "-o", tmp_path / "cells" / "job0")
    with pytest.raises(ValueError, match=r"pinned on every swept axis"):
        reassemble_experiment_results(
            tmp_path / "cells", tmp_path / "out", stem=STEM, axes=lambda: {"Kuramoto.omega": OMEGAS, "Kuramoto.gain": gains}
        )


def test_each_cell_s_base_run_is_kept_on_its_pinned_axis(sweep, tmp_path):
    """Each cell ran its own base run at its pinned value, so a base-run variable carries the pinned axis, one base run per cell."""
    cells = _cells_copy(sweep, tmp_path)
    for h5 in sorted(cells.glob("*/*_result.h5")):
        ds = xr.load_dataset(h5, engine="h5netcdf")
        ds["integration__theta"] = xr.DataArray(np.full(4, float(ds["Kuramoto.omega"])), dims=["time_base"])
        ds.to_netcdf(h5, engine="h5netcdf", mode="w")
    reassemble_experiment_results(cells, tmp_path / "out", stem=STEM, axes=lambda: AXES)
    base = xr.load_dataset(tmp_path / "out" / f"{STEM}.h5", engine="h5netcdf")["integration__theta"]
    assert base.dims == ("Kuramoto.omega", "time_base")
    np.testing.assert_allclose(base.isel(time_base=0).values, OMEGAS)


def test_an_axis_table_is_carried_once_rather_than_once_per_cell(sweep, tmp_path):
    cells = _cells_copy(sweep, tmp_path)
    table = xr.DataArray(np.arange(4.0).reshape(2, 2), dims=["Kuramoto.gain", "entry"])
    for h5 in sorted(cells.glob("*/*_result.h5")):
        xr.load_dataset(h5, engine="h5netcdf").assign(axis_points__gain=table).to_netcdf(h5, engine="h5netcdf", mode="w")
    reassemble_experiment_results(cells, tmp_path / "out", stem=STEM, axes=lambda: AXES)
    gathered = xr.load_dataset(tmp_path / "out" / f"{STEM}.h5", engine="h5netcdf")["axis_points__gain"]
    xr.testing.assert_equal(gathered.drop_vars(list(gathered.coords)), table)


def test_only_the_parts_named_are_gathered(sweep, tmp_path):
    """A cell left from an earlier emission of the sweep, at a value it no longer declares, is not among the parts the gather is given; a listed line's trailing blank is not part of its path."""
    recipe, whole, _ = sweep
    cells = _cells_copy(sweep, tmp_path)
    shutil.copytree(cells / "job2", cells / "stale")
    stale = xr.load_dataset(cells / "stale" / f"{STEM}.h5", engine="h5netcdf").assign_coords({"Kuramoto.omega": 0.08})
    stale.to_netcdf(cells / "stale" / f"{STEM}.h5", engine="h5netcdf", mode="w")
    listing = tmp_path / "parts.txt"
    listing.write_text("\n".join(f"{p} " for p in sorted(cells.glob("job*/*_result.h5"))) + "\n")
    _tvbo("workflow", "finalize", "--parts-from", listing, "-o", tmp_path / "out", "--stem", STEM, "--spec", recipe)
    xr.testing.assert_allclose(_results(tmp_path / "out" / f"{STEM}.h5"), _results(whole))


def test_cells_fanned_on_a_later_axis_keep_the_declared_axis_order(sweep, tmp_path):
    _, whole, _ = sweep
    recipe = tmp_path / "on-gain.yaml"
    recipe.write_text(FANNED_ON_GAIN)
    for job, gain in enumerate(GAINS):
        _tvbo("run", recipe, f"--pin=Kuramoto.gain={gain}", "-o", tmp_path / "cells" / f"job{job}")
    _tvbo("workflow", "finalize", tmp_path / "cells", "-o", tmp_path / "out", "--stem", STEM, "--spec", recipe)
    with (
        xr.open_dataset(whole, engine="h5netcdf") as a,
        xr.open_dataset(tmp_path / "out" / f"{STEM}.h5", engine="h5netcdf") as b,
    ):
        assert b["results"].dims == a["results"].dims
        xr.testing.assert_allclose(b["results"].load(), a["results"].load())


_SECOND_EXPLORATION = {
    "omega-only": "  omega_only:\n    name: omega_only\n    mode: product\n    space:\n      - {parameter: Kuramoto.omega, explored_values: [0.05, 0.06, 0.07]}\n",
    "ensemble": "  ensemble:\n    name: ensemble\n    n_trials: 3\n",
}


def _with_second_exploration(recipe_text: str, kind: str) -> str:
    return recipe_text.replace("workflow:\n  distribute:", _SECOND_EXPLORATION[kind] + "workflow:\n  distribute:")


@pytest.mark.parametrize("kind", list(_SECOND_EXPLORATION))
def test_a_partial_fan_of_several_explorations_is_refused(tmp_path, kind):
    """Each job would run every exploration at its pinned values, which no gather turns into what a run of the whole sweep writes."""
    recipe = tmp_path / "two.yaml"
    recipe.write_text(_with_second_exploration(FANNED, kind))
    result = runner.invoke(app, ["workflow", "snakemake", str(recipe), "-o", str(tmp_path / "kit")])
    assert result.exit_code != 0 and "several explorations" in _said(result)
    _tvbo("workflow", "plan", recipe)


@pytest.mark.parametrize("recipe_text", [CHUNKED, FANNED_EVERYWHERE], ids=["chunked", "fanned-everywhere"])
def test_several_explorations_run_ungathered(tmp_path, recipe_text):
    """A chunked sweep of several explorations runs as one job, since its shards are counted over all of them, and a fan of every axis gathers nothing."""
    recipe = tmp_path / "two.yaml"
    recipe.write_text(_with_second_exploration(recipe_text, "ensemble"))
    _tvbo("workflow", "snakemake", recipe, "-o", tmp_path / "kit")
    assert "_gather:" not in (tmp_path / "kit" / "Snakefile").read_text()


def test_cells_whose_base_runs_differ_in_length_are_refused_by_name(sweep, tmp_path):
    cells = _cells_copy(sweep, tmp_path)
    for steps, h5 in enumerate(sorted(cells.glob("*/*_result.h5")), start=3):
        ds = xr.load_dataset(h5, engine="h5netcdf")
        ds.assign(integration__branch=xr.DataArray(np.zeros(steps), dims=["step"])).to_netcdf(h5, engine="h5netcdf", mode="w")
    with pytest.raises(ValueError, match=r"job0.*job1.*'step' at lengths 3 and 4.*integration__branch"):
        reassemble_experiment_results(cells, tmp_path / "out", stem=STEM, axes=lambda: AXES)


def test_shards_keep_the_first_shard_s_base_run_once(tmp_path):
    """Shards run on other nodes can differ in the last bit of their base runs; the first one's is kept."""
    recipe = tmp_path / "chunked.yaml"
    recipe.write_text(CHUNKED)
    for shard in range(2):
        _tvbo("run", recipe, f"--shard={shard:04d}/2", "-o", tmp_path / "shards")
    for shard, h5 in enumerate(sorted((tmp_path / "shards").glob("*_result.h5"))):
        ds = xr.load_dataset(h5, engine="h5netcdf")
        ds.assign(integration__theta=xr.DataArray(np.arange(4.0) + shard * 1e-15, dims=["time_base"])).to_netcdf(
            h5, engine="h5netcdf", mode="w"
        )
    reassemble_experiment_results(tmp_path / "shards", tmp_path / "out", stem=STEM)
    base = xr.load_dataset(tmp_path / "out" / f"{STEM}.h5", engine="h5netcdf")["integration__theta"]
    assert base.dims == ("time_base",) and np.array_equal(base.values, np.arange(4.0))


def _timed_on(h5: Path, host: str, cpu: str) -> None:
    """Give the part at *h5* a timing record of the machine *cpu* on *host*, as a timed run writes one."""
    ds = xr.load_dataset(h5, engine="h5netcdf")
    wall = xr.DataArray(np.ones(2), dims=["evaluation"], attrs={"host": host, "cpu_model": cpu})
    ds.assign(timing__wall_time=wall).to_netcdf(h5, engine="h5netcdf", mode="w")


def test_cells_timed_on_different_machine_classes_are_refused_rather_than_stamped_with_one(sweep, tmp_path):
    """One gathered variable carries one machine, so cells whose timing records name different CPU or GPU models are refused by name instead of keeping the first cell's machine or none."""
    cells = _cells_copy(sweep, tmp_path)
    for h5, cpu in zip(sorted(cells.glob("*/*_result.h5")), ["Xeon", "EPYC", "Xeon"], strict=True):
        _timed_on(h5, "node", cpu)
    with pytest.raises(
        ValueError, match=r"timing records of different machines, cell .* from (Xeon|EPYC) and cell"
    ) as refused:
        reassemble_experiment_results(cells, tmp_path / "out", stem=STEM, axes=lambda: AXES)
    assert "job1" in str(refused.value) and "EPYC" in str(refused.value)


def test_cells_timed_on_one_machine_class_keep_it(sweep, tmp_path):
    """Cells timed on several nodes of one machine class gather with that machine as the record's attributes."""
    cells = _cells_copy(sweep, tmp_path)
    for node, h5 in enumerate(sorted(cells.glob("*/*_result.h5"))):
        _timed_on(h5, f"node-{node}", "Xeon")
    reassemble_experiment_results(cells, tmp_path / "out", stem=STEM, axes=lambda: AXES)
    gathered = xr.load_dataset(tmp_path / "out" / f"{STEM}.h5", engine="h5netcdf")["timing__wall_time"]
    assert gathered.attrs["cpu_model"] == "Xeon"


def test_shards_timed_on_different_machine_classes_are_refused_rather_than_stamped_with_one(tmp_path):
    """A shard's timing record is not concatenated, so shards timed on different machine classes are refused by name instead of keeping the first shard's."""
    recipe = tmp_path / "chunked.yaml"
    recipe.write_text(CHUNKED)
    for shard in range(2):
        _tvbo("run", recipe, f"--shard={shard:04d}/2", "-o", tmp_path / "shards")
    for h5, cpu in zip(sorted((tmp_path / "shards").glob("*_result.h5")), ["Xeon", "EPYC"], strict=True):
        _timed_on(h5, "node", cpu)
    with pytest.raises(ValueError, match=r"shard .* from Xeon and shard .* from EPYC"):
        reassemble_experiment_results(tmp_path / "shards", tmp_path / "out", stem=STEM)


def test_a_cell_pinned_on_a_parameter_no_axis_sweeps_is_refused_by_name(sweep, tmp_path):
    cells = _cells_copy(sweep, tmp_path)
    for h5 in sorted(cells.glob("*/*_result.h5")):
        _record_command(h5, "tvbo run spec.yaml --pin=Kuramoto.omega=0.05 --pin=Kuramoto.phase=1")
    with pytest.raises(ValueError, match=r"job0.*was pinned on \['Kuramoto.phase'\], which none of the swept axes"):
        reassemble_experiment_results(cells, tmp_path / "out", stem=STEM, axes=lambda: AXES)


def test_a_dimension_only_a_later_cell_holds_is_refused_by_name(sweep, tmp_path):
    cells = _cells_copy(sweep, tmp_path)
    h5 = cells / "job1" / f"{STEM}.h5"
    ds = xr.load_dataset(h5, engine="h5netcdf")
    ds.assign(integration__rates=xr.DataArray(np.zeros(2), dims=["population"])).to_netcdf(h5, engine="h5netcdf", mode="w")
    with pytest.raises(ValueError, match=r"job1.*job0.*'population' at lengths 2 and 0.*integration__rates"):
        reassemble_experiment_results(cells, tmp_path / "out", stem=STEM, axes=lambda: AXES)


def test_cells_whose_base_runs_disagree_on_a_coordinate_are_refused_by_name(sweep, tmp_path):
    cells = _cells_copy(sweep, tmp_path)
    h5 = cells / "job1" / f"{STEM}.h5"
    ds = xr.load_dataset(h5, engine="h5netcdf")
    name = next(str(n) for n, index in ds.indexes.items() if index.dtype.kind == "f")
    ds.assign_coords({name: ds[name].values + 0.5}).to_netcdf(h5, engine="h5netcdf", mode="w")
    with pytest.raises(ValueError, match=rf"job0.*job1.*{re.escape(name)!s}.*different values"):
        reassemble_experiment_results(cells, tmp_path / "out", stem=STEM, axes=lambda: AXES)


def test_finalize_states_a_refusal_rather_than_raising(sweep, tmp_path):
    recipe = sweep[0]
    cells = _cells_copy(sweep, tmp_path)
    shutil.rmtree(cells / "job1")
    result = runner.invoke(
        app, ["workflow", "finalize", str(cells), "-o", str(tmp_path / "out"), "--stem", STEM, "--spec", str(recipe)]
    )
    assert result.exit_code == 1 and isinstance(result.exception, SystemExit) and "cells are missing" in _said(result)


def test_a_pin_no_exploration_sweeps_is_not_recorded_as_an_axis():
    from tvbo.classes.experiment import SimulationExperiment
    from tvbo.run.study import apply_axis_pins

    experiment = SimulationExperiment.from_string(
        FANNED.replace("      - {parameter: Kuramoto.gain, explored_values: [0.5, 1.0]}\n", "")
    )
    apply_axis_pins(experiment, [("Kuramoto.omega", 0.06), ("Kuramoto.gain", 2.0)])
    assert experiment._pinned_axes == {"Kuramoto.omega": 0.06}


def _zipped(distribute: str) -> str:
    return (
        RECIPE.replace("mode: product", "mode: zip")
        .replace("explored_values: [0.5, 1.0]", "explored_values: [0.5, 1.0, 1.5]")
        .replace("DISTRIBUTE", distribute)
    )


def test_a_chunked_paired_sweep_runs_as_one_job(tmp_path):
    """Its shards would be counted over the grid of its axes, three times as many as its points."""
    smk = _snakefile(tmp_path, _zipped("chunk: 8"))
    assert "_gather:" not in smk and "SHARD" not in smk


def test_a_chunked_warm_started_sweep_runs_as_one_job(tmp_path):
    """Each point starts from the state the one before it settled in, so a strided share of the points cannot be integrated apart."""
    smk = _snakefile(tmp_path, CHUNKED.replace("mode: product", "mode: product\n    sweep_seeding: from_previous"))
    assert "_gather:" not in smk and "SHARD" not in smk


@pytest.mark.parametrize(
    ("recipe_text", "reason"),
    [
        (_zipped("workflow: [Kuramoto.omega]"), "pairs its axes"),
        (FANNED.replace("mode: product", "mode: product\n    strategy: nsga2"), "adaptive search"),
        (FANNED.replace("mode: product", "mode: product\n    sweep_seeding: from_previous"), "sequential scan"),
    ],
    ids=["paired", "adaptive", "warm-started"],
)
def test_a_partial_fan_whose_jobs_miss_the_sweep_s_points_is_refused(tmp_path, recipe_text, reason):
    recipe = tmp_path / "unsplittable.yaml"
    recipe.write_text(recipe_text)
    result = runner.invoke(app, ["workflow", "snakemake", str(recipe), "-o", str(tmp_path / "kit")])
    assert result.exit_code != 0 and reason in _said(result)


def test_an_optimization_seeded_by_the_exploration_keeps_its_sweep_whole():
    """Each job would refine the best point of its own share, where a run of the whole sweep refines the best of all."""
    from types import SimpleNamespace

    from tvbo.cli.workflow import _unsplittable

    sweep = SimpleNamespace(mode="product", strategy="grid")
    fit = SimpleNamespace(depends_on="sweep")
    assert "optimization fit starts from the exploration" in _unsplittable(
        SimpleNamespace(explorations={"sweep": sweep}, optimizations={"fit": fit})
    )
    assert (
        _unsplittable(SimpleNamespace(explorations={"sweep": sweep}, optimizations={"fit": SimpleNamespace(depends_on=None)}))
        is None
    )
    named = SimpleNamespace(name="grid-sweep", mode="product", strategy="grid")
    by_name = SimpleNamespace(depends_on="grid-sweep")
    assert "optimization fit" in _unsplittable(SimpleNamespace(explorations={"sweep": named}, optimizations={"fit": by_name}))


def test_finalize_reads_a_spec_that_includes_a_fragment(sweep, tmp_path, monkeypatch):
    cells = _cells_copy(sweep, tmp_path)
    shutil.copy(sweep[0], tmp_path / "fragment.yaml")
    (tmp_path / "spec").mkdir()
    (tmp_path / "spec" / "fanned.yaml").write_text("<<: !include ../fragment.yaml\n")
    monkeypatch.chdir(tmp_path)
    _tvbo("workflow", "finalize", cells, "-o", tmp_path / "out", "--stem", STEM)
    xr.testing.assert_allclose(_results(tmp_path / "out" / f"{STEM}.h5"), _results(sweep[1]))


@pytest.mark.parametrize("layout", ["fanned.yaml", "200/experiment.yaml"], ids=["slurm", "snakemake"])
def test_finalize_finds_the_one_spec_beside_its_networks_and_unreadable_files(sweep, tmp_path, monkeypatch, layout):
    cells = _cells_copy(sweep, tmp_path)
    (tmp_path / "spec" / layout).parent.mkdir(parents=True)
    shutil.copy(sweep[0], tmp_path / "spec" / layout)
    (tmp_path / "spec" / "network.yaml").write_text(
        "tvbo_class: tvbo:Network\nnumber_of_nodes: 2\ndynamics: {Kuramoto: {name: Kuramoto}}\n"
    )
    (tmp_path / "spec" / "hcp_fc.yaml").write_text("number_of_nodes: 2\n")
    (tmp_path / "spec" / "subjects.yaml").write_text("subject: 1\nsubject: 2\n")
    monkeypatch.chdir(tmp_path)
    _tvbo("workflow", "finalize", cells, "-o", tmp_path / "out", "--stem", STEM)
    xr.testing.assert_allclose(_results(tmp_path / "out" / f"{STEM}.h5"), _results(sweep[1]))


def test_finalize_refuses_to_guess_among_several_specs(sweep, tmp_path, monkeypatch):
    cells = _cells_copy(sweep, tmp_path)
    (tmp_path / "spec").mkdir()
    for name in ("a.yaml", "b.yaml"):
        shutil.copy(sweep[0], tmp_path / "spec" / name)
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(app, ["workflow", "finalize", str(cells), "-o", str(tmp_path / "out"), "--stem", STEM])
    assert result.exit_code != 0 and "a.yaml, b.yaml" in _said(result) and not (tmp_path / "out").exists()


def test_working_out_the_shard_stem_leaves_the_split_an_experiment_holds():
    from tvbo.classes.experiment import SimulationExperiment
    from tvbo.cli.workflow import _shard_stem

    experiment = SimulationExperiment.from_string(CHUNKED)
    experiment._active_split = 1
    assert "split-0000" in _shard_stem(experiment) and experiment._active_split == 1
    del experiment._active_split
    _shard_stem(experiment)
    assert not hasattr(experiment, "_active_split")


def test_a_part_named_that_does_not_exist_is_refused_by_name(sweep, tmp_path):
    cells = _cells_copy(sweep, tmp_path)
    with pytest.raises(FileNotFoundError, match=r"the first .*job9"):
        reassemble_experiment_results([cells / "job0", cells / "job9"], tmp_path / "out", stem=STEM, axes=lambda: AXES)


def test_a_part_named_twice_is_gathered_once(sweep, tmp_path):
    _, whole, _ = sweep
    cells = _cells_copy(sweep, tmp_path)
    reassemble_experiment_results([cells, cells / "job1" / f"{STEM}.h5"], tmp_path / "out", stem=STEM, axes=lambda: AXES)
    xr.testing.assert_allclose(_results(tmp_path / "out" / f"{STEM}.h5"), _results(whole))


def test_finalize_refuses_a_parts_listing_that_names_no_part(sweep, tmp_path):
    (tmp_path / "parts.txt").write_text("\n")
    result = runner.invoke(
        app,
        [
            "workflow",
            "finalize",
            "--parts-from",
            str(tmp_path / "parts.txt"),
            "-o",
            str(tmp_path / "out"),
            "--spec",
            str(sweep[0]),
        ],
    )
    assert result.exit_code != 0 and "names no part" in _said(result) and not (tmp_path / "out").exists()


def test_a_recipe_that_fails_leaves_no_container(sweep, tmp_path):
    def _broken(out_dir):
        raise RuntimeError("the network's data is out of reach")

    cells = _cells_copy(sweep, tmp_path)
    with pytest.raises(RuntimeError, match="out of reach"):
        reassemble_experiment_results(cells, tmp_path / "out", stem=STEM, axes=lambda: AXES, recipe=_broken)
    assert not (tmp_path / "out" / f"{STEM}.h5").exists()


def test_cells_of_an_axis_declaring_one_value_gather_into_the_container_the_whole_sweep_writes(tmp_path):
    recipe = tmp_path / "one.yaml"
    recipe.write_text(FANNED.replace("explored_values: [0.05, 0.06, 0.07]", "explored_values: [0.05]"))
    _tvbo("run", recipe, "-o", tmp_path / "whole")
    _tvbo("run", recipe, "--pin=Kuramoto.omega=0.05", "-o", tmp_path / "cells" / "job0")
    _tvbo("workflow", "finalize", tmp_path / "cells", "-o", tmp_path / "cells", "--stem", STEM, "--spec", recipe)
    xr.testing.assert_allclose(_results(tmp_path / "cells" / f"{STEM}.h5"), _results(tmp_path / "whole" / f"{STEM}.h5"))


@pytest.mark.backend_tvboptim
def test_a_float_parameter_swept_over_values_written_as_integers_is_fanned_and_gathered_at_floats(tmp_path):
    """The experiment's axis reads `explored_values: [1, 2, 3]` of the float parameter `gain` as floats: its kit names the parts `gain=1.0`, `gain=2.0` and `gain=3.0`, and the cells pinned there gather into the float coordinates a run of the whole sweep writes."""
    smk = _snakefile(tmp_path, FANNED_ON_GAIN.replace("explored_values: [0.5, 1.0]", "explored_values: [1, 2, 3]"))
    assert "SWEEP_EXP_200_GAIN = [1.0, 2.0, 3.0]\n" in smk and 'f"{OUT_DIR}/200/gain={{gain}}/' in smk
    recipe = tmp_path / "sweep.yaml"
    _tvbo("run", recipe, "-o", tmp_path / "whole")
    for gain in ("1.0", "2.0", "3.0"):
        _tvbo("run", recipe, f"--pin=Kuramoto.gain={gain}", "-o", tmp_path / "cells" / f"gain={gain}")
    _tvbo("workflow", "finalize", tmp_path / "cells", "-o", tmp_path / "cells", "--stem", STEM, "--spec", recipe)
    gathered, whole = (_results(root / f"{STEM}.h5") for root in (tmp_path / "cells", tmp_path / "whole"))
    assert gathered["Kuramoto.gain"].dtype.kind == whole["Kuramoto.gain"].dtype.kind == "f"
    assert gathered["Kuramoto.gain"].values.tolist() == [1.0, 2.0, 3.0]
    xr.testing.assert_allclose(gathered, whole)


def test_a_recorded_command_that_does_not_parse_is_refused_naming_its_cell(sweep, tmp_path):
    cells = _cells_copy(sweep, tmp_path)
    _without_pinned_axis(cells, "tvbo run 'spec.yaml --pin=Kuramoto.omega={omega}")
    with pytest.raises(ValueError, match=r"job0.*gives no readable --pin"):
        reassemble_experiment_results(cells, tmp_path / "out", stem=STEM, axes=lambda: AXES)


@pytest.mark.parametrize("unreadable", ["command", "sidecar", "no-mapping"])
def test_a_cell_that_holds_its_pin_is_placed_whatever_its_sidecar_records(sweep, tmp_path, unreadable):
    """The provenance joins argv unquoted, so a quote leaves the command unparsable, and a node killed mid-write leaves the sidecar unparsable or a bare word."""
    cells = _cells_copy(sweep, tmp_path)
    for h5 in sorted(cells.glob("*/*_result.h5")):
        if unreadable == "command":
            _record_command(h5, "tvbo run spec.yaml -o /home/o'neil/out")
        elif unreadable == "sidecar":
            h5.with_suffix(".yaml").write_text("provenance: {activities: [\n")
        else:
            h5.with_suffix(".yaml").write_text("tvbo_cla\n")
    reassemble_experiment_results(cells, tmp_path / "out", stem=STEM, axes=lambda: AXES)
    xr.testing.assert_allclose(_results(tmp_path / "out" / f"{STEM}.h5"), _results(sweep[1]))


def test_a_cell_says_where_it_sits_whoever_started_its_run(sweep):
    """The pin is in the container itself, as a scalar coordinate that leaves the dimensions of an unpinned run, so a run started without a command line is placed like any other."""
    with xr.open_dataset(sweep[2] / "job1" / f"{STEM}.h5", engine="h5netcdf") as cell:
        assert cell["Kuramoto.omega"].ndim == 0 and float(cell["Kuramoto.omega"]) == OMEGAS[1]
        assert "Kuramoto.omega" not in cell.dims


def test_shards_gather_into_the_container_the_whole_sweep_writes(sweep, tmp_path):
    _, whole, _ = sweep
    recipe = tmp_path / "chunked.yaml"
    recipe.write_text(CHUNKED)
    for shard in range(2):
        _tvbo("run", recipe, f"--shard={shard:04d}/2", "-o", tmp_path / "200" / "shards")
    _tvbo("workflow", "finalize", tmp_path / "200", "-o", tmp_path / "200", "--stem", STEM, "--spec", recipe)
    gathered = _results(tmp_path / "200" / f"{STEM}.h5")
    np.testing.assert_allclose(gathered.sel({"Kuramoto.omega": list(OMEGAS), "Kuramoto.gain": list(GAINS)}), _results(whole))
    assert locate_exp_container(tmp_path, 200) == tmp_path / "200" / f"{STEM}.h5"


def test_a_point_held_by_two_shards_is_refused(tmp_path):
    recipe = tmp_path / "chunked.yaml"
    recipe.write_text(CHUNKED)
    _tvbo("run", recipe, "--shard=0/2", "-o", tmp_path / "shards")
    shard = next((tmp_path / "shards").glob("*_result.h5"))
    shutil.copy(shard, shard.with_name(shard.name.replace("split-0000", "split-0001")))
    with pytest.raises(ValueError, match=r"held by more than one shard"):
        reassemble_experiment_results(tmp_path / "shards", tmp_path / "out", stem=STEM)


def _snakefile(tmp_path, recipe_text) -> str:
    recipe = tmp_path / "sweep.yaml"
    recipe.write_text(recipe_text)
    _tvbo("workflow", "snakemake", recipe, "-o", tmp_path / "kit")
    return (tmp_path / "kit" / "Snakefile").read_text()


def test_the_gather_rule_runs_in_the_environment_its_cells_declare(tmp_path):
    smk = _snakefile(
        tmp_path, FANNED + "  slurm:\n    time: '02:00:00'\n    env:\n      - {name: HDF5_USE_FILE_LOCKING, value: 'FALSE'}\n"
    )
    gather = smk[smk.index("rule sweep_exp_200_gather:") :]
    assert "export HDF5_USE_FILE_LOCKING=FALSE && " in gather and "runtime=120" in gather


def test_the_gather_takes_memory_from_its_parts_and_keeps_the_cells_options(tmp_path):
    smk = _snakefile(tmp_path, FANNED + "  snakemake:\n    options:\n      - {name: slurm_extra, value: '--qos=long'}\n")
    gather = smk[smk.index("rule sweep_exp_200_gather:") :]
    assert "mem_mb=lambda wildcards, input, attempt: max(0, 2048 + 12 * int(input.size_mb)) * attempt" in gather
    assert 'slurm_extra="--qos=long"' in gather


def test_the_gather_retries_as_often_as_its_cells(tmp_path):
    """Its memory grows with each attempt, which only a retry reaches."""
    smk = _snakefile(tmp_path, FANNED + "  retries: 3\n")
    gather = smk[smk.index("rule sweep_exp_200_gather:") :]
    assert "retries: 3" in gather[: gather.index("run:")]


def test_the_gather_s_time_grows_with_each_retry_as_its_cells_does(tmp_path):
    smk = _snakefile(tmp_path, FANNED + "  retries: 2\n  slurm:\n    time: '01:00:00'\n")
    gather = smk[smk.index("rule sweep_exp_200_gather:") : smk.index("run:", smk.index("rule sweep_exp_200_gather:"))]
    assert re.search(r"runtime=lambda wildcards, attempt: \S+ \* attempt", gather), gather


def test_a_gpu_sweep_is_gathered_on_the_cluster_s_default_partition(tmp_path):
    """An empty partition overrides the profile's, which a GPU study sets to its GPU one, and the executor then submits to the cluster's default, so the GPU node's host memory is not asked of it."""
    smk = _snakefile(tmp_path, FANNED + "  slurm:\n    partition: gpu\n    gres: 'gpu:1'\n    mem: 480G\n")
    gather = smk[smk.index("rule sweep_exp_200_gather:") : smk.index("run:", smk.index("rule sweep_exp_200_gather:"))]
    assert 'slurm_partition=""' in gather and "gres" not in gather
    assert "491520" not in gather and "2048 + 12 * int(input.size_mb)" in gather


def test_finalize_refuses_a_parts_listing_that_does_not_exist(tmp_path):
    result = runner.invoke(
        app,
        ["workflow", "finalize", "--parts-from", str(tmp_path / "missing.txt"), "-o", str(tmp_path / "out"), "--stem", STEM],
    )
    assert result.exit_code == 2 and "'--parts-from'" in _said(result) and "does not exist" in _said(result)


def test_a_sweep_fanned_over_every_axis_has_no_gather_rule(tmp_path):
    smk = _snakefile(tmp_path, FANNED_EVERYWHERE)
    assert "rule sweep_exp_200:" in smk and "_gather:" not in smk


def test_the_slurm_gather_job_runs_in_the_environment_of_the_array(tmp_path):
    recipe = tmp_path / "chunked.yaml"
    recipe.write_text(CHUNKED + "  slurm:\n    env:\n      - {name: HDF5_USE_FILE_LOCKING, value: 'FALSE'}\n")
    _tvbo("workflow", "slurm", recipe, "-o", tmp_path / "kit")
    run, gather = ((tmp_path / "kit" / name).read_text() for name in ("run.sbatch", "finalize.sbatch"))
    for line in ("export HDF5_USE_FILE_LOCKING=FALSE", "RESULTS_ROOT="):
        assert line in run and line in gather
    assert '--results-root "${RESULTS_ROOT}"' in gather and "--spec spec/200.yaml" in gather


def test_a_chunked_sweep_is_as_many_snakemake_jobs_as_the_plan_counts(tmp_path):
    """``distribute.chunk`` shards under Snakemake as the plan says, with the ``--shard`` the sbatch kit uses and a gather behind it."""
    smk = _snakefile(tmp_path, CHUNKED)
    planned = int(re.search(r"(\d+) array task", _tvbo("workflow", "plan", tmp_path / "sweep.yaml")).group(1))
    shards = eval(re.search(r"_SHARD = (\[.*\])", smk).group(1))
    assert len(shards) == planned == 2
    assert "--shard={wildcards.shard}/2" in smk
    assert f'f"{{OUT_DIR}}/200/shards/{STEM.replace("_result", "_split-{{shard}}_result")}.h5"' in smk


@pytest.mark.parametrize("recipe_text", [FANNED, CHUNKED], ids=["fanned", "chunked"])
def test_the_kit_targets_one_gathered_result(tmp_path, recipe_text):
    smk = _snakefile(tmp_path, recipe_text)
    target = f'f"{{OUT_DIR}}/200/{STEM}.h5"'
    assert smk[smk.index("rule all:") : smk.index("rule sweep_exp_200:")].count(target) == 1
    gather = smk[smk.index("rule sweep_exp_200_gather:") :]
    assert target in gather and "expand(" in gather
    assert (
        f"tvbo workflow finalize --parts-from {{_parts:q}} -o $(dirname {{output}}) --stem {STEM} --spec spec/200/experiment.yaml --results-root "
        in gather
    )


@pytest.mark.parametrize(
    ("declared", "pins"),
    [(("1e-3", "1e-2"), (0.001, 0.01)), ((0, 1), (False, True)), ((0.1, 0.2), (0.1 + 1e-12, 0.2)), (("a", "b"), ("a", "b"))],
    ids=["text-spelled-numbers", "bool-pins", "round-tripped-float", "text"],
)
def test_a_cell_is_placed_by_its_pin_read_as_a_number_where_it_is_one(declared, pins):
    """A pin matches its declared value as a number wherever both read as one, a value YAML kept as the text ``1e-3`` and a bool pin included, and by its text otherwise."""
    from tvbo.data.types import place_pinned_cells

    cells = place_pinned_cells(["a.h5", "b.h5"], [{"x": pin} for pin in pins], ["x"], {"x": declared})
    assert cells == {(0,): 0, (1,): 1}
