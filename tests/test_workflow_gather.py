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
from tvbo.run.analysis.arguments import reference_context
from tvbo.run.analysis.execute import run_analysis
from tvbo.run.analysis.table_import import _index_labels
from tvbo.run.provenance import _shared_command
from tvbo.run.results.container import SHARE
from tvbo.run.results.shards import _recorded_pins, reassemble_experiment_results
from tvbo.specify.datamodel import Analysis, DataRef
from tvbo.specify.sources.containers import AmbiguousContainerError, locate_exp_container
from tvbo.specify.sources.dataref import resolve_dataref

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
        return ds["results"].load().transpose("Kuramoto.omega", "Kuramoto.gain", "time", "variable", "node")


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


def _provenance(h5: Path) -> dict:
    import yaml

    return yaml.safe_load(h5.with_suffix(".yaml").read_text())["provenance"]


@pytest.mark.parametrize("split", ["cells", "shards"])
def test_the_gather_records_the_run_its_parts_recorded(sweep, tmp_path, split):
    """A part that ran elsewhere counts with its own machine and versions, never with those of the process that gathers it, and the parts are together a run of the experiment as declared."""
    import yaml

    recipe, whole, cells = sweep
    if split == "cells":
        cells = _cells_copy(sweep, tmp_path)
    else:
        cells = tmp_path / "shards"
        for shard in range(2):
            _tvbo("run", recipe, f"--shard={shard:04d}/2", "-o", cells)
    parts = sorted(cells.rglob("*_result.h5"))
    for i, part in enumerate(parts):
        _record_command(part, f"tvbo run spec.yaml --shard={i}/{len(parts)}")
    away = parts[0].with_suffix(".yaml")
    document = yaml.safe_load(away.read_text())
    record = document["provenance"]
    record["environment"] |= {"platform": "Elsewhere", "requirements": [{"name": "tvbo", "version": "0.0.1"}]}
    record["activities"][0]["started_at"] = "2001-01-01T00:00:00+00:00"
    away.write_text(yaml.safe_dump(document))
    _tvbo("workflow", "finalize", cells, "-o", tmp_path / "out", "--stem", STEM, "--spec", recipe)
    gathered, direct = _provenance(tmp_path / "out" / f"{STEM}.h5"), _provenance(whole)
    here = direct["environment"]
    assert gathered["environment"]["platform"] == f"Elsewhere, {here['platform']}"
    versions = {r["name"]: r["version"] for r in gathered["environment"]["requirements"]}
    installed = {r["name"]: r["version"] for r in here["requirements"]}
    assert versions == {**installed, "tvbo": f"0.0.1, {installed['tvbo']}"}
    assert gathered["activities"][0]["started_at"] == "2001-01-01T00:00:00+00:00"
    assert gathered["activities"][0]["iri"] == direct["activities"][0]["iri"]
    assert gathered["activities"][0]["command"].startswith("tvbo run spec.yaml --shard=… && ")
    for field in ("experiment_yaml_hash", "outputs"):
        assert gathered[field] == direct[field], field


@pytest.mark.parametrize("option", ["--max-iterations 2", "--smoke", "--duration 5", "--set integration.step_size=0.5"])
def test_the_record_of_a_gather_holds_no_digest_where_a_part_ran_another_experiment_than_declared(sweep, tmp_path, option):
    recipe, _, _ = sweep
    cells = _cells_copy(sweep, tmp_path)
    _record_command(min(cells.glob("*/*_result.h5")), f"tvbo run spec.yaml --pin=Kuramoto.omega=0.05 {option}")
    _tvbo("workflow", "finalize", cells, "-o", cells, "--stem", STEM, "--spec", recipe)
    assert "experiment_yaml_hash" not in _provenance(cells / f"{STEM}.h5")


def _drop_record(document: dict) -> None:
    del document["provenance"]


def _record_unknown_slot(document: dict) -> None:
    document["provenance"]["environment"]["from_another_version"] = 1


@pytest.mark.parametrize(("ran", "whole"), [((0, 1), True), ((0,), False)], ids=["every-share", "one-share"])
def test_only_every_share_of_a_sharded_sweep_is_a_run_of_the_experiment(tmp_path, ran, whole):
    """A smoke submission runs one array task and its gather follows, so the record of that gather claims no whole run."""
    recipe = tmp_path / "recipe.yaml"
    recipe.write_text(CHUNKED)
    for shard in ran:
        _tvbo("run", recipe, f"--shard={shard}/2", "-o", tmp_path / "shards" / str(shard))
        _record_command(
            next((tmp_path / "shards" / str(shard)).glob("*_result.h5")), f"tvbo run recipe.yaml --shard={shard}/2"
        )
    _tvbo("workflow", "finalize", tmp_path / "shards", "-o", tmp_path / "out", "--stem", STEM, "--spec", recipe)
    assert ("experiment_yaml_hash" in _provenance(tmp_path / "out" / f"{STEM}.h5")) == whole


@pytest.mark.parametrize(
    ("change", "recorded"), [(_drop_record, True), (_record_unknown_slot, False)], ids=["absent", "unreadable"]
)
def test_a_part_whose_record_is_absent_or_unreadable_never_fails_the_gather(sweep, tmp_path, change, recorded):
    """Without one part's record the run cannot be told to be the experiment as declared, so its record holds no digest; a record this version cannot read leaves the container without one."""
    import yaml

    recipe, _, _ = sweep
    cells = _cells_copy(sweep, tmp_path)
    sidecar = min(cells.glob("*/*_result.h5")).with_suffix(".yaml")
    document = yaml.safe_load(sidecar.read_text())
    change(document)
    sidecar.write_text(yaml.safe_dump(document))
    _tvbo("workflow", "finalize", cells, "-o", cells, "--stem", STEM, "--spec", recipe)
    gathered = yaml.safe_load((cells / f"{STEM}.yaml").read_text())
    assert ("provenance" in gathered) == recorded
    assert "experiment_yaml_hash" not in gathered.get("provenance", {})


def test_parts_without_a_record_leave_the_gathered_container_without_one(sweep, tmp_path, caplog):
    import yaml

    recipe, _, _ = sweep
    cells = _cells_copy(sweep, tmp_path)
    for h5 in cells.glob("*/*_result.h5"):
        document = yaml.safe_load(h5.with_suffix(".yaml").read_text())
        del document["provenance"]
        h5.with_suffix(".yaml").write_text(yaml.safe_dump(document))
    _tvbo("workflow", "finalize", cells, "-o", cells, "--stem", STEM, "--spec", recipe)
    assert "provenance" not in yaml.safe_load((cells / f"{STEM}.yaml").read_text())
    assert "none of its 3 parts holds one" in caplog.text


@pytest.mark.parametrize(
    ("values", "rows"),
    [([0.1 + 0.2, 0.3], 1), ([1.0, np.inf], 2), ([1.0, np.nan], 2), ([0.0, 1e-300], 2), ([1, 2], 2)],
)
def test_only_values_a_rounding_apart_are_one_swept_value(values, rows):
    from tvbo.run.results.shards import _one_value_per_point

    assert len(np.unique(_one_value_per_point(values))) == rows
    single = _one_value_per_point(np.array([np.float32(0.1), np.nextafter(np.float32(0.1), np.float32(1))]))
    assert single[0] == single[1]


def test_a_point_near_zero_and_the_declared_ones_of_a_log_axis_keep_their_rows():
    """Zero computed as 1e-17 on an axis reaching 0.6 is the declared zero, and declared points closer together than that stay apart."""
    from tvbo.run.results.shards import _one_value_per_point

    np.testing.assert_array_equal(_one_value_per_point([-0.3, 0.0, -1.4e-17, 0.6], (-0.3, 0.0, 0.6)), [-0.3, 0, 0, 0.6])
    log = [1e-20, 1e-18, 1.0]
    np.testing.assert_array_equal(_one_value_per_point(log, log), log)
    np.testing.assert_array_equal(_one_value_per_point([1.0, 5.0, np.inf], [1.0, np.inf]), [1.0, 5.0, np.inf])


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
        with xr.open_dataset(run_analysis(analysis, root, write_root=out), engine="h5netcdf") as ds:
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


def test_an_axis_a_gathered_run_holds_is_no_pin_of_it(tmp_path):
    """Its command states the values its parts do not share as one sign, and a result gathered from it is not placed by them."""
    h5 = tmp_path / "part_result.h5"
    h5.with_suffix(".yaml").write_text("provenance: {}\n")
    _record_command(h5, _shared_command([f"tvbo run a.yaml --pin=M.g={g} --pin=M.a=2.0 -o g{g}" for g in (0.5, 1.0)]))
    assert _recorded_pins(str(h5)) == {"M.a": 2.0}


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


def _timed_on(h5: Path, host: str | None, cpu: str | None) -> None:
    """Give the part at *h5* a timing record of the machine *cpu* on *host*, as a timed run writes one, on no named host where *host* is None, and naming no machine where *cpu* is None."""
    ds = xr.load_dataset(h5, engine="h5netcdf")
    machine = {"cpu_model": cpu, "host": host} if cpu else {}
    wall = xr.DataArray(np.ones(2), dims=["evaluation"], attrs={field: value for field, value in machine.items() if value})
    ds.assign(timing__wall_time=wall).to_netcdf(h5, engine="h5netcdf", mode="w")


MIXED = ["Xeon", "EPYC", "Xeon"]
"""The machine class each cell of the sweep is timed on, in the order of its omega."""

NODES = ("node-0", "node-1", "node-2")


def _timed_cells(sweep, tmp_path, cpus, hosts=NODES) -> Path:
    """The sweep's cells timed on *cpus* and *hosts*, in the order of their omega, gathered into ``out``."""
    cells = _cells_copy(sweep, tmp_path)
    for h5, host, cpu in zip(sorted(cells.glob("*/*_result.h5")), hosts, cpus, strict=True):
        _timed_on(h5, host, cpu)
    reassemble_experiment_results(cells, tmp_path / "out", stem=STEM, axes=lambda: AXES)
    return tmp_path / "out"


def _wall_time(**slots) -> DataRef:
    return DataRef(experiment=200, output="timing__wall_time", **slots)


REFUSED = r"'timing__wall_time': sets side by side timing records of different machines, the cell at Kuramoto.omega = 0.05 from Xeon and the cell at Kuramoto.omega = 0.06 from EPYC; select the cells of one machine class with `sel`, map the analysis over the cells \(`apply_on_dimension`\), or compare machines .*`stack`"


def test_cells_timed_on_different_machine_classes_gather_with_each_cell_s_machine_named_over_the_gathered_axis(
    sweep, tmp_path
):
    """A scheduler may place the cells of one sweep on nodes of different classes: every cell is gathered, and the timing record, which then names no machine of its own, names each cell's, host beside class, in coordinates over the gathered axis, which no other variable is read with."""
    out = _timed_cells(sweep, tmp_path, MIXED)
    with xr.open_dataset(out / f"{STEM}.h5", engine="h5netcdf") as ds:
        gathered = ds["timing__wall_time"].load()
    assert gathered.dims == ("Kuramoto.omega", "evaluation") and gathered.attrs == {"machine_per_cell": 1}
    assert gathered["cell_machine__cpu_model"].values.tolist() == MIXED
    assert gathered["cell_machine__host"].values.tolist() == list(NODES)
    results = resolve_dataref(DataRef(experiment=200, output="results"), results_root=out)
    assert not [name for name in results.coords if name.startswith("cell_machine__")]


@pytest.fixture
def mean_wall_time(monkeypatch):
    """A factory of analyses taking the mean of the gathered wall times, ``x``, a timing record of the machine ``x`` names, beside any other *arguments*, and the attributes of the arguments of each call, in order."""
    handed = []
    calls = types.ModuleType("_test_gather_mean")

    def mean(**records):
        handed.append({key: dict(record.attrs) for key, record in records.items()})
        return {"mean": records["x"].mean(keep_attrs=True)}

    calls.mean = mean
    monkeypatch.setitem(sys.modules, "_test_gather_mean", calls)

    def analysis(arguments=(), **used):
        x = {"used": {"experiment": 200, "output": "timing__wall_time", **used}}
        return Analysis(
            name="mean", callable={"name": "mean", "module": "_test_gather_mean"}, arguments={"x": x, **dict(arguments)}
        )

    return analysis, handed


def test_an_analysis_reducing_a_record_across_cells_of_two_machine_classes_is_refused_naming_both(
    sweep, tmp_path, mean_wall_time
):
    out = _timed_cells(sweep, tmp_path, MIXED)
    with pytest.raises(ValueError, match=REFUSED):
        run_analysis(mean_wall_time[0](), out, write_root=tmp_path / "analyses")


def test_validate_reads_a_record_of_two_machine_classes_as_the_run_does(sweep, tmp_path, mean_wall_time):
    """`tvbo validate study` reads the record of cells timed on two machine classes through the run's reader: a ``coordinate`` read of it, which takes no timing, and an analysis mapped over its cells pass, and an analysis reducing it across the cells is listed, as its run is refused."""
    from types import SimpleNamespace

    from tvbo.report.checks import study as study_checks

    out = _timed_cells(sweep, tmp_path, MIXED)
    analysis = mean_wall_time[0]
    study = SimpleNamespace(
        experiments=[SimpleNamespace(id=200)],
        analyses=[
            analysis(coordinate="cell_machine__cpu_model").model_copy(update={"name": "machines"}),
            analysis().model_copy(update={"name": "per_cell", "apply_on_dimension": ["Kuramoto.omega"]}),
            analysis().model_copy(update={"name": "across"}),
        ],
    )
    (problem,) = study_checks.binding_problems(study, out)[0]
    assert problem.startswith("analysis across, argument x: cannot be read as its run reads it (ValueError: ")
    assert re.search(REFUSED, problem)
    run_analysis(study.analyses[1], out, write_root=tmp_path / "analyses")
    with pytest.raises(ValueError, match=REFUSED):
        run_analysis(study.analyses[2], out, write_root=tmp_path / "analyses")


@pytest.mark.parametrize(
    "sel, machine",
    [
        ({"Kuramoto.omega": [0.05, 0.07]}, {"cpu_model": "Xeon"}),
        ({"Kuramoto.omega": 0.06}, {"cpu_model": "EPYC", "host": "node-1"}),
    ],
    ids=["two-nodes-of-one-class", "one-cell"],
)
def test_an_analysis_reading_the_cells_of_one_machine_class_reads_a_record_of_that_class(
    sweep, tmp_path, mean_wall_time, sel, machine
):
    """The cells of one class are read as a gather of cells of that one class stores them: the class as the record's attributes, with the host where the cells share one."""
    out = _timed_cells(sweep, tmp_path, MIXED)
    analysis, handed = mean_wall_time
    with xr.open_dataset(run_analysis(analysis(sel=sel), out, write_root=tmp_path / "analyses"), engine="h5netcdf") as ds:
        assert float(ds["observation__mean"]) == 1.0
    assert handed == [{"x": machine}]


@pytest.fixture
def _mean():
    from tvbo.report.figures.registry import register_transform
    from tvbo.specify.sources.array_transforms import TRANSFORMS

    register_transform("_test_gather_mean")(lambda da: da.mean("evaluation"))
    yield "_test_gather_mean"
    TRANSFORMS.pop("_test_gather_mean", None)


def test_a_transform_reads_the_record_on_the_machines_of_the_cells_it_reads(sweep, tmp_path, mean_wall_time, _mean):
    """A reference's transform reads the record whole, so the cells it reads are held to one machine class before it derives what no longer names them."""
    out = _timed_cells(sweep, tmp_path, MIXED)
    analysis, handed = mean_wall_time
    with pytest.raises(ValueError, match=REFUSED):
        run_analysis(analysis(transform=_mean), out, write_root=tmp_path / "analyses")
    run_analysis(analysis(transform=_mean, sel={"Kuramoto.omega": [0.05, 0.07]}), out, write_root=tmp_path / "analyses")
    assert len(handed) == 1


def _read_by(reader: str, out: Path):
    """The gathered wall times read across every cell by *reader*, a reader of kept results other than a study analysis."""
    from tvbo.report.figures.containers import load_layer
    from tvbo.run.study import manifest as study_manifest
    from tvbo.specify.sources import quantities

    if reader == "target":
        return quantities.read(types.SimpleNamespace(used=_wall_time(), reduce="mean"), out)
    if reader == "binding":
        binding = types.SimpleNamespace(
            used=_wall_time(sel={"evaluation": 0}), value=None, count=None, format=None, description=None
        )
        return study_manifest.resolve_binding(binding, out)
    layer = {"container": str(out / f"{STEM}.h5"), "output": "timing__wall_time", "frame": "static"}
    return load_layer(layer | ({"transform": "_test_gather_mean"} if reader == "layer-transform" else {}))


@pytest.mark.parametrize("reader", ["target", "binding", "layer", "layer-transform"])
def test_every_reader_of_kept_results_refuses_a_record_across_two_machine_classes(sweep, tmp_path, _mean, reader):
    """A target's reading, a report's number and a figure's layer read the record where its marks are read, before a reduction or transform derives what names no machine."""
    out = _timed_cells(sweep, tmp_path, MIXED)
    with pytest.raises(ValueError, match=REFUSED):
        _read_by(reader, out)


def _cohort(root: Path, cpus) -> Path:
    """A per-subject cohort of experiment 200 whose subjects were timed on *cpus*, one node each, in *root*."""
    root.mkdir(parents=True)
    for at, cpu in enumerate(cpus):
        wall = xr.DataArray(np.full(2, at + 1.0), dims=["evaluation"], attrs={"host": f"node-{at}", "cpu_model": cpu})
        xr.Dataset({"timing__wall_time": wall}).to_netcdf(root / f"sub-0{at + 1}_{STEM}.h5", engine="h5netcdf")
    return root


def test_a_cohort_whose_subjects_were_timed_on_two_machine_classes_is_read_on_the_machine_of_each_subject(
    tmp_path, mean_wall_time
):
    """Each subject's record is stacked with its machine named along ``subject``, so a read across the subjects is refused instead of carrying the first subject's machine, and an analysis mapped over them reads each on its own; subjects of one class on different nodes are read as that class, with no one node's name."""
    assert resolve_dataref(_wall_time(), results_root=_cohort(tmp_path / "xeon", ["Xeon"] * 3)).attrs == {"cpu_model": "Xeon"}
    root = _cohort(tmp_path / "mixed", MIXED)
    with pytest.raises(ValueError, match=r"the cell at subject = 01 from Xeon and the cell at subject = 02 from EPYC"):
        resolve_dataref(_wall_time(), results_root=root)
    assert resolve_dataref(_wall_time(coordinate="cell_machine__cpu_model"), results_root=root).values.tolist() == MIXED
    analysis, handed = mean_wall_time
    run_analysis(analysis().model_copy(update={"apply_on_dimension": ["subject"]}), root, write_root=tmp_path / "analyses")
    assert handed == [{"x": {"host": f"node-{at}", "cpu_model": cpu}} for at, cpu in enumerate(MIXED)]


def _cohort_of_gathers(sweep, tmp_path, *cpus) -> Path:
    """A per-subject cohort of experiment 200 whose subject ``0<n>`` is a gather of the sweep's cells timed on the *n*-th of *cpus*, in the order of their omega."""
    root = tmp_path / "cohort"
    root.mkdir()
    for at, classes in enumerate(cpus, start=1):
        gathered = _timed_cells(sweep, tmp_path / f"sub-{at}", classes)
        shutil.copy(gathered / f"{STEM}.h5", root / f"sub-0{at}_{STEM}.h5")
    return root


@pytest.mark.parametrize("second", [["EPYC", "EPYC", "Xeon"], ["Xeon"] * 3], ids=["two-classes", "one-class"])
def test_a_cohort_of_gathers_of_two_machine_classes_names_the_machine_of_each_cell_of_each_subject(sweep, tmp_path, second):
    """Subjects whose own containers gather cells of several classes are stacked naming every cell's machine along ``subject`` and the gathered axis, a subject of one class naming its class for each of its cells, rather than the first subject's cells' for all."""
    root = _cohort_of_gathers(sweep, tmp_path, MIXED, second)
    read = resolve_dataref(_wall_time(coordinate="cell_machine__cpu_model"), results_root=root)
    assert read.dims == ("subject", "Kuramoto.omega") and read.values.tolist() == [MIXED, second]


def test_a_machine_coordinate_of_a_gather_of_one_class_is_refused_naming_where_it_is_kept(sweep, tmp_path):
    """A gather of cells of one class names that class in the record's attributes, byte for byte as a gather of one class stores it, and no machine per cell, so a ``coordinate`` naming one is refused saying so."""
    out = _timed_cells(sweep, tmp_path, ["Xeon"] * 3)
    with pytest.raises(
        ValueError,
        match=r"`coordinate: cell_machine__cpu_model` names the machine each cell was timed on, which a gather names cell by cell only where its cells name more than one machine class, or some name none",
    ):
        resolve_dataref(_wall_time(coordinate="cell_machine__cpu_model"), results_root=out)


def test_a_gather_names_a_host_only_where_every_cell_names_the_same_one(sweep, tmp_path):
    """A host one cell does not name is not the record's, nor that cell's."""
    out = _timed_cells(sweep, tmp_path, ["Xeon"] * 3, ("node-a", None, "node-a"))
    with xr.open_dataset(out / f"{STEM}.h5", engine="h5netcdf") as ds:
        assert ds["timing__wall_time"].attrs == {"cpu_model": "Xeon"}
    assert resolve_dataref(_wall_time(sel={"Kuramoto.omega": 0.06}), results_root=out).attrs == {"cpu_model": "Xeon"}


@pytest.mark.parametrize("cpus", [["Xeon", "EPYC", None], ["Xeon", "Xeon", None]], ids=["two-classes", "one-class"])
def test_a_cell_whose_timing_record_names_no_machine_is_gathered_beside_cells_that_name_theirs(sweep, tmp_path, cpus):
    """The record names each cell's machine, empty for the cell that names none, so a cell read alone names its own, and a read across cells of two classes is refused."""
    out = _timed_cells(sweep, tmp_path, cpus)
    with xr.open_dataset(out / f"{STEM}.h5", engine="h5netcdf") as ds:
        gathered = ds["timing__wall_time"].load()
    assert gathered.attrs == {"machine_per_cell": 1}
    assert gathered["cell_machine__cpu_model"].values.tolist() == [cpu or "" for cpu in cpus]
    read = resolve_dataref(_wall_time(sel={"Kuramoto.omega": 0.05}), results_root=out)
    assert read.attrs == {"cpu_model": "Xeon", "host": "node-0"}
    if "EPYC" in cpus:
        with pytest.raises(ValueError, match=REFUSED):
            resolve_dataref(_wall_time(), results_root=out)


def test_a_machine_coordinate_a_gather_of_two_classes_does_not_carry_is_refused_naming_those_it_does(sweep, tmp_path):
    """A gather of cells that name no GPU names none per cell, and a misspelt field is no machine coordinate either: both are refused naming the coordinates the record carries."""
    out = _timed_cells(sweep, tmp_path, MIXED)
    for name in ("cell_machine__gpu_model", "cell_machine__cpu_modl"):
        with pytest.raises(ValueError, match=r"names no coordinate of the array, which carries .*'cell_machine__cpu_model'"):
            resolve_dataref(_wall_time(coordinate=name), results_root=out)


def test_attributes_every_cell_gives_alike_are_kept_however_they_compare():
    """A NaN and a ragged list that every cell gives are the same value, as xarray's ``drop_conflicts`` compares them; a key one cell lacks is dropped."""
    from tvbo.specify.sources.machines import joined_attrs

    cell = {"missing": np.nan, "bands": [[1], [2, 3]], "host": "node-a"}
    joined = joined_attrs([cell, {**cell, "bands": [[1], [2, 3]]}, {key: cell[key] for key in ("missing", "bands")}])
    assert sorted(joined) == ["bands", "missing"]


def test_a_cohort_of_a_gather_of_two_classes_and_a_run_of_the_whole_sweep_names_that_run_s_machine_on_each_of_its_cells(
    sweep, tmp_path
):
    """A subject whose sweep ran in one job holds one timing record for all its cells, which the stack names on each of them beside the cells of a subject gathered from cells of two classes."""
    root = _cohort_of_gathers(sweep, tmp_path, MIXED, ["Xeon"] * 3)
    one_job = root / f"sub-02_{STEM}.h5"
    ds = xr.load_dataset(one_job, engine="h5netcdf")
    wall = xr.DataArray(np.ones(2), dims=["evaluation"], attrs={"cpu_model": "Xeon", "host": "node-9"})
    ds.drop_vars("timing__wall_time").assign(timing__wall_time=wall).to_netcdf(one_job, engine="h5netcdf", mode="w")
    read = resolve_dataref(_wall_time(coordinate="cell_machine__cpu_model"), results_root=root)
    assert read.dims == ("subject", "Kuramoto.omega") and read.values.tolist() == [MIXED, ["Xeon"] * 3]


def test_a_gather_of_a_thousand_cells_on_two_machine_classes_names_the_machine_of_each(tmp_path):
    """Each cell's machine lies in coordinates over the gathered axis, which grow with the cells as the data does, so a gather of a thousand cells on two classes is written and read back cell by cell."""
    omegas = tuple(float(at) for at in range(1000))
    models = ("Intel(R) Xeon(R) Gold 6248 CPU @ 2.50GHz", "AMD EPYC 7742 64-Core Processor")
    for at, omega in enumerate(omegas):
        machine = {"host": f"node-{at:04d}.cluster.example.org", "cpu_model": models[at % 2]}
        cell = xr.Dataset(
            {"timing__wall_time": ("evaluation", np.ones(2), machine), "results": ("Kuramoto.gain", np.zeros(2))},
            coords={"Kuramoto.omega": omega, "Kuramoto.gain": list(GAINS)},
        )
        (tmp_path / "cells" / f"job{at}").mkdir(parents=True)
        cell.to_netcdf(tmp_path / "cells" / f"job{at}" / f"{STEM}.h5", engine="h5netcdf")
    reassemble_experiment_results(
        tmp_path / "cells", tmp_path / "out", stem=STEM, axes=lambda: AXES | {"Kuramoto.omega": omegas}
    )
    read = resolve_dataref(_wall_time(sel={"Kuramoto.omega": 999.0}), results_root=tmp_path / "out")
    assert read.attrs == {"cpu_model": models[1], "host": "node-0999.cluster.example.org"}


def test_an_analysis_mapped_over_the_cells_reads_each_on_the_machine_it_was_timed_on(sweep, tmp_path, mean_wall_time):
    """Mapped over the gathered axis, the analysis takes the cells one at a time, each read on its own machine, and refuses only the records of different classes it would set side by side in one call."""
    out = _timed_cells(sweep, tmp_path, MIXED)
    analysis, handed = mean_wall_time
    mapped = analysis().model_copy(update={"apply_on_dimension": ["Kuramoto.omega"]})
    run_analysis(mapped, out, write_root=tmp_path / "analyses")
    assert handed == [{"x": {"host": host, "cpu_model": cpu}} for host, cpu in zip(NODES, MIXED, strict=True)]
    beside = {"y": {"used": {"experiment": 200, "output": "timing__wall_time", "sel": {"Kuramoto.omega": 0.06}}}}
    mapped = analysis(arguments=beside).model_copy(update={"apply_on_dimension": ["Kuramoto.omega"]})
    with pytest.raises(
        ValueError,
        match=r"analysis 'mean' at Kuramoto.omega = 0.05: sets side by side timing records of different machines, argument 'x' from Xeon and argument 'y' from EPYC",
    ):
        run_analysis(mapped, out, write_root=tmp_path / "analyses")


def test_what_an_analysis_mapped_over_the_cells_derives_from_each_names_that_cell_s_machine(sweep, tmp_path, mean_wall_time):
    """A result computed cell by cell from timing records of different machine classes names each cell's machine over the mapped axis, as a gather does, so a later read across the cells is refused rather than stamped with the first cell's."""
    out = _timed_cells(sweep, tmp_path, MIXED)
    mapped = mean_wall_time[0]().model_copy(update={"apply_on_dimension": ["Kuramoto.omega"]})
    with xr.open_dataset(run_analysis(mapped, out, write_root=tmp_path / "analyses"), engine="h5netcdf") as ds:
        assert ds["observation__mean"]["cell_machine__cpu_model"].values.tolist() == MIXED
    with pytest.raises(
        ValueError, match=r"the cell at Kuramoto.omega = 0.05 from Xeon and the cell at Kuramoto.omega = 0.06 from EPYC"
    ):
        resolve_dataref(DataRef(analysis="mean", output="mean"), results_root=tmp_path / "analyses")


def _stamped(monkeypatch, mode, hosts):
    """An analysis sweeping ``arguments.at`` over the cells at 0.05 and 0.07 in *mode*, each call returning a value whose timing record names Xeon and the host of *hosts* that cell ran on, none where it is None."""
    calls = types.ModuleType("_test_gather_stamped")
    calls.stamped = lambda at=0: {
        "mean": xr.DataArray(1.0, attrs={"cpu_model": "Xeon"} | ({"host": hosts[int(at)]} if hosts[int(at)] else {}))
    }
    monkeypatch.setitem(sys.modules, "_test_gather_stamped", calls)
    return Analysis(
        name="mean",
        callable={"name": "stamped", "module": "_test_gather_stamped"},
        arguments={"at": {"value": 0}},
        explorations={
            "cells": {"mode": mode, "space": {"arguments.at": {"parameter": "arguments.at", "explored_values": [0, 2]}}}
        },
    )


@pytest.mark.parametrize("hosts", [NODES, ("node-a", "node-b", None)], ids=["two-hosts", "a-host-and-none"])
@pytest.mark.parametrize("laid_out", ["mapped", "product", "zip"])
def test_what_an_analysis_computes_cell_by_cell_on_one_machine_class_names_a_host_only_where_every_cell_names_it(
    sweep, tmp_path, mean_wall_time, monkeypatch, laid_out, hosts
):
    """Cells of one class on two nodes, or on a node and none named, are laid out as a gather joins them, keeping what every cell names alike: the class, and no one cell's host."""
    out = _timed_cells(sweep, tmp_path, MIXED, hosts)
    if laid_out == "mapped":
        analysis = mean_wall_time[0](sel={"Kuramoto.omega": [0.05, 0.07]})
        analysis = analysis.model_copy(update={"apply_on_dimension": ["Kuramoto.omega"]})
    else:
        analysis = _stamped(monkeypatch, laid_out, hosts)
    with xr.open_dataset(run_analysis(analysis, out, write_root=tmp_path / "analyses"), engine="h5netcdf") as ds:
        assert ds["observation__mean"].attrs == {"cpu_model": "Xeon"}


@pytest.mark.parametrize("cpus", [MIXED, ["Xeon"] * 3], ids=["two-classes", "one-class"])
def test_an_equation_aggregating_over_the_axis_it_maps_reduces_cells_of_one_machine_class_alone(tmp_path, cpus):
    """An ``aggregate`` over the axis an equation is mapped over reduces the cells along it together, so cells timed on different classes are refused by name before they are evaluated, and cells of one class are reduced."""
    total = Analysis(
        name="total",
        equation={"rhs": "x"},
        execution={"backend": "tvboptim"},
        apply_on_dimension=["subject"],
        aggregate={"over": "subject", "type": "mean"},
        arguments={"x": {"used": {"experiment": 200, "output": "timing__wall_time"}}},
    )
    root = _cohort(tmp_path / "cohort", cpus)
    if cpus == MIXED:
        with pytest.raises(
            ValueError,
            match=r"analysis 'total', argument 'x', aggregated over 'subject': sets side by side timing records of different machines, the cell at subject = 01 from Xeon and the cell at subject = 02 from EPYC; aggregate over 'subject' only cells timed on one machine class",
        ):
            run_analysis(total, root, write_root=tmp_path / "analyses")
        return
    with xr.open_dataset(run_analysis(total, root, write_root=tmp_path / "analyses"), engine="h5netcdf") as ds:
        np.testing.assert_allclose(ds["observation__total"].values, [2.0, 2.0])


def test_an_analysis_mapped_over_one_of_two_axes_reads_cells_whose_class_follows_that_axis(tmp_path, mean_wall_time):
    """Cells pinned on two axes whose machine class changes along one of them alone are read one class at a time by an analysis mapped over that axis, which takes the cells along the other axis together, all of one class."""
    for at, (omega, gain) in enumerate((omega, gain) for omega in OMEGAS for gain in GAINS):
        machine = {"host": f"node-{at}", "cpu_model": MIXED[OMEGAS.index(omega)]}
        cell = xr.Dataset(
            {"timing__wall_time": ("evaluation", np.ones(2), machine)}, coords={"Kuramoto.omega": omega, "Kuramoto.gain": gain}
        )
        (tmp_path / "cells" / f"job{at}").mkdir(parents=True)
        cell.to_netcdf(tmp_path / "cells" / f"job{at}" / f"{STEM}.h5", engine="h5netcdf")
    reassemble_experiment_results(
        tmp_path / "cells", tmp_path / "out", stem=STEM, axes=lambda: AXES, whole_run=frozenset(AXES)
    )
    analysis, handed = mean_wall_time
    mapped = analysis().model_copy(update={"apply_on_dimension": ["Kuramoto.omega"]})
    run_analysis(mapped, tmp_path / "out", write_root=tmp_path / "analyses")
    assert handed == [{"x": {"cpu_model": cpu}} for cpu in MIXED]


@pytest.mark.parametrize(
    "coordinate, labels", [("Kuramoto.omega", list(OMEGAS)), ("cell_machine__cpu_model", MIXED)], ids=["axis", "machine"]
)
def test_a_coordinate_of_a_record_across_two_machine_classes_is_read(sweep, tmp_path, coordinate, labels):
    """A ``coordinate`` read takes a record's labels, none of its timings, so no machine class is held to, and the machine each cell was timed on is one of them, which says which cells a `sel` of one class takes."""
    out = _timed_cells(sweep, tmp_path, MIXED)
    assert resolve_dataref(_wall_time(coordinate=coordinate), results_root=out).values.tolist() == labels


def test_a_layer_transform_reads_the_record_whole_whatever_the_reference_selects(sweep, tmp_path, _mean):
    """A layer's transform runs before the reference's selection, so the cells of one class that selection keeps do not keep the transform to that class; the reference's own transform reads what it selected."""
    from tvbo.report.figures.containers import load_layer

    out = _timed_cells(sweep, tmp_path, MIXED)
    layer = {
        "container": str(out / f"{STEM}.h5"),
        "output": "timing__wall_time",
        "frame": "static",
        "sel": {"Kuramoto.omega": [0.05, 0.07]},
    }
    with pytest.raises(ValueError, match=REFUSED + r".*declare it as the reference's own `transform`"):
        load_layer(layer | {"transform": _mean})
    assert load_layer(layer | {"ref_transform": _mean}).values.tolist() == [1.0, 1.0]


def _spectrum(da):
    """The wall times of each cell as a spectrum over ``frequency``, an axis the record does not hold."""
    return da.rename({"evaluation": "frequency"}).assign_coords(frequency=[5.0, 10.0])


def test_a_layer_transform_that_makes_the_axis_its_sel_picks_is_refused_naming_an_analysis_to_compute_it(
    sweep, tmp_path, monkeypatch
):
    """The reference's own transform reads after its `sel`, which cannot pick an axis the transform makes, so the refusal names the route that can: an analysis reading the cells of one class computes the transform, and the layer picks from its output."""
    from tvbo.report.figures.containers import load_layer
    from tvbo.specify.sources.array_transforms import TRANSFORMS

    monkeypatch.setitem(TRANSFORMS, "_test_gather_spectrum", _spectrum)
    out = _timed_cells(sweep, tmp_path, MIXED)
    cells = {"Kuramoto.omega": [0.05, 0.07]}
    layer = {
        "container": str(out / f"{STEM}.h5"),
        "output": "timing__wall_time",
        "frame": "static",
        "sel": cells | {"frequency": 10.0},
    }
    with pytest.raises(ValueError, match=REFUSED + r".*`sel` on 'frequency'.*an analysis") as refused:
        load_layer(layer | {"transform": "_test_gather_spectrum"})
    assert "reference's own `transform`, which reads" not in str(refused.value)
    calls = types.ModuleType("_test_gather_spectra")
    calls.spectrum = lambda x: {"spectrum": _spectrum(x)}
    monkeypatch.setitem(sys.modules, "_test_gather_spectra", calls)
    analysis = Analysis(
        name="spectrum",
        callable={"name": "spectrum", "module": "_test_gather_spectra"},
        arguments={"x": {"used": {"experiment": 200, "output": "timing__wall_time", "sel": cells}}},
    )
    drawn = load_layer(
        {
            "container": str(run_analysis(analysis, out, write_root=tmp_path / "analyses")),
            "output": "spectrum",
            "frame": "static",
            "sel": {"frequency": 10.0},
        }
    )
    assert drawn["Kuramoto.omega"].values.tolist() == cells["Kuramoto.omega"] and drawn.values.tolist() == [1.0, 1.0]


def test_a_sheet_is_indexed_by_the_labels_of_a_record_across_two_machine_classes(sweep, tmp_path):
    """A read of a record's labels alone reads none of its timings, so no machine class is held to."""
    out = _timed_cells(sweep, tmp_path, MIXED)
    labels = _index_labels(_wall_time(), "Kuramoto.omega", "sheet", reference_context(out), {})
    assert labels.tolist() == list(OMEGAS)


def test_a_cell_that_is_itself_a_gather_of_two_machine_classes_is_refused_rather_than_misattributed(sweep, tmp_path):
    """A gathered container names its cells' machines over its own axes, which a gather of it with other cells would leave naming cells it no longer lays out, so it is refused by name."""
    gathered = {
        cpus: _timed_cells(sweep, tmp_path / name, cpus) / f"{STEM}.h5"
        for name, cpus in (("mixed", tuple(MIXED)), ("xeon", ("Xeon",) * 3))
    }
    for at, path in enumerate(gathered.values()):
        (tmp_path / "outer" / f"job{at}").mkdir(parents=True)
        cell = xr.load_dataset(path, engine="h5netcdf").assign_coords({"Kuramoto.c": float(at)})
        cell.to_netcdf(tmp_path / "outer" / f"job{at}" / f"{STEM}.h5", engine="h5netcdf")
    with pytest.raises(ValueError, match=r"job0.* is itself a gather of cells timed on different machine classes"):
        reassemble_experiment_results(
            tmp_path / "outer", tmp_path / "out", stem=STEM, axes=lambda: {"Kuramoto.c": (0.0, 1.0), **AXES}
        )


@pytest.mark.parametrize(
    "hosts, machine",
    [
        (("node-a", "node-b", "node-a"), {"cpu_model": "Xeon", "host": "node-a"}),
        (("node-a", "node-b", None), {"cpu_model": "Xeon"}),
    ],
    ids=["one-host", "one-cell-without-host"],
)
def test_a_read_names_a_host_only_where_every_cell_it_reads_names_the_same(sweep, tmp_path, mean_wall_time, hosts, machine):
    out = _timed_cells(sweep, tmp_path, MIXED, hosts)
    analysis, handed = mean_wall_time
    run_analysis(analysis(sel={"Kuramoto.omega": [0.05, 0.07]}), out, write_root=tmp_path / "analyses")
    assert handed == [{"x": machine}]


def test_cells_timed_on_one_machine_class_keep_it(sweep, tmp_path):
    """Cells timed on several nodes of one machine class gather with that machine as the record's attributes, and no record of each cell's."""
    gathered = xr.load_dataset(_timed_cells(sweep, tmp_path, ["Xeon"] * 3) / f"{STEM}.h5", engine="h5netcdf")
    assert gathered["timing__wall_time"].attrs == {"cpu_model": "Xeon"}
    assert not [name for name in gathered.coords if name.startswith("cell_machine__")]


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
    from tvbo.run.study.pins import apply_axis_pins
    from tvbo.specify.datamodel import SimulationExperiment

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


def _paired_shards(tmp_path, count: int, omegas: str = "[0.05, 0.06, 0.07]", gains: str = "[0.5, 1.0, 1.5]") -> Path:
    """The recipe of a paired sweep of three points beside its whole run and its *count* shards, whose records hold the command of this test process, as those of a run from Python do."""
    recipe = tmp_path / "paired.yaml"
    recipe.write_text(_zipped("chunk: 8").replace("[0.05, 0.06, 0.07]", omegas).replace("[0.5, 1.0, 1.5]", gains))
    _tvbo("run", recipe, "-o", tmp_path / "whole")
    for shard in range(count):
        _tvbo("run", recipe, f"--shard={shard}/{count}", "-o", tmp_path / "shards" / f"job{count - shard}")
    return recipe


def _drop_share(h5: Path) -> None:
    """Make the shard at *h5* one whose container does not state its share, as an earlier version wrote it."""
    ds = xr.load_dataset(h5, engine="h5netcdf")
    ds.attrs = {k: v for k, v in ds.attrs.items() if k not in SHARE}
    ds.to_netcdf(h5, engine="h5netcdf", mode="w")


def _finalize(tmp_path, recipe):
    parts, out = str(tmp_path / "shards"), str(tmp_path / "out")
    return runner.invoke(app, ["workflow", "finalize", parts, "-o", out, "--stem", STEM, "--spec", str(recipe)])


@pytest.mark.parametrize("count", [2, 3])
@pytest.mark.parametrize(
    ("omegas", "gains"),
    [("[0.07, 0.05, 0.06]", "[1.5, 0.5, 1.0]"), ("[0.06, 0.05, 0.06]", "[1.0, 0.5, 1.0]")],
    ids=["unsorted", "a-point-twice"],
)
def test_the_shards_of_a_paired_sweep_gather_into_the_points_the_whole_sweep_writes(tmp_path, count, omegas, gains):
    """Its points are a list and no grid: pivoted by value they would leave most of the grid empty."""
    result = _finalize(tmp_path, _paired_shards(tmp_path, count, omegas, gains))
    assert result.exit_code == 0, result.output
    whole, gathered = (xr.load_dataset(tmp_path / d / f"{STEM}.h5", engine="h5netcdf") for d in ("whole", "out"))
    xr.testing.assert_allclose(gathered, whole)
    assert gathered["results"].dims == whole["results"].dims and gathered.sizes["point"] == 3
    assert not {"is_shard", *SHARE} & set(gathered.attrs)


def test_shards_whose_containers_state_no_share_are_placed_by_the_recorded_command(tmp_path):
    recipe = _paired_shards(tmp_path, 3)
    for shard in range(3):
        h5 = next((tmp_path / "shards" / f"job{3 - shard}").glob("*_result.h5"))
        _drop_share(h5)
        _record_command(h5, f"tvbo run paired.yaml --shard {shard}/3")
    assert _finalize(tmp_path, recipe).exit_code == 0
    whole, gathered = (xr.load_dataset(tmp_path / d / f"{STEM}.h5", engine="h5netcdf") for d in ("whole", "out"))
    xr.testing.assert_allclose(gathered, whole)


def test_a_paired_sweep_sized_at_run_time_that_lost_its_last_shard_is_refused(tmp_path):
    """Its axes declare no number of points, so the shards' own count of the whole sweep tells."""
    _paired_shards(tmp_path, 3)
    shutil.rmtree(tmp_path / "shards" / "job1")
    with pytest.raises(ValueError, match=r"one whole sweep of 3 points.*without the points \[2\]"):
        reassemble_experiment_results(tmp_path / "shards", tmp_path / "out", stem=STEM, paired=True)


@pytest.mark.parametrize("lost", [0, 2], ids=["first", "last"])
def test_a_paired_sweep_that_lost_a_shard_is_refused_with_its_point(tmp_path, lost):
    recipe = _paired_shards(tmp_path, 3)
    shutil.rmtree(tmp_path / "shards" / f"job{3 - lost}")
    result = _finalize(tmp_path, recipe)
    assert result.exit_code == 1 and f"without the points [{lost}]" in _said(result)


def test_a_shard_of_a_paired_sweep_without_its_share_is_refused_by_name(tmp_path):
    recipe = _paired_shards(tmp_path, 3)
    _drop_share(next((tmp_path / "shards" / "job1").glob("*_result.h5")))
    result = _finalize(tmp_path, recipe)
    assert result.exit_code == 1 and "names no share of its sweep" in _said(result)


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

    from tvbo.run.workflow.kit.names import unsplittable

    sweep = SimpleNamespace(mode="product", strategy="grid")
    fit = SimpleNamespace(depends_on="sweep")
    assert "optimization fit starts from the exploration" in unsplittable(
        SimpleNamespace(explorations={"sweep": sweep}, optimizations={"fit": fit})
    )
    assert (
        unsplittable(SimpleNamespace(explorations={"sweep": sweep}, optimizations={"fit": SimpleNamespace(depends_on=None)}))
        is None
    )
    named = SimpleNamespace(name="grid-sweep", mode="product", strategy="grid")
    by_name = SimpleNamespace(depends_on="grid-sweep")
    assert "optimization fit" in unsplittable(SimpleNamespace(explorations={"sweep": named}, optimizations={"fit": by_name}))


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
    from tvbo.run.workflow.kit.names import shard_stem
    from tvbo.specify.datamodel import SimulationExperiment

    experiment = SimulationExperiment.from_string(CHUNKED)
    experiment._active_split = 1
    assert "split-0000" in shard_stem(experiment) and experiment._active_split == 1
    del experiment._active_split
    shard_stem(experiment)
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
    from tvbo.run.results.shards import place_pinned_cells

    cells = place_pinned_cells(["a.h5", "b.h5"], [{"x": pin} for pin in pins], ["x"], {"x": declared})
    assert cells == {(0,): 0, (1,): 1}


def test_shards_gather_into_the_layout_and_rows_of_a_whole_run(tmp_path):
    """A gathered grid lists its axes first, as a run of the whole sweep does, and holds one row per swept value although two jobs computed it to a different last bit."""
    recipe = tmp_path / "recipe.yaml"
    recipe.write_text(CHUNKED)
    _tvbo("run", recipe, "-o", tmp_path / "whole")
    for shard in range(2):
        _tvbo("run", recipe, f"--shard={shard:04d}/2", "-o", tmp_path / "shards")
    first = min((tmp_path / "shards").glob("*_result.h5"))
    ds = xr.open_dataset(first, engine="h5netcdf").load()
    ds.close()
    ds.assign_coords({"Kuramoto.omega": ds["Kuramoto.omega"].copy(data=np.nextafter(ds["Kuramoto.omega"], 1))}).to_netcdf(
        first, engine="h5netcdf"
    )
    reassemble_experiment_results(tmp_path / "shards", tmp_path / "out", stem=STEM, axes=lambda: AXES)
    whole = xr.open_dataset(tmp_path / "whole" / f"{STEM}.h5", engine="h5netcdf")
    gathered = xr.open_dataset(tmp_path / "out" / f"{STEM}.h5", engine="h5netcdf")
    for name, value in whole.data_vars.items():
        assert gathered[name].dims == value.dims, name
        np.testing.assert_allclose(gathered[name], value, err_msg=name)
