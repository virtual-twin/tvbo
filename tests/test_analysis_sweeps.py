"""An analysis sweeps its own arguments with the ``explorations`` an experiment sweeps its parameters with, and one cell of the sweep runs on its own.

The axes address an argument's literal value as ``arguments.<name>``. The whole sweep runs in one process and writes one container whose grid dims are keyed by value, named as an experiment grid's are; a ``--pin`` runs one cell, exactly as it does for an experiment, which is what a workflow rule per cell calls.
"""

from __future__ import annotations

import itertools
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import xarray as xr
import yaml
from typer.testing import CliRunner

from tvbo.cli import app
from tvbo.data import analysis_io, dataref
from tvbo.datamodel import Analysis
from tvbo.run.study import StudyRunError, pin_analysis_cell

pytestmark = pytest.mark.backend_core


@pytest.fixture
def calls(monkeypatch):
    """A throwaway module of analysis callables, importable by bare name."""
    mod = types.ModuleType("_test_sweep_calls")

    def affine(base=(1.0, 2.0, 3.0), scale=1.0, offset=0.0):
        return {"y": np.asarray(base) * scale + offset}

    mod.affine = affine
    monkeypatch.setitem(sys.modules, "_test_sweep_calls", mod)
    return mod


def _swept(mode="product", **axes):
    """The affine analysis, sweeping each named argument over its values."""
    return Analysis(
        name="lines",
        callable={"name": "affine", "module": "_test_sweep_calls"},
        arguments={"scale": {"value": 1.0}, "offset": {"value": 0.0}},
        explorations={
            "grid": {
                "mode": mode,
                "space": {
                    f"arguments.{arg}": {"parameter": f"arguments.{arg}", "explored_values": list(values)}
                    for arg, values in axes.items()
                },
            }
        },
    )


def _read(path: Path) -> xr.Dataset:
    with xr.open_dataset(path, engine="h5netcdf") as ds:
        return ds.load()


def test_a_product_sweep_writes_one_container_keyed_by_value(tmp_path, calls):
    """Every cell lands at the coordinates it was computed at, in the declared order of each axis, whatever order the values were listed in."""
    ds = _read(analysis_io.run_analysis(_swept(scale=[2.0, 0.5], offset=[0.0, 10.0]), tmp_path))

    y = ds["observation__y"]
    assert set(y.dims) == {"scale", "offset", "y_d0"}
    assert list(y.coords["scale"].values) == [2.0, 0.5]
    assert list(y.coords["offset"].values) == [0.0, 10.0]
    np.testing.assert_allclose(y.sel(scale=0.5, offset=10.0), [10.5, 11.0, 11.5])
    np.testing.assert_allclose(y.sel(scale=2.0, offset=0.0), [2.0, 4.0, 6.0])


def test_an_axis_of_one_value_is_a_dim_of_one_value(tmp_path, calls):
    y = _read(analysis_io.run_analysis(_swept(scale=[2.0], offset=[0.0, 10.0]), tmp_path))["observation__y"]

    assert list(y.coords["scale"].values) == [2.0]
    np.testing.assert_allclose(y.sel(scale=2.0, offset=10.0), [12.0, 14.0, 16.0])


def test_a_zip_sweep_pairs_the_axes_on_one_point_dim(tmp_path, calls):
    ds = _read(analysis_io.run_analysis(_swept(mode="zip", scale=[1.0, 3.0], offset=[5.0, 0.0]), tmp_path))

    y = ds["observation__y"]
    assert y.dims == ("point", "y_d0")
    assert list(y.coords["scale"].values) == [1.0, 3.0]
    assert list(y.coords["offset"].values) == [5.0, 0.0]
    np.testing.assert_allclose(y.isel(point=1), [3.0, 6.0, 9.0])


def test_a_pinned_cell_runs_at_its_value_and_sweeps_the_rest(tmp_path, calls):
    """The pin a workflow rule passes holds one axis at the cell's value, as it does for an experiment, and the other axes still sweep."""
    analysis = _swept(scale=[2.0, 0.5], offset=[0.0, 10.0])
    pin_analysis_cell(analysis, [("arguments.scale", 0.5)])
    y = _read(analysis_io.run_analysis(analysis, tmp_path))["observation__y"]

    assert set(y.dims) == {"offset", "y_d0"}
    np.testing.assert_allclose(y.sel(offset=10.0), [10.5, 11.0, 11.5])


@pytest.mark.parametrize(
    ("parameter", "refusal"),
    [
        ("Kuramoto.omega", r"sweeps 'Kuramoto\.omega'.*`arguments\.<name>`"),
        ("arguments.width", r"sweeps 'arguments\.width', an argument it does not declare"),
    ],
)
def test_an_axis_must_sweep_a_declared_argument(tmp_path, calls, parameter, refusal):
    analysis = _swept(scale=[1.0])
    analysis.explorations["grid"].space = {parameter: {"parameter": parameter, "explored_values": [1.0, 2.0]}}
    with pytest.raises(ValueError, match=refusal):
        analysis_io.run_analysis(analysis, tmp_path)


def test_an_axis_cannot_sweep_an_argument_read_from_a_container(tmp_path, calls):
    analysis = _swept(scale=[1.0, 2.0])
    analysis.arguments["scale"] = {"used": {"analysis": "other"}}
    with pytest.raises(ValueError, match=r"'arguments\.scale'.*reads its value through `used:`"):
        analysis_io.run_analysis(analysis, tmp_path)


STUDY = """tvbo_class: tvbo:SimulationStudy
key: Lines
title: "A swept analysis reading another"
analyses:
  - name: base
    callable: {module: lines, name: base}
  - name: lines
    callable: {module: lines, name: affine}
    arguments:
      base: {used: {analysis: base, output: base}}
      scale: {value: 1.0}
    explorations:
      grid:
        space:
          arguments.scale: {parameter: arguments.scale, explored_values: [2.0, 0.5]}
"""

LINES = '''"""The callables of the swept study."""

import numpy as np


def base():
    return {"base": np.array([1.0, 2.0, 3.0])}


def affine(base, scale=1.0):
    return {"y": np.asarray(base) * scale}
'''


def test_one_cell_reads_its_inputs_from_one_root_and_writes_to_another(tmp_path):
    """A workflow rule reads what the rules before it wrote (``--results-root``) and writes its own output where the kit expects it (``-o``)."""
    (tmp_path / "code").mkdir()
    (tmp_path / "code" / "lines.py").write_text(LINES, encoding="utf-8")
    spec = tmp_path / "Lines.yaml"
    spec.write_text(STUDY, encoding="utf-8")
    upstream, cell = tmp_path / "upstream", tmp_path / "cell"

    runner = CliRunner()
    made = runner.invoke(app, ["run", str(spec), "--analysis", "base", "-o", str(upstream)])
    assert made.exit_code == 0, made.output
    ran = runner.invoke(
        app,
        [
            "run",
            str(spec),
            "--analysis",
            "lines",
            "--pin",
            "arguments.scale=0.5",
            "--results-root",
            str(upstream),
            "-o",
            str(cell),
        ],
    )
    assert ran.exit_code == 0, ran.output

    assert not (cell / "ana-base_result.h5").exists()
    y = _read(cell / "ana-lines_result.h5")["observation__y"]
    assert "scale" not in y.dims
    np.testing.assert_allclose(y, [0.5, 1.0, 1.5])


PEAK = """  - name: peak
    callable: {module: peaks, name: peak}
    arguments:
      y: {used: {analysis: lines, output: y}}
"""


def test_a_reader_of_a_swept_analysis_reads_its_one_container_keyed_by_value(tmp_path):
    """The sweep's one container is what a reader opens, whatever cells were run on their own below the same results: a cell is never a candidate, so reading a swept analysis is never ambiguous."""
    (tmp_path / "code").mkdir()
    (tmp_path / "code" / "lines.py").write_text(LINES, encoding="utf-8")
    (tmp_path / "code" / "peaks.py").write_text('def peak(y):\n    return {"peak": y.max("y_d0")}\n', encoding="utf-8")
    spec = tmp_path / "Lines.yaml"
    spec.write_text(STUDY + PEAK, encoding="utf-8")
    results = tmp_path / "results"
    root = str(results)
    cell = ["--pin", "arguments.scale=0.5", "--results-root", root, "-o", f"{root}/cells/scale-0.5"]

    runner = CliRunner()
    for args in (["base,lines", "-o", root], ["lines", *cell], ["peak", "-o", root]):
        ran = runner.invoke(app, ["run", str(spec), "--analysis", *args])
        assert ran.exit_code == 0, ran.output

    peak = _read(results / "ana-peak_result.h5")["observation__peak"]
    assert peak.dims == ("scale",)
    np.testing.assert_allclose(peak.sel(scale=[2.0, 0.5]), [6.0, 1.5])


def test_a_pin_names_one_analysis(tmp_path):
    (tmp_path / "code").mkdir()
    (tmp_path / "code" / "lines.py").write_text(LINES, encoding="utf-8")
    spec = tmp_path / "Lines.yaml"
    spec.write_text(STUDY, encoding="utf-8")
    ran = CliRunner().invoke(app, ["run", str(spec), "--analysis", "base,lines", "--pin", "arguments.scale=0.5"])
    assert ran.exit_code != 0
    assert "--pin acts on one analysis" in ran.output


def test_a_rule_refuses_an_upstream_its_results_root_does_not_hold(tmp_path):
    """Producing the missing upstream on the side would write it where no reader looks, so the rule names the command that produces it instead."""
    (tmp_path / "code").mkdir()
    (tmp_path / "code" / "lines.py").write_text(LINES, encoding="utf-8")
    spec = tmp_path / "Lines.yaml"
    spec.write_text(STUDY, encoding="utf-8")
    ran = CliRunner().invoke(
        app, ["run", str(spec), "--analysis", "lines", "--results-root", str(tmp_path / "empty"), "-o", str(tmp_path / "cell")]
    )
    assert ran.exit_code != 0
    assert "reads base, whose container is not under --results-root" in ran.output
    assert not (tmp_path / "cell" / "ana-base_result.h5").exists()


def test_a_pinned_cell_needs_its_own_output_directory(tmp_path):
    """The cell's container takes the name the whole sweep's does, so writing it into the study's results would replace the sweep with one cell."""
    (tmp_path / "code").mkdir()
    (tmp_path / "code" / "lines.py").write_text(LINES, encoding="utf-8")
    spec = tmp_path / "Lines.yaml"
    spec.write_text(STUDY, encoding="utf-8")
    ran = CliRunner().invoke(app, ["run", str(spec), "--analysis", "lines", "--pin", "arguments.scale=0.5"])
    assert ran.exit_code != 0
    assert "give the cell its own -o" in ran.output


def test_a_pin_holds_an_axis_the_analysis_sweeps(calls):
    """A pin on anything else (an argument it does not sweep, a slot of the analysis) would change the computation rather than select one of its cells."""
    analysis = _swept(scale=[2.0, 0.5])
    with pytest.raises(StudyRunError, match=r"sweeps arguments\.scale"):
        pin_analysis_cell(analysis, [("arguments.offset", 3.0)])


def _gathered(tmp_path: Path, analysis, fanned: list[str], values: dict) -> Path:
    """The container a gather writes from the cells of *analysis* (a factory) pinned on each axis in *fanned*, every cell written into its own directory, as the rules of a kit fanning those axes write them."""
    parts = []
    for point in itertools.product(*(values[a] for a in fanned)):
        cell = analysis()
        pin_analysis_cell(cell, [(f"arguments.{a}", v) for a, v in zip(fanned, point, strict=True)])
        parts.append(analysis_io.run_analysis(cell, tmp_path, write_root=tmp_path / "cells" / "-".join(map(str, point))))
    return analysis_io.run_analysis(analysis(), tmp_path, write_root=tmp_path / "gathered", parts=parts)


def _digest(path: Path) -> str:
    return yaml.safe_load(dataref.sidecar_path(path).read_text())["declaration_digest"]


@pytest.mark.parametrize("fanned", [["scale"], ["offset"], ["scale", "offset"]], ids=["scale", "offset", "both"])
def test_a_gather_of_the_cells_writes_the_container_of_the_whole_sweep(tmp_path, calls, fanned):
    """A kit that fans some axes of a sweep runs one cell per rule and gathers them: the gathered container is the one a run of the whole sweep writes, whichever axes were fanned and whichever swept inside each cell, and its sidecar digests the same declaration, so neither reads as stale."""
    values = {"scale": [2.0, 0.5], "offset": [0.0, 10.0, 5.0]}
    whole = analysis_io.run_analysis(_swept(**values), tmp_path / "whole")
    gathered = _gathered(tmp_path, lambda: _swept(**values), fanned, values)

    xr.testing.assert_identical(_read(gathered), _read(whole))
    assert _digest(gathered) == _digest(whole)


def test_a_gather_lays_out_cells_of_differing_labels_and_lengths_as_the_whole_sweep_does(tmp_path, monkeypatch):
    """Where a cell's labels or length follow its arguments, a part sweeping the rest lays its cells out by position and pads them; the gather reads each cell back on its own labels, so the cells are laid out together exactly as one process lays them out."""
    mod = types.ModuleType("_test_gather_bins")

    def bins(n=3, width=1.0):
        return {"power": xr.DataArray(np.arange(n) * width, dims=["freq"], coords={"freq": np.arange(n) / width})}

    mod.bins = bins
    monkeypatch.setitem(sys.modules, "_test_gather_bins", mod)
    values = {"width": [1.0, 4.0], "n": [3, 5]}

    def analysis():
        return Analysis(
            name="bins",
            callable={"name": "bins", "module": "_test_gather_bins"},
            arguments={"n": {"value": 3}, "width": {"value": 1.0}},
            explorations={
                "grid": {
                    "space": {
                        f"arguments.{a}": {"parameter": f"arguments.{a}", "explored_values": v} for a, v in values.items()
                    }
                }
            },
        )

    whole = _read(analysis_io.run_analysis(analysis(), tmp_path / "whole"))
    assert "freq_index" in whole.dims
    xr.testing.assert_identical(_read(_gathered(tmp_path, analysis, ["width"], values)), whole)


def test_a_gather_from_the_command_line_writes_the_sweep_its_readers_open(tmp_path):
    """The gather rule of a kit runs `tvbo run --analysis <name> --parts-from <listing>` over the cells its cell rules wrote with `--pin`."""
    (tmp_path / "code").mkdir()
    (tmp_path / "code" / "lines.py").write_text(LINES, encoding="utf-8")
    spec = tmp_path / "Lines.yaml"
    spec.write_text(STUDY, encoding="utf-8")
    results, whole = tmp_path / "results", tmp_path / "whole"
    runner = CliRunner()

    def run(*args):
        ran = runner.invoke(app, ["run", str(spec), "--analysis", *args])
        assert ran.exit_code == 0, ran.output

    run("base,lines", "-o", str(whole))
    run("base", "-o", str(results))
    for scale in (2.0, 0.5):
        run(
            "lines",
            "--pin",
            f"arguments.scale={scale}",
            "--results-root",
            str(results),
            "-o",
            str(results / "cells" / f"scale={scale}"),
        )
    listing = tmp_path / "parts"
    listing.write_text("\n".join(str(p) for p in sorted((results / "cells").rglob("ana-lines_result.h5"))) + "\n")
    run("lines", "--parts-from", str(listing), "--results-root", str(results), "-o", str(results))

    xr.testing.assert_identical(_read(results / "ana-lines_result.h5"), _read(whole / "ana-lines_result.h5"))


def test_a_gather_refuses_parts_that_are_not_one_whole_sweep(tmp_path, calls):
    """A missing cell or a part holding no pin would leave a grid point empty or misplace a cell, so each is refused by name."""
    values = {"scale": [2.0, 0.5]}
    cell = _swept(**values)
    pin_analysis_cell(cell, [("arguments.scale", 2.0)])
    pinned = analysis_io.run_analysis(cell, tmp_path, write_root=tmp_path / "cell")
    unpinned = analysis_io.run_analysis(_swept(**values), tmp_path, write_root=tmp_path / "whole")

    for parts, refusal in (([pinned], r"1 of 2 cells are missing"), ([unpinned], r"is pinned on none of the swept axes")):
        with pytest.raises(ValueError, match=refusal):
            analysis_io.run_analysis(_swept(**values), tmp_path, write_root=tmp_path / "gathered", parts=parts)


@pytest.mark.parametrize(
    ("flags", "refusal"),
    [
        (["--analysis", "lines", "--pin", "arguments.scale=0.5"], "a run does one of the two"),
        (["--analysis", "base,lines"], "--parts-from acts on one analysis"),
        ([], "name the analysis with --analysis"),
    ],
    ids=["with-pin", "two-analyses", "no-analysis"],
)
def test_parts_gather_the_cells_of_one_named_analysis(tmp_path, flags, refusal):
    (tmp_path / "code").mkdir()
    (tmp_path / "code" / "lines.py").write_text(LINES, encoding="utf-8")
    spec = tmp_path / "Lines.yaml"
    spec.write_text(STUDY, encoding="utf-8")
    listing = tmp_path / "parts"
    listing.write_text("cell/ana-lines_result.h5\n")
    ran = CliRunner().invoke(app, ["run", str(spec), *flags, "--parts-from", str(listing), "-o", str(tmp_path / "out")])
    assert ran.exit_code != 0
    assert refusal in ran.output
