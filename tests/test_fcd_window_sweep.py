"""A search for the sliding window of an FCD on a stored series, declared as analyses: the curated ``FCDMatrix`` swept over its window, step and skipped samples, each cell holding its own number of windows, which the sweep records, and analyses mapped over the cells of that sweep, each reading its cell at its own extent."""

from __future__ import annotations

import itertools

import numpy as np
import pytest
import xarray as xr

from tvbo.run.analysis.connectivity_dynamics import lag_profile
from tvbo.run.analysis import analysis_io
from tvbo.specify.sources import dataref
from tvbo.specify.datamodel import Analysis, DataRef

from .test_analysis_command import _explorations
from .test_analysis_sweeps import _gathered, _read
from .test_curated_statistics import _seed

pytestmark = pytest.mark.backend_core

SAMPLES = 200
AXES = {"window": [10, 30], "step": [3, 10], "skip_t": [0, 20]}
CELLS = list(itertools.product(*AXES.values()))
NESTED = {"window": [5, 8], "skip_t": [0, 2]}
"""The axes of a sweep of FCDs of the cells of the FCD sweep over `step`, each matrix read as a series."""


@pytest.fixture
def series(tmp_path):
    """The values of a series of 200 samples of 6 regions stored under *tmp_path*, half of them sharing a slow drive, the first region constant over the last 12 samples, so that the last window of a short window is NaN."""
    rng = np.random.default_rng(5)
    x = rng.standard_normal((SAMPLES, 6))
    x[:, :3] += np.cumsum(rng.standard_normal(SAMPLES))[:, None] / 5
    x[188:, 0] = 1.0
    _seed(tmp_path, "series", xr.DataArray(x, dims=["time", "region"]))
    return x


def _windows(window, step, skip_t):
    """The number of windows ``FCDMatrix`` lays on the series at a cell, a trailing remainder dropped."""
    return (SAMPLES - skip_t - window) // step + 1


def _reference(x, window, step, skip_t):
    """The FCD of *x* in numpy float64: the Pearson correlation between the upper triangles of the FC of every pair of windows."""
    x = x[skip_t:]
    upper = np.triu_indices(x.shape[1], 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.corrcoef([np.corrcoef(x[s : s + window].T)[upper] for s in range(0, len(x) - window + 1, step)])


def _fcd_windows(**axes) -> Analysis:
    return Analysis(
        name="fcd_windows",
        iri="tvbo:functions/FCDMatrix",
        execution={"precision": "float64"},
        arguments={"bold": {"used": {"analysis": "series", "output": "series"}}, "window": 20, "step": 5, "skip_t": 0},
        explorations=_explorations(**axes) if axes else None,
    )


def _fcd_of_cells() -> Analysis:
    """``FCDMatrix`` of each cell of the FCD sweep over `step`, mapped over those cells and swept over :data:`NESTED`."""
    return Analysis(
        name="fcd_of_cells",
        iri="tvbo:functions/FCDMatrix",
        execution={"precision": "float64"},
        apply_on_dimension=["step"],
        arguments={
            "bold": {"used": {"analysis": "fcd_windows", "output": "fcd_windows"}},
            "window": 5,
            "step": 2,
            "skip_t": 0,
        },
        explorations=_explorations(**NESTED),
    )


def _profiles(root):
    """``LagProfile`` mapped over the cells of the FCD sweep, run under *root* after the sweep."""
    analysis_io.run_analysis(_fcd_windows(**AXES), root)
    analysis_io.run_analysis(
        Analysis(
            name="profiles",
            iri="tvbo:functions/LagProfile",
            apply_on_dimension=list(AXES),
            arguments={
                "fcd": {"used": {"analysis": "fcd_windows", "output": "fcd_windows"}},
                "max_lag": 2,
                "baseline_fraction": 0.25,
            },
        ),
        root,
    )


def _at(root, analysis, output, cell):
    """*output* of *analysis* read through a reference that selects one cell."""
    return dataref.resolve_dataref(
        DataRef(analysis=analysis, output=output, sel=dict(zip(AXES, cell, strict=True))), results_root=root
    )


def test_an_fcd_matrix_reads_a_stored_series_at_the_declared_precision(tmp_path, series):
    """A labelled series read from a container is handed to the JAX function as an array, and the analysis declaring float64 computes in it, whatever precision JAX runs at in the process."""
    fcd = _read(analysis_io.run_analysis(_fcd_windows(), tmp_path))["observation__fcd_windows"]
    assert fcd.dtype == np.float64
    np.testing.assert_allclose(fcd.values, _reference(series, 20, 5, 0), rtol=0, atol=1e-12)


def test_a_cell_of_the_fcd_sweep_reads_back_its_own_matrix_and_a_read_across_the_cells_is_refused(tmp_path, series):
    """The cells hold different numbers of windows, padded with NaN to the longest, and the sweep records each cell's: a reference to one cell reads back that cell's matrix, a last window NaN of its own kept, and a read across the cells, which would reach the padding, is refused, naming the axis."""
    analysis_io.run_analysis(_fcd_windows(**AXES), tmp_path)
    trailing_nan = False
    for cell in CELLS:
        expected = _reference(series, *cell)
        assert expected.shape == (_windows(*cell),) * 2
        np.testing.assert_allclose(_at(tmp_path, "fcd_windows", "fcd_windows", cell).values, expected, rtol=0, atol=1e-12)
        trailing_nan |= bool(np.isnan(expected[-1]).all())
    assert trailing_nan
    with pytest.raises(ValueError, match=r"hold 'fcd_windows_d[01]' at different extents"):
        dataref.resolve_dataref(DataRef(analysis="fcd_windows", output="fcd_windows"), results_root=tmp_path)


def test_lag_profile_mapped_over_the_fcd_sweep_profiles_each_cells_own_matrix(tmp_path, series):
    """LagProfile mapped over the cells of the sweep takes each cell's matrix at its own number of windows, a last window NaN of its own among them, so each cell gets the profile, counts and baseline of its own matrix."""
    _profiles(tmp_path)
    for cell in CELLS:
        expected = lag_profile(_reference(series, *cell), max_lag=2, baseline_fraction=0.25)
        assert int(_at(tmp_path, "profiles", "n_windows", cell)) == expected["n_windows"] == _windows(*cell)
        np.testing.assert_allclose(_at(tmp_path, "profiles", "mean", cell).values, expected["mean"].values, rtol=0, atol=1e-12)
        counts = _at(tmp_path, "profiles", "n", cell)
        assert counts.dtype.kind == "i" and counts.values.tolist() == expected["n"].values.tolist()
        assert float(_at(tmp_path, "profiles", "baseline", cell)) == pytest.approx(expected["baseline"], abs=1e-12)


def test_an_equation_mapped_over_the_cells_of_the_profiles_reads_each_at_its_own_lags(tmp_path, series):
    """An equation mapped over cells that hold an axis at different extents is evaluated one cell at a time, each on the lags it holds, since the cells cannot share one array without the padding: the mean count over the lags of each cell is that of its own profile, where the padding would make it NaN."""
    _profiles(tmp_path)
    counts = Analysis(
        name="counts",
        equation={"rhs": "mean(n, lag)"},
        execution={"backend": "tvboptim", "precision": "float64"},
        apply_on_dimension=list(AXES),
        arguments={"n": {"used": {"analysis": "profiles", "output": "n"}}},
    )
    out = _read(analysis_io.run_analysis(counts, tmp_path))["observation__counts"]
    for cell in CELLS:
        expected = lag_profile(_reference(series, *cell), max_lag=2)["n"].values.mean()
        assert float(out.sel(dict(zip(AXES, cell, strict=True)))) == pytest.approx(expected, rel=1e-15)


def test_a_sweep_mapped_over_the_cells_of_the_fcd_sweep_records_the_extent_of_each_of_their_cells(tmp_path, series):
    """A sweep of FCDs over their window and skipped samples, mapped over the cells of the FCD sweep over `step`, holds a matrix of its own extent at every combination of the three, and records each: a reference to one reads back its own matrix, and the sweep fanned over its skipped samples, each part still sweeping its window, gathers into the container of the whole sweep."""
    analysis_io.run_analysis(_fcd_windows(step=AXES["step"]), tmp_path)
    whole = analysis_io.run_analysis(_fcd_of_cells(), tmp_path)
    for window, skip_t, step in itertools.product(*NESTED.values(), AXES["step"]):
        expected = _reference(_reference(series, 20, step, 0), window, 2, skip_t)
        cell = {"window": window, "skip_t": skip_t, "step": step}
        got = dataref.resolve_dataref(DataRef(analysis="fcd_of_cells", output="fcd_of_cells", sel=cell), results_root=tmp_path)
        np.testing.assert_allclose(got.values, expected, rtol=0, atol=1e-12)
    xr.testing.assert_identical(_read(_gathered(tmp_path, _fcd_of_cells, ["skip_t"], NESTED)), _read(whole))
