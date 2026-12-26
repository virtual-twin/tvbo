"""`Reduce` reduces values along one named dimension by a statistic named as text, so a categorical sweep over the statistic is one axis of a `space`.

`mean`, `median` and `min` leave out NaN entries, `first` takes the first entry along the dimension in its stored order, and `none` keeps every value. Each keeps the dimension as one unlabelled axis, of one entry for a reduction and of every entry for `none`, so the results of all statistics have the same dimensions and a `space` over `statistic` stacks them, padding the shorter with NaN; every other dimension keeps its labels.
"""

import numpy as np
import pytest
import xarray as xr

from tvbo.run.analysis import analysis_io

from .test_curated_statistics import _curated

VALUES = xr.DataArray(
    [[3.0, 1.0, np.nan, 2.0], [8.0, 6.0, 4.0, 5.0]],
    dims=["start", "repetition"],
    coords={"start": ["a", "b"], "repetition": [10, 11, 12, 13]},
)


@pytest.mark.parametrize(
    ("statistic", "want"),
    [("mean", [[2.0], [5.75]]), ("median", [[2.0], [5.5]]), ("min", [[1.0], [4.0]]), ("first", [[3.0], [8.0]])],
)
def test_a_statistic_reduces_the_dimension_to_one_unlabelled_entry(statistic, want):
    got = _curated("Reduce")(VALUES, dim="repetition", statistic=statistic)
    assert got.dims == ("start", "repetition")
    assert "repetition" not in got.coords
    np.testing.assert_array_equal(got["start"].values, ["a", "b"])
    np.testing.assert_allclose(got.values, want)


def test_none_keeps_every_value_along_an_unlabelled_dimension():
    got = _curated("Reduce")(VALUES, dim="repetition", statistic="none")
    assert got.dims == ("start", "repetition") and "repetition" not in got.coords
    np.testing.assert_array_equal(got.values, VALUES.values)


def test_the_statistics_stack_on_one_axis_padded_with_nan():
    """The stacking a `space` does (:func:`tvbo.run.analysis.analysis_io._padded_cells`): every statistic's result has the same dimensions, so they concatenate, the shorter padded with NaN."""
    reduce = _curated("Reduce")
    statistics = [("mean",), ("none",)]
    cells = [reduce(VALUES, dim="repetition", statistic=s).to_dataset(name="reduce") for (s,) in statistics]
    padded, _, _ = analysis_io._padded_cells(cells, ["statistic"], statistics, "analysis 'reduce'")
    stacked = xr.concat(padded, dim="statistic")["reduce"]
    assert stacked.sizes == {"statistic": 2, "start": 2, "repetition": 4}
    assert np.isnan(stacked.values[0, :, 1:]).all()


def test_a_bare_array_runs_along_the_dimension():
    got = _curated("Reduce")(np.array([4.0, 2.0, 9.0]), dim="trial", statistic="median")
    assert got.dims == ("trial",)
    np.testing.assert_allclose(got.values, [4.0])


def test_a_statistic_it_does_not_name_is_refused():
    with pytest.raises(ValueError, match=r"statistic must be one of \('mean', 'median', 'min', 'first', 'none'\), got 'max'"):
        _curated("Reduce")(VALUES, dim="repetition", statistic="max")


@pytest.mark.parametrize("statistic", ["mean", "median", "min", "first", "none"])
def test_every_coordinate_along_the_dimension_is_dropped(statistic):
    """A coordinate along the dimension, a `seed` per repetition, labels entries every statistic leaves unlabelled, so it goes under each of them alike and the results still stack."""
    seeded = VALUES.assign_coords(seed=("repetition", [7, 8, 9, 10]))
    got = _curated("Reduce")(seeded, dim="repetition", statistic=statistic)
    assert set(got.coords) == {"start"}
