"""`apply_on_dimension` names one axis or several: every combination of their entries is one call, and the results lie along those axes in the order named, ahead of the axes each call leaves.

So a curated distance that reduces every axis of its input gives one value per cell of a (G, w) sweep (Pille2026's `search_fcd_loss_exp1`), where it gave one number for the whole grid. One axis is written as before and gives the same result.
"""

import numpy as np
import pytest
import xarray as xr

pytest.importorskip("jax")

from tvbo.run.analysis.sweeps import evaluate
from tvbo.specify.datamodel import Analysis
from tvbo.specify.sources.cells import trim_to_cell
from tvbo.specify.sources.selection import select_labeled

RNG = np.random.default_rng(0)
PDF = xr.DataArray(
    RNG.random((2, 3, 4)),
    dims=["c_glob.G", "w", "point"],
    coords={"c_glob.G": [0.1, 0.2], "w": [1.0, 2.0, 3.0]},
)
TARGET = xr.DataArray(RNG.random(4), dims=["point"])


def _analysis(mapped, **slots):
    return Analysis(name="distance", apply_on_dimension=mapped, **slots)


def _equation(mapped, rhs="sum(abs(pdf - target))"):
    return _analysis(mapped, equation={"rhs": rhs}, execution={"backend": "tvboptim", "precision": "float64"})


def _value(analysis, **kwargs):
    return evaluate(analysis, kwargs or {"pdf": PDF, "target": TARGET}, None)["observation__distance"]


WANT = np.abs(PDF.values - TARGET.values).sum(axis=-1)


@pytest.mark.parametrize(
    "analysis",
    [
        _equation(["c_glob.G", "w"]),
        _analysis(["c_glob.G", "w"], callable={"module": "tests.test_apply_on_several_dimensions", "name": "distance"}),
    ],
    ids=["equation", "callable"],
)
def test_every_cell_of_the_named_axes_is_one_call(analysis):
    out = _value(analysis)
    assert out.dims == ("c_glob.G", "w")
    np.testing.assert_allclose(out.values, WANT)
    np.testing.assert_array_equal(out["c_glob.G"].values, [0.1, 0.2])
    np.testing.assert_array_equal(out["w"].values, [1.0, 2.0, 3.0])


def distance(pdf, target):
    """The summed absolute difference of two arrays, over every axis."""
    return float(np.abs(np.asarray(pdf) - np.asarray(target)).sum())


def test_the_axes_lead_in_the_order_named_and_an_axis_each_call_keeps_follows():
    out = _value(_equation(["w", "c_glob.G"], rhs="abs(pdf - target)"))
    assert out.dims == ("w", "c_glob.G", "point")
    np.testing.assert_allclose(out.values, np.abs(PDF.values - TARGET.values).transpose(1, 0, 2))


def test_an_argument_carrying_one_of_the_axes_is_handed_its_entry_in_every_cell():
    scale = xr.DataArray([10.0, 20.0, 30.0], dims=["w"], coords={"w": [1.0, 2.0, 3.0]})
    out = _value(_equation(["c_glob.G", "w"], rhs="sum(pdf) * scale"), pdf=PDF, scale=scale)
    np.testing.assert_allclose(out.values, PDF.values.sum(axis=-1) * [10.0, 20.0, 30.0])


def test_one_axis_gives_what_it_gave_named_alone():
    one = _value(_equation("c_glob.G", rhs="sum(pdf - target)"))
    listed = _value(_equation(["c_glob.G"], rhs="sum(pdf - target)"))
    xr.testing.assert_identical(one, listed)
    np.testing.assert_allclose(one.values, (PDF.values - TARGET.values).sum(axis=(1, 2)))


def test_an_axis_no_argument_carries_is_refused_by_name():
    with pytest.raises(ValueError, match=r"`apply_on_dimension: trial` names an axis no argument carries"):
        _value(_equation(["c_glob.G", "trial"]))


def test_an_axis_two_arguments_label_differently_is_refused():
    other = PDF.assign_coords(w=[3.0, 2.0, 1.0])
    with pytest.raises(ValueError, match=r"carry `apply_on_dimension: w` with different labels or lengths"):
        _value(_equation(["c_glob.G", "w"], rhs="sum(pdf - other)"), pdf=PDF, other=other)


def test_declared_dims_naming_the_axes_hold_over_every_cell():
    """The analysis declares the dims of its whole result, the mapped axes among them."""
    analysis = _analysis(
        ["c_glob.G", "w"],
        equation={"rhs": "abs(pdf - target)"},
        execution={"backend": "tvboptim", "precision": "float64"},
        dims=["c_glob.G", "w", "point"],
    )
    out = _value(analysis)
    assert out.dims == ("c_glob.G", "w", "point")
    np.testing.assert_allclose(out.values, np.abs(PDF.values - TARGET.values))


def test_a_chunked_map_over_several_axes_gives_what_the_single_map_gives():
    """With `batch_size` the first axis runs through tvboptim's chunked execution, each of its lanes mapped over the others."""
    chunked = _analysis(
        ["c_glob.G", "w"],
        equation={"rhs": "abs(pdf - target)"},
        execution={"backend": "tvboptim", "precision": "float64", "batch_size": 1},
    )
    xr.testing.assert_identical(_value(chunked), _value(_equation(["c_glob.G", "w"], rhs="abs(pdf - target)")))


def test_an_equation_over_one_axis_refuses_arguments_that_label_it_differently():
    """The equation pairs the arguments' entries along the mapped axis by position, so they must label it alike, as a `callable`'s must."""
    other = PDF.assign_coords(w=[3.0, 2.0, 1.0])
    with pytest.raises(ValueError, match=r"carry `apply_on_dimension: w` with different labels or lengths"):
        _value(_equation("w", rhs="sum(pdf - other)"), pdf=PDF, other=other)


def test_a_callable_mapped_over_an_axis_named_like_one_of_its_outputs_keeps_both():
    """`TwoSampleKS` returns `statistic` and is mapped over the `statistic` a `Reduce` exploration stacks its candidates on: the output is stored as `observation__statistic` beside the axis `statistic`, as the container keeps them apart."""
    reductions = xr.DataArray(RNG.random((2, 5)), dims=["statistic", "repetition"], coords={"statistic": ["mean", "median"]})
    analysis = Analysis(name="search", iri="tvbo:functions/TwoSampleKS", apply_on_dimension="statistic")
    ds = evaluate(analysis, {"x": reductions, "y": xr.DataArray(RNG.random(4), dims=["sample"])}, None)
    assert ds["observation__statistic"].dims == ("statistic",)
    assert ds["statistic"].values.tolist() == ["mean", "median"]
    assert ds["observation__n"].values.tolist() == [5, 5]


def first_positive(x):
    """The largest entry of *x*, and the position of its first positive entry where it has one."""
    x = np.asarray(x)
    return {"largest": float(x.max())} | ({"first_positive": int(np.argmax(x > 0))} if (x > 0).any() else {})


def test_an_output_some_cells_of_an_unlabelled_axis_never_wrote_is_found_by_their_positions():
    """The cells of an axis no argument labels are named by their positions, the labels a selection reads on such an axis: a read across the cells, or of the one that never wrote the output, is refused, naming it, and a read of a cell that wrote it reads its value."""
    x = xr.DataArray([[1.0, -2.0], [-1.0, -3.0], [-1.0, 4.0]], dims=["trial", "k"])
    analysis = _analysis("trial", callable={"module": "tests.test_apply_on_several_dimensions", "name": "first_positive"})
    out = evaluate(analysis, {"x": x}, None)["observation__first_positive"]
    with pytest.raises(ValueError, match=r"never written by the cell at trial = 1"):
        trim_to_cell(out)
    with pytest.raises(ValueError, match=r"never written by the cell at trial = 1"):
        select_labeled(out, {"trial": 1})
    assert select_labeled(out, {"trial": 2}).item() == 1
