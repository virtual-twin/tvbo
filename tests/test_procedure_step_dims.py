"""`dims:` on a procedure's equation step and output states the axes of a result whose axes its expression does not tell, as an `equation:` analysis's `dims:` does, and a result of another rank is refused.

A step's declared axes are the names later steps combine it by. Its entries carry no labels along them, so it is paired by position with an operand that labels none of those axes either, and refused beside one that labels them, rather than paired with labelled entries by position. Where the expression tells its axes, declared `dims` that name them otherwise, renamed or in another order, are refused.
"""

import numpy as np
import pytest
import xarray as xr

pytest.importorskip("jax")

from tvbo.run.analysis import analysis_io
from tvbo.specify.datamodel import Analysis

MODELS = ["a", "b", "c"]
PAIRS = xr.DataArray(np.arange(9.0).reshape(3, 3), dims=["model_i", "model_j"], coords={"model_i": MODELS, "model_j": MODELS})
SCALE = xr.DataArray([1.0, 10.0, 100.0], dims=["model"])
LABELLED_SCALE = xr.DataArray([300.0, 200.0, 100.0], dims=["model"], coords={"model": ["c", "b", "a"]})
X = xr.DataArray(np.arange(9.0).reshape(3, 3), dims=["a", "b"], coords={"a": [0, 1, 2], "b": [10, 20, 30]})
Y = xr.DataArray([1.0, 2.0, 4.0], dims=["c"])
OWN = {"own": {"equation": {"rhs": "diag(pairs)"}, "dims": ["model"]}}


def _procedure(steps, output):
    return Analysis(
        name="summary",
        execution={"backend": "tvboptim", "precision": "float64"},
        procedure={"steps": steps, "output": output},
    )


def test_an_output_declares_the_axes_its_expression_does_not_tell():
    out = analysis_io._render(_procedure({}, OWN), {"pairs": PAIRS})
    assert out["own"].dims == ("model",)
    np.testing.assert_allclose(out["own"].values, [0.0, 4.0, 8.0])


def test_a_step_declared_on_an_axis_is_combined_by_that_name_with_an_operand_that_labels_none():
    analysis = _procedure(OWN, {"scaled": {"equation": {"rhs": "own * scale"}}})
    out = analysis_io._render(analysis, {"pairs": PAIRS, "scale": SCALE})
    assert out["scaled"].dims == ("model",)
    np.testing.assert_allclose(out["scaled"].values, [0.0, 40.0, 800.0])


def test_a_step_declared_on_an_axis_is_refused_beside_an_operand_that_labels_it():
    """`scale` labels `model` c, b, a; `own`'s entries carry no labels, so pairing them would be by position."""
    analysis = _procedure(OWN, {"scaled": {"equation": {"rhs": "own * scale"}}})
    with pytest.raises(
        ValueError, match=r"summary', procedure output 'scaled': `own` carries no labels along `model`, which `scale` labels"
    ):
        analysis_io._render(analysis, {"pairs": PAIRS, "scale": LABELLED_SCALE})


def test_a_step_that_keeps_a_declared_axis_unlabelled_is_refused_beside_an_operand_that_labels_it():
    """`t = own * 2` keeps `own`'s unlabelled `model` axis, so `t` is paired by position with `scale` as `own` would be."""
    steps = {**OWN, "t": {"equation": {"rhs": "own * 2"}}}
    analysis = _procedure(steps, {"scaled": {"equation": {"rhs": "t * scale"}}})
    with pytest.raises(
        ValueError, match=r"procedure output 'scaled': `t` carries no labels along `model`, which `scale` labels"
    ):
        analysis_io._render(analysis, {"pairs": PAIRS, "scale": LABELLED_SCALE})


@pytest.mark.parametrize("declared", [{}, {"dims": ["a", "b"]}], ids=["undeclared", "redundant"])
def test_a_step_whose_expression_drops_the_labels_is_combined_by_position_as_written(declared):
    """`sort(x, a)` leaves `a` unlabelled because the expression moves its entries; the pairing by position with `x` is what the expression says, also where `dims` names the axes the expression tells."""
    analysis = _procedure({"s": {"equation": {"rhs": "sort(x, a)"}, **declared}}, {"o": {"equation": {"rhs": "s - x"}}})
    out = analysis_io._render(analysis, {"x": X})
    np.testing.assert_allclose(out["o"].values, np.zeros((3, 3)))


def test_a_result_of_another_rank_than_its_declared_dims_is_refused():
    analysis = _procedure({}, {"own": {"equation": {"rhs": "diag(pairs)"}, "dims": ["model", "other"]}})
    with pytest.raises(
        ValueError, match=r"summary\.own.*rank-1 result where its declaration implies 2 axes \['model', 'other'\]"
    ):
        analysis_io._render(analysis, {"pairs": PAIRS})


@pytest.mark.parametrize(
    ("rhs", "dims", "leaves"),
    [("x + 0", ["b", "a"], ["a", "b"]), ("sum_axis(x, a)", ["node"], ["b"])],
    ids=["transposed", "renamed"],
)
def test_declared_dims_that_name_the_axes_the_expression_tells_otherwise_are_refused(rhs, dims, leaves):
    analysis = _procedure({}, {"o": {"equation": {"rhs": rhs}, "dims": dims}})
    with pytest.raises(
        ValueError, match=rf"declares the axes {dims} where its expression leaves {leaves}".replace("[", r"\[")
    ):
        analysis_io._render(analysis, {"x": X})


def test_declared_dims_that_name_the_axes_the_expression_tells_are_honoured():
    out = analysis_io._render(_procedure({}, {"o": {"equation": {"rhs": "x + 0"}, "dims": ["a", "b"]}}), {"x": X})
    assert out["o"].dims == ("a", "b")
    np.testing.assert_array_equal(out["o"]["b"].values, [10, 20, 30])


def test_declared_dims_are_honoured_where_the_axes_followed_are_not_the_results():
    """`outer` lays a matrix's entries along one axis, so the three axes followed through it are not the result's two, which only `dims` names."""
    analysis = _procedure({}, {"o": {"equation": {"rhs": "outer(x, y) * 2"}, "dims": ["cell", "c"]}})
    out = analysis_io._render(analysis, {"x": X, "y": Y})
    assert out["o"].dims == ("cell", "c")
    np.testing.assert_array_equal(out["o"].values, 2 * np.outer(X.values, Y.values))


def test_a_step_that_reduces_one_named_axis_keeps_the_others_without_declaring_dims():
    """D1: `median(ratio, model)` on (model, delay_condition) leaves `delay_condition`, with its labels, as the expression's axes say."""
    ratio = xr.DataArray(
        [[1.0, 4.0], [2.0, 5.0], [3.0, 9.0]],
        dims=["model", "delay_condition"],
        coords={"model": MODELS, "delay_condition": ["none", "delayed"]},
    )
    out = analysis_io._render(
        _procedure({"m": {"equation": {"rhs": "median(ratio, model)"}}}, {"o": {"equation": {"rhs": "m * 1"}}}),
        {"ratio": ratio},
    )
    assert out["o"].dims == ("delay_condition",)
    np.testing.assert_array_equal(out["o"]["delay_condition"].values, ["none", "delayed"])
    np.testing.assert_allclose(out["o"].values, [2.0, 5.0])


def test_a_step_lays_its_operands_in_the_order_the_analysis_declares_them():
    """`ravel` reads the axes by position, so their order is the same in every process, whatever order Python hashes the names in."""
    names = ["first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth"]
    arrays = {name: xr.DataArray(np.arange(2.0) + 3 * k, dims=[f"axis_{name}"]) for k, name in enumerate(names)}
    pairs = list(zip(names[::2], names[1::2], strict=True)) + list(zip(names[:4], names[4:], strict=True))
    steps = {f"{a}_{b}": {"equation": {"rhs": f"ravel({b} * {a})"}, "dims": ["entry"]} for a, b in pairs}
    out = analysis_io._render(_procedure({}, steps), arrays)
    for a, b in pairs:
        np.testing.assert_array_equal(out[f"{a}_{b}"].values, np.outer(arrays[a], arrays[b]).ravel())
