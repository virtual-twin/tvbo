"""`positions(x, axis)` is 0, 1, ..., n - 1 along one axis of `x`, the axis named or numbered as every axis argument is, and it carries that axis with `x`'s labels along it.

So an equation that weighs the entries of an axis by their place, such as the window lag of a lag profile, combines the positions with the operand by name. `arange(n)` beside an operand on that axis carries no axis name, so an equation analysis refuses it rather than pair the two by position (Pille2026's `candidates_fcd_window_fig2f`).
"""

import numpy as np
import pytest
import xarray as xr

pytest.importorskip("jax")

from tests.test_analysis_broadcast_by_name import _evaluated
from tvbo.generate.printing.code import render_expression

PROFILE = xr.DataArray(
    np.arange(12.0).reshape(3, 4) + 1.0, dims=["model", "lag"], coords={"model": ["a", "b", "c"], "lag": [1, 2, 3, 4]}
)


def test_the_positions_along_a_named_axis_combine_with_the_operand_by_name():
    out = _evaluated("profile * (positions(profile, lag) + 1)", profile=PROFILE)
    assert out.dims == ("model", "lag")
    np.testing.assert_allclose(out.values, PROFILE.values * np.arange(1, 5)[None, :])
    np.testing.assert_array_equal(out["lag"].values, [1, 2, 3, 4])


def test_the_positions_along_the_leading_axis_meet_the_operand_on_that_axis():
    out = _evaluated("profile + positions(profile, model)", profile=PROFILE)
    np.testing.assert_allclose(out.values, PROFILE.values + np.arange(3)[:, None])


def test_the_positions_of_a_slice_count_its_own_entries():
    """The first two lags of each model, weighed by 1 and 2, as Pille2026's lag model weighs the first `max_lag` lags."""
    out = _evaluated(
        "sum(slice_axis(profile, lag, 0, n) * (positions(slice_axis(profile, lag, 0, n), lag) + 1), 1)",
        ["model"],
        profile=PROFILE,
        n=2,
    )
    np.testing.assert_allclose(out.values, PROFILE.values[:, 0] + 2 * PROFILE.values[:, 1])


def test_an_axis_the_operand_does_not_carry_is_refused_by_name():
    with pytest.raises(
        ValueError, match=r"positions\(x, axis\): axis 'time' is not an axis of the operand; its axes are \['model', 'lag'\]"
    ):
        _evaluated("profile * positions(profile, time)", profile=PROFILE)


@pytest.mark.parametrize(("fmt", "module"), [("numpy", "np"), ("jax", "jnp")])
def test_positions_print_as_a_range_over_the_axis_length(fmt, module):
    assert render_expression("positions(x, 1)", format=fmt) == f"{module}.arange(x.shape[1])"


@pytest.mark.parametrize("rhs", ["sum(positions(2 * profile, lag))", "sum(positions(k * profile, lag))"])
def test_the_positions_of_an_expression_count_the_entries_of_its_axis(rhs):
    """An operand written as an expression is the one whose axis is counted, not its last factor: the four lags give 0 + 1 + 2 + 3."""
    assert float(_evaluated(rhs, profile=PROFILE, k=3)) == 6.0


@pytest.mark.parametrize(("fmt", "module"), [("numpy", "np"), ("jax", "jnp")])
def test_an_expression_operand_is_parenthesised_before_its_shape_is_read(fmt, module):
    assert render_expression("positions(2*x, 1)", format=fmt) == f"{module}.arange((2*x).shape[1])"
    assert render_expression("shape(2*x, 0)", format=fmt) == "(2*x).shape[0]"


@pytest.mark.parametrize(
    ("rhs", "match"),
    [
        ("positions(s, 0)", r"positions\(x, axis\): the operand is a scalar, which has no axis"),
        (
            "profile * positions(profile, 2)",
            r"positions\(x, axis\): axis 2 is out of range for the operand's 2 axes \['model', 'lag'\]",
        ),
    ],
    ids=["scalar", "out-of-range"],
)
def test_a_scalar_or_an_axis_out_of_range_is_refused_by_name(rhs, match):
    with pytest.raises(ValueError, match=match):
        _evaluated(rhs, profile=PROFILE, s=1.0)


def test_a_length_one_labelled_axis_is_not_broadcast_against_the_whole_axis():
    """The first lag, labelled 1, beside all four lags: xarray would pair it with lag 1 only, so it is refused rather than spread over every lag."""
    with pytest.raises(ValueError, match=r"label `lag` differently"):
        _evaluated("profile * (positions(slice_axis(profile, lag, 0, 1), lag) + 1)", profile=PROFILE)
