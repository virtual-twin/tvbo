"""`sum`, `mean`, `min`, `max`, `std`, `var` and `prod` take the axis they reduce by name, as `median` does, and drop it from the axes the expression leaves; `ravel(x, name)` lays every entry of `x` along one axis of that name.

So an equation analysis reduces the repetitions of each start by `mean(x, repetition)` and takes the lowest share of a whole grid as `slice_axis(sort(ravel(x, cell), cell), cell, 0, n)`, where a named axis printed as it was written raised NameError and the axes of the result were unknown (Pille2026's `densities_fig2c` and `table_fig2d`). An integer axis prints as before.
"""

import numpy as np
import pytest
import xarray as xr

pytest.importorskip("jax")

from tests.test_analysis_broadcast_by_name import _evaluated
from tvbo.generate.printing.code import render_expression

RUNS = xr.DataArray(
    np.array([[3.0, 1.0, 2.0], [6.0, 5.0, 4.0]]),
    dims=["start", "repetition"],
    coords={"start": ["s0", "s1"], "repetition": [0, 1, 2]},
)
GRID = xr.DataArray(
    np.array([[9.0, 2.0, 7.0], [4.0, 1.0, 8.0]]), dims=["G", "w"], coords={"G": [0.1, 0.2], "w": [1.0, 2.0, 3.0]}
)


@pytest.mark.parametrize("reduction", ["sum", "mean", "min", "max", "std", "var", "prod"])
def test_a_reduction_over_a_named_axis_drops_it_and_keeps_the_others_labels(reduction):
    out = _evaluated(f"{reduction}(runs, repetition)", runs=RUNS)
    assert out.dims == ("start",)
    assert list(out["start"].values) == ["s0", "s1"]
    np.testing.assert_allclose(out.values, getattr(np, reduction)(RUNS.values, axis=1))


def test_a_named_reduction_combines_by_name_with_an_array_on_the_axis_it_keeps():
    offset = xr.DataArray([10.0, 20.0], dims=["start"], coords={"start": ["s0", "s1"]})
    out = _evaluated("mean(runs, repetition) - offset", runs=RUNS, offset=offset)
    np.testing.assert_allclose(out.values, RUNS.values.mean(axis=1) - [10.0, 20.0])


def test_an_axis_the_operand_does_not_carry_is_refused_by_name():
    with pytest.raises(
        ValueError, match=r"axis 'trial' is not an axis of the operand; its axes are \['start', 'repetition'\]"
    ):
        _evaluated("mean(runs, trial)", runs=RUNS)


def test_ravel_lays_every_entry_along_one_named_axis():
    out = _evaluated("ravel(grid, cell)", grid=GRID)
    assert out.dims == ("cell",)
    np.testing.assert_array_equal(out.values, GRID.values.ravel())


def test_the_lowest_entries_of_a_whole_grid():
    out = _evaluated("slice_axis(sort(ravel(grid, cell), cell), cell, 0, n)", grid=GRID, n=3)
    assert out.dims == ("cell",)
    np.testing.assert_array_equal(out.values, [1.0, 2.0, 4.0])


@pytest.mark.parametrize(("fmt", "module"), [("numpy", "np"), ("jax", "jnp")])
def test_an_integer_axis_and_ravel_print_as_the_module_functions(fmt, module):
    assert render_expression("mean(x, 1)", format=fmt) == f"{module}.mean(x, 1)"
    assert render_expression("max(x)", format=fmt) == f"{module}.max(x)"
    assert render_expression("ravel(x, cell)", format=fmt) == f"{module}.ravel(x)"


@pytest.mark.parametrize(("fmt", "module"), [("numpy", "np"), ("jax", "jnp")])
def test_a_name_that_is_no_axis_of_the_operand_is_printed_as_a_variable(fmt, module):
    """Only a name of one of the operand's axes is an axis; any other name in that place is a variable, whose value numpy reads as the axis when the code runs."""
    assert render_expression("mean(x, k)", format=fmt) == f"{module}.mean(x, k)"
    assert render_expression("mean(x, node)", format=fmt, dims={"x": ("time", "node")}) == f"{module}.mean(x, 1)"


def test_a_misspelt_axis_is_reported_as_an_unbound_name():
    """The name is no axis of the operand, so it is a variable, and one nothing binds is refused by name before code is emitted."""
    from tvbo.generate.backends.tvboptim.equations import refuse_unbound_equation_names, stage_expression

    with pytest.raises(ValueError, match=r"\['nod'\] left unresolved in 'mean\(x, nod\)'"):
        refuse_unbound_equation_names(stage_expression("mean(x, nod)", {"x"}), {"x"}, dims={"x": ("time", "node")})
    refuse_unbound_equation_names(
        stage_expression("mean(x * k, node)", {"x", "k"}), {"x", "k"}, dims={"x": ("time", "node"), "k": ()}
    )


def test_a_scalar_argument_given_as_the_axis_leaves_the_axes_unknown():
    """A scalar variable is read as the axis only when the code runs, so the axes the reduction leaves cannot be named beforehand."""
    from tvbo.specify.elaboration.axis_rules import expression_dims
    from tvbo.specify.equations.expression import parse_eq

    assert expression_dims(parse_eq("mean(x, k)", parameters=["x", "k"]), {"x": ("time", "node"), "k": ()}) is None
    assert expression_dims(parse_eq("mean(x, node)", parameters=["x"]), {"x": ("time", "node")}) == ("time",)
