"""`diag(M)` is the diagonal of the trailing two axes of `M`, and the leading axes are kept, as `off_diagonal` keeps them, so a stack of matrices gives one diagonal per matrix; a matrix gives the vector it gave before.

`diag` lowered to the module's `diag`, which takes one matrix only, so it failed on a lane holding repetitions in front of the matrix (Pille2026's `twins_fig4f_diagonal`).
"""

import numpy as np
import pytest
import xarray as xr

pytest.importorskip("jax")

from tests.test_analysis_broadcast_by_name import _evaluated
from tvbo.generate.printing.code import render_expression

STACK = xr.DataArray(np.arange(18.0).reshape(2, 3, 3), dims=["seed", "region", "region_j"], coords={"seed": [0, 1]})


def test_a_stack_of_matrices_gives_one_diagonal_per_matrix():
    out = _evaluated("diag(w)", ["seed", "region"], w=STACK)
    np.testing.assert_array_equal(out.values, [[0.0, 4.0, 8.0], [9.0, 13.0, 17.0]])


def test_a_matrix_gives_its_main_diagonal():
    out = _evaluated("diag(w)", ["region"], w=STACK.isel(seed=1, drop=True))
    np.testing.assert_array_equal(out.values, np.diag(STACK.values[1]))


@pytest.mark.parametrize(("fmt", "module"), [("numpy", "np"), ("jax", "jnp")])
def test_diag_prints_as_the_diagonal_of_the_trailing_two_axes(fmt, module):
    assert render_expression("diag(M)", format=fmt) == f"{module}.diagonal(M, axis1=-2, axis2=-1)"


def test_a_vector_is_refused_where_its_axes_are_known():
    """`diag` takes a diagonal and builds no matrix from a vector, as the module's `diag` did, so an operand known to carry one axis is refused by name when the code is generated, not when it runs."""
    with pytest.raises(ValueError, match=r"diag\(M\): `w` carries the axes \['region'\], fewer than the two"):
        _evaluated("diag(w)", None, w=STACK.isel(seed=0, region_j=0, drop=True))
    with pytest.raises(ValueError, match=r"diag\(M\): `v` carries the axes \['region'\]"):
        render_expression("diag(v)", format="jax", dims={"v": ("region",)})


def test_julia_prints_the_diagonal_of_one_matrix_and_refuses_a_stack():
    """Julia's `diag` takes one matrix, so the stacked meaning is printed for numpy and jax only and a stack known to carry more than two axes is refused by name."""
    assert render_expression("diag(M)", format="julia", dims={"M": ("region", "region_j")}) == "diag(M)"
    with pytest.raises(
        ValueError, match=r"diag\(M\): `w` carries the axes \['seed', 'region', 'region_j'\].*numpy and jax only"
    ):
        render_expression("diag(w)", format="julia", dims={"w": ("seed", "region", "region_j")})
