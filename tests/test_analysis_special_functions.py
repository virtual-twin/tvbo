"""An equation analysis evaluates the special functions its printer writes, `erf` and its relatives.

The case that found the defect is Stefanovski2019's `region_tests`, whose studentized range needs the normal distribution function.
"""

import numpy as np
import pytest
import xarray as xr
from scipy import special

from tests.test_analysis_broadcast_by_name import _evaluated


@pytest.mark.parametrize("name", ["erf", "erfc", "gamma"])
def test_a_special_function_is_evaluated(name):
    """The value is SciPy's at every entry."""
    x = xr.DataArray([0.5, 1.0, 2.5], dims=["x"])
    assert np.asarray(_evaluated(f"{name}(x)", x=x)) == pytest.approx(getattr(special, name)(x.values), rel=1e-12)
