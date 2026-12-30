"""`BootstrapWeights` turns a mean over runs into its bootstrap distribution: how often each run is drawn, over the number of runs."""

import numpy as np
import pytest

from .test_curated_statistics import _curated


def test_every_sample_draws_as_many_runs_as_there_are():
    weights = _curated("BootstrapWeights")(n_runs=8, dim="random_seed", resamples=50, seed=3)
    assert weights.dims == ("resample", "random_seed") and weights.shape == (50, 8)
    np.testing.assert_allclose(weights.sum("random_seed"), 1)
    np.testing.assert_array_equal(weights * 8, np.round(weights * 8))


def test_the_spread_of_the_weighted_means_is_the_standard_error():
    values = np.random.default_rng(1).normal(size=40)
    means = _curated("BootstrapWeights")(n_runs=40, dim="run", resamples=20000).values @ values
    assert np.std(means) == pytest.approx(np.std(values) / np.sqrt(40), rel=0.03)


def test_a_seed_gives_one_set_of_samples():
    draw = _curated("BootstrapWeights")
    np.testing.assert_array_equal(draw(n_runs=5, dim="run", seed=2), draw(n_runs=5, dim="run", seed=2))
    assert (draw(n_runs=5, dim="run", seed=2) != draw(n_runs=5, dim="run", seed=3)).any()


def test_one_run_has_no_spread():
    with pytest.raises(ValueError, match="needs two"):
        _curated("BootstrapWeights")(n_runs=1, dim="run")
