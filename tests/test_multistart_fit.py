"""A multi-start optimization: many fits of one loss, each from its own start and repeated with its own noise key, run as one batched loop whose every fit keeps its history.

- `fit_lanes` takes, for each lane, the step a single `OptaxOptimizer` fit takes, so one lane walks the single fit's path, lanes share nothing (a gradient clip included), and the vectorised width does not change the result;
- the starts come from uniform draws over the free parameters' domains keyed by the run's seed and the parameter, or from the best cells of a grid exploration ranked by a declared criterion;
- the result holds every fit on a `start` and a `repetition` axis.
"""

import logging
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("tvboptim")

import jax
import jax.numpy as jnp
import optax
from tvboptim.experimental.network_dynamics.core.bunch import Bunch as StateBunch
from tvboptim.optim.callbacks import MultiCallback, SavingLossCallback, SavingParametersCallback
from tvboptim.optim.optax import OptaxOptimizer
from tvboptim.types.parameter import BoundedParameter, Parameter

from tvbo.generate.backends.tvboptim import callbacks
from tvbo.generate.backends.tvboptim.fitting import fit_lanes, lane_state, select_lane, starts_result, uniform_starts
from tvbo.run.results.experiment import ExperimentResult
from tvbo.run.results.exploration import ExplorationResult
from tvbo.run.results.optimization import OptimizationResult
from tvbo.specify.pytree import Bunch

_TARGET = jnp.asarray([1.0, -2.0, 0.5])


def _loss(state):
    return jnp.sum((state.dynamics.x * state.dynamics.k - _TARGET) ** 2) + jnp.sum(jnp.sin(3.0 * state.dynamics.x))


def _state(x, bounded=False):
    x = jnp.asarray(x, dtype=float)
    return StateBunch(dynamics=StateBunch(x=BoundedParameter(x, -4.0, 4.0) if bounded else Parameter(x), k=jnp.asarray(1.5)))


def _single(x, max_steps, save_every, tx):
    savers = [SavingLossCallback(every=save_every), SavingParametersCallback(every=save_every)]
    final, history = OptaxOptimizer(_loss, tx, callback=MultiCallback(savers)).run(_state(x), max_steps=max_steps)
    losses = np.asarray(history["loss"]["save"].tolist(), dtype=float)
    params = np.stack([np.asarray(p.dynamics.x) for p in history["parameters"]["save"]])
    return np.asarray(final.dynamics.x), losses, params


def _lanes(starts, repetitions=1):
    return lane_state(_state(np.zeros(3)), ["dynamics.x"], {"dynamics.x": np.asarray(starts)}, repetitions)


@pytest.mark.parametrize("clip", [None, 0.2])
def test_each_lane_walks_the_path_of_its_own_single_fit(clip):
    starts = [[0.0, 0.0, 0.0], [2.0, -1.0, 3.0]]
    tx = optax.chain(optax.clip_by_global_norm(clip), optax.adam(0.1)) if clip else optax.adam(0.1)
    final, record = fit_lanes(_loss, _lanes(starts), tx, max_steps=12, save_every=5, n_parallel=2)
    assert record["step"] == [0, 5, 10]
    for lane, start in enumerate(starts):
        fitted, losses, params = _single(start, 12, 5, tx)
        np.testing.assert_allclose(np.asarray(record["loss"])[:, lane], losses, rtol=1e-6, atol=1e-9)
        np.testing.assert_allclose(np.asarray(record["parameters"][0].dynamics.x.value)[lane], params[0], rtol=1e-6, atol=1e-9)
        np.testing.assert_allclose(np.asarray(final.dynamics.x.value)[lane], fitted, rtol=1e-6, atol=1e-9)


def test_the_vectorised_width_does_not_change_the_fits():
    starts = [[0.0, 0.0, 0.0], [2.0, -1.0, 3.0], [-1.0, 1.0, 0.2]]
    one = fit_lanes(_loss, _lanes(starts), optax.adam(0.1), max_steps=6, save_every=2, n_parallel=1)
    all_ = fit_lanes(_loss, _lanes(starts), optax.adam(0.1), max_steps=6, save_every=2, n_parallel=3)
    np.testing.assert_allclose(np.asarray(one[1]["loss"]), np.asarray(all_[1]["loss"]), rtol=1e-6, atol=1e-9)


def test_a_used_up_budget_stops_every_lane_at_the_first_step():
    _, record = fit_lanes(
        _loss, _lanes([[0.0, 0.0, 0.0]] * 2), optax.adam(0.1), max_steps=50, save_every=10, n_parallel=2, wall_time_budget=0.0
    )
    assert record["stopped_at"] == 0
    assert record["step"] == [0] and len(record["wall_time"]) == 1


def test_the_saved_steps_carry_a_rising_wall_time():
    _, record = fit_lanes(_loss, _lanes([[0.0, 0.0, 0.0]]), optax.adam(0.1), max_steps=9, save_every=4, n_parallel=1)
    assert record["stopped_at"] is None
    assert len(record["wall_time"]) == 3 and np.all(np.diff(record["wall_time"]) >= 0)


def test_each_lane_integrates_with_its_own_noise_key():
    def noisy(state):
        return jnp.sum((state.dynamics.x - jax.random.normal(state.noise.key, (3,))) ** 2)

    state = _state(np.zeros(3))
    state.noise = StateBunch(key=jax.random.key(0))
    lanes = lane_state(state, ["dynamics.x"], {}, 2)
    keys = jax.vmap(lambda r: jax.random.fold_in(jax.random.key(0), r))(jnp.arange(2))
    _, record = fit_lanes(noisy, lanes, optax.sgd(0.0), keys=keys, max_steps=1, save_every=1, n_parallel=2)
    for lane in range(2):
        expected = float(jnp.sum(jax.random.normal(jax.random.fold_in(jax.random.key(0), lane), (3,)) ** 2))
        assert float(np.asarray(record["loss"])[0, lane]) == pytest.approx(expected, rel=1e-6)


def _cosine(state):
    return jnp.sum(1.0 - jnp.cos(state.dynamics.x))


def test_the_fits_are_ranked_by_their_loss_at_the_fitted_parameters():
    """Lane 0 has the lower loss at its last saved step and the higher one after that step's update, so ranking by the saved loss would pick the worse fit."""
    starts = np.asarray([[0.5], [2.0]])
    lanes = lane_state(_state(np.zeros(1)), ["dynamics.x"], {"dynamics.x": starts}, 1)
    final, record = fit_lanes(_cosine, lanes, optax.sgd(3.0), max_steps=1, save_every=1, n_parallel=2)
    result = starts_result(final, record, ["dynamics.x"], {"dynamics.x": starts}, 1)
    assert np.asarray(record["loss"])[-1, 0] < np.asarray(record["loss"])[-1, 1]
    expected = [float(_cosine(select_lane(final, ["dynamics.x"], lane))) for lane in range(2)]
    np.testing.assert_allclose(result.final_loss[:, 0], expected, rtol=1e-6)
    assert result.selected_lane == 1


def test_the_final_loss_of_a_lane_is_taken_under_its_own_noise_key():
    def noisy(state):
        return jnp.sum((state.dynamics.x - jax.random.normal(state.noise.key, (3,))) ** 2)

    state = _state(np.zeros(3))
    state.noise = StateBunch(key=jax.random.key(0))
    keys = jax.vmap(lambda r: jax.random.fold_in(jax.random.key(0), r))(jnp.arange(2))
    final, record = fit_lanes(
        noisy, lane_state(state, ["dynamics.x"], {}, 2), optax.sgd(0.1), keys=keys, max_steps=2, save_every=1, n_parallel=2
    )
    for lane in range(2):
        assert float(record["final_loss"][lane]) == pytest.approx(
            float(noisy(select_lane(final, ["dynamics.x"], lane, key=keys[lane]))), rel=1e-6
        )


def _host(monkeypatch, n_devices, cores, flag="--xla_cpu_multi_thread_eigen=false"):
    """Make the callbacks see *n_devices* host devices and *cores* usable cores under the XLA *flag*."""
    monkeypatch.setattr(callbacks, "_devices", lambda: (SimpleNamespace(platform="cpu"),) * n_devices)
    monkeypatch.setattr(callbacks, "usable_cpu_count", lambda: cores)
    monkeypatch.setattr(callbacks, "auto_nvmap_budget_bytes", lambda: 4000)
    monkeypatch.setenv("XLA_FLAGS", flag)
    monkeypatch.delenv("TVBO_NVMAP_MAX", raising=False)


@pytest.mark.parametrize(
    ("n_devices", "cores", "spec", "n_lanes", "per_lane", "split"),
    [
        (16, 16, "auto", 100, 3000, (16, 1)),
        (8, 8, "auto", 32, 100, (8, 4)),
        (64, 2, "auto", 100, 200, (2, 10)),
        (16, 16, 8, 100, None, (8, 1)),
        (4, 4, 8, 100, None, (4, 2)),
        (8, 8, 9, 100, None, (8, 1)),
        (8, 8, "auto", 100, 210, (8, 2)),
        (16, 16, "auto", 3, 100, (3, 1)),
        (1, 1, "auto", 100, 1000, (1, 4)),
    ],
)
def test_the_lanes_held_at_once_are_shared_among_the_devices(monkeypatch, n_devices, cores, spec, n_lanes, per_lane, split):
    """Auto uses every device a core stands behind and fills the budget over all of them; a declared width is the lanes held at once whatever the device count."""
    _host(monkeypatch, n_devices, cores)
    assert callbacks.resolve_lane_split(spec, n_lanes, per_lane) == split


def test_a_lowered_width_cap_lowers_the_lanes_held_on_any_number_of_devices(monkeypatch):
    _host(monkeypatch, 16, 16)
    monkeypatch.setenv("TVBO_NVMAP_MAX", "4")
    assert callbacks.resolve_lane_split("auto", 100, 10) == (4, 1)
    assert callbacks.resolve_lane_split(64, 100) == (4, 1)


def test_host_devices_whose_ffts_can_deadlock_leave_the_lanes_on_one(monkeypatch, caplog):
    _host(monkeypatch, 16, 16, flag="--xla_force_host_platform_device_count=16")
    assert callbacks.resolve_lane_split("auto", 100, 1000) == (1, 4)
    assert "one of 16 host devices" in caplog.text


@pytest.mark.skipif(jax.local_device_count() < 2, reason="needs two devices")
@pytest.mark.parametrize("n_starts", [4, 5])
def test_the_device_count_does_not_change_the_fits(monkeypatch, caplog, n_starts):
    """Lanes shared by two devices, evenly and with a share the lanes do not fill, walk the paths they walk on one, in their order and each under its own noise key, beside an empty array in the state."""

    def noisy(state):
        return _loss(state) + jnp.sum(state.dynamics.x * jax.random.normal(state.noise.key, (3,)))

    def fit(n_pmap):
        monkeypatch.setattr(callbacks, "resolve_lane_split", lambda *a: (n_pmap, 1))
        lanes = _lanes(np.random.default_rng(0).normal(size=(n_starts, 3)))
        lanes.noise = StateBunch(key=jax.random.key(0))
        lanes.external = StateBunch(data=jnp.ones(2), empty=jnp.zeros((0, 2)))
        keys = jax.random.split(jax.random.key(1), n_starts)
        return fit_lanes(noisy, lanes, optax.adam(0.1), keys=keys, max_steps=6, save_every=2)

    caplog.set_level(logging.INFO, logger="tvbo.run")
    (one, one_record), (two, two_record) = fit(1), fit(2)
    assert f"{n_starts} fits on 2 devices" in caplog.text
    np.testing.assert_allclose(np.asarray(two.dynamics.x.value), np.asarray(one.dynamics.x.value), rtol=1e-6, atol=1e-9)
    for name in ("loss", "final_loss"):
        np.testing.assert_allclose(np.asarray(two_record[name]), np.asarray(one_record[name]), rtol=1e-6, atol=1e-9)
    for a, b in zip(two_record["parameters"], one_record["parameters"], strict=True):
        np.testing.assert_allclose(np.asarray(a.dynamics.x.value), np.asarray(b.dynamics.x.value), rtol=1e-6, atol=1e-9)


def test_lane_state_repeats_each_start_and_broadcasts_a_cell_value_over_the_parameter():
    lanes = lane_state(_state(np.zeros(3)), ["dynamics.x"], {"dynamics.x": np.asarray([1.0, 2.0])}, 3)
    np.testing.assert_array_equal(np.asarray(lanes.dynamics.x.value)[:, 0], [1.0, 1.0, 1.0, 2.0, 2.0, 2.0])
    assert lanes.dynamics.x.value.shape == (6, 3)
    kept = lane_state(_state([0.5, 0.5, 0.5]), ["dynamics.x"], {}, 2)
    assert kept.dynamics.x.value.shape == (2, 3) and float(kept.dynamics.x.value[1, 0]) == 0.5


def test_starts_of_another_shape_than_the_parameter_are_refused():
    lanes = _lanes([[0.0, 0.0, 0.0]])
    lanes.dynamics.x.value = jnp.asarray(0.0)
    with pytest.raises(ValueError, match=r"'dynamics.x' have shape \(3,\) each and the parameter has shape \(\)"):
        lane_state(lanes, ["dynamics.x"], {"dynamics.x": np.zeros((2, 3))}, 1)


def test_select_lane_hands_back_one_fit_as_an_unbatched_state():
    lanes = _lanes([[1.0, 1.0, 1.0], [2.0, 2.0, 2.0]])
    chosen = select_lane(lanes, ["dynamics.x"], 1)
    np.testing.assert_array_equal(np.asarray(chosen.dynamics.x.value), [2.0, 2.0, 2.0])
    assert float(_loss(chosen)) == float(_loss(_state([2.0, 2.0, 2.0])))


def test_select_lane_carries_the_noise_key_of_the_lane():
    state = _state(np.zeros(3))
    state.noise = StateBunch(key=jax.random.key(0))
    lanes = lane_state(state, ["dynamics.x"], {}, 2)
    key = jax.random.fold_in(jax.random.key(0), 1)
    chosen = select_lane(lanes, ["dynamics.x"], 1, key=key)
    assert np.array_equal(jax.random.key_data(chosen.noise.key), jax.random.key_data(key))
    assert np.array_equal(jax.random.key_data(lanes.noise.key), jax.random.key_data(jax.random.key(0)))


def test_uniform_starts_are_seeded_bounded_and_independent_of_the_other_parameters():
    one = uniform_starts(7, 5, {"dynamics.w": (0.1, 0.7, ())})
    two = uniform_starts(7, 5, {"coupling.C.G": (0.0, 1.0, (4,)), "dynamics.w": (0.1, 0.7, ())})
    np.testing.assert_array_equal(one["dynamics.w"], two["dynamics.w"])
    assert two["coupling.C.G"].shape == (5, 4)
    assert np.all((one["dynamics.w"] >= 0.1) & (one["dynamics.w"] <= 0.7))
    assert not np.array_equal(uniform_starts(8, 5, {"dynamics.w": (0.1, 0.7, ())})["dynamics.w"], one["dynamics.w"])


def test_starts_result_lays_every_fit_on_a_start_and_a_repetition_axis():
    lanes = _lanes([[0.0, 0.0, 0.0], [2.0, -1.0, 3.0]], repetitions=2)
    final, record = fit_lanes(_loss, lanes, optax.adam(0.1), max_steps=4, save_every=2, n_parallel=4)
    result = starts_result(final, record, ["dynamics.x"], {"dynamics.x": np.asarray([[0.0, 0.0, 0.0], [2.0, -1.0, 3.0]])}, 2)
    assert result.loss_trajectory.shape == (2, 2, 2)
    assert result.final_loss.shape == (2, 2)
    assert result.fitted["dynamics.x"].shape == (2, 2, 3)
    assert result.history["dynamics.x"].shape == (2, 2, 2, 3)
    assert result.start["dynamics.x"].shape == (2, 3)
    s, r = result.selected
    assert result.final_loss[s, r] == np.nanmin(result.final_loss)
    assert result.selected_lane == 2 * s + r


def _grid():
    w, g = np.array([0.1, 0.2, 0.3]), np.array([1.0, 2.0])
    axes = [Bunch(name="M.w", n=3, explored_values=w), Bunch(name="C.G", n=2, explored_values=g)]
    ww, gg = np.meshgrid(w, g, indexing="ij")
    loss = (ww - 0.2) ** 2 + (gg - 2.0) ** 2
    loss[2, 1] = np.nan
    return ExplorationResult(
        name="grid",
        results=loss.ravel(),
        axes=axes,
        observable="rmse",
        cell_coords={"M.w": ww.ravel(), "C.G": gg.ravel()},
        observations={"corr": -loss.ravel(), "fc": np.zeros((6, 2, 2))},
    )


def test_the_best_cells_are_ranked_by_the_observable():
    best = _grid().best_cells("rmse", mode="min", count=2)
    assert best["M.w"].tolist() == [0.2, 0.1] and best["C.G"].tolist() == [2.0, 2.0]


def test_the_best_cells_are_ranked_by_a_recorded_observation_in_max_mode():
    best = _grid().best_cells("corr", mode="max", count=1)
    assert best["M.w"].tolist() == [0.2] and best["C.G"].tolist() == [2.0]


def test_the_best_cells_of_an_axis_of_arrays_are_its_arrays():
    """An axis of per-node vectors holds the point's index as its coordinate, and its best cells are the vectors at the best indices."""
    vectors = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    grid = ExplorationResult(
        name="grid",
        results=np.array([0.3, 0.1, 0.2]),
        axes=[Bunch(name="M.a", n=3, explored_values=np.arange(3))],
        observable="rmse",
        cell_coords={"M.a": np.arange(3)},
        axis_points={"M.a": vectors},
    )
    assert grid.best_cells("rmse", count=2)["M.a"].tolist() == [[3.0, 4.0], [5.0, 6.0]]


def test_a_fraction_takes_the_floor_of_the_cell_count_and_at_least_one():
    assert len(_grid().best_cells("rmse", fraction=0.5)["M.w"]) == 3
    assert len(_grid().best_cells("rmse", fraction=0.01)["M.w"]) == 1


def test_a_cell_without_a_value_is_never_chosen():
    best = _grid().best_cells("rmse", mode="max", count=5)
    assert (0.3, 2.0) not in list(zip(best["M.w"].tolist(), best["C.G"].tolist(), strict=True))
    with pytest.raises(ValueError, match="only 5 cells"):
        _grid().best_cells("rmse", count=6)


def test_an_unknown_or_non_scalar_criterion_is_refused():
    with pytest.raises(ValueError, match="'nope'.*neither"):
        _grid().best_cells("nope", count=1)
    with pytest.raises(ValueError, match="'fc'.*one number per cell"):
        _grid().best_cells("fc", count=1)


def test_every_fit_reaches_the_container_on_its_start_and_repetition(tmp_path):
    xr = pytest.importorskip("xarray")
    lanes = _lanes([[0.0, 0.0, 0.0], [2.0, -1.0, 3.0]], repetitions=2)
    final, record = fit_lanes(_loss, lanes, optax.adam(0.1), max_steps=4, save_every=2, n_parallel=4)
    starts = starts_result(final, record, ["dynamics.x"], {"dynamics.x": np.asarray([[0.0, 0.0, 0.0], [2.0, -1.0, 3.0]])}, 2)
    opt = OptimizationResult(
        name="fit",
        state=select_lane(final, ["dynamics.x"], starts.selected_lane),
        history={"wall_time": np.asarray(record["wall_time"]), "stopped_at": record["stopped_at"]},
        starts=starts,
    )
    source = SimpleNamespace(network=SimpleNamespace(node_labels=["n0"]), dynamics=None, coupling=None)
    written = ExperimentResult(optimizations={"fit": opt}, source=source).save(
        str(tmp_path), compress=False, record_only=False
    )
    with xr.open_dataset([p for p in written if p.endswith(".h5")][0], engine="h5netcdf") as ds:
        assert ds["optimization__fit__loss_trajectory"].dims == ("start", "repetition", "step")
        assert ds["optimization__fit__final_loss"].dims == ("start", "repetition")
        assert ds["optimization__fit__fitted__dynamics__x"].dims[:2] == ("start", "repetition")
        assert ds["optimization__fit__history__dynamics.x"].dims[:3] == ("start", "repetition", "step")
        assert ds["optimization__fit__start__dynamics.x"].dims[0] == "start"
        assert ds["optimization__fit__wall_time"].dims == ("step",)
        assert int(ds["optimization__fit__selected_start"]) == starts.selected[0]
        assert int(ds["optimization__fit__selected_repetition"]) == starts.selected[1]
        selected = ds["optimization__fit__selected__dynamics__x"]
        fitted = ds["optimization__fit__fitted__dynamics__x"]
        assert selected.dims == fitted.dims[2:]
        np.testing.assert_array_equal(selected.values, fitted.values[starts.selected])
