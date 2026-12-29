"""A monitor's ``time`` axis carries its sample times, in the container and back out of it.

Each observation reports its own sample times beside its array (``ObservationResult.ts``). Two monitors on different clocks cannot share one ``time`` dimension in a file, so the container stores each under ``<variable>__time``; a reader of an output gets ``time`` back, coordinate included.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from tvbo.run.results.experiment import ExperimentResult
from tvbo.run.results.exploration import ExplorationResult
from tvbo.run.results.observations import ObservationResult
from tvbo.run.results.simulation import SimulationResult
from tvbo.specify.sources.labelled import resolve_dim
from tvbo.specify.sources.result_records import output_array

xr = pytest.importorskip("xarray")

LABELS = ["n0", "n1", "n2"]
DURATION = 40.0
FAST, SLOW = 5.0, 4.0
N_FAST, N_SLOW = int(DURATION / FAST), int(DURATION / SLOW)
FAST_TIMES = (np.arange(N_FAST) + 1) * FAST
SLOW_TIMES = (np.arange(N_SLOW) + 1) * SLOW
TRAJECTORY_TIMES = np.arange(1, int(DURATION) + 1, dtype=float)

SOURCE = SimpleNamespace(
    network=SimpleNamespace(node_labels=LABELS),
    dynamics=None,
    coupling=None,
    integration=SimpleNamespace(step_size=1.0, duration=DURATION, transient_time=10.0),
    observations={},
)


def _trajectory():
    return SimpleNamespace(data=np.zeros((len(TRAJECTORY_TIMES), 1, len(LABELS))), ts=TRAJECTORY_TIMES)


def _saved(tmp_path, result):
    """The container *result* writes, loaded, beside the path it was written to."""
    written = result.save(str(tmp_path), compress=False, record_only=False)
    path = [p for p in written if p.endswith(".h5")][0]
    with xr.open_dataset(path, engine="h5netcdf") as ds:
        return ds.load(), path


def _monitors(times, **values):
    """A base run holding the monitors *values*, each on a ``time`` axis stamped with its entry of *times*."""
    dims = {name: ("time", "node")[: np.ndim(value)] for name, value in values.items()}
    observed = {name: ObservationResult(ys=value, ts=(times or {}).get(name)) for name, value in values.items()}
    return SimulationResult(observations=observed, nodes=LABELS, observation_dims=dims)


@pytest.fixture
def two_monitors(tmp_path):
    """One scalar monitor every 5 ms and one per-node monitor every 4 ms, the scalar one also recorded per trial."""
    integration = SimulationResult(
        result=_trajectory(),
        observations={
            "fast": ObservationResult(ys=np.arange(N_FAST, dtype=float), ts=FAST_TIMES),
            "slow": ObservationResult(ys=np.zeros((N_SLOW, len(LABELS))), ts=SLOW_TIMES),
        },
        state_names=["x"],
        nodes=LABELS,
        observation_dims={"fast": ("time",), "slow": ("time", "node")},
    )
    per_trial = xr.DataArray(np.zeros((3, N_FAST)), dims=("trial", "time"))
    trials = ExplorationResult(name="trials", observations={"fast": per_trial})
    result = ExperimentResult(integration=integration, explorations={"trials": trials}, source=SOURCE)
    ds, path = _saved(tmp_path, result)
    return result, ds, path


def test_colliding_time_axes_are_stored_per_variable_with_sample_times(two_monitors):
    """The file keeps its layout, one ``<variable>__time`` per monitor, and that axis is a coordinate holding the sample times."""
    _, ds, _ = two_monitors
    assert ds["integration__fast"].dims == ("integration__fast__time",)
    assert ds["integration__slow"].dims == ("integration__slow__time", "node")
    assert ds["fast"].dims == ("trial", "fast__time")
    np.testing.assert_allclose(ds.coords["integration__fast__time"].values, FAST_TIMES)
    np.testing.assert_allclose(ds.coords["integration__slow__time"].values, SLOW_TIMES)
    np.testing.assert_allclose(ds.coords["fast__time"].values, FAST_TIMES)


@pytest.mark.parametrize(
    "output,dims,times",
    [
        ("integration__fast", ("time",), FAST_TIMES),
        ("integration__slow", ("time", "node"), SLOW_TIMES),
        ("observation__slow", ("time", "node"), SLOW_TIMES),
        ("fast", ("trial", "time"), FAST_TIMES),
    ],
)
def test_an_output_reads_back_under_its_declared_time_axis(two_monitors, output, dims, times):
    """A reader sees ``time`` with the sample times on it, whatever the file had to call the axis."""
    _, ds, path = two_monitors
    da = output_array(ds, path, output)
    assert da.dims == dims
    np.testing.assert_allclose(da.coords["time"].values, times)


def test_a_selection_may_name_the_stored_axis(two_monitors):
    """``<variable>__time`` names the same axis as ``time`` on the array a reader is handed."""
    _, ds, path = two_monitors
    da = output_array(ds, path, "integration__fast")
    assert resolve_dim(da, "integration__fast__time") == "time"


def test_the_trajectory_keeps_its_own_time_coordinate(two_monitors, tmp_path):
    """The base trajectory is stamped by its solver, in memory and when it is the container's only output."""
    result, _, _ = two_monitors
    np.testing.assert_allclose(result.integration.data.coords["time"].values, TRAJECTORY_TIMES)
    alone = ExperimentResult(
        integration=SimulationResult(result=_trajectory(), state_names=["x"], nodes=LABELS), source=SOURCE
    )
    ds, path = _saved(tmp_path / "trajectory", alone)
    np.testing.assert_allclose(output_array(ds, path, "integration__trajectory").coords["time"].values, TRAJECTORY_TIMES)


def test_a_monitor_alone_gets_the_coordinate_on_a_plain_time_axis(tmp_path):
    """Nothing collides, so the axis is stored as ``time`` and still carries the sample times."""
    integration = _monitors({"fast": FAST_TIMES}, fast=np.zeros(N_FAST))
    ds, path = _saved(tmp_path, ExperimentResult(integration=integration, source=SOURCE))
    assert ds["integration__fast"].dims == ("time",)
    np.testing.assert_allclose(output_array(ds, path, "integration__fast").coords["time"].values, FAST_TIMES)


def test_equally_long_axes_on_different_clocks_are_stored_apart(tmp_path):
    """Two monitors with as many samples at different times keep their own axes, so neither is padded onto the other's grid."""
    late = FAST_TIMES + 2.5
    integration = _monitors(
        {"fast": FAST_TIMES, "late": late}, fast=np.arange(N_FAST, dtype=float), late=np.arange(N_FAST, dtype=float)
    )
    ds, path = _saved(tmp_path, ExperimentResult(integration=integration, source=SOURCE))
    for output, times in (("integration__fast", FAST_TIMES), ("integration__late", late)):
        da = output_array(ds, path, output)
        assert da.sizes["time"] == N_FAST and not np.isnan(da.values).any()
        np.testing.assert_allclose(da.coords["time"].values, times)


def test_an_observation_the_backend_did_not_stamp_gets_no_guessed_times(tmp_path):
    """A ``time`` axis whose sample times nothing reported stays unstamped."""
    integration = _monitors(None, trace=np.zeros(N_FAST))
    ds, _ = _saved(tmp_path, ExperimentResult(integration=integration, source=SOURCE))
    assert ds["integration__trace"].dims == ("time",)
    assert "time" not in ds.coords
