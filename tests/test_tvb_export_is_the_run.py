"""The exported tvb script, started on its own, gives the numbers `run("tvb")` gives.

A run hands the simulator the declared opening and the parameters single nodes set. The script has to state both itself: without an opening TVB draws one from its own generator, and without the node values every node takes the model's.
"""

from __future__ import annotations

import copy
import runpy

import numpy as np
import pytest
import xarray as xr

pytest.importorskip("tvb")

from tvbo import SimulationExperiment

from .test_tvb_delayed_clock import MONITORS, SETTLE, _settled
from .test_tvb_seeded_draw import DRAWN

pytestmark = pytest.mark.backend_tvb

UNEVEN = 0.7579544029403025
"""A weight whose decimal text pandas' default reader rounds to a neighbouring float."""


def _probe(settle=0.0, monitors=None, node_parameter=False, noise=False):
    """The delayed probe, whose nodes declare an ``x`` of their own, coupled by `UNEVEN` and changed as asked."""
    spec = _settled(settle, monitors)
    for edge in spec["network"]["edges"]:
        edge["parameters"]["weight"]["value"] = UNEVEN
    if node_parameter:
        spec["network"]["nodes"][1]["parameters"] = {"k": {"name": "k", "value": -0.2}}
    if noise:
        spec["integration"]["noise"] = {"additive": True, "parameters": {"sigma": {"name": "sigma", "value": 0.01}}}
    return spec


SPECS = {
    "node-state": _probe(),
    "node-parameter": _probe(node_parameter=True),
    "drawn-opening": copy.deepcopy(DRAWN),
    "noise": _probe(noise=True),
    "settle-and-monitors": _probe(settle=SETTLE, monitors=MONITORS),
}


@pytest.mark.parametrize("spec", SPECS.values(), ids=SPECS)
def test_the_script_alone_gives_the_run(spec, tmp_path, monkeypatch):
    """The script, started with nothing but the weights and lengths files, gives the run's result: the trajectory and what each monitor recorded, on the same clock."""
    experiment = SimulationExperiment(**copy.deepcopy(spec))
    script, weights, lengths = (tmp_path / name for name in ("script.py", "weights.csv", "lengths.csv"))
    script.write_text(experiment.render_code("tvb"))
    connectivity = experiment.network.execute("tvb")
    np.savetxt(weights, connectivity.weights, delimiter=",")
    np.savetxt(lengths, connectivity.tract_lengths, delimiter=",")
    monkeypatch.setattr("sys.argv", [str(script), "--fweights", str(weights), "--flengths", str(lengths)])
    alone, run = (
        runpy.run_path(str(script), run_name="__main__")["results"],
        SimulationExperiment(**copy.deepcopy(spec)).run("tvb"),
    )
    assert alone.name == run.name
    alone, run = alone.integration, run.integration
    assert alone.units == run.units
    assert set(alone.observations) == set(run.observations)
    for exported, ran in [(alone, run), *((alone.observations[name], run.observations[name]) for name in run.observations)]:
        xr.testing.assert_equal(exported.full, ran.full)
        assert (exported.transient is None) == (ran.transient is None)


def test_the_opening_follows_a_delay_changed_after_the_simulator_is_built():
    """The history is filled when the simulator is configured, over the delays it has then."""
    experiment = SimulationExperiment(**_probe())
    script = {"__name__": "exported"}
    exec(experiment.render_code("tvb"), script)
    connectivity = experiment.network.execute("tvb")
    simulator = script["define_simulation"](connectivity)
    connectivity.speed = connectivity.speed / 2
    simulator.configure()
    assert simulator.initial_conditions.shape[0] == connectivity.horizon
    np.testing.assert_array_equal(simulator.current_state, script["OPENING_STATE"])
