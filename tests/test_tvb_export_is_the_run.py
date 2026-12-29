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
    script.write_text(experiment.render("tvb"))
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


def _exported(spec):
    """The namespace of the script exported for *spec*."""
    script = {"__name__": "exported"}
    exec(SimulationExperiment(**copy.deepcopy(spec)).render("tvb"), script)
    return script


@pytest.mark.parametrize("configured_before", [False, True], ids=["first-configure", "second-configure"])
def test_the_opening_follows_a_delay_changed_after_the_simulator_is_built(configured_before):
    """Every configure fills the whole history with the opening, over the delays the simulator has then."""
    script = _exported(_probe())
    connectivity = SimulationExperiment(**_probe()).network.execute("tvb")
    simulator = script["define_simulation"](connectivity)
    if configured_before:
        simulator.configure()
    connectivity.speed = connectivity.speed / 2
    simulator.configure()
    np.testing.assert_array_equal(simulator.current_state, script["OPENING_STATE"])
    history = simulator.history.buffer
    assert history.shape[0] == connectivity.horizon
    np.testing.assert_array_equal(history, np.broadcast_to(script["OPENING_STATE"][simulator.model.cvar], history.shape))


def test_model_kwargs_keep_the_node_parameters_they_do_not_name():
    """A caller's `model_kwargs` replace the node parameters they name and no other."""
    script = _exported(_probe(node_parameter=True))
    connectivity = SimulationExperiment(**_probe()).network.execute("tvb")
    kept = script["define_simulation"](connectivity, model_kwargs={"variables_of_interest": ("x",)}).model.k
    np.testing.assert_array_equal(kept, script["NODE_PARAMETERS"]["k"])
    replaced = script["define_simulation"](connectivity, model_kwargs={"k": np.array([0.5])}).model.k
    np.testing.assert_array_equal(replaced, [0.5])


@pytest.mark.parametrize("value", [-0.3, 0.0], ids=["other-value", "model-value"])
def test_a_frozen_script_runs_the_record_s_node_parameters(value):
    """A frozen script handed to `execute` builds the model with the node parameters of the record that runs it, a node set back to the model's value included."""
    spec = _probe(node_parameter=True)
    frozen = SimulationExperiment(**copy.deepcopy(spec)).render("tvb")
    spec["network"]["nodes"][1]["parameters"]["k"]["value"] = value
    k = SimulationExperiment(**spec).execute("tvb", rendered_code=frozen).model.k
    np.testing.assert_array_equal(np.broadcast_to(k.ravel(), 2), [0.0, value])


def test_a_frozen_script_opens_on_the_record_s_state():
    """A run of a frozen script opens on the state the record that runs it declares, not on the one the script was exported with."""
    spec = _probe()
    frozen = SimulationExperiment(**copy.deepcopy(spec)).render("tvb")
    spec["network"]["nodes"][1]["state"]["x"]["value"] = 0.25
    changed = SimulationExperiment(**spec)
    np.testing.assert_array_equal(changed.execute("tvb", rendered_code=frozen).current_state, changed.opening_state())


def test_an_opening_every_node_shares_fits_a_connectome_of_another_size():
    """The script takes the caller's weights and lengths, so an opening the nodes share holds on however many regions they have."""
    spec = copy.deepcopy(DRAWN)
    for variable in spec["dynamics"]["state_variables"].values():
        del variable["distribution"]
        variable["initial_value"] = 0.5
    script = _exported(spec)
    larger = copy.deepcopy(spec)
    larger["network"]["nodes"].append({"id": 4, "label": "r4"})
    larger["network"]["number_of_nodes"] = 5
    simulator = script["define_simulation"](SimulationExperiment(**larger).network.execute("tvb"))
    simulator.configure()
    np.testing.assert_array_equal(simulator.current_state, np.full((2, 5, 1), 0.5))
