"""A ``--set`` override that a materialised object has already consumed must take effect.

Resolution latches: a Network builds its connectivity once and caches it, which is what stops it rebuilding on every access. ``--set`` mutates the loaded object AFTER that, so an override of anything the network resolved from — a graph generator's parameters, a parcellation — was reported on the console and then ignored. The run completed, the FC came out bit-identical to the un-overridden one, and nothing anywhere said so.

That is the worst shape a defect can take: a flag that says it did something, a result that looks right, and no way to tell from the output that the run was not the one asked for. So the contract pinned here is that an override invalidates what it feeds.
"""

from __future__ import annotations

import numpy as np
import pytest

from tvbo import SimulationExperiment
from tvbo.run.study.overrides import apply_overrides
from tvbo.specify.datamodel import Network


class _Experiment:
    """The minimum the override walker traverses."""

    def __init__(self, network):
        self.network = network
        self.name = "exp"


def _network(**kw):
    return Network(number_of_nodes=3, nodes=[], **kw)


def test_a_resolved_network_is_invalidated_by_an_override_beneath_it():
    net = _network()
    net._resolved = True
    net.set_array("edges/weight", np.ones((3, 3)))
    apply_overrides(_Experiment(net), [("network.number_of_nodes", 4)])
    assert net._resolved is False and "edges/weight" not in net.arrays


def test_the_override_value_itself_still_lands():
    net = _network()
    net._resolved = True
    apply_overrides(_Experiment(net), [("network.number_of_nodes", 4)])
    assert net.number_of_nodes == 4


def test_produced_matrices_are_dropped_too():
    """`_producers_resolved` latches separately and would survive a bare `_resolved` reset."""
    net = _network()
    net._resolved = True
    object.__setattr__(net, "_producers_resolved", True)
    object.__setattr__(net, "_arrays", {"weight": np.eye(3)})
    apply_overrides(_Experiment(net), [("network.number_of_nodes", 4)])
    assert net._get_arrays() == {}


def test_an_override_nowhere_near_a_network_invalidates_nothing():
    class _Exec:
        def __init__(self):
            self.random_seed = 0

    class _Exp:
        def __init__(self, net):
            self.network, self.execution = net, _Exec()

    net = _network()
    net._resolved = True
    exp = _Exp(net)
    apply_overrides(exp, [("execution.random_seed", 7)])
    assert exp.execution.random_seed == 7
    assert net._resolved is True


def test_the_innermost_materialised_object_wins():
    """Two networks side by side: overriding one must not rebuild the other."""

    class _Exp:
        def __init__(self, a, b):
            self.a, self.b = a, b

    a, b = _network(), _network()
    a._resolved = b._resolved = True
    apply_overrides(_Exp(a, b), [("a.number_of_nodes", 4)])
    assert a._resolved is False and b._resolved is True


def test_invalidate_resolution_is_idempotent():
    net = _network()
    net.invalidate_resolution()
    net.invalidate_resolution()
    assert net._resolved is False and net._get_arrays() == {}


def test_a_graph_generator_parameter_is_reachable_and_invalidates():
    """The path that motivated this: swapping the connectome a builder reads."""
    from tvbo.specify.datamodel import GraphGenerator

    net = _network()
    net.graph_generator = GraphGenerator(  # attached after construction: no builder runs
        name="G",
        type="G",
        builder={"name": "build", "module": "mod"},
        parameters={"connectome": {"name": "connectome", "value": "a.mat"}},
    )
    net._resolved = True
    apply_overrides(_Experiment(net), [("network.graph_generator.parameters.connectome.value", "b.mat")])
    assert net.graph_generator.parameters["connectome"].value == "b.mat"
    assert net._resolved is False


def test_an_override_of_a_generated_size_runs_the_new_size(tmp_path, monkeypatch):
    """The run receives the network rebuilt from the overridden declaration, not the one built at load."""
    import yaml

    from tvbo import SimulationExperiment
    from tvbo.run.study.experiment import run_experiment
    from tvbo.run.study.options import RunOptions

    path = tmp_path / "ring.yaml"
    network = {"graph_generator": {"name": "ring", "type": "Cycle"}, "number_of_nodes": 5}
    path.write_text(yaml.safe_dump({"id": 1, "label": "ring", "network": network}, sort_keys=False))
    experiment = SimulationExperiment.from_file(str(path))
    seen = {}

    def run(experiment, *args, **kwargs):
        seen["nodes"] = len(experiment.network.nodes)
        seen["side"] = np.asarray(experiment.network.matrix("weight", format="dense")).shape

    monkeypatch.setattr("tvbo.run.study.experiment._run_one", run)
    options = RunOptions(overrides=[("network.number_of_nodes", 7)])
    run_experiment(experiment, str(path), tmp_path / "results", options=options)
    assert seen == {"nodes": 7, "side": (7, 7)}


def test_a_key_of_a_keyed_collection_may_hold_dots():
    """An exploration axis is keyed by the path of its parameter, `Model.g`, so splitting an override at every dot never reaches it."""

    class _Domain:
        def __init__(self):
            self.n = 101

    class _Axis:
        def __init__(self):
            self.domain = _Domain()

    class _Exploration:
        def __init__(self):
            self.space = {"Model.g": _Axis(), "execution.random_seed": _Axis()}

    class _Exp:
        def __init__(self):
            self.explorations = {"sweep": _Exploration()}

    exp = _Exp()
    apply_overrides(
        exp,
        [("explorations.sweep.space.Model.g.domain.n", 11), ("explorations.sweep.space.execution.random_seed.domain.n", 2)],
    )
    space = exp.explorations["sweep"].space
    assert (space["Model.g"].domain.n, space["execution.random_seed"].domain.n) == (11, 2)


@pytest.mark.parametrize(
    ("slot", "value"),
    [
        ("pre_expression", {"rhs": "x_j - x_i"}),
        ("pre_expression.rhs", "x_j - x_i"),
        ("post_expression.rhs", "2 * a * gx + b"),
        ("", {"pre_expression": {"rhs": "x_j - x_i"}}),
    ],
)
def test_an_override_inside_a_coupling_keeps_the_rest_of_the_function_its_key_names(slot, value):
    experiment = SimulationExperiment(network={"number_of_nodes": 2, "coupling": {"Linear": {}}})
    assert set(experiment.network.coupling["Linear"].parameters) == {"a", "b"}
    apply_overrides(experiment, [(f"network.coupling.Linear.{slot}".rstrip("."), value)])
    coupling = experiment.elaborate().network.coupling["Linear"]
    assert set(coupling.parameters) == {"a", "b"}
    changed = value["pre_expression"]["rhs"] if slot == "" else getattr(value, "get", lambda _: value)("rhs")
    assert changed in (coupling.pre_expression.rhs, coupling.post_expression.rhs)
    assert "a" in coupling.post_expression.rhs and "x_j" in coupling.pre_expression.rhs


def test_an_override_inside_a_coupling_an_earlier_one_added_keeps_the_function_it_names():
    experiment = SimulationExperiment(network={"number_of_nodes": 2})
    added = [("network.coupling.Linear", {}), ("network.coupling.Linear.pre_expression.rhs", "x_j - x_i")]
    apply_overrides(experiment, added)
    coupling = experiment.elaborate().network.coupling["Linear"]
    assert (coupling.pre_expression.rhs, set(coupling.parameters)) == ("x_j - x_i", {"a", "b"})
