"""A network's tract lengths are its ``length`` edge in any spelling, or the edge its ``primary_length`` names, by the rule that ``primary_weight`` sets for the weights (register WT1)."""

from __future__ import annotations

import h5py
import numpy as np
import pytest

from tvbo import Network, SimulationExperiment

W = np.array([[0.0, 2.0, 0.5], [2.0, 0.0, 1.0], [0.5, 1.0, 0.0]])
L = np.array([[0.0, 30.0, 60.0], [30.0, 0.0, 90.0], [60.0, 90.0, 0.0]])
UNDECLARED = ("sc_length", "streamlineLength", "fiber_length")


def _named(length="sc_length", **declared):
    """A three-node network holding its weights as ``sc_weight`` and its lengths as *length*."""
    return Network.from_matrix(sc_weight=W, **{length: L}, primary_weight="sc_weight", **declared)


def test_the_declared_layer_is_the_lengths_under_every_spelling():
    net = _named(primary_length="sc_length")
    for name in ("length", "lengths", "tractLength", "sc_length"):
        np.testing.assert_array_equal(net.matrix(name, format="dense"), L)
        assert net.carries(name)
    np.testing.assert_array_equal(net.matrix("weight", format="dense"), W)


def test_the_delays_are_those_of_a_network_that_calls_the_layer_length():
    plain = Network.from_matrix(W, lengths=L)
    np.testing.assert_array_equal(_named(primary_length="sc_length").calculate_delays(3.0), plain.calculate_delays(3.0))


@pytest.mark.parametrize("name", UNDECLARED)
def test_lengths_under_an_undeclared_name_are_refused(name):
    net = _named(name)
    refusal = rf"holds the edge '{name}' and no 'length', and declares no `primary_length`"
    with pytest.raises(ValueError, match=refusal):
        net.matrix("length")
    with pytest.raises(ValueError, match=refusal):
        net.carries("length")


def test_an_undeclared_name_beside_the_lengths_is_a_layer_of_its_own():
    net = _named()
    net.set_matrix("tractLength", 2 * L)
    np.testing.assert_array_equal(net.matrix("length", format="dense"), 2 * L)
    np.testing.assert_array_equal(net.matrix("sc_length", format="dense"), L)


@pytest.mark.parametrize("target", ["length", "tractLength", "sc_length"])
def test_a_transform_of_the_lengths_applies_under_every_name(target):
    net = _named(primary_length="sc_length")
    net.add_transform(target, "length * 2")
    np.testing.assert_array_equal(net.matrix("length", format="dense"), 2 * L)
    np.testing.assert_array_equal(net.matrix("sc_length", format="dense"), 2 * L)


def test_a_transform_aimed_at_lengths_no_layer_has_is_refused():
    net = Network.from_matrix(W, lengths=L)
    net.add_transform("sc_length", "sc_length * 2")
    with pytest.raises(ValueError, match=r"aimed at 'sc_length', .*Aim it at the lengths with `name: length`"):
        net.matrix("length")


@pytest.mark.parametrize("spelling", ["length", "tractLength"])
def test_setting_and_saving_the_lengths_uses_the_declared_layer(tmp_path, spelling):
    net = _named(primary_length="sc_length")
    net.set_matrix(spelling, 2 * L)
    net.save(tmp_path / "net.yaml")
    with h5py.File(tmp_path / "net.h5") as f:
        assert set(f["edges"]) == {"sc_weight", "sc_length"}
    again = Network.from_file(tmp_path / "net.yaml")
    assert again.primary_length == "sc_length"
    np.testing.assert_array_equal(again.matrix("length", format="dense"), 2 * L)


def test_a_bep017_folder_reads_the_declared_lengths(tmp_path):
    for measure, matrix in (("streamlineCount", W), ("scLength", L)):
        np.savetxt(tmp_path / f"atlas-Probe_meas-{measure}_relmat.dense.tsv", matrix, delimiter="\t")
    declared = {"primary_weight": "streamlineCount", "primary_length": "scLength"}
    for net in (Network.from_bids(tmp_path, **declared), Network(bids_dir=str(tmp_path), **declared)):
        np.testing.assert_array_equal(net.matrix("length", format="dense"), L)
    with pytest.raises(ValueError, match=r"no 'fiberLength', the measure its `primary_length` names"):
        Network.from_bids(tmp_path, primary_weight="streamlineCount", primary_length="fiberLength")


@pytest.mark.parametrize("backend", ["tvboptim", "tvb"])
def test_a_run_integrates_the_declared_lengths(backend):
    def series(network):
        experiment = SimulationExperiment(
            dynamics={"name": "Generic2dOscillator", "iri": "tvbo:Generic2dOscillator"},
            network=network,
            integration={"method": "Euler", "step_size": 0.1, "duration": 60.0},
        )
        result = experiment.run(backend)
        return np.asarray(getattr(result, "integration", result).data)

    delayed = {
        "parameters": {"conduction_speed": {"name": "conduction_speed", "value": 3.0}},
        "coupling": {"Linear": {"name": "Linear", "delayed": True}},
    }
    named = series(_named(primary_length="sc_length", **delayed))
    np.testing.assert_array_equal(named, series(Network.from_matrix(W, lengths=L, **delayed)))
    assert not np.array_equal(named, series(Network.from_matrix(W, lengths=np.zeros_like(L), **delayed)))
