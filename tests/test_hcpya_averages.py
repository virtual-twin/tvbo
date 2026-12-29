"""The average connectomes of HCP Young Adult: one network per parcellation with weights, tract lengths and functional connectivity of the same people, and the lobes made from the Desikan-Killiany one."""

from pathlib import Path

import numpy as np
import pytest

from tvbo import Network, SimulationExperiment
from tvbo.explore.database import resolve
from tvbo.explore.database.networks import networks_with

SCRIPTS = Path(__file__).parents[1] / "scripts"
AVERAGES = [f.stem for f in networks_with({"rec": "SIFT2", "desc": "SCFC"})]
REGIONS = {
    "DesikanKilliany": 87,
    "Destrieux": 167,
    "HCPMMP1": 379,
    "Schaefer2018_seg-17Networks_scale-200": 219,
    "Schaefer2018_seg-17Networks_scale-400": 419,
    "Schaefer2018_seg-17Networks_scale-1000": 1017,
    "DesikanKillianyThalamicNuclei": 114,
    "HCPMMP1ThalamicNuclei": 406,
    "Lobar8": 16,
}


def _network(atlas):
    (stem,) = (stem for stem in AVERAGES if f"_atlas-{atlas}_desc" in stem)
    return Network(iri=f"tvbo:networks/{stem}")


def test_there_is_one_average_per_parcellation():
    assert len(AVERAGES) == len(REGIONS)


@pytest.mark.parametrize(("atlas", "regions"), REGIONS.items())
def test_an_average_holds_three_layers_over_named_and_placed_regions(atlas, regions):
    network = _network(atlas)
    assert set(network.matrix_names) == {"weight", "length", "fc"}
    assert len({node.label for node in network.nodes}) == len(network.nodes) == regions
    assert all(node.position is not None for node in network.nodes)
    for layer in ("weight", "length", "fc"):
        matrix = network.matrix(layer, format="dense")
        assert matrix.shape == (regions, regions) and np.isfinite(matrix).all()
        np.testing.assert_allclose(matrix, matrix.T, rtol=1e-6)
    assert (network.matrix("weight", format="dense") >= 0).all()
    assert np.abs(network.matrix("fc", format="dense")).max() <= 1


def test_every_example_that_fits_the_measured_connectivity_finds_it():
    """A curated experiment that takes its target from the average's ``fc`` layer is handed that layer, which the average declares as measured."""
    held = _network("DesikanKilliany").matrix("fc", format="dense")
    fits = [
        f.stem
        for f in sorted(resolve("SimulationExperiment", "RWW_BOLD_FC_Optimization").parent.glob("*.yaml"))
        if "source: [network.edges.fc]" in f.read_text()
    ]
    assert len(fits) >= 4
    for name in fits:
        targets = SimulationExperiment.from_db(name).resolve_network_observations()
        assert targets
        for target in targets.values():
            np.testing.assert_array_equal(target, held)


@pytest.mark.parametrize("atlas", REGIONS)
def test_a_homologue_is_a_region_of_the_other_side_that_names_this_one_back(atlas):
    nodes = {node.label: node for node in _network(atlas).nodes}
    for node in nodes.values():
        if node.homologue:
            other = nodes[node.homologue]
            assert other.homologue == node.label and {node.hemisphere, other.hemisphere} == {"left", "right"}


def test_the_lobes_are_the_desikan_killiany_average_over_lobes(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    from create_lobar8_network import DTOR, over_lobes

    layers, lobes = over_lobes(_network("DesikanKilliany")), _network("Lobar8")
    for name, matrix in layers.items():
        np.testing.assert_allclose(lobes.matrix(name, format="dense"), matrix, rtol=1e-6)
    np.testing.assert_allclose(Network(iri=f"tvbo:networks/{DTOR}").matrix("fc", format="dense"), layers["fc"], rtol=1e-6)


def test_regions_are_joined_by_name_whatever_their_order(monkeypatch):
    """Structure and function of two regions given in opposite orders meet under one name, and a region no atlas of tvbo names is refused."""
    monkeypatch.syspath_prepend(str(SCRIPTS))
    from import_hcpya_averages import SOURCES, average, by_label

    source = SOURCES["DesikanKilliany"]
    regions = [by_label(Network(iri=f"tvbo:networks/{source.regions[0]}"), source.entities["template"])]
    pair = np.array([[0.0, 3.0, 1.0], [3.0, 0.0, 2.0], [1.0, 2.0, 0.0]])
    names, turned = ["L_insula", "R_insula", "THALAMUS_LEFT"], [2, 0, 1]
    structure = Network.from_matrix(pair, lengths=10 * pair, labels=names)
    function = Network.from_matrix(fc=(pair / 10)[np.ix_(turned, turned)], labels=[names[i] for i in turned])
    joined = average(structure, function, source, regions, "DesikanKilliany")
    assert [node.label for node in joined.nodes] == ["ctx-lh-insula", "ctx-rh-insula", "left-thalamus"]
    np.testing.assert_allclose(joined.matrix("fc", format="dense"), pair / 10)
    np.testing.assert_allclose(joined.matrix("length", format="dense"), 10 * pair)
    with pytest.raises(ValueError, match="no region of tvbo's atlas is called 'L_nowhere'"):
        average(Network.from_matrix(pair, labels=["L_nowhere", *names[1:]]), function, source, regions, "DesikanKilliany")


def test_the_average_it_replaces_is_refused_naming_it_and_how_the_data_differ():
    old = "tpl-MNI152NLin2009cAsym_cohort-HCPYA_rec-avgMatrix_atlas-DesikanKilliany_desc-SCFC_relmat"
    with pytest.raises(ValueError, match=r"was archived.*rec-SIFT2_atlas-DesikanKilliany.*1,063 people on 87 regions"):
        resolve("Network", old)
