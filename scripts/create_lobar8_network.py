#!/usr/bin/env python3
"""Create the Lobar8 network, eight lobes per hemisphere, from the average Desikan-Killiany connectome of ``import_hcpya_averages.py``.

Each region joins the lobe that ``create_lobar_network.py`` gives it, and the lobes keep the positions of that script's Lobar network. For each pair of lobes, over every pair of their regions, ``weight`` is the mean weight, ``length`` the mean tract length weighted by the weights and ``fc`` the mean correlation: means and not sums, so that a lobe's number of regions does not set its connectivity. The brainstem joins no lobe. The ``fc`` is also the functional layer of the dTOR Lobar8 network, whose weights and lengths ``rebuild_dtor_networks.py`` counts.

Usage:
    python scripts/create_lobar8_network.py
"""

from __future__ import annotations

import numpy as np
from create_lobar_network import DK_REGION_TO_LOBE, LOBE_ORDER_8
from import_hcpya_averages import EDGES, NETWORKS, PEOPLE, PROVENANCE

from tvbo import Network

DK = "tpl-MNI152NLin2009cAsym_cohort-HCPYA_rec-SIFT2_atlas-DesikanKilliany_desc-SCFC_relmat"
LOBAR = "tpl-MNI152NLin2009cAsym_cohort-HCPYA_rec-dTOR_atlas-Lobar_desc-SC_relmat"
DTOR = "tpl-MNI152NLin2009cAsym_cohort-HCPYA_rec-dTOR_atlas-Lobar8_desc-SCFC_relmat"

DESCRIPTION = (
    f"The average Desikan-Killiany connectome `tvbo:networks/{DK}` of {PEOPLE} people of the HCP Young Adult release on 8 lobes per hemisphere, made by `scripts/create_lobar8_network.py`. "
    "11 cortical regions of a hemisphere join Frontal, 5 Parietal, 9 Temporal, 4 Occipital, 4 Cingulate and the insula Insular; the thalamus, caudate, putamen, pallidum, hippocampus, amygdala, accumbens and ventral diencephalon Subcortical; the cerebellar cortex Cerebellum; the brainstem none. "
    "For each pair of lobes, over every pair of their regions, a region paired with itself included, `weight` is the mean weight, `length` the mean tract length weighted by the weights and `fc` the mean correlation; the Desikan-Killiany diagonal is zero in all three."
)


def lobe_of(region: str) -> str | None:
    """The lobe of the FreeSurfer region *region* (``ctx-lh-insula``, ``left-thalamus``), ``None`` for the brainstem."""
    if region == "brain-stem":
        return None
    if region.startswith("ctx-"):
        _, hemisphere, name = region.split("-", 2)
        return f"{hemisphere.upper()}_{DK_REGION_TO_LOBE[name]}"
    side, name = region.split("-", 1)
    return f"{side[0].upper()}H_{'Cerebellum' if name.startswith('cerebellum') else 'Subcortical'}"


def over_lobes(network: Network) -> dict[str, np.ndarray]:
    """The three layers of the Desikan-Killiany *network* between the lobes of ``LOBE_ORDER_8``."""
    lobes = [lobe_of(node.label) for node in network.nodes]
    member = np.array([[lobe == own for own in lobes] for lobe in LOBE_ORDER_8], dtype=float)
    weight, length, fc = (network.matrix(layer, format="dense").astype(float) for layer in ("weight", "length", "fc"))
    pairs = np.outer(member.sum(axis=1), member.sum(axis=1))
    weights = member @ weight @ member.T
    lengths = np.divide(member @ (weight * length) @ member.T, weights, out=np.zeros_like(weights), where=weights > 0)
    layers = {"weight": weights / pairs, "length": lengths, "fc": member @ fc @ member.T / pairs}
    return {name: matrix.astype(np.float32) for name, matrix in layers.items()}


def main() -> None:
    layers = over_lobes(Network(iri=f"tvbo:networks/{DK}"))
    places = {node.label: node for node in Network(iri=f"tvbo:networks/{LOBAR}").nodes}
    nodes = [places[lobe].model_copy(update={"id": index}) for index, lobe in enumerate(LOBE_ORDER_8)]
    network = Network(nodes=nodes, number_of_nodes=len(nodes))
    for layer, matrix in layers.items():
        network.set_matrix(layer, matrix)
    for edge in network.edges:
        edge.unit, edge.non_negative = EDGES[edge.label]["unit"], EDGES[edge.label]["non_negative"]
    network.label = f"Lobar8 (HCP Young Adult, SC and FC of {PEOPLE} people)"
    network.description = DESCRIPTION
    network.descriptor = "SCFC"
    network.structural_measures, network.observational_measures = ["weight", "length"], ["fc"]
    network.distance_unit, network.time_unit = "mm", "ms"
    network.parcellation = {"atlas": {"name": "Lobar8", "coordinateSpace": "MNI152NLin2009cAsym"}}
    network.bids = {
        "template": "MNI152NLin2009cAsym",
        "cohort": "HCPYA",
        "reconstruction": "SIFT2",
        "atlas": "Lobar8",
        "desc": "SCFC",
        "suffix": "relmat",
    }
    network.provenance = {
        **PROVENANCE,
        "derived_from": f"tvbo:networks/{DK}",
        "generated_by": "tvbo scripts/create_lobar8_network.py",
    }
    lobe_names = list(dict.fromkeys(lobe[3:] for lobe in LOBE_ORDER_8))
    network.set_node_mapping(np.array([lobe_names.index(lobe[3:]) for lobe in LOBE_ORDER_8], dtype=np.int32))
    network.save((NETWORKS / network.bids_filename).with_suffix(".yaml"))

    dtor = Network(iri=f"tvbo:networks/{DTOR}")
    dtor.set_matrix("fc", layers["fc"])
    dtor.save(NETWORKS / f"{DTOR}.yaml")
    print(f"Saved Lobar8 and the functional layer of {DTOR}")


if __name__ == "__main__":
    main()
