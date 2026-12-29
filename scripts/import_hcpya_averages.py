#!/usr/bin/env python3
"""Import the average connectomes of 1,063 people of the HCP Young Adult release, one network per parcellation with weights, tract lengths and functional connectivity.

The averages are group products of hcpython (https://git.bihealth.org/martinl/hcpython), read from its ``structural_connectomes/group`` and ``functional_connectomes/group``; both averages of a parcellation run over the same people. This script averages nothing: it joins the two by region name, names every region as tvbo's atlas does and places it at that atlas's centre, and writes the ``rec-SIFT2`` networks in ``tvbo/explore/database/networks/``. A region of the average that tvbo's atlas does not name is an error.

Usage:
    python scripts/import_hcpya_averages.py /Volumes/bronkodata/hcp/derivatives/hcp_ya [--only DesikanKilliany ...]
"""

from __future__ import annotations

import argparse
import copy
import re
from functools import cache
from pathlib import Path
from typing import NamedTuple

import nibabel as nib
import numpy as np
from templateflow import api

from tvbo import Network, database_path
from tvbo.specify import datamodel

NETWORKS = database_path / "networks"
PEOPLE = 1063


class Source(NamedTuple):
    """One parcellation: hcpython's name of it, the curated networks that name and place its regions, the first giving the template, and the BIDS entities of the network written."""

    hcpython: str
    regions: tuple[str, ...]
    entities: dict[str, str]


DK = "tpl-MNI152NLin2009cAsym_cohort-HCPYA_rec-dTOR_atlas-DesikanKilliany_desc-SC_relmat"
DESTRIEUX = "tpl-MNI152NLin2009cAsym_cohort-HCPYA_rec-dTOR_atlas-Destrieux_desc-SC_relmat"
MMP = "tpl-MNI152NLin2009bAsym_cohort-HCPYA_rec-dTOR_atlas-HCPMMP1_desc-SC_relmat"
SCHAEFER = "tpl-MNI152NLin6Asym_cohort-HCPYA_rec-dTOR_atlas-Schaefer2018_seg-17Networks_scale-{}_desc-SC_relmat"

SOURCES = {
    "DesikanKilliany": Source("aparcaseg", (DK,), {"template": "MNI152NLin2009cAsym", "atlas": "DesikanKilliany"}),
    "Destrieux": Source("aparcA2009saseg", (DESTRIEUX,), {"template": "MNI152NLin2009cAsym", "atlas": "Destrieux"}),
    "HCPMMP1": Source("HCPMMP1", (MMP,), {"template": "MNI152NLin2009bAsym", "atlas": "HCPMMP1"}),
    **{
        f"Schaefer{scale}": Source(
            f"Schaefer{scale}",
            (SCHAEFER.format(scale), DK),
            {"template": "MNI152NLin6Asym", "atlas": "Schaefer2018", "segmentation": "17Networks", "scale": str(scale)},
        )
        for scale in (200, 400, 1000)
    },
    "DesikanKillianyThalamicNuclei": Source(
        "DKThalamicNuclei", (DK,), {"template": "MNI152NLin2009bAsym", "atlas": "DesikanKillianyThalamicNuclei"}
    ),
    "HCPMMP1ThalamicNuclei": Source(
        "HCPMMP1ThalamicNuclei", (MMP,), {"template": "MNI152NLin2009bAsym", "atlas": "HCPMMP1ThalamicNuclei"}
    ),
}

SUBCORTEX = {
    "CEREBELLUM": ("cerebellum-cortex", "Cerebellum"),
    "THALAMUS": ("thalamus", "Thalamus"),
    "CAUDATE": ("caudate", "Caudate"),
    "PUTAMEN": ("putamen", "Putamen"),
    "PALLIDUM": ("pallidum", "Pallidum"),
    "HIPPOCAMPUS": ("hippocampus", "Hippocampus"),
    "AMYGDALA": ("amygdala", "Amygdala"),
    "ACCUMBENS": ("accumbens-area", "Accumbens"),
    "DIENCEPHALON_VENTRAL": ("ventraldc", "VentralDC"),
}
"""The CIFTI names of the subcortical structures and what tvbo's FreeSurfer atlases and its HCP-MMP1 call them."""

FREESURFER = {
    "left-cerebellum-cortex": 8,
    "left-thalamus": 10,
    "left-caudate": 11,
    "left-putamen": 12,
    "left-pallidum": 13,
    "brain-stem": 16,
    "left-hippocampus": 17,
    "left-amygdala": 18,
    "left-accumbens-area": 26,
    "left-ventraldc": 28,
    "right-cerebellum-cortex": 47,
    "right-thalamus": 49,
    "right-caudate": 50,
    "right-putamen": 51,
    "right-pallidum": 52,
    "right-hippocampus": 53,
    "right-amygdala": 54,
    "right-accumbens-area": 58,
    "right-ventraldc": 60,
}
"""The subcortical regions in tvbo's FreeSurfer atlases and their codes in FreeSurfer's colour table, which TemplateFlow's HCP segmentation uses."""

EDGES = {
    "weight": {
        "unit": "dimensionless",
        "description": f"Sum of the SIFT2 weights of the streamlines between two regions, averaged over the {PEOPLE} people, one without a streamline between them counting as zero and one without one of the regions left out",
        "non_negative": True,
    },
    "length": {
        "unit": "mm",
        "description": "Mean streamline length weighted by the SIFT2 weights, averaged over the people with a streamline between the two regions",
        "non_negative": True,
    },
    "fc": {
        "unit": "dimensionless",
        "description": f"Pearson correlation of the resting-state BOLD signals of two regions, the Fisher-z mean over the {PEOPLE} people, one without one of the regions left out; the diagonal is zero",
        "non_negative": False,
    },
}

PROVENANCE = {
    "derived_from": "https://www.humanconnectome.org/study/hcp-young-adult",
    "references": [
        "https://doi.org/10.1016/j.neuroimage.2013.05.041",
        "https://doi.org/10.1016/j.neuroimage.2015.06.092",
        "https://git.bihealth.org/martinl/hcpython",
    ],
    "how_to_acknowledge": [
        "Data were provided [in part] by the Human Connectome Project, WU-Minn Consortium (Principal Investigators: David Van Essen and Kamil Ugurbil; 1U54MH091657) funded by the 16 NIH Institutes and Centers that support the NIH Blueprint for Neuroscience Research; and by the McDonnell Center for Systems Neuroscience at Washington University."
    ],
    "generated_by": "tvbo scripts/import_hcpya_averages.py",
}
"""Where every network comes from: the HCP Young Adult data (Van Essen et al. 2013), tracked and weighted with MRtrix3's SIFT2 (Smith et al. 2015) and averaged by hcpython, with the acknowledgement HCP data asks for. The networks with thalamic nuclei also name the atlas those come from (Iglesias et al. 2018)."""


def spellings(label: str) -> tuple[str, ...]:
    """The names tvbo's atlases may give the region hcpython calls *label*, its own among them."""
    if label == "BRAIN_STEM":
        return ("brain-stem", "Brain-Stem")
    if structure := re.fullmatch(r"([A-Z_]+)_(LEFT|RIGHT)", label):
        name, side = structure.groups()
        freesurfer, mmp = SUBCORTEX[name]
        return (f"{side.lower()}-{freesurfer}", f"{side[0]}_{mmp}")
    if cortex := re.fullmatch(r"([LR])_(.+?)(_ROI)?", label):
        side, name = cortex[1].lower(), cortex[2]
        return (f"{cortex[1]}_{name}", f"ctx-{side}h-{name}", f"ctx_{side}h_{name}".lower())
    return (label,)


def place(source_nodes, regions, space: str) -> list:
    """The nodes of an average, each the node of the first of the networks *regions* that names it, numbered in the average's order.

    A region placed in another template keeps its name and takes the centre `centres` gives it in *space*. A region none of the networks names must carry a position in *space* itself, as the thalamic nuclei do; its side is the word its name starts with. A homologue the average does not hold is left out.
    """
    nodes = []
    for index, source in enumerate(source_nodes):
        found = next(((net, net[name]) for net in regions for name in spellings(source.label) if name in net), None)
        if found is not None:
            node = copy.deepcopy(found[1])
            if node.position.coordinateSpace != space:
                node.position = datamodel.Coordinate(
                    **dict(zip("xyz", centres(space)[node.label], strict=True)), coordinateSpace=space
                )
        elif source.position is not None and str(source.position.coordinateSpace) == space:
            side, name = source.label.split("-", 1)
            node = datamodel.Node(label=source.label, position=source.position, hemisphere=side.lower())
            node.homologue = f"{'Right' if side == 'Left' else 'Left'}-{name}"
        else:
            raise ValueError(f"no region of tvbo's atlas is called {source.label!r} ({', '.join(spellings(source.label))})")
        node.id = index
        nodes.append(node)
    held = {node.label for node in nodes}
    if len(held) != len(nodes):
        raise ValueError("two regions of the average took one name of tvbo's atlas")
    for node in nodes:
        if node.homologue not in held:
            node.homologue = None
    return nodes


@cache
def centres(space: str) -> dict[str, list[float]]:
    """The centre of mass of every subcortical region in *space*, from the HCP's own segmentation in TemplateFlow, on whose voxels the functional averages were computed."""
    image = nib.load(api.get(space, resolution=2, atlas="HCP", suffix="dseg", extension=".nii.gz"))
    codes = np.asarray(image.dataobj)
    return {
        name: np.round(nib.affines.apply_affine(image.affine, np.argwhere(codes == code).mean(axis=0)), 4).tolist()
        for name, code in FREESURFER.items()
    }


def by_label(network: Network, space: str) -> dict:
    """The nodes of *network* by label, each position stating the space the network's atlas is in; MNI152NLin2009b and MNI152NLin2009c are one space sampled at two resolutions, so a position in either stands in *space* when *space* is one of them."""
    stated = str(network.parcellation.atlas.coordinateSpace)
    space = space if {stated, space} <= {"MNI152NLin2009bAsym", "MNI152NLin2009cAsym"} else stated
    for node in network.nodes:
        node.position.coordinateSpace = space
    return {node.label: node for node in network.nodes}


def aligned(network: Network, layer: str, labels: list[str]) -> np.ndarray:
    """The matrix *layer* of *network* with its rows and columns in the order of *labels*, at single precision."""
    order = [node.label for node in network.nodes]
    if set(order) != set(labels):
        raise ValueError(f"{network.label}: its regions are not those of the structural average")
    at = [order.index(label) for label in labels]
    return network.matrix(layer, format="dense")[np.ix_(at, at)].astype(np.float32)


def functional_networks(network: Network, parcels: Network) -> None:
    """Give each parcel of *network* the functional network *parcels* names for it, and every region outside the cortex the entry ``Subcortical``."""
    names = [*parcels.array("nodes/functional_network_labels"), b"Subcortical"]
    of = dict(zip(parcels.node_labels, parcels.array("nodes/parent_index").astype(int), strict=True))
    network.set_array("nodes/functional_network_labels", np.array(names))
    network.set_array("nodes/parent_index", np.array([of.get(node.label, len(names) - 1) for node in network.nodes]))
    labels = copy.deepcopy(parcels.parameters["functional_network_labels"])
    labels.description = f"{labels.description} Regions outside the cortex have the entry Subcortical."
    network.parameters = {**network.parameters, "functional_network_labels": labels}
    network.node_template = parcels.node_template


def average(structure: Network, function: Network, source: Source, regions: list[dict], title: str) -> Network:
    """The network of one parcellation from its *structure* and *function* averages."""
    labels = [node.label for node in structure.nodes]
    space = source.entities["template"]
    nodes = place(structure.nodes, regions, space)
    network = Network(nodes=nodes, number_of_nodes=len(nodes))
    for layer, origin in (("weight", structure), ("length", structure), ("fc", function)):
        network.set_matrix(layer, aligned(origin, layer, labels))
    for edge in network.edges:
        for slot, value in EDGES[edge.label].items():
            setattr(edge, slot, value)
    network.label = f"{title} (HCP Young Adult, SC and FC of {PEOPLE} people)"
    network.description = (
        f"Average connectome of {PEOPLE} people of the HCP Young Adult release on {len(nodes)} regions: SIFT2 streamline weights (`weight`) and mean tract lengths (`length`) from diffusion MRI, and resting-state functional connectivity (`fc`), every layer over the same people. "
        f"The averages are hcpython's, stored here at single precision; the regions are named and placed as in {', '.join(f'`tvbo:networks/{name}`' for name in source.regions)}. "
        + ("The thalamic nuclei keep the names and positions of hcpython's atlas. " if "ThalamicNuclei" in title else "")
        + ("The average holds 998 of the 1,000 cortical parcels. " if title == "Schaefer1000" else "")
        + (
            "The subcortical regions are placed at their centres in the HCP segmentation of TemplateFlow. "
            if title.startswith("Schaefer")
            else ""
        )
        + f"Functional average: {' '.join(str(function.description).split())}"
    )
    network.descriptor = "SCFC"
    network.structural_measures, network.observational_measures = ["weight", "length"], ["fc"]
    network.distance_unit, network.time_unit = "mm", "ms"
    thalamic = ["https://doi.org/10.1016/j.neuroimage.2018.08.012"] if "ThalamicNuclei" in title else []
    network.provenance = {**PROVENANCE, "references": [*PROVENANCE["references"], *thalamic]}
    network.bids = {**source.entities, "cohort": "HCPYA", "reconstruction": "SIFT2", "desc": "SCFC", "suffix": "relmat"}
    network.parcellation = {"atlas": {"name": source.entities["atlas"], "coordinateSpace": space}}
    return network


def read(folder: Path, atlas: str, desc: str) -> Network:
    """Hcpython's group average of *atlas* over the 1,063 people."""
    (path,) = folder.glob(f"tpl-*_cohort-HCPYA_atlas-{atlas}_n-{PEOPLE}_desc-{desc}_relmat.yaml")
    return Network.from_file(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("derivatives", type=Path, help="hcpython's HCP Young Adult derivatives")
    parser.add_argument("--only", nargs="+", choices=SOURCES, default=list(SOURCES))
    args = parser.parse_args()
    for title in args.only:
        source = SOURCES[title]
        network = average(
            read(args.derivatives / "structural_connectomes/group", source.hcpython, "SCgroupavg"),
            read(args.derivatives / "functional_connectomes/group", source.hcpython, "FCgroupavg"),
            source,
            [by_label(Network(iri=f"tvbo:networks/{name}"), source.entities["template"]) for name in source.regions],
            title,
        )
        if source.entities["atlas"] == "Schaefer2018":
            functional_networks(network, Network(iri=f"tvbo:networks/{source.regions[0]}"))
        path = (NETWORKS / network.bids_filename).with_suffix(".yaml")
        network.save(path)
        print(f"{path.name}: {len(network.nodes)} regions")


if __name__ == "__main__":
    main()
