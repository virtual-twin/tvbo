"""A network as a TVB connectivity, and back from TVB's objects and files."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from tvbo.generate.backends.base import edge_needs, refuse_declared_delays, require_edge_attributes
from tvbo.specify import datamodel as tvbo_datamodel
from tvbo.specify.elaboration.connections import connections_delayed, dense_matrix

if TYPE_CHECKING:
    from tvbo.specify.datamodel import Network


def from_tvb_zip(zip_path):
    """Import a TVB connectivity ZIP into a tvbo Network.

    TVB ZIPs contain: ``weights.txt``, ``tract_lengths.txt``, ``centres.txt``.

    Parameters
    ----------
    zip_path : str or Path
        Path to TVB connectivity ZIP file.

    Returns:
    -------
    Network
        Network instance with loaded arrays ready for ``save()``.
    """
    import zipfile

    from tvbo.specify.sources.array_formats import CANONICAL_EDGE_DIMS, read_array

    zip_path = Path(zip_path)
    with zipfile.ZipFile(zip_path, "r") as zf:
        weights = read_array(zf.open("weights.txt"), format="text", dims=CANONICAL_EDGE_DIMS).values
        lengths = read_array(zf.open("tract_lengths.txt"), format="text", dims=CANONICAL_EDGE_DIMS).values
        centres_raw = zf.read("centres.txt").decode()

    labels, coords = [], []
    for line in centres_raw.strip().split("\n"):
        parts = line.split()
        labels.append(parts[0])
        coords.append([float(x) for x in parts[1:4]])
    return _network_from_arrays(weights, lengths, labels, np.asarray(coords, dtype="float64"), label=zip_path.stem)


def from_tvb_h5(h5_path) -> Network:
    """Import a TVB connectivity HDF5 file into a tvbo Network.

    TVB's file holds ``weights``, ``tract_lengths``, ``centres`` and ``region_labels`` datasets and optionally ``cortical``, ``areas``, ``hemispheres`` and ``orientations``; its matrices are receiver-row like tvbo's, so they are declared `CANONICAL_EDGE_DIMS` as read.
    """
    from tvbo.specify.sources.array_formats import CANONICAL_EDGE_DIMS, declare, open_store

    h5_path = Path(h5_path)
    store = open_store(h5_path)
    with store:
        held = set(store.keys())
        missing = sorted({"weights", "tract_lengths", "centres", "region_labels"} - held)
        if missing:
            raise ValueError(f"{h5_path} is not a TVB connectivity file: it holds no {missing} dataset(s).")
        weights = declare(store.read("weights"), CANONICAL_EDGE_DIMS, f"{h5_path}:weights").values
        lengths = declare(store.read("tract_lengths"), CANONICAL_EDGE_DIMS, f"{h5_path}:tract_lengths").values
        centres = np.asarray(store.read("centres"), dtype="float64")
        labels = [v.decode() if isinstance(v, bytes) else str(v) for v in store.read("region_labels")]
        per_node = {name: store.read(field) for name, (field, _) in TVB_NODE_FIELDS.items() if field in held}
    return _network_from_arrays(weights, lengths, labels, centres, label=h5_path.stem, node_parameters=per_node)


def _network_from_arrays(weights, lengths, labels, centres, *, label: str, node_parameters: dict | None = None) -> Network:
    """A region Network from TVB's arrays (`Network.from_matrix`), each node at its centre with any TVB array that holds one entry per node as a node parameter."""
    from tvbo.specify.datamodel import Network

    net = Network.from_matrix(weights, lengths, labels=[str(name) for name in labels], label=label)
    per_node = {name: values for name, values in (node_parameters or {}).items() if len(values) == len(net.nodes)}
    for i, node in enumerate(net.nodes):
        node.position = tvbo_datamodel.Coordinate(x=float(centres[i, 0]), y=float(centres[i, 1]), z=float(centres[i, 2]))
        for name, values in per_node.items():
            node.parameters[name] = tvbo_datamodel.Parameter(name=name, value=np.asarray(values[i], dtype=float).tolist())
    net.descriptor = "SC"
    return net


TVB_NODE_FIELDS = {
    "cortical": ("cortical", bool),
    "area": ("areas", float),
    "hemisphere": ("hemispheres", bool),
    "orientation": ("orientations", float),
}
"""Per node parameter that `from_tvb` stores and `to_tvb` writes back: the TVB ``Connectivity`` field it holds and that field's dtype. ``orientation`` is a node's unit vector, three numbers, where the others are one."""


def from_tvb(connectivity):
    """Import a live TVB Connectivity object into a tvbo Network.

    Lossless conversion — all TVB fields are preserved as tvbo Node parameters and Network-level metadata.

    Parameters
    ----------
    connectivity : tvb.datatypes.connectivity.Connectivity
        A configured TVB Connectivity instance.

    Returns:
    -------
    Network
        Network instance with arrays loaded, ready for ``save()``.
    """
    conn = connectivity
    weights = np.asarray(conn.weights, dtype="float64")
    lengths = np.asarray(conn.tract_lengths, dtype="float64")
    per_node = {
        name: values for name, (field, _) in TVB_NODE_FIELDS.items() if (values := getattr(conn, field, None)) is not None
    }
    net = _network_from_arrays(
        weights,
        lengths,
        list(conn.region_labels),
        np.asarray(conn.centres, dtype="float64"),
        label=getattr(conn, "title", None) or "TVB Connectivity",
        node_parameters=per_node,
    )

    speed = np.asarray(conn.speed).ravel()
    cs_val = float(speed[0]) if len(speed) > 0 else 3.0
    net.parameters["conduction_speed"] = tvbo_datamodel.Parameter(
        name="conduction_speed",
        label="v",
        value=cs_val,
        unit="mm_per_ms",
    )

    return net


def from_tvb_surface(connectivity, surface, region_mapping):
    """Create a multi-level tvbo Network from TVB surface simulation data.

    Produces two linked networks:

    1. **Region-level** (parent): from TVB Connectivity
    2. **Vertex-level** (child): mesh + region_mapping linking vertices to regions via hierarchical ``node_mapping``

    Parameters
    ----------
    connectivity : tvb.datatypes.connectivity.Connectivity
        Configured TVB Connectivity (region-level).
    surface : tvb.datatypes.surfaces.Surface
        TVB CorticalSurface (or any Surface subclass).
    region_mapping : tvb.datatypes.region_mapping.RegionMapping
        TVB RegionMapping mapping vertices to regions.

    Returns:
    -------
    tuple[Network, Network]
        ``(region_network, surface_network)``
    """
    from tvbo.specify.datamodel import Network

    region_net = from_tvb(connectivity)

    vertices = np.asarray(surface.vertices, dtype="float32")
    triangles = np.asarray(surface.triangles, dtype="int32")
    normals = np.asarray(surface.vertex_normals, dtype="float32")
    mapping = np.asarray(region_mapping.array_data, dtype="int32")
    n_vertices = vertices.shape[0]
    n_elements = triangles.shape[0]

    surface_nodes = [
        tvbo_datamodel.Node(
            id=i,
            label=f"vertex_{i}",
            position=tvbo_datamodel.Coordinate(
                x=float(vertices[i, 0]),
                y=float(vertices[i, 1]),
                z=float(vertices[i, 2]),
            ),
        )
        for i in range(n_vertices)
    ]

    surface_net = Network(
        nodes=surface_nodes,
        edges=[],
        number_of_nodes=n_vertices,
    )
    surface_net.label = f"Surface ({n_vertices} vertices, {n_elements} triangles)"
    surface_net.descriptor = "surface"

    mesh = tvbo_datamodel.Mesh(
        label=getattr(surface, "surface_type", "CorticalSurface"),
        element_type="triangle",
        number_of_vertices=n_vertices,
        number_of_elements=n_elements,
    )
    surface_net.mesh = mesh
    surface_net.set_array("mesh/vertices", vertices)
    surface_net.set_array("mesh/elements", triangles)
    surface_net.set_array("mesh/normals", normals)

    surface_net.set_node_mapping(
        mapping,
        parent_network=region_net,
        dataset_path="/mesh/region_mapping",
    )

    return region_net, surface_net


def tvb_node_fields(network, n_regions: int) -> dict[str, np.ndarray]:
    """The per-region fields of the TVB ``Connectivity`` tvbo builds for *network* of *n_regions* regions, by ``Connectivity`` field name.

    ``centres`` are the node positions and ``region_labels`` the node labels, or the atlas's where the nodes do not label every region. The ``cortical`` flags, ``areas``, ``hemispheres`` and ``orientations`` are the node parameters ``cortical``, ``area``, ``hemisphere`` and ``orientation`` (`TVB_NODE_FIELDS`), as `from_tvb` stores them, where every node carries the parameter; otherwise the field is left out for TVB, which leaves `cortical`, `areas` and `orientations` unset and guesses `hemispheres` from the region labels. `to_tvb` builds a run's connectivity from these, and the exported tvb script embeds them.
    """
    # Region labels for THIS connectome come from its own nodes (they align with the weights matrix). Only fall back to the parcellation atlas for networks with no per-node labels; the atlas may lack terminology (-> nii volume lookup that raises for label-only parcellations like Lobar8) or hold the full parcellation (87 DK entities vs an 84-node connectome subset).
    labels = network.node_labels
    if not labels or len(labels) != n_regions:
        labels = list(network.atlas.region_labels)
    vectors = network.node_parameter_vectors
    return {
        "centres": np.asarray(list(network.get_centers().values()), dtype=float),
        "region_labels": np.asarray(labels),
        **{field: vectors[name].astype(dtype) for name, (field, dtype) in TVB_NODE_FIELDS.items() if name in vectors},
    }


def to_tvb(network, time_unit: str | None = None):
    """Export a tvbo Network to a TVB Connectivity object, its per-region fields from `tvb_node_fields`.

    TVB takes its delays as ``tract_lengths / speed`` and no unit, so the tract lengths are scaled onto *time_unit* (`Network.lengths_on_clock`) and that quotient is a delay on the clock the simulator's ``dt`` is in. Where that scaling is not 1 the connectivity holds no lengths in the network's distance unit, and `from_tvb` cannot read the network back from it. TVB has no switch for a coupling declared ``delayed: false``, so a run of one gets a connectivity without tracts.

    Parameters
    ----------
    network : Network
        tvbo Network instance with weights and lengths matrices.
    time_unit : str, optional
        The clock of the run the connectivity is built for. It is ms, TVB's own, when None, so a connectivity exported on its own holds lengths and a speed whose quotient is in ms, which is what `from_tvb` reads back.

    Returns:
    -------
    tvb.datatypes.connectivity.Connectivity
        Configured TVB Connectivity ready for simulation.
    """
    from tvb.datatypes.connectivity import Connectivity

    refuse_declared_delays(network, "tvb")
    require_edge_attributes(network, "tvb", edge_needs(network))
    _weights = dense_matrix(network, "weight")
    if _weights is None:
        raise ValueError(f"{network} carries no weight matrix, so there is no connectome to build a TVB Connectivity from.")
    _lengths = dense_matrix(network, "length") if time_unit is None or connections_delayed(network) else None
    if _lengths is None:
        _lengths = np.zeros_like(_weights)
    cs_param = getattr(network, "conduction_speed", None)
    cs_value = cs_param.value if cs_param and hasattr(cs_param, "value") else 3.0
    _speed = np.asarray([cs_value], dtype=float)

    tvb_conn = Connectivity(
        weights=_weights,
        tract_lengths=network.lengths_on_clock(_lengths, time_unit or "ms"),
        speed=_speed,
        **tvb_node_fields(network, _weights.shape[0]),
    )
    tvb_conn.configure()
    return tvb_conn
