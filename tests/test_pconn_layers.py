"""A network saved with ``binary_format="pconn"`` writes each dense node-by-node layer as a CIFTI-2 parcellated connectivity file (``.pconn.nii``) whose parcels are the nodes' labels, and every other array as a CSV save does; a layer read from such a file is laid out on the network's nodes by label."""

from __future__ import annotations

import numpy as np
import pytest
import yaml
from scipy import sparse

from tvbo import Network
from tvbo.specify.sources import matrix_io

pytest.importorskip("nibabel")

pytestmark = pytest.mark.backend_core

W = np.array([[0.0, 2 / 7, 5 / 7], [2 / 7, 0.0, 9 / 7], [5 / 7, 9 / 7, 0.0]])
L = (10 * W + 1 / 3).astype("float32")
LABELS = ["A", "B", "C"]


def _network(layers: dict, **formats) -> Network:
    """A network on A, B, C that declares and holds *layers*, a layer named in *formats* in that storage format."""
    net = Network(nodes=[{"id": i, "label": k} for i, k in enumerate(LABELS)], edges=[{"label": name} for name in layers])
    for name, matrix in layers.items():
        net.set_matrix(name, matrix)
    for edge in net.edges:
        edge.format = formats.get(edge.label, edge.format)
    return net


def _edges(sidecar) -> dict:
    return {edge["label"]: edge for edge in yaml.safe_load(sidecar.read_text())["edges"]}


def test_dense_layers_are_written_as_pconn_and_read_back_at_their_dtype(tmp_path):
    _network({"weight": W, "length": L}).save(tmp_path / "exp-1_network.yaml", binary_format="pconn")

    edges = _edges(tmp_path / "exp-1_network.yaml")
    assert {name: edge["data_file"] for name, edge in edges.items()} == {
        "weight": "exp-1_meas-weight_network.pconn.nii",
        "length": "exp-1_meas-length_network.pconn.nii",
    }
    back = Network.from_file(str(tmp_path / "exp-1_network.yaml"))
    for name, matrix in (("weight", W), ("length", L)):
        got = np.asarray(back.matrix(name))
        assert got.dtype == matrix.dtype
        np.testing.assert_array_equal(got, matrix)
    assert back._store.info("weight").shape == (3, 3)


def test_a_sparse_layer_stays_a_csv_beside_the_pconn_files(tmp_path):
    net = _network({"weight": W, "sparse": sparse.csr_matrix(np.triu(W))}, sparse="csr")
    net.save(tmp_path / "n.yaml", binary_format="pconn")

    edges = _edges(tmp_path / "n.yaml")
    assert edges["weight"]["data_file"].endswith(".pconn.nii") and edges["sparse"]["data_file"].endswith(".csv")
    back = Network.from_file(str(tmp_path / "n.yaml"))
    np.testing.assert_array_equal(back._store["sparse"].toarray(), np.triu(W))


def test_a_file_that_names_the_nodes_in_another_order_is_read_onto_the_network(tmp_path):
    order = [2, 0, 1]
    matrix_io.write_pconn(tmp_path / "w.pconn.nii", W[np.ix_(order, order)], [LABELS[i] for i in order])

    np.testing.assert_array_equal(matrix_io.read_pconn(tmp_path / "w.pconn.nii", LABELS), W)
    np.testing.assert_array_equal(matrix_io.read_pconn(tmp_path / "w.pconn.nii"), W[np.ix_(order, order)])


def test_a_file_whose_parcels_are_not_the_nodes_is_refused(tmp_path):
    matrix_io.write_pconn(tmp_path / "w.pconn.nii", W, ["A", "B", "X"])

    with pytest.raises(ValueError, match=r"it lacks \['C'\] and has \['X'\] beside them"):
        matrix_io.read_pconn(tmp_path / "w.pconn.nii", LABELS)


def test_a_cifti_file_without_parcels_on_both_axes_is_refused(tmp_path):
    import nibabel
    from nibabel.cifti2.cifti2_axes import ParcelsAxis, ScalarAxis

    parcels = ParcelsAxis(LABELS, [np.zeros((0, 3), dtype=int)] * 3, [{}] * 3, nvertices={})
    nibabel.save(nibabel.Cifti2Image(W, header=(ScalarAxis(list("xyz")), parcels)), str(tmp_path / "w.pconn.nii"))

    with pytest.raises(ValueError, match="is no parcellated connectivity matrix"):
        matrix_io.read_pconn(tmp_path / "w.pconn.nii")


def test_a_layer_at_a_dtype_nifti_does_not_hold_stays_a_csv(tmp_path):
    _network({"weight": W, "half": W.astype("float16")}).save(tmp_path / "n.yaml", binary_format="pconn")

    edges = _edges(tmp_path / "n.yaml")
    assert edges["weight"]["data_file"].endswith(".pconn.nii") and edges["half"]["data_file"].endswith(".csv")


def test_a_pconn_file_answers_its_dtype_where_the_sidecar_states_none(tmp_path):
    _network({"length": L}).save(tmp_path / "n.yaml", binary_format="pconn")
    sidecar = yaml.safe_load((tmp_path / "n.yaml").read_text())
    del sidecar["edges"][0]["dtype"]
    (tmp_path / "n.yaml").write_text(yaml.safe_dump(sidecar))

    assert Network.from_file(str(tmp_path / "n.yaml"))._store.info("length").dtype == np.float32
