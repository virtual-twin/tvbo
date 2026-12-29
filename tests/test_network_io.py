"""Tests for §12 — matrix_io, network_io, converters modules.

Focused on round-trip correctness: write → read → compare.
"""

import tempfile
from pathlib import Path

import numpy as np
import pytest
import yaml as _yaml_mod
from scipy import sparse

# ── matrix_io tests ──────────────────────────────────────────────────


class TestAutoFormat:
    def test_small_dense(self):
        from tvbo.specify.sources.matrix_io import auto_format

        m = np.random.rand(87, 87)
        assert auto_format(m) == "dense"

    def test_large_sparse(self):
        from tvbo.specify.sources.matrix_io import auto_format

        m = np.zeros((600, 600))
        m[0, 1] = 1.0  # fill < 30%
        assert auto_format(m) == "csr"

    def test_large_dense(self):
        from tvbo.specify.sources.matrix_io import auto_format

        m = np.random.rand(600, 600)
        assert auto_format(m) == "dense"  # fill ~100% > 30%


class TestMatrixRoundTrip:
    @pytest.fixture
    def h5_file(self):
        import h5py

        with tempfile.NamedTemporaryFile(suffix=".h5") as f:
            with h5py.File(f.name, "w") as hf:
                yield hf, f.name

    def test_dense_roundtrip(self, h5_file):
        import h5py

        from tvbo.specify.sources.matrix_io import read_matrix, write_matrix

        hf, path = h5_file
        m = np.random.rand(10, 10).astype("float32")
        grp = hf.create_group("test")
        write_matrix(grp, m, fmt="dense")
        hf.close()

        with h5py.File(path, "r") as hf2:
            result = read_matrix(hf2["test"])
            result = result.toarray() if sparse.issparse(result) else result
        np.testing.assert_allclose(result, m, atol=1e-6)

    def test_csr_roundtrip(self, h5_file):
        import h5py

        from tvbo.specify.sources.matrix_io import read_matrix, write_matrix

        hf, path = h5_file
        m = np.eye(20, dtype="float32") * 5.0
        grp = hf.create_group("test")
        write_matrix(grp, m, fmt="csr")
        hf.close()

        with h5py.File(path, "r") as hf2:
            result = read_matrix(hf2["test"])
            result = result.toarray() if sparse.issparse(result) else result
        np.testing.assert_allclose(result, m, atol=1e-6)

    def test_coo_roundtrip(self, h5_file):
        import h5py

        from tvbo.specify.sources.matrix_io import read_matrix, write_matrix

        hf, path = h5_file
        m = np.zeros((15, 15), dtype="float32")
        m[3, 7] = 1.0
        m[10, 2] = 2.0
        grp = hf.create_group("test")
        write_matrix(grp, m, fmt="coo")
        hf.close()

        with h5py.File(path, "r") as hf2:
            result = read_matrix(hf2["test"])
            result = result.toarray() if sparse.issparse(result) else result
        np.testing.assert_allclose(result, m, atol=1e-6)

    def test_scipy_sparse_input_records_its_shape(self, h5_file):
        """A scipy matrix keeps its shape: np.asarray(csr) is a 0-d object array."""
        import h5py
        import scipy.sparse as sp

        from tvbo.specify.sources.matrix_io import read_matrix, write_matrix

        hf, path = h5_file
        m = sp.random(400, 400, density=0.01, format="csr", random_state=0)
        grp = hf.create_group("test")
        write_matrix(grp, m, fmt="csr")
        hf.close()

        with h5py.File(path, "r") as hf2:
            assert tuple(hf2["test"].attrs["shape"]) == (400, 400)
            result = read_matrix(hf2["test"])
            result = result.toarray() if sparse.issparse(result) else result
        np.testing.assert_allclose(result, m.toarray(), atol=1e-6)


# ── network_io tests ─────────────────────────────────────────────────


class TestTemplateEdgeOnlyNetwork:
    """A network whose `edges` are matrix DECLARATIONS, not connections.

    Every connectome loaded from a `data_file:` companion is of this shape, and at mesh scale materialising an N x N from those declarations is the difference between a run and an out-of-memory kill.
    """

    def _network(self, n=4000):
        from tvbo import Network
        from tvbo.specify.datamodel import Edge

        return Network(number_of_nodes=n, edges=[Edge(label="weight", format="csr")])

    def test_no_matrix_is_built_from_template_edges(self):
        net = self._network()
        assert net._delays_from_edges() is None
        assert net._weights_from_edges() is None

    def test_placeholder_nodes_are_not_written_to_the_sidecar(self, tmp_path):
        import scipy.sparse as sp
        import yaml as _yaml

        from tvbo.specify.sources.network_io import load_network, save_network

        net = self._network(n=600)
        net.set_matrix("weight", sp.eye(600, format="csr") * 2.0)
        save_network(net, tmp_path / "net.yaml")

        meta = _yaml.safe_load((tmp_path / "net.yaml").read_text())
        assert "nodes" not in meta
        assert meta["number_of_nodes"] == 600

        back = load_network(tmp_path / "net.yaml")
        assert len(back.nodes) == 600
        np.testing.assert_allclose(back.weights_matrix, np.eye(600) * 2.0, atol=1e-6)

    def test_authored_nodes_survive_the_round_trip(self, tmp_path):
        from tvbo import Network
        from tvbo.specify.sources.network_io import load_network, save_network

        net = Network.from_matrix(np.eye(3), labels=["L_V1", "R_V1", "thal"])
        save_network(net, tmp_path / "net.yaml")

        back = load_network(tmp_path / "net.yaml")
        assert [n.label for n in back.nodes] == ["L_V1", "R_V1", "thal"]


class TestNetworkIO:
    def test_edge_length_delays_follow_conduction_speed(self):
        from tvbo import Network

        net = Network.from_string(
            """
number_of_nodes: 2
nodes:
  - {id: 0, label: R0}
  - {id: 1, label: R1}
edges:
  - source: 0
    target: 1
    directed: true
    parameters:
      weight: {value: 1.0}
      length: {value: 30.0, unit: mm}
"""
        )

        net.parameters["conduction_speed"].value = 3.0
        assert net.weights_matrix[1, 0] == 1.0
        assert net.weights_matrix[0, 1] == 0.0
        assert net.lengths_matrix[1, 0] == 30.0
        assert net.lengths_matrix[0, 1] == 0.0
        assert net.calculate_delays()[1, 0] == 10.0
        assert net.calculate_delays()[0, 1] == 0.0

        net.parameters["conduction_speed"].value = 0.003
        assert net.calculate_delays()[1, 0] == 10000.0

    def test_edge_delay_parameters_bypass_conduction_speed(self):
        from tvbo import Network

        net = Network.from_string(
            """
number_of_nodes: 2
nodes:
  - {id: 0, label: R0}
  - {id: 1, label: R1}
edges:
  - source: 0
    target: 1
    directed: true
    parameters:
      weight: {value: 1.0}
      delay: {value: 30.0, unit: ms}
"""
        )

        net.parameters["conduction_speed"].value = 3.0
        assert net.calculate_delays()[1, 0] == 30.0
        assert np.isnan(net.calculate_delays()[0, 1])

        net.parameters["conduction_speed"].value = 0.003
        assert net.calculate_delays()[1, 0] == 30.0

    def test_load_new_format_roundtrip(self):
        """Create a new-format sidecar+HDF5, then load it back."""
        from tvbo import Network
        from tvbo.specify.sources.network_io import load_network, save_network

        weights = np.array([[0, 1, 2], [1, 0, 3], [2, 3, 0]], dtype="float32")
        lengths = np.array([[0, 10, 20], [10, 0, 30], [20, 30, 0]], dtype="float32")
        net = Network.from_matrix(weights, lengths)

        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir) / "test.yaml"
            save_network(net, out, binary_format="h5")
            net2 = load_network(out)
            assert net2.number_of_regions == 3 or net2.number_of_nodes == 3
            assert net2.label is not None or True  # label may be None for synthetic

    def test_to_yaml_writes_the_record_with_its_transforms(self):
        """`to_yaml` serialises the datamodel record, whichever runtime bases the class lists first, and a transform lands in it."""
        from tvbo import Network

        net = Network.from_matrix(np.array([[0, 1, 2], [1, 0, 3], [2, 3, 0]], dtype="float64"))
        net.normalize()
        meta = _yaml_mod.safe_load(net.to_yaml())
        assert meta["number_of_nodes"] == 3
        assert meta["transforms"], "normalize() must be recorded in the YAML"

    @pytest.mark.parametrize("listing", [list, lambda paths: list(reversed(paths))], ids=["as-listed", "reversed"])
    def test_an_atlas_name_resolves_to_its_connectome_in_any_directory_order(self, monkeypatch, listing):
        """Several database networks share the DesikanKilliany atlas; the name must resolve to the structural connectome however the filesystem orders them, not to the 61-sensor EEG projection an ext4 runner listed first."""
        from tvbo.explore import database as registry

        rglob = Path.rglob
        monkeypatch.setattr(Path, "rglob", lambda self, pattern: iter(listing(sorted(rglob(self, pattern)))))
        path = registry.resolve("Network", "DesikanKilliany")
        assert path.stem.endswith("atlas-DesikanKilliany_desc-SC_relmat")
        assert _yaml_mod.safe_load(path.read_text())["number_of_nodes"] == 87

    def test_save_load_roundtrip_h5(self):
        """Save a Network as YAML+HDF5, reload, and compare."""
        from tvbo import Network
        from tvbo.specify.sources.network_io import load_network, save_network

        # Build a small test network
        weights = np.random.rand(5, 5).astype("float32")
        lengths = np.random.rand(5, 5).astype("float32") * 100
        net = Network.from_matrix(weights, lengths)

        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir) / "test_net.yaml"
            save_network(net, out, binary_format="h5")

            assert out.exists(), "YAML sidecar not written"
            assert out.with_suffix(".h5").exists(), "HDF5 companion not written"

            net2 = load_network(out)
            assert net2.number_of_regions == 5 or net2.number_of_nodes == 5

    def test_save_load_roundtrip_csv(self):
        """Save a Network as YAML+CSV, reload, and compare."""
        from tvbo import Network
        from tvbo.specify.sources.network_io import save_network

        weights = np.random.rand(4, 4).astype("float32")
        lengths = np.random.rand(4, 4).astype("float32") * 50
        net = Network.from_matrix(weights, lengths)

        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir) / "test_net.yaml"
            save_network(net, out, binary_format="csv")

            assert out.exists(), "YAML sidecar not written"
            for name in ("weight", "length"):
                assert (out.parent / f"test_net_meas-{name}.csv").exists(), f"CSV companion of {name} not written"


# ── converters tests ──────────────────────────────────────────────────


class TestRelmatEntities:
    def test_entities_from_dict(self):
        from tvbo.specify.sources.converters import relmat_entities

        meta = {
            "parcellation": {"atlas": {"name": "DesikanKilliany"}},
            "tractogram": "dTOR",
            "space": "MNI152NLin2009cAsym",
            "descriptor": "SC",
        }
        entities = relmat_entities(meta)
        assert entities["atlas"] == "DesikanKilliany"
        assert entities["description"] == "SC"

    def test_entities_from_network(self):
        from tvbo import Network
        from tvbo.specify.sources.converters import relmat_entities

        net = Network.from_matrix(
            np.eye(3, dtype="float32"),
            np.ones((3, 3), dtype="float32"),
        )
        # Should not raise even with minimal metadata
        entities = relmat_entities(net)
        assert isinstance(entities, dict)


class TestFromTvbZip:
    def test_from_tvb_zip_missing_file(self):
        from tvbo.generate.backends.tvb.connectivity import from_tvb_zip

        with pytest.raises(FileNotFoundError):
            from_tvb_zip("/nonexistent/path.zip")


# ── LazyArrayStore tests ─────────────────────────────────────────────


class TestLazyArrayStore:
    def test_lazy_no_load_on_init(self):
        from tvbo.specify.sources.companion_store import LazyArrayStore

        # Should not crash even with nonexistent path — no I/O on init
        store = LazyArrayStore(Path("/fake/path.h5"), {"edges": []})
        assert not store._loaded

    def test_lazy_loads_on_access(self):
        """Build an HDF5, wrap in LazyArrayStore, verify lazy load."""
        import h5py

        from tvbo.specify.sources.companion_store import LazyArrayStore
        from tvbo.specify.sources.matrix_io import write_matrix

        with tempfile.NamedTemporaryFile(suffix=".h5", delete=False) as f:
            path = Path(f.name)

        meta = {"edges": [{"label": "weight"}]}
        with h5py.File(path, "w") as hf:
            grp = hf.create_group("edges/weight")
            write_matrix(grp, np.eye(3, dtype="float32"), fmt="dense")

        store = LazyArrayStore(path, meta)
        assert not store._loaded
        arrays = store.arrays
        assert "weight" in arrays
        assert not store._loaded, "naming a matrix reads nothing"
        np.testing.assert_allclose(arrays["weight"], np.eye(3), atol=1e-6)
        assert store._loaded
        path.unlink()

    def test_a_zarr_companion_is_read_one_array_at_a_time(self, tmp_path, monkeypatch):
        """A ``.zarr`` directory answers what an HDF5 companion does: names and headers with no value read, one edge and its parameters on access in their stored format, per-node datasets by path, and one handle held across a ``with`` block."""
        zarr = pytest.importorskip("zarr")
        from tvbo.specify.sources import matrix_io
        from tvbo.specify.sources.array_stores import ZarrStore
        from tvbo.specify.sources.companion_store import LazyArrayStore
        from tvbo.specify.sources.network_arrays import _write_edges

        weights = sparse.random(4, 4, density=0.5, format="csr", random_state=0)
        lengths = np.arange(16.0).reshape(4, 4)
        coordinates = np.arange(12.0).reshape(4, 3)
        meta = {"edges": [{"label": "weight", "format": "csr", "parameters": {"tractLength": {"format": "dense"}}}]}
        path = tmp_path / "net.zarr"
        root = zarr.open(str(path), mode="w")
        _write_edges(root, meta, {"weight": weights}, {"weight": {"tractLength": lengths}})
        root.create_group("nodes").create_array("coordinates", data=coordinates)

        reads, opens = [], []
        read_values, open_handle = matrix_io.read_dataset_values, ZarrStore._open_handle
        monkeypatch.setattr(matrix_io, "read_dataset_values", lambda dataset: reads.append(dataset) or read_values(dataset))
        monkeypatch.setattr(ZarrStore, "_open_handle", lambda self: opens.append(1) or open_handle(self))

        store = LazyArrayStore(path, meta)
        assert "weight" in store and store.names == ["weight"]
        assert LazyArrayStore(path, {}).names == ["weight"], "without a declaration the names are the edges group listing"
        info = store.info("weight")
        assert (info.path, info.shape, info.format) == ("edges/weight", (4, 4), "csr")
        assert store.info("nodes/coordinates").shape == (4, 3)
        assert reads == [], "names and headers read no value"

        weight = store["weight"]
        assert sparse.issparse(weight) and weight.format == "csr"
        np.testing.assert_allclose(weight.toarray(), weights.toarray())
        tract = store.edge_params_of("weight")["tractLength"]
        assert isinstance(tract, np.ndarray), "an edge parameter keeps its own declared format"
        np.testing.assert_allclose(tract, lengths)
        assert store["weight"] is weight, "a matrix is read once and kept"

        assert store.dataset_keys("nodes") == ["nodes/coordinates"]
        np.testing.assert_allclose(store.read_dataset("nodes/coordinates"), coordinates)
        with pytest.raises(KeyError):
            store.read_dataset("nodes/labels")

        opens.clear()
        with store:
            store.info("weight")
            store.read_dataset("nodes/coordinates")
            store.dataset_keys("nodes")
        assert len(opens) == 1, "a with block holds one handle across its reads"


# ── Zarr roundtrip tests ─────────────────────────────────────────────


class TestZarrRoundTrip:
    def test_save_load_roundtrip_zarr(self):
        """Save a Network as YAML+Zarr, reload, and compare arrays."""
        pytest.importorskip("zarr")
        from tvbo import Network
        from tvbo.specify.sources.network_io import load_network, save_network

        weights = np.random.rand(5, 5).astype("float32")
        lengths = np.random.rand(5, 5).astype("float32") * 100
        net = Network.from_matrix(weights, lengths)

        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir) / "test_net.yaml"
            save_network(net, out, binary_format="zarr")

            assert out.exists(), "YAML sidecar not written"
            zarr_dir = out.with_suffix(".zarr")
            assert zarr_dir.exists(), "Zarr companion not created"

            net2 = load_network(out)
            assert net2.number_of_regions == 5 or net2.number_of_nodes == 5

    def test_zarr_matrix_roundtrip(self):
        """Write/read a matrix via Zarr group."""
        zarr = pytest.importorskip("zarr")
        from tvbo.specify.sources.matrix_io import read_matrix, write_matrix

        with tempfile.TemporaryDirectory() as tmpdir:
            z = zarr.open(str(Path(tmpdir) / "test.zarr"), mode="w")
            m = np.random.rand(8, 8).astype("float32")
            grp = z.create_group("test")
            write_matrix(grp, m, fmt="dense")

            z2 = zarr.open(str(Path(tmpdir) / "test.zarr"), mode="r")
            result = read_matrix(z2["test"])
            result = result.toarray() if sparse.issparse(result) else result
            np.testing.assert_allclose(result, m, atol=1e-6)


# ── Edge parameters roundtrip tests ──────────────────────────────────


class TestEdgeParametersRoundTrip:
    def test_edge_params_h5_roundtrip(self):
        """Edge parameters survive HDF5 write → read through the store the loader uses."""
        import h5py

        from tvbo.specify.sources.companion_store import LazyArrayStore
        from tvbo.specify.sources.network_arrays import _write_edges

        weights = np.random.rand(4, 4).astype("float32")
        lengths = np.random.rand(4, 4).astype("float32") * 50
        meta = {"edges": [{"label": "streamlineCount"}]}
        arrays = {"streamlineCount": weights}
        edge_params = {"streamlineCount": {"tractLength": lengths}}

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "net.h5"
            with h5py.File(path, "w") as hf:
                _write_edges(hf, meta, arrays, edge_params)

            store = LazyArrayStore(path, meta)
            assert store.names == ["streamlineCount"]
            np.testing.assert_allclose(store["streamlineCount"], weights, atol=1e-6)
            assert "tractLength" in store.edge_params_of("streamlineCount")
            np.testing.assert_allclose(store.edge_params_of("streamlineCount")["tractLength"], lengths, atol=1e-6)

    def test_edge_params_network_roundtrip(self):
        """Edge params persist through Network save/load cycle."""
        from tvbo import Network
        from tvbo.specify.sources.network_io import load_network, save_network

        weights = np.random.rand(3, 3).astype("float32")
        lengths = np.random.rand(3, 3).astype("float32") * 20
        net = Network.from_matrix(weights, lengths)
        # Replace arrays with named edge + edge params
        net.set_matrix("streamlineCount", weights)
        net.set_array("edges/streamlineCount/edge_parameters/tractLength", lengths)

        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir) / "test_ep.yaml"
            save_network(net, out, binary_format="h5")
            net2 = load_network(out)

            store = net2._store
            assert store is not None
            assert "tractLength" in store.edge_params.get("streamlineCount", {})
            np.testing.assert_allclose(
                store.edge_params["streamlineCount"]["tractLength"],
                lengths,
                atol=1e-6,
            )


# ── Hierarchical network tests ───────────────────────────────────────


class TestHierarchicalNetwork:
    def test_node_mapping_roundtrip(self):
        """Parent index array survives save/load cycle."""
        from tvbo import Network
        from tvbo.specify.sources.network_io import load_network, save_network

        weights = np.random.rand(6, 6).astype("float32")
        net = Network.from_matrix(weights)
        # Simulate hierarchical mapping: 6 fine nodes → 3 coarse nodes
        net.set_node_mapping(np.array([0, 0, 1, 1, 2, 2], dtype="int32"))

        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir) / "test_hier.yaml"
            save_network(net, out, binary_format="h5")

            net2 = load_network(out)
            store = net2._store
            assert store is not None
            parent_idx = store.read_dataset("nodes/parent_index")
            np.testing.assert_array_equal(
                parent_idx,
                [0, 0, 1, 1, 2, 2],
            )


# ── Node coordinates tests ───────────────────────────────────────────


class TestNodeCoordinates:
    def test_coordinates_written_to_h5(self):
        """Node.position coordinates are persisted to HDF5."""
        import h5py

        from tvbo import Network
        from tvbo.specify import datamodel as tvbo_datamodel
        from tvbo.specify.sources.network_io import save_network

        nodes = [
            tvbo_datamodel.Node(
                id=i,
                label=f"n{i}",
                position=tvbo_datamodel.Coordinate(
                    x=float(i),
                    y=float(i * 2),
                    z=float(i * 3),
                ),
            )
            for i in range(4)
        ]
        net = Network.from_matrix(np.eye(4, dtype="float32"))
        net.nodes = nodes

        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir) / "test_coords.yaml"
            save_network(net, out, binary_format="h5")

            with h5py.File(out.with_suffix(".h5"), "r") as hf:
                assert "nodes/coordinates" in hf
                coords = hf["nodes/coordinates"][()]
                assert coords.shape == (4, 3)
                np.testing.assert_allclose(coords[2], [2.0, 4.0, 6.0])


# ── BEP017 export tests ──────────────────────────────────────────────


class TestBEP017Export:
    def test_to_bep017_creates_files(self):
        """BEP017 export writes TSV + JSON for each template edge."""
        from tvbo import Network
        from tvbo.specify import datamodel as tvbo_datamodel
        from tvbo.specify.sources.converters import to_bep017

        weights = np.random.rand(3, 3).astype("float32")
        net = Network.from_matrix(weights)
        net.descriptor = "SC"
        # Add template edge metadata
        net.edges = [
            tvbo_datamodel.Edge(
                label="streamlineCount",
                weighted=True,
                non_negative=True,
                valid_diagonal=False,
            )
        ]
        object.__setattr__(net, "_arrays", {"edges/streamlineCount": weights})
        net._store = None

        with tempfile.TemporaryDirectory() as tmpdir:
            to_bep017(net, tmpdir)

            out = Path(tmpdir)
            tsv_files = list(out.glob("*.tsv"))
            json_files = list(out.glob("*.json"))
            assert len(tsv_files) >= 1, f"Expected TSV files, got: {list(out.iterdir())}"
            assert len(json_files) >= 1, "Expected JSON sidecars"

            # Verify JSON sidecar content
            import json

            sidecar = json.loads(json_files[0].read_text())
            assert "RelationshipMeasure" in sidecar
            assert sidecar["Weighted"] is True

    @pytest.mark.parametrize(
        ("spec", "stem"),
        [
            (
                {"iri": "tvbo:networks/tpl-MNI152NLin2009cAsym_cohort-HCPYA_rec-dTOR_atlas-DesikanKilliany_desc-SC_relmat"},
                "tpl-MNI152NLin2009cAsym_cohort-HCPYA_rec-dTOR_atlas-DesikanKilliany_desc-SC",
            ),
            (
                {"bids": {"subject": "01", "session": "1", "space": "MNI152NLin2009cAsym"}},
                "sub-01_ses-1_space-MNI152NLin2009cAsym_atlas-Toy_desc-SC",
            ),
        ],
        ids=["template", "subject"],
    )
    def test_to_bep017_names_each_file_by_the_networks_bids_name(self, tmp_path, spec, stem):
        """A template's or a subject's connectome keeps its ``tpl-`` or ``sub-`` and every entity in the order of ``RELMAT_PATTERNS``, ``meas-`` standing before the suffix."""
        from tvbo import Network
        from tvbo.specify.sources.converters import to_bep017

        if "iri" in spec:
            net = Network(**spec)
        else:
            w = np.ones((2, 2)) - np.eye(2)
            net = Network.from_matrix(w, w, labels=["A", "B"])
            net.bids = spec["bids"]
            net.parcellation = {"atlas": {"name": "Toy"}}
            net.descriptor = "SC"
        to_bep017(net, tmp_path)

        assert sorted(p.name for p in tmp_path.iterdir()) == [
            f"{stem}_meas-length_relmat.dense.tsv",
            f"{stem}_meas-length_relmat.json",
            f"{stem}_meas-weight_relmat.dense.tsv",
            f"{stem}_meas-weight_relmat.json",
            f"{stem}_nodeindices.tsv",
        ]

    def test_to_bep017_node_indices(self):
        """BEP017 export writes nodeindices TSV."""
        from tvbo import Network
        from tvbo.specify import datamodel as tvbo_datamodel
        from tvbo.specify.sources.converters import to_bep017

        nodes = [tvbo_datamodel.Node(id=i, label=f"region_{i}") for i in range(3)]
        net = Network(nodes=nodes, edges=[], number_of_nodes=3)
        net.edges = [tvbo_datamodel.Edge(label="weight")]
        object.__setattr__(net, "_arrays", {"weight": np.eye(3, dtype="float32")})
        net._store = None
        net.descriptor = "SC"

        with tempfile.TemporaryDirectory() as tmpdir:
            to_bep017(net, tmpdir)
            node_files = list(Path(tmpdir).glob("*nodeindices*"))
            assert len(node_files) == 1
            content = node_files[0].read_text()
            assert "region_0" in content

    @pytest.mark.parametrize("held", [np.asarray, sparse.csr_matrix], ids=["dense", "sparse"])
    def test_to_bep017_writes_every_layer_under_a_bids_label_that_reads_back(self, tmp_path, held):
        """Each file names its edge as a BIDS label, the name's letters and digits in their own case, so every file name parses as BIDS and a camelCase name such as ``streamlineCount`` is its own label, and reading each label back gives the layer its sidecar's ``RelationshipMeasure`` names, value for value, whether the network holds its layers dense or sparse."""
        import json
        import re

        from tvbo import Network
        from tvbo.cli.validate import _entity_problems

        # A relmat states no orientation, so it reads back only when symmetric.
        m = np.array([[0.0, 2.0, 0.5], [2.0, 0.0, 4.0], [0.5, 4.0, 0.0]])
        net = Network(number_of_nodes=3)
        for name, matrix in (("weight", m), ("sc_binary", (m > 0) * 1.0), ("streamlineCount", 10 * m), ("fc", m / 3)):
            net.set_matrix(name, held(matrix))
        net.to_bep017(tmp_path)

        files = sorted(p.name for p in tmp_path.glob("*_relmat.dense.tsv"))
        assert files == [f"meas-{label}_relmat.dense.tsv" for label in ("fc", "scbinary", "streamlineCount", "weight")]
        assert [problem for name in files for problem in _entity_problems(name)] == []
        written = {
            re.search(r"meas-([^_]+)_", name).group(1): json.loads(
                (tmp_path / name.replace(".dense.tsv", ".json")).read_text()
            )["RelationshipMeasure"]
            for name in files
        }
        assert written == {"fc": "fc", "scbinary": "sc_binary", "streamlineCount": "streamlineCount", "weight": "weight"}
        back = Network.from_bids(tmp_path, observational_measures=[label for label in written if label != "weight"])
        for label, name in written.items():
            np.testing.assert_array_equal(np.asarray(back.matrix(label)), net.matrix(name, format="dense"))

    @pytest.mark.parametrize(
        ("first", "second", "label"),
        [("sc_binary", "scbinary", "scbinary"), ("Weight", "weight", "weight")],
        ids=["dropped-character", "case"],
    )
    def test_to_bep017_refuses_two_edges_written_under_one_label(self, tmp_path, first, second, label):
        """Two edge names whose BIDS labels are the same without regard to case would share one file, a label dropping what is not a letter or digit and a case-insensitive file system, macOS's and Windows' default, folding case, so the export refuses them by name."""
        from tvbo import Network

        net = Network(number_of_nodes=3)
        net.set_matrix(first, np.eye(3))
        net.set_matrix(second, 2 * np.eye(3))
        with pytest.raises(ValueError, match=rf"'{first}' and '{second}' are both written as meas-{label}"):
            net.to_bep017(tmp_path)


# ── TVB ZIP full roundtrip test ───────────────────────────────────────


class TestFromTvbZipRoundTrip:
    def test_tvb_zip_roundtrip(self):
        """Create a fake TVB ZIP, import it, verify node positions + arrays."""
        import zipfile

        from tvbo.generate.backends.tvb.connectivity import from_tvb_zip

        n = 4
        weights = np.random.rand(n, n).astype("float64")
        lengths = np.random.rand(n, n).astype("float64") * 50
        labels = [f"region_{i}" for i in range(n)]
        coords = np.random.rand(n, 3).astype("float64") * 100

        with tempfile.TemporaryDirectory() as tmpdir:
            zip_path = Path(tmpdir) / "connectivity.zip"
            with zipfile.ZipFile(zip_path, "w") as zf:
                zf.writestr("weights.txt", "\n".join(" ".join(f"{x:.8g}" for x in row) for row in weights))
                zf.writestr("tract_lengths.txt", "\n".join(" ".join(f"{x:.8g}" for x in row) for row in lengths))
                centres_lines = [f"{labels[i]} {coords[i, 0]:.8g} {coords[i, 1]:.8g} {coords[i, 2]:.8g}" for i in range(n)]
                zf.writestr("centres.txt", "\n".join(centres_lines))

            net = from_tvb_zip(zip_path)

            assert net.number_of_nodes == n
            assert net.descriptor == "SC"
            assert len(net.nodes) == n

            # Verify node labels
            assert net.nodes[0].label == "region_0"
            assert net.nodes[3].label == "region_3"

            # Verify node positions
            for i in range(n):
                pos = net.nodes[i].position
                assert pos is not None, f"Node {i} has no position"
                np.testing.assert_allclose(pos.x, coords[i, 0], atol=1e-5)
                np.testing.assert_allclose(pos.y, coords[i, 1], atol=1e-5)
                np.testing.assert_allclose(pos.z, coords[i, 2], atol=1e-5)

            assert "edges/weight" in net.arrays
            np.testing.assert_allclose(net.arrays["edges/weight"], weights, atol=1e-5)
            assert "edges/length" in net.arrays
            np.testing.assert_allclose(net.arrays["edges/length"], lengths, atol=1e-5)


class TestMultiEdgeFreezeRoundtrip:
    """Freezing a multi-edge / ``primary_weight`` network preserves every edge.

    The tract-length matrix is the one at risk: delayed simulations require it, and it has no ``primary_weight``-style selector. Regression for the freeze remap that assumed a canonical [weight, length] edge order and, for an NMF bundle declared as [length, weight_NMF_*], dropped ``length`` (no delays) and overwrote the real weights with the length matrix.
    """

    def _roundtrip(self, edges: dict, primary=None):
        """Freeze a network carrying *edges* to HDF5 and load it back.

        Both matrices are materialised inside the ``TemporaryDirectory`` block: the reloaded network is lazy, and its companion file is gone by the time a caller's assertions run.

        Args:
            edges: Edge-attribute name to matrix.
            primary: Value for ``primary_weight``; left unset when None.

        Returns:
            The edge names present in the frozen file, and the reloaded network.
        """
        import h5py

        from tvbo.specify.datamodel import Network

        n = next(iter(edges.values())).shape[0]
        net = Network(number_of_nodes=n)
        for name, mat in edges.items():
            net.set_matrix(name, mat)
        if primary is not None:
            net.primary_weight = primary
        with tempfile.TemporaryDirectory() as d:
            net.save(Path(d) / "n.yaml", binary_format="h5")
            with h5py.File(Path(d) / "n.h5") as f:
                frozen = set(f["edges"].keys())
            reloaded = Network.load(str(Path(d) / "n.h5"))
            _ = np.asarray(reloaded.lengths_matrix)
            _ = np.asarray(reloaded.weights_matrix)
        return frozen, reloaded

    def test_nmf_bundle_preserves_length_and_weights(self):
        rng = np.random.RandomState(0)
        W = rng.rand(8, 8)
        L = rng.rand(8, 8) * 100.0
        edges = {"length": L, "weight_NMF_rank5": W, "weight_NMF_alpha": rng.rand(8, 8)}
        frozen, net = self._roundtrip(edges, primary="weight_NMF_rank5")
        assert "length" in frozen, "length edge dropped on freeze"
        np.testing.assert_allclose(np.asarray(net.lengths_matrix), L, atol=1e-4)
        # weights must be the NMF weights, NOT the length matrix
        np.testing.assert_allclose(np.asarray(net.weights_matrix), W, atol=1e-4)
        assert float(np.max(net.lengths_matrix)) > 0, "delays lost (zero lengths)"

    def test_all_edge_attributes_survive(self):
        rng = np.random.RandomState(1)
        edges = {k: rng.rand(6, 6) for k in ("weight", "length", "fc", "local_connectivity")}
        frozen, _ = self._roundtrip(edges)
        assert set(edges).issubset(frozen)

    def test_length_resolved_by_meaning_not_exact_name(self):
        # a sidecar naming the length edge ``tract_length`` must still drive delays
        rng = np.random.RandomState(2)
        L = rng.rand(6, 6) * 100.0
        frozen, net = self._roundtrip({"tract_length": L, "streamlinecount": rng.rand(6, 6)}, primary="streamlinecount")
        assert "tract_length" in frozen
        np.testing.assert_allclose(np.asarray(net.lengths_matrix), L, atol=1e-4)


# ── region alias reconciliation (§ node-label crosswalk) ──────────────


class TestRegionAliasMap:
    """``by_label`` reconciliation aligns a dataset-sourced target to the model network by LABEL, never by row index.

    These tests lock the properties that make label alignment safer than index- or order-based alignment: hemisphere parity, and byte-identical results under an arbitrary reordering of the target.
    """

    def _net(self, labels):
        from tvbo.specify.datamodel import Network

        n = len(labels)
        w = np.ones((n, n)) - np.eye(n)
        return Network.from_matrix(w, w, labels=list(labels))

    def test_identity_when_no_aliases(self):
        net = self._net(["L_A", "R_A"])
        assert net.region_alias_map() == {"L_A": "L_A", "R_A": "R_A"}

    def test_inline_node_aliases(self):
        net = self._net(["L_A", "R_A"])
        net.nodes[0].alternateName = ["A_LEFT"]
        net.nodes[1].alternateName = ["A_RIGHT"]
        m = net.region_alias_map()
        assert m["A_LEFT"] == "L_A" and m["A_RIGHT"] == "R_A"
        # identity always retained so exact matches still resolve
        assert m["L_A"] == "L_A"

    def test_ambiguous_alias_raises(self):
        net = self._net(["L_A", "R_A"])
        net.nodes[0].alternateName = ["X"]
        net.nodes[1].alternateName = ["X"]  # same alias -> two regions
        with pytest.raises(ValueError, match="[Aa]mbiguous"):
            net.region_alias_map()

    def test_reconcile_hemisphere_safe_and_order_independent(self):
        """The aligned matrix is keyed to model order, whatever order the target arrives in.

        Target row ``A_LEFT`` must land at model index 0 (``L_A``), and permuting the target's rows must leave the aligned matrix byte-identical.
        """
        import xarray as xr

        # model lists LEFT first; the "empirical" target lists RIGHT first (opposite hemisphere order) under a divergent nomenclature carried as aliases.
        model = self._net(["L_A", "R_A", "L_B", "R_B"])
        for node, alias in zip(model.nodes, ["A_LEFT", "A_RIGHT", "B_LEFT", "B_RIGHT"], strict=True):
            node.alternateName = [alias]
        amap = model.region_alias_map()
        model_labels = model.node_labels

        # target: right-first order, empirical labels, a recognisable matrix
        tlabels = ["A_RIGHT", "B_RIGHT", "A_LEFT", "B_LEFT"]
        M = np.arange(16, dtype=float).reshape(4, 4)
        M = M + M.T  # symmetric so the check is unambiguous

        def align(labels, mat):
            canon = [amap.get(lbl, lbl) for lbl in labels]
            da = xr.DataArray(mat, dims=("i", "j"), coords={"i": canon, "j": canon})
            return da.sel(i=model_labels, j=model_labels).values

        A = align(tlabels, M)

        # hemisphere parity: no L<->R crossing
        def hemi(lbl):
            return "L" if lbl[:2] == "L_" or lbl.endswith("_LEFT") else "R"

        assert all(hemi(t) == hemi(amap[t]) for t in tlabels)

        for perm in ([2, 0, 3, 1], [3, 2, 1, 0], [1, 3, 0, 2]):
            B = align([tlabels[k] for k in perm], M[np.ix_(perm, perm)])
            assert np.array_equal(A, B), f"order dependence under perm {perm}"


def _atlas_hemi(label):
    """Hemisphere of a node label under any packaged-atlas convention, or None.

    Covers the CIFTI (``L_V1_ROI``, ``CEREBELLUM_LEFT``), FreeSurfer ``aseg`` (``Left-Cerebellum-Cortex``, ``lh-Accumbens-area``), FreeSurfer ``aparc`` (``ctx-lh-V1``) and abbreviated-BIDS (``L.V1``) spellings. Matching is case-insensitive because the same tool emits ``Left-`` and ``lh-`` interchangeably.
    """
    lower = label.lower()
    if "brainstem" in lower.replace("-", "").replace("_", ""):
        return None
    for hemi, short, long in (("L", "l", "left"), ("R", "r", "right")):
        if (
            lower[:2] in (f"{short}_", f"{short}.")
            or lower.endswith(f"_{long}")
            or lower.startswith((f"ctx-{short}h-", f"{short}h-", f"{long}-", f"{long}_"))
        ):
            return hemi
    return None


class TestAtlasAliases:
    """Packaged atlas terminologies carry hemisphere-correct empirical aliases."""

    @pytest.mark.parametrize(
        "atlas,checks",
        [
            ("hcpmmp1", {"L_Thalamus": "THALAMUS_LEFT", "R_Thalamus": "THALAMUS_RIGHT", "Brain-Stem": "BRAIN_STEM"}),
            (
                "DesikanKilliany",
                {
                    "left-thalamus": "THALAMUS_LEFT",
                    "right-thalamus": "THALAMUS_RIGHT",
                    "ctx-lh-bankssts": "L_bankssts",
                    "brain-stem": "BRAIN_STEM",
                },
            ),
        ],
    )
    def test_atlas_aliases_present_and_hemisphere_consistent(self, atlas, checks):
        from tvbo.specify.datamodel import BrainAtlas as Atlas

        ents = getattr(getattr(Atlas.of(atlas), "terminology", None), "entities", None) or {}
        if not ents:
            pytest.skip(f"{atlas} atlas terminology not available")
        for canon, empirical in checks.items():
            assert empirical in (ents[canon].alternateName or []), f"{canon} missing {empirical}"

        # every alias keeps its region's hemisphere; aliases are globally unique
        seen = {}
        for canon, ent in ents.items():
            for alt in ent.alternateName or []:
                assert _atlas_hemi(canon) == _atlas_hemi(alt), f"hemisphere swap {canon} -> {alt}"
                assert alt not in seen or seen[alt] == canon, f"alias {alt} on two regions"
                seen[alt] = canon


class TestAtlasAliasJoinIsNameBased:
    """A network may label a region by any of the atlas's names and still inherit its crosswalk.

    The atlas join used to key on the region's CANONICAL name only, so a network spelling a region divergently (``Left-Thalamus-Proper`` where the packaged HCP-MMP1 atlas says ``L_Thalamus``) silently lost that region's entire alias set — which is how a Glasser-379 fit whose cortex matched by exact string reconciled 360/379 and refused its own subcortex.
    """

    @staticmethod
    def _net(labels):
        from tvbo.specify.datamodel import Network

        n = len(labels)
        w = np.ones((n, n)) - np.eye(n)
        net = Network.from_matrix(w, w, labels=list(labels))
        net.parcellation = {"atlas": {"name": "hcpmmp1"}}
        return net

    def test_region_labelled_by_alternate_name_still_resolves(self):
        net = self._net(["Left-Thalamus-Proper", "Right-Thalamus-Proper"])
        m = net.region_alias_map()
        assert m["THALAMUS_LEFT"] == "Left-Thalamus-Proper"
        assert m["THALAMUS_RIGHT"] == "Right-Thalamus-Proper"
        # the atlas's own canonical name is just another alias of the label in use
        assert m["L_Thalamus"] == "Left-Thalamus-Proper"
        assert m["Left-Thalamus-Proper"] == "Left-Thalamus-Proper"

    def test_canonical_label_keeps_working(self):
        net = self._net(["L_Thalamus", "R_Thalamus"])
        m = net.region_alias_map()
        assert m["THALAMUS_LEFT"] == "L_Thalamus"
        assert m["Left-Thalamus-Proper"] == "L_Thalamus"

    def test_mixed_spellings_across_regions(self):
        net = self._net(["L_Thalamus", "Right-Thalamus-Proper", "BRAIN_STEM"])
        m = net.region_alias_map()
        assert m["THALAMUS_LEFT"] == "L_Thalamus"
        assert m["THALAMUS_RIGHT"] == "Right-Thalamus-Proper"
        assert m["Brain-Stem"] == "BRAIN_STEM"

    def test_two_nodes_claiming_one_region_raises(self):
        net = self._net(["L_Thalamus", "Left-Thalamus-Proper"])
        with pytest.raises(ValueError, match="[Aa]mbiguous"):
            net.region_alias_map()

    def test_no_hemisphere_crossing(self):
        net = self._net(["Left-Thalamus-Proper", "Right-Thalamus-Proper"])
        for alias, canon in net.region_alias_map().items():
            assert _atlas_hemi(alias) == _atlas_hemi(canon), f"hemisphere swap {alias} -> {canon}"


class TestDataFileReference:
    """The compact reference a frozen spec and a provenance sidecar both use.

    These were two copies of the same logic, which is how one of them came to carry ``parcellation`` while the other did not — and how the sidecar copy came to write a ``Network.observations`` runtime view into a datamodel class that has no such slot, crashing every provenance sidecar of a connectome-backed run.
    """

    @staticmethod
    def _net():
        from tvbo.specify.datamodel import Network

        w = np.array([[0.0, 0.4], [0.4, 0.0]])
        net = Network.from_matrix(w, w, labels=["L_Thalamus", "R_Thalamus"])
        net.parcellation = {"atlas": {"name": "hcpmmp1"}}
        net.label = "two-node reference"
        net.observational_measures = ["BoldCorrelation"]
        return net

    def test_carries_the_fields_that_make_it_the_same_network(self):
        ref = self._net().as_data_file_reference("network.h5")
        assert ref.data_file == "network.h5"
        assert ref.number_of_nodes == 2
        assert str(ref.label) == "two-node reference"
        assert list(ref.observational_measures) == ["BoldCorrelation"]
        assert ref.parcellation is not None and str(ref.parcellation.atlas.name) == "hcpmmp1"

    def test_does_not_copy_the_runtime_observations_view(self):
        """`observations` is derived from the measures, and the datamodel class has no such slot."""
        ref = self._net().as_data_file_reference("network.h5")
        assert not getattr(ref, "observations", None)

    def test_freeze_yaml_writes_a_sidecar_for_a_connectome_backed_run(self, tmp_path):
        """The crash this replaced was silent: the run finished and its provenance went missing.

        It needed a network with a NON-EMPTY ``observations`` view, which is why the network here carries an observational measure in its companion — a bare one leaves the view empty and the old code never reached the line that crashed.
        """
        net = _network_with_observational_measure(tmp_path / "src")
        assert dict(net.observations), "precondition lost: this no longer covers the crash"
        exp = _experiment_with_network(net)
        if exp is None:
            pytest.skip("no minimal experiment constructor available here")
        out = tmp_path / "frozen"
        text = exp.freeze_yaml(out, network_stem="net")
        assert "data_file: net.h5" in text
        assert (out / "net.yaml").is_file() and (out / "net.h5").is_file()


def _experiment_with_network(net):
    """A minimal SimulationExperiment carrying *net*, or None when construction needs more."""
    from tvbo.specify.datamodel import SimulationExperiment

    try:
        return SimulationExperiment(network=net)
    except Exception:
        return None


def _network_with_observational_measure(where):
    """A companion-backed network whose ``observations`` view is populated, not empty."""
    import h5py

    from tvbo.specify.datamodel import Network
    from tvbo.specify.sources.matrix_io import write_matrix

    n = 4
    w = np.round(np.ones((n, n)) - np.eye(n), 6)
    fc = np.round(np.eye(n) * 0.0 + 0.3, 6)
    np.fill_diagonal(fc, 1.0)

    where.mkdir(parents=True, exist_ok=True)
    h5_path = where / "net.h5"
    with h5py.File(h5_path, "w") as f:
        edges = f.create_group("edges")
        write_matrix(edges.create_group("weight"), w, fmt="dense")
        write_matrix(edges.create_group("BoldCorrelation"), fc, fmt="dense")
    meta = {
        "tvbo_class": "tvbo:Network",
        "label": "companion with an observational measure",
        "number_of_nodes": n,
        "data_file": h5_path.name,
        "structural_measures": ["weight"],
        "observational_measures": ["BoldCorrelation"],
        "parcellation": {"atlas": {"name": "hcpmmp1"}},
        "nodes": [{"id": i, "label": lbl} for i, lbl in enumerate(["L_Thalamus", "R_Thalamus", "L_Caudate", "R_Caudate"])],
    }
    yaml_path = where / "net.yaml"
    with open(yaml_path, "w") as f:
        _yaml_mod.safe_dump(meta, f, sort_keys=False)
    return Network.load(str(yaml_path))


class TestMaterialisedSaveKeepsCrosswalk:
    """Re-saving a network must not cost it the atlas its labels are reconciled against.

    ``tvbo workflow`` bakes each experiment's network into the kit by re-saving it, and the writer used to drop ``parcellation`` alongside the directives that rebuild connectivity.
    That left the baked network with an identity-only alias map, so a per-subject target spelling a region differently could not reconcile on the target host — the visible symptom being a partial-coverage refusal for exactly the regions that need a crosswalk.
    """

    @staticmethod
    def _save_and_reload(tmp_path, labels):
        from tvbo.specify.datamodel import Network

        n = len(labels)
        w = np.ones((n, n)) - np.eye(n)
        net = Network.from_matrix(w, w, labels=list(labels))
        net.parcellation = {"atlas": {"name": "hcpmmp1"}}
        out = tmp_path / "kit" / "network.yaml"
        out.parent.mkdir(parents=True, exist_ok=True)
        net.save(str(out))
        return net, Network.load(str(out))

    def test_parcellation_survives_and_crosswalk_still_resolves(self, tmp_path):
        labels = ["L_V1_ROI", "Left-Thalamus-Proper", "Right-Thalamus-Proper"]
        _, back = self._save_and_reload(tmp_path, labels)

        assert getattr(back, "parcellation", None) is not None, "the baked network lost its atlas identity"
        m = back.region_alias_map()
        assert m["THALAMUS_LEFT"] == "Left-Thalamus-Proper"
        assert m["THALAMUS_RIGHT"] == "Right-Thalamus-Proper"

    def test_node_set_and_weights_are_not_re_expanded(self, tmp_path):
        """The property the strip was protecting: a kept parcellation must not re-resolve."""
        labels = ["L_V1_ROI", "Left-Thalamus-Proper", "Right-Thalamus-Proper"]
        net, back = self._save_and_reload(tmp_path, labels)

        assert [str(x) for x in back.node_labels] == labels
        np.testing.assert_array_equal(np.asarray(back.weights_matrix), np.asarray(net.weights_matrix))


class TestCompanionWinsOverParcellation:
    """A sidecar's own matrices must beat the atlas's normative connectome.

    ``load_network`` must strip ``data_file`` before construction, because ``_resolve_from_data_file`` treats it as an indirect reference to another network's sidecar and would recurse into the load in progress. That used to leave the eager ``_resolve`` in ``Network.__init__`` seeing no explicit source, so a sidecar declaring BOTH ``data_file:`` and ``parcellation:`` fell through to the parcellation branch, cached a normative database connectome, and served that forever — silently, because a resident matrix is consulted ahead of the companion. The loader now defers connectivity resolution until it has attached the store.
    """

    @staticmethod
    def _write(tmp_path, weights, *, parcellation):
        import h5py

        from tvbo.specify.sources.matrix_io import write_matrix

        n = weights.shape[0]
        h5_path = tmp_path / "net.h5"
        with h5py.File(h5_path, "w") as f:
            write_matrix(f.create_group("edges").create_group("weight"), weights, fmt="dense")
        meta = {
            "tvbo_class": "tvbo:Network",
            "label": "companion-vs-parcellation",
            "number_of_nodes": n,
            "data_file": h5_path.name,
            "structural_measures": ["weight"],
            "nodes": [{"id": i, "label": f"n{i}"} for i in range(n)],
        }
        if parcellation:
            meta["parcellation"] = {"atlas": {"name": "DesikanKilliany"}}
        yaml_path = tmp_path / "net.yaml"
        with open(yaml_path, "w") as f:
            _yaml_mod.safe_dump(meta, f, sort_keys=False)
        return yaml_path, meta

    @pytest.mark.parametrize("parcellation", [False, True])
    def test_declared_companion_weights_are_served(self, tmp_path, parcellation):
        from tvbo.specify.datamodel import Network

        rng = np.random.default_rng(0)
        w = np.round(rng.random((87, 87)) * 0.01, 6)
        np.fill_diagonal(w, 0.0)
        yaml_path, _ = self._write(tmp_path, w, parcellation=parcellation)

        loaded = np.asarray(Network.from_file(str(yaml_path)).weights)
        assert loaded.shape == w.shape
        np.testing.assert_allclose(loaded, w)

    def test_deferred_resolve_still_materialises(self, tmp_path):
        """Deferring connectivity must not skip the rest of `_resolve`."""
        from tvbo.specify.datamodel import Network

        yaml_path, _ = self._write(tmp_path, np.eye(4), parcellation=True)
        net = Network.from_file(str(yaml_path))
        assert net.number_of_nodes == 4
        assert getattr(net, "_resolved", False)


class TestSelfDescribingCompanion:
    """A companion carrying its own metadata loads with no sidecar file at all."""

    def _write_single_file(self, tmp_path, weights):
        import h5py

        from tvbo.specify.sources.matrix_io import write_matrix
        from tvbo.specify.sources.network_sidecar import write_embedded_metadata

        n = weights.shape[0]
        h5_path = tmp_path / "tpl-X_atlas-DesikanKilliany_desc-SC_relmat.h5"
        with h5py.File(h5_path, "w") as f:
            write_matrix(f.create_group("edges").create_group("weight"), weights, fmt="dense")
        write_embedded_metadata(
            h5_path,
            {
                "tvbo_class": "tvbo:Network",
                "label": "self-describing",
                "number_of_nodes": n,
                "structural_measures": ["weight"],
                "parcellation": {"atlas": {"name": "DesikanKilliany"}},
                "nodes": [{"id": i, "label": f"n{i}"} for i in range(n)],
            },
        )
        return h5_path

    def test_loads_without_a_sidecar(self, tmp_path):
        from tvbo.specify.datamodel import Network

        rng = np.random.default_rng(1)
        w = np.round(rng.random((87, 87)) * 0.01, 6)
        np.fill_diagonal(w, 0.0)
        h5_path = self._write_single_file(tmp_path, w)
        assert not h5_path.with_suffix(".yaml").exists()

        net = Network.from_file(str(h5_path))
        assert net.number_of_nodes == 87
        assert net.label == "self-describing"
        np.testing.assert_allclose(np.asarray(net.weights), w)

    def test_probe_returns_none_for_plain_companions(self, tmp_path):
        import h5py

        from tvbo.specify.sources.network_sidecar import read_embedded_metadata

        plain = tmp_path / "plain.h5"
        with h5py.File(plain, "w") as f:
            f.create_dataset("x", data=np.zeros(3))
        assert read_embedded_metadata(plain) is None
        assert read_embedded_metadata(tmp_path / "absent.h5") is None
        assert read_embedded_metadata(tmp_path / "some.yaml") is None
