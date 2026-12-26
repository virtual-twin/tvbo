"""Every reader of a ``DataRef`` lays the array out on its own nodes by name unless the reference asks for the stored order.

One rule serves them all (:func:`tvbo.specify.sources.dataref.on_node_order`). Its cases are held here on an array alone, then each reader that has nodes, a network's layers and transform arguments and what an experiment reads, is held to it on an array whose nodes come in another order than its own. A study analysis's arguments, matched to each other, are in ``test_study_analyses.py``.
"""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr
import yaml

from tvbo import Network, SimulationExperiment
from tvbo.specify.sources import dataref
from tvbo.run.analysis.analysis_io import container_path
from tvbo.specify.sources.matrix_io import read_staged
from tvbo.run import lanes

pytestmark = pytest.mark.backend_core

NODES = ["A", "B", "C"]
STORED = ["C", "A", "B"]
"""The order every source here stores its nodes in, another than the reader's `NODES`."""

VALUE = {"A": 1.0, "B": 2.0, "C": 3.0}
BY_NAME = [1.0, 2.0, 3.0]
AS_STORED = [3.0, 1.0, 2.0]

STATED = [
    pytest.param({}, BY_NAME, id="unset"),
    pytest.param({"reconcile": "by_label"}, BY_NAME, id="by_label"),
    pytest.param({"reconcile": "none"}, AS_STORED, id="none"),
]
"""What a reference may state of its nodes, with the per-node values its reader then holds."""


def _vector(labels=STORED, dim="node"):
    """One value per node of *labels*, or three values on an unlabelled axis for ``None``."""
    if labels is None:
        return xr.DataArray(AS_STORED, dims=[dim])
    return xr.DataArray([VALUE.get(label, 0.0) for label in labels], dims=[dim], coords={dim: labels})


def _matrix(values):
    """The asymmetric per-edge matrix ``(i, j) -> 10 i + j`` of the per-node *values*."""
    values = np.asarray(values)
    return 10 * values[:, None] + values[None, :]


# ----------------------------------------------------------------- the rule


def _read(da, mode=None, aliases=None, nodes=NODES):
    return dataref.on_node_order(da, mode, lambda: (nodes, aliases or {}), "the array")


@pytest.mark.parametrize(("stated", "values"), STATED)
def test_an_array_naming_the_readers_nodes_is_laid_out_on_them_unless_it_asks_for_its_stored_order(stated, values):
    np.testing.assert_array_equal(_read(_vector(), stated.get("reconcile")), values)


@pytest.mark.parametrize("mode", [None, "by_label"])
def test_both_axes_and_the_aliases_are_matched_and_further_nodes_left_out(mode):
    named = ["C", "left-A", "D", "B"]
    da = xr.DataArray(_matrix([3.0, 1.0, 9.0, 2.0]), dims=["node_i", "node_j"], coords={"node_i": named, "node_j": named})
    read = _read(da, mode, {"left-A": "A"})
    np.testing.assert_array_equal(read, _matrix(BY_NAME))
    assert list(read["node_i"].values) == list(read["node_j"].values) == NODES


@pytest.mark.parametrize("mode", [None, "by_label", "none"])
@pytest.mark.parametrize(
    "da",
    [_vector(None), _vector(["X", "Y", "Z"]), _vector().assign_coords(node=[2, 0, 1])],
    ids=["unlabelled", "other", "numbers"],
)
def test_an_axis_that_shares_no_name_with_the_readers_nodes_is_read_as_stored(mode, da):
    xr.testing.assert_identical(_read(da, mode), da)


@pytest.mark.parametrize("mode", [None, "by_label"])
@pytest.mark.parametrize(
    ("labels", "reason"),
    [
        (["C", "A", "X"], r"no entry along 'node' is labelled \['B'\]"),
        (["C", "A"], r"no entry along 'node' is labelled \['B'\]"),
        (["C", "A", "B", "B"], r"\['B'\] label more than one entry along 'node'"),
    ],
    ids=["another-name", "a-node-short", "a-name-twice"],
)
def test_an_axis_that_names_only_some_of_the_nodes_or_one_twice_is_refused(mode, labels, reason):
    """Positions would be a guess there, so the refusal names the axis and the way to read it as stored, which is honoured."""
    with pytest.raises(ValueError, match=f"^the array: .*{reason}.*`reconcile: none`"):
        _read(_vector(labels), mode)
    xr.testing.assert_identical(_read(_vector(labels), "none"), _vector(labels))


@pytest.mark.parametrize("mode", [None, "by_label"])
def test_further_nodes_are_left_out_also_where_they_share_a_name(mode):
    np.testing.assert_array_equal(_read(_vector(["C", "Unknown", "A", "B", "Unknown"]), mode), BY_NAME)


@pytest.mark.parametrize("mode", [None, "by_label"])
def test_an_axis_that_already_is_the_readers_stays_though_the_reader_repeats_a_name(mode):
    """A run started from an earlier run of its own network, whose nodes share a name, has nothing to move."""
    nodes = ["A", "A", "B"]
    da = xr.DataArray([1.0, 2.0, 3.0], dims=["node"], coords={"node": nodes})
    xr.testing.assert_identical(_read(da, mode, nodes=nodes), da)


@pytest.mark.parametrize("mode", [None, "by_label"])
def test_a_matrix_labelled_on_one_node_axis_is_refused_only_where_it_would_move(mode):
    """Reordering the rows alone would scramble the matrix; an unlabelled axis that is no node axis, such as the modes of a square eigenbasis, follows its rows."""

    def half(labels, column="node_j"):
        return xr.DataArray(_matrix(AS_STORED), dims=["node_i", column], coords={"node_i": labels})

    with pytest.raises(ValueError, match="node axis 'node_j' carries no labels.*`reconcile: none`"):
        _read(half(STORED), mode)
    xr.testing.assert_identical(_read(half(NODES), mode), half(NODES))
    xr.testing.assert_identical(_read(half(STORED), "none"), half(STORED))
    np.testing.assert_array_equal(_read(half(STORED, "mode"), mode), _matrix(AS_STORED)[[1, 2, 0]])


def test_a_reader_without_nodes_reads_as_stored_and_refuses_only_by_label():
    for mode in (None, "none"):
        xr.testing.assert_identical(dataref.on_node_order(_vector(), mode, None, "the array"), _vector())
        xr.testing.assert_identical(_read(_vector(), mode, nodes=[]), _vector())
    with pytest.raises(ValueError, match="`reconcile: by_label` on the array .* nothing gave it one"):
        dataref.on_node_order(_vector(), "by_label", None, "the array")
    with pytest.raises(ValueError, match="`reconcile: by_label` on the array .* the network has no nodes"):
        _read(_vector(), "by_label", nodes=[])


def test_the_readers_aliases_are_built_only_for_an_array_that_carries_names():
    """An ambiguous crosswalk is an error of the network, and stays out of the way of an array it says nothing about."""

    def ambiguous():
        raise ValueError("ambiguous alias")

    assert dataref.on_node_order(_vector(None), None, ambiguous, "the array").shape == (3,)
    assert dataref.on_node_order(_vector(), "none", ambiguous, "the array").shape == (3,)
    with pytest.raises(ValueError, match="ambiguous alias"):
        dataref.on_node_order(_vector(), None, ambiguous, "the array")


# ----------------------------------------------------------------- a network


@pytest.fixture
def results(tmp_path):
    """The containers every reader here reads: an analysis with a per-node vector, a per-edge matrix, a sweep of the vector and a two-trial recording, and a run with its settled state and tuned estimate, all on the nodes in the order `STORED`."""
    vector = _vector()
    matrix = _matrix(AS_STORED)
    recording = np.stack([vector.values, 2 * vector.values])[:, None, :].repeat(4, axis=1)
    arrays = {
        "vector": vector,
        "matrix": xr.DataArray(matrix, dims=["node_i", "node_j"], coords={"node_i": STORED, "node_j": STORED}),
        "sweep": xr.DataArray([vector.values, 2 * vector.values], dims=["lane", "node"], coords={"node": STORED}),
        "recording": xr.DataArray(recording, dims=["trial", "time", "node"], coords={"node": STORED}),
        "hub": xr.DataArray(["B"], dims=["node"], coords={"node": ["B"]}),
    }
    source = xr.Dataset({f"observation__{name}": da for name, da in arrays.items() if name != "hub"})
    source.to_netcdf(container_path("source", tmp_path), engine="h5netcdf")
    xr.Dataset({"observation__hub": arrays["hub"]}).to_netcdf(container_path("chosen", tmp_path), engine="h5netcdf")
    run = xr.Dataset(
        {
            "observation__x_final": (("point", "node"), np.stack([0 * vector.values, vector.values])),
            "estimate__g": vector,
        },
        coords={"point": [0.5, 1.5], "node": STORED},
    )
    run.to_netcdf(tmp_path / "exp-7_model-Toy_result.h5", engine="h5netcdf")
    return tmp_path


def _ref(output, **stated):
    return {"analysis": "source", "output": output, **stated}


def _network(**declared):
    return Network(nodes=[{"id": i, "label": label} for i, label in enumerate(NODES)], **declared)


@pytest.mark.parametrize(("stated", "values"), STATED)
def test_a_network_lays_its_layers_and_transform_arguments_out_by_name(results, stated, values):
    """The layer and the argument are read apart, so each is held to the rule."""
    layer = _network(edges=[{"label": "weight", "used": _ref("matrix", **stated)}]).bind_references(results_root=results)
    np.testing.assert_array_equal(layer.matrix("weight", format="dense"), _matrix(values))

    ones = {"analysis": "source", "output": "matrix"}
    scaled = {
        "name": "weight",
        "equation": {"rhs": "weight / scale"},
        "arguments": {"scale": {"used": _ref("matrix", **stated)}},
    }
    ratio = _network(edges=[{"label": "weight", "used": ones}], transforms=[scaled]).bind_references(results_root=results)
    np.testing.assert_allclose(ratio.matrix("weight", format="dense"), _matrix(BY_NAME) / _matrix(values))


def test_a_layer_naming_only_some_of_the_networks_nodes_is_refused(results):
    net = Network(
        nodes=[{"id": i, "label": label} for i, label in enumerate(["A", "B", "D"])],
        edges=[{"label": "weight", "used": _ref("matrix")}],
    ).bind_references(results_root=results)
    with pytest.raises(
        ValueError, match=r"analysis 'source', output 'matrix': .* no entry along 'node_i' is labelled \['D'\]"
    ):
        net.matrix("weight")


# ----------------------------------------------------------------- an experiment


def _experiment(tmp_path, **declared):
    """An experiment on the nodes `NODES`, with *declared* merged over its sections."""
    spec = {
        "id": 8,
        "dynamics": {
            "name": "Relaxation",
            "parameters": {"g": {"value": 1.0}},
            "state_variables": {"x": {"equation": {"rhs": "g - x"}, "initial_value": 0.0}},
            "output": ["x"],
        },
        "network": {"nodes": [{"id": i, "label": label} for i, label in enumerate(NODES)]},
        "integration": {"method": "Euler", "duration": 2.0, "step_size": 1.0},
        **declared,
    }
    path = tmp_path / "experiment.yaml"
    path.write_text(yaml.safe_dump(spec, sort_keys=False))
    return SimulationExperiment.from_file(str(path))


def _with_parameter(tmp_path, **parameter):
    dynamics = {
        "name": "Relaxation",
        "parameters": {"g": {"value": 0.0, "shape": "(n_nodes,)", **parameter}},
        "state_variables": {"x": {"equation": {"rhs": "g - x"}, "initial_value": 0.0}},
        "output": ["x"],
    }
    return _experiment(tmp_path, dynamics=dynamics)


@pytest.mark.parametrize(("stated", "values"), STATED)
def test_a_parameter_read_from_another_run_is_laid_out_by_name(results, stated, values):
    experiment = _with_parameter(results, used={"experiment": 7, "output": "estimate__g", **stated})
    np.testing.assert_array_equal(experiment._resolve_from_experiment_params(results)["g"], values)


@pytest.mark.parametrize(("stated", "values"), STATED)
def test_a_builder_argument_is_laid_out_by_name(results, stated, values):
    builder = {"callable": {"name": "scaled", "module": "toy"}, "arguments": {"base": {"used": _ref("vector", **stated)}}}
    experiment = _experiment(results, explorations=[{"name": "scan", "space": [{"parameter": "g", "builder": builder}]}])
    (value,) = experiment._resolve_builder_datarefs(results).values()
    np.testing.assert_array_equal(value, values)


def test_the_points_of_an_exploration_axis_keep_their_order_and_their_nodes_are_laid_out(results):
    """The leading axis holds points, which a zipped axis pairs by position, also where they are named like the nodes or like some of them."""

    def points(output, **stated):
        axis = {"parameter": "g", "values": _ref(output, **stated)}
        return _experiment(results, explorations=[{"name": "scan", "space": [axis]}])._resolve_builder_datarefs(results)["g"]

    np.testing.assert_array_equal(points("vector"), AS_STORED)
    np.testing.assert_array_equal(points("vector", sel={"node": {"value": ["C", "A"]}}), AS_STORED[:2])
    np.testing.assert_array_equal(points("vector", reconcile="by_label"), BY_NAME)
    np.testing.assert_array_equal(points("sweep"), np.outer([1, 2], BY_NAME))
    np.testing.assert_array_equal(points("sweep", reconcile="none"), np.outer([1, 2], AS_STORED))


@pytest.mark.parametrize(("stated", "values"), STATED)
def test_a_pipeline_steps_argument_is_laid_out_by_name(results, monkeypatch, stated, values):
    monkeypatch.setenv("TVBO_CONSTANTS_DIR", str(results / "constants"))
    step = {
        "callable": {"module": "jax.numpy", "name": "multiply"},
        "arguments": {"x1": {"value": "x"}, "x2": {"used": _ref("vector", **stated)}},
    }
    experiment = _experiment(results, observations={"scaled": {"source": ["x"], "pipeline": [step]}})
    with experiment.arguments_bound(results):
        (held,) = experiment.staged_arrays()
        np.testing.assert_array_equal(read_staged(held.path, held.key), values)


@pytest.mark.parametrize("point", ["endpoint", "branch"])
def test_a_warm_start_takes_its_state_by_name(results, point):
    """The settled state a run opens on names no reference and is held to the rule as it stands."""
    start = {"method": "from_experiment", "source_experiment": 7, "source_point": point}
    experiment = _experiment(results, initial_state=start)
    if point == "endpoint":
        np.testing.assert_array_equal(experiment._resolve_from_experiment_seed(results)["x"], BY_NAME)
    else:
        np.testing.assert_array_equal(experiment._resolve_from_experiment_branch(results)["seeds"]["x"][1], BY_NAME)


@pytest.mark.parametrize(("stated", "values"), STATED)
def test_a_stimulus_recording_is_played_by_name_unless_channel_picks_its_columns(results, stated, values):
    """Without `channel` the columns are the nodes; `channel` numbers the columns as the recording stores them, so they stay where they are."""

    def recording(**parameters):
        data = {"data": {"used": _ref("recording", **stated)}, **parameters}
        experiment = _experiment(results, events={"drive": {"event_type": "stimulus", "parameters": data}})
        return experiment._resolve_stimulus_datarefs(results)["drive"]

    np.testing.assert_array_equal(recording()[1, 0], 2 * np.asarray(values))
    if stated.get("reconcile") == "by_label":
        with pytest.raises(ValueError, match="nothing gave it one"):
            recording(channel={"value": [0, 0, 1]})
    else:
        np.testing.assert_array_equal(recording(channel={"value": [0, 0, 1]})[1, 0], 2 * np.asarray(AS_STORED))


@pytest.mark.parametrize("stated", [{}, {"reconcile": "by_label"}, {"reconcile": "none"}], ids=["unset", "by_label", "none"])
def test_a_lane_parameter_is_laid_out_by_name(results, stated):
    parameter = {"shape": "(n_nodes,)", "used": {"iri": str(container_path("source", results)), "output": "sweep", **stated}}
    event = {"event_type": "stimulus", "equation": {"rhs": "gain"}, "parameters": {"gain": parameter}, "target_variable": "x"}
    experiment = _experiment(results, events={"drive": event})
    if stated.get("reconcile") == "none":
        with pytest.raises(ValueError, match="in that order by name unless it declares `reconcile: none`"):
            lanes.lane_parameters(experiment)
    else:
        np.testing.assert_array_equal(lanes.lane_parameters(experiment)[0].values[0], BY_NAME)


def test_the_label_a_selection_reads_from_a_result_is_not_laid_out(results):
    """The label names no node order, though the axis it lies on names one of the nodes; what it selects keeps that axis, so it holds one of the reader's nodes and is refused unless `none` asks for it as stored."""
    chosen = {"node": {"used": {"analysis": "chosen", "output": "hub"}}}
    used = {"experiment": 7, "output": "estimate__g", "sel": chosen}
    experiment = _with_parameter(results, used={**used, "reconcile": "none"}, shape=None)
    assert np.asarray(experiment._resolve_from_experiment_params(results)["g"]).item() == VALUE["B"]
    with pytest.raises(ValueError, match="no entry along 'node' is labelled"):
        _with_parameter(results, used=used, shape=None)._resolve_from_experiment_params(results)


# ----------------------------------------------------------------- a fit target


@pytest.mark.parametrize(("stated", "values"), STATED)
def test_a_subjects_fit_target_is_matched_by_name(tmp_path, stated, values):
    """An observation's own `reconcile` defaults to `by_label`, which also refuses a target sharing no name."""
    folder = tmp_path / "sub-01" / "func"
    folder.mkdir(parents=True)
    fc = _matrix(AS_STORED)
    Network.from_matrix(fc, fc, labels=STORED).save(folder / "sub-01_atlas-Toy_desc-FC_relmat.yaml")
    query = {"atlas": "Toy", "desc": "FC", "suffix": "relmat"}
    experiment = SimulationExperiment(
        network=_network(),
        dataset={"dataset_id": "toy", "bids_root": str(tmp_path), "subjects": [{"subject_id": "01"}]},
        observations={"fc_target": {"source": ["dataset.subject.weight"], "query": query, **stated}},
    )
    target = experiment.resolve_dataset_observations("01")["fc_target"]
    np.testing.assert_array_equal(np.asarray(target), _matrix(values))
    gathered = {} if stated.get("reconcile") == "none" else {"fc_target": [0, 1, 2]}
    assert experiment.dataset_reconcile_indices() == gathered


# ----------------------------------------------------------------- what a dump states


@pytest.mark.parametrize("stated", [{}, {"reconcile": "by_label"}, {"reconcile": "none"}], ids=["unset", "by_label", "none"])
def test_a_dumped_reference_states_only_what_was_declared(tmp_path, stated):
    """A frozen kit's network and experiment are such dumps, so an unset mode stays unset in them and a declared one is kept."""
    declared = _ref("matrix", **stated)
    net = _network(edges=[{"label": "weight", "used": declared}])
    assert yaml.safe_load(net.to_yaml())["edges"][0]["used"] == declared
    assert dataref.reconcile_mode(Network.from_string(net.to_yaml()).edges[0].used) == stated.get("reconcile")

    experiment = _with_parameter(tmp_path, used={"experiment": 7, "output": "estimate__g", **stated})
    used = yaml.safe_load(experiment.to_yaml())["dynamics"]["parameters"]["g"]["used"]
    assert {key: value for key, value in used.items() if key == "reconcile"} == stated
