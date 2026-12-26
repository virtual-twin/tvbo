"""An experiment that reads another experiment's result finds it in a dataset in the BEP034 layout as it does among the results a run wrote."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import xarray as xr
import yaml

from tvbo import Network, SimulationExperiment
from tvbo.run import inputs
from tvbo.share import bep034
from tvbo.specify.datamodel import DataRef
from tvbo.specify.sources import dataref
from tvbo.specify.sources.containers import AmbiguousContainerError, locate_exp_container
from tvbo.specify.sources.result_records import (
    network_companion_path,
    result_record,
    run_dynamics,
    sidecar_path,
    source_producers,
)

pytestmark = pytest.mark.backend_core

SOURCE = {
    "id": 7,
    "label": "A fit with two algorithms.",
    "dynamics": {"name": "Relaxation", "state_variables": {"x": {"equation": {"rhs": "1 - x"}}}},
    "algorithms": {"first": {"type": "fic"}, "second": {"type": "fic"}},
}
LEVELS = {"sub-01_ses-pre_": 1.0, "sub-01_ses-post_": 2.0, "sub-02_": 3.0}
CONSUMER = """
id: 8
initial_state: {method: from_experiment, source_experiment: 7}
dynamics:
  name: Relaxation
  state_variables:
    x: {equation: {rhs: "1 - x"}, initial_value: 0.0}
  output: [x]
network:
  nodes: [{id: 0, label: A}, {id: 1, label: B}]
"""


def _results(folder: Path, levels=("",)) -> None:
    """The results of the source experiment as a run leaves them in `folder`, one for each of `levels`: the state each algorithm ended at, the second at the level's own value."""
    folder.mkdir()
    (folder / "dataset_description.json").write_text(json.dumps({"Name": "Native", "BIDSVersion": "1.11.1"}))
    for level in levels:
        end = LEVELS.get(level, 1.0)
        arrays = xr.Dataset(
            {"algorithm__first__x_final": (("node",), [0.0, 0.0]), "algorithm__second__x_final": (("node",), [end, 2 * end])},
            coords={"node": ["A", "B"]},
        )
        arrays.to_netcdf(folder / f"{level}exp-7_model-Relaxation_result.h5", engine="h5netcdf")
        (folder / f"{level}exp-7_model-Relaxation_result.yaml").write_text(yaml.safe_dump(SOURCE))


@pytest.fixture
def consumer(tmp_path):
    (tmp_path / "consumer.yaml").write_text(CONSUMER)
    return SimulationExperiment.from_file(tmp_path / "consumer.yaml")


def test_a_warm_start_reads_the_source_from_the_dataset_as_from_the_run(tmp_path, consumer):
    """The last-declared algorithm is where the source finished, and the dataset states the algorithms in the description of the experiment."""
    native, out = tmp_path / "native", tmp_path / "bids"
    _results(native)
    bep034.export_results(native, out)

    held = locate_exp_container(out, 7)
    assert held == out / "sim-7_result.h5"
    assert source_producers(held) == source_producers(locate_exp_container(native, 7)) == ["second", "first"]
    assert run_dynamics(str(held))["name"] == "Relaxation"
    for root in (native, out):
        np.testing.assert_array_equal(np.asarray(inputs.source_endpoint(consumer, root)["x"]), [1.0, 2.0])


def test_a_reader_takes_the_result_of_its_own_subject_and_session(tmp_path, consumer):
    native, out = tmp_path / "native", tmp_path / "bids"
    _results(native, LEVELS)
    bep034.export_results(native, out)

    for level, end in LEVELS.items():
        subject, _, session = level.rstrip("_").removeprefix("sub-").partition("_ses-")
        held = locate_exp_container(out, 7, subject=subject, session=session or None)
        assert held.name == f"{level}sim-7_result.h5" and held.parent.name == (
            f"ses-{session}" if session else f"sub-{subject}"
        )
        consumer._active_subject, consumer._active_session = subject, session or None
        np.testing.assert_array_equal(np.asarray(inputs.source_endpoint(consumer, out)["x"]), [end, 2 * end])
        read = dataref.resolve_dataref(
            DataRef(experiment=7, output="algorithm__second__x_final"),
            results_root=out,
            subject=subject,
            session=session or None,
        )
        np.testing.assert_array_equal(read.values, [end, 2 * end])
    with pytest.raises(AmbiguousContainerError, match="2 shards for subject '01'"):
        locate_exp_container(out, 7, subject="01")


def test_a_reference_reads_the_network_of_the_run_from_the_dataset(tmp_path):
    """The connectome of a result in the dataset is the network description its recipe names, so a parameter the nodes of that network carry is not answered by the one value the recipe declares."""
    native, out = tmp_path / "native", tmp_path / "bids"
    _results(native)
    held = locate_exp_container(native, 7)
    network = Network.from_matrix(weights=np.array([[0.0, 1.0], [2.0, 0.0]]), labels=["A", "B"])
    for node, value in zip(network.nodes, (0.5, 1.5), strict=True):
        node.parameters = {"a": {"name": "a", "value": value}}
    network.save(network_companion_path(held))
    dynamics = SOURCE["dynamics"] | {"parameters": {"a": {"value": 0.0}, "b": {"value": 4.0}}}
    recipe = SOURCE | {"dynamics": dynamics, "network": {"data_file": "exp-7_model-Relaxation_network.h5"}}
    sidecar_path(held).write_text(yaml.safe_dump(recipe))
    bep034.export_results(native, out)

    for root in (native, out):
        read = {
            output: dataref.resolve_dataref(DataRef(experiment=7, output=output), results_root=root)
            for output in ("network.weight", "network.nodes.a", "dynamics.b")
        }
        np.testing.assert_array_equal(read["network.weight"].values, [[0.0, 1.0], [2.0, 0.0]])
        np.testing.assert_array_equal(read["network.nodes.a"].values, [0.5, 1.5])
        assert float(read["dynamics.b"]) == 4.0
        with pytest.raises(ValueError, match="its values are in `network.nodes.a`"):
            dataref.resolve_dataref(DataRef(experiment=7, output="dynamics.a"), results_root=root)


def test_a_reference_to_an_experiment_of_the_dataset_is_not_listed_as_staying(tmp_path):
    native, out = tmp_path / "native", tmp_path / "bids"
    _results(native)
    parameters = {name: {"used": {"experiment": source, "output": "x"}} for name, source in (("k", 7), ("m", 9))}
    reader = SOURCE | {"id": 8, "dynamics": SOURCE["dynamics"] | {"parameters": parameters}}
    xr.Dataset({"x": (("node",), [0.0, 0.0])}).to_netcdf(native / "exp-8_model-Relaxation_result.h5", engine="h5netcdf")
    (native / "exp-8_model-Relaxation_result.yaml").write_text(yaml.safe_dump(reader))

    export = bep034.export_results(native, out)
    assert export.references == {out / "spec" / "sim-8_experiment.json": ["/dynamics/parameters/m"]}


@pytest.mark.parametrize("in_a_dataset", [False, True])
def test_a_result_with_no_recipe_has_no_record(tmp_path, in_a_dataset):
    """Neither has a `sim-` result outside a dataset, nor one in a dataset that does not describe its experiment."""
    if in_a_dataset:
        (tmp_path / "dataset_description.json").write_text("{}")
    held = tmp_path / "sim-7_result.h5"
    xr.Dataset().to_netcdf(held, engine="h5netcdf")
    assert result_record(held) is None and source_producers(held) == []
    with pytest.raises(ValueError, match="has no recipe"):
        run_dynamics(str(held))
