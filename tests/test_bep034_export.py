"""Finished results written as a BIDS dataset in the layout the revised BEP034 proposes (`tvbo.share.bep034`), and an experiment read back from one."""

from __future__ import annotations

import copy
import importlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import xarray as xr
import yaml
from typer.testing import CliRunner

from tvbo import Network, SimulationExperiment
from tvbo.cli import app
from tvbo.explore.database import DATABASE_ROOT
from tvbo.share import bep034
from tvbo.specify.datamodel import Dataset
from tvbo.specify.datamodel.pydantic import version as schema_version
from tvbo.specify.sources import bids

pytestmark = pytest.mark.backend_core

RECORD = {
    "id": 7,
    "label": "Hopf at two conduction speeds.",
    "dynamics": {
        "name": "Hopf",
        "parameters": {"a": {"value": -0.02, "unit": "per_ms", "description": "Bifurcation parameter."}},
    },
    "network": {"parameters": {"conduction_speed": {"value": 3.0, "unit": "mm_per_ms", "description": "Conduction speed."}}},
    "observations": {"bold": {"description": "Simulated BOLD signal."}},
}


def _native(folder: Path, stem: str, record: dict, network: bool = False, arrays: xr.Dataset | None = None) -> None:
    """One result as a run leaves it in `folder`: the container, holding `arrays` when given, its frozen recipe, and a connectome companion with its sidecar when `network` is set."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "dataset_description.json").write_text(
        json.dumps({"Name": "Native", "BIDSVersion": "1.11.1", "DatasetType": "derivative"})
    )
    if arrays is None:
        arrays = xr.Dataset(
            {
                "bold": (("network.conduction_speed", "time"), np.zeros((2, 3))),
                "results": (("a",), np.zeros(2), {"units": "Hz", "description": "Peak frequency."}),
            },
            coords={"network.conduction_speed": [1.0, 2.0], "a": [0.0, 0.1]},
        )
    arrays.to_netcdf(folder / f"{stem}_result.h5", engine="h5netcdf")
    record = copy.deepcopy(record)
    if network:
        companion = f"{stem}_network.h5"
        (folder / companion).write_bytes(b"connectome")
        (folder / companion).with_suffix(".yaml").write_text(yaml.safe_dump({"label": "DK", "data_file": companion}))
        record["network"]["data_file"] = companion
    (folder / f"{stem}_result.yaml").write_text(yaml.safe_dump(record))


def _sidecar(tmp_path: Path, record: dict, arrays: xr.Dataset) -> dict:
    """What the export states about each of `arrays`, the result of the experiment `record`."""
    _native(tmp_path / "native", "exp-7_model-Hopf", record, arrays=arrays)
    bep034.export_results(tmp_path / "native", tmp_path / "bids")
    sidecar = json.loads((tmp_path / "bids" / "sim-7_result.json").read_text())
    return {name: entry for name, entry in sidecar.items() if name != "Description"}


def _frozen(tmp_path: Path) -> tuple[SimulationExperiment, Path]:
    """A curated experiment with a connectome, and the directory holding its result as a run leaves it."""
    experiment = SimulationExperiment.from_file(DATABASE_ROOT / "experiments" / "Delay_Speed_Synchronization.yaml")
    native = tmp_path / "native"
    stem = experiment.get_result_stem()
    _native(native, stem.removesuffix("_result"), {})
    (native / f"{stem}.yaml").write_text(experiment.freeze_yaml(native, network_stem=experiment.get_network_stem()))
    return experiment, native


def _files(root: Path) -> set[str]:
    return {path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file()}


def test_a_result_becomes_a_dataset_with_its_description_in_spec(tmp_path):
    _native(tmp_path / "native", "exp-7_model-Hopf", RECORD, network=True)
    out = tmp_path / "bids"
    export = bep034.export_results(tmp_path / "native", out)

    assert _files(out) == {
        "dataset_description.json",
        "spec/sim-7_experiment.json",
        "spec/desc-Hopf_dynamics.json",
        "spec/desc-DK_network.json",
        "sim-7_result.h5",
        "sim-7_result.json",
        "sourcedata/networks/desc-DK_network.h5",
    }
    assert {path.relative_to(out).as_posix() for path in export.written} == _files(out)
    assert export.skipped == {}
    description = json.loads((out / "dataset_description.json").read_text())
    assert description["ModelFormat"] == "TVBO" and description["ModelFormatVersion"] == schema_version
    assert description["Name"] == "Native"
    experiment = json.loads((out / "spec" / "sim-7_experiment.json").read_text())
    assert experiment["dynamics"] == {"iri": "bids::spec/desc-Hopf_dynamics.json"}
    assert experiment["network"] == {"iri": "bids::spec/desc-DK_network.json"}
    assert json.loads((out / "spec" / "desc-Hopf_dynamics.json").read_text()) == RECORD["dynamics"]
    network = json.loads((out / "spec" / "desc-DK_network.json").read_text())
    assert network == {"label": "DK", "data_file": "bids::sourcedata/networks/desc-DK_network.h5"} | RECORD["network"]
    description = bids.read_description(out, "7")
    assert description["dynamics"] == RECORD["dynamics"]
    assert (
        description["network"]
        == {"label": "DK", "data_file": str(out.resolve() / "spec" / "desc-DK_network.json")} | RECORD["network"]
    )


def test_a_network_stated_in_its_sidecar_is_addressed_without_a_container(tmp_path):
    native, out = tmp_path / "native", tmp_path / "bids"
    _native(native, "exp-7_model-Hopf", RECORD, network=True)
    (native / "exp-7_model-Hopf_network.h5").unlink()
    (native / "exp-7_model-Hopf_network.yaml").write_text(
        yaml.safe_dump({"label": "Pair", "edges": [{"source": 0, "target": 1}]})
    )
    bep034.export_results(native, out)

    assert not (out / "sourcedata").exists()
    described = out.resolve() / "spec" / "desc-Pair_network.json"
    assert bids.read_description(out, "7")["network"]["data_file"] == str(described)
    assert json.loads(described.read_text()) == {"label": "Pair", "edges": [{"source": 0, "target": 1}]} | RECORD["network"]


def test_the_sidecar_describes_every_array(tmp_path):
    _native(tmp_path / "native", "exp-7_model-Hopf", RECORD)
    out = tmp_path / "bids"
    bep034.export_results(tmp_path / "native", out)

    assert json.loads((out / "sim-7_result.json").read_text()) == {
        "Description": "Hopf at two conduction speeds.",
        "bold": {"Description": "Simulated BOLD signal.", "Dimensions": ["network.conduction_speed", "time"]},
        "results": {"Description": "Peak frequency.", "Units": "Hz", "Dimensions": ["a"]},
        "network.conduction_speed": {
            "Description": "Conduction speed.",
            "Units": "mm/ms",
            "Dimensions": ["network.conduction_speed"],
        },
        "a": {"Description": "Bifurcation parameter.", "Units": "1/ms", "Dimensions": ["a"]},
    }


def test_an_array_nobody_describes_takes_what_the_experiment_states_about_it(tmp_path):
    record = copy.deepcopy(RECORD)
    record["integration"] = {"time_unit": "s"}
    record["observations"] = {
        "fc": {"label": "Simulated FC"},
        "mean_x": {"source": ["x"], "aggregation": "mean"},
        "bare": {"source": ["x"]},
    }
    record["explorations"] = {"grid": {"space": {"execution.random_seed": {"label": "Noise seed"}}}}
    arrays = xr.Dataset(
        {name: (("time", "node"), np.zeros((1, 1))) for name in ("fit__fc", "mean_x", "bare")},
        coords={"time": [0.0], "node": ["a"], "execution.random_seed": [1]},
    )

    sidecar = _sidecar(tmp_path, record, arrays)
    assert {name: (entry.get("Description"), entry.get("Units")) for name, entry in sidecar.items()} == {
        "fit__fc": ("Simulated FC", None),
        "mean_x": ("Mean of x.", None),
        "bare": (None, None),
        "time": (bep034.DIMENSIONS["time"], "s"),
        "node": (bep034.DIMENSIONS["node"], None),
        "execution.random_seed": ("Noise seed", None),
    }


def test_an_array_without_dimensions_states_that_it_has_none(tmp_path):
    assert _sidecar(tmp_path, RECORD, xr.Dataset({"loss": ((), 0.5)}))["loss"] == {"Dimensions": []}


def test_an_exploration_axis_points_to_its_parameter(tmp_path):
    record = copy.deepcopy(RECORD)
    record["network"]["coupling"] = {"Linear": {"name": "Linear", "parameters": {"G": {"value": 1.0}}}}
    record["functions"] = {
        "gain": {"name": "Twice", "parameters": {"k": {}}},
        "other": {"name": "Twice", "parameters": {"k": {}}},
    }
    record["dynamics"]["state_variables"] = {
        variable: {"noise": {"parameters": {"sigma": {"value": 0.01}}}} for variable in "xy"
    }
    axes = ("network.conduction_speed", "a", "Linear.G", "Twice.k", "noise.sigma")
    record["explorations"] = {"grid": {"space": {axis: {} for axis in axes}}}
    arrays = xr.Dataset(
        coords={
            "network.conduction_speed": [1.0],
            "a": [0.0],
            "Linear.G": [1.0],
            "Twice.k": [2.0],
            "noise.sigma": [0.01],
            "time": [0],
        }
    )

    sidecar = _sidecar(tmp_path, record, arrays)
    assert {name: entry.get("Parameter") for name, entry in sidecar.items()} == {
        "network.conduction_speed": "/network/parameters/conduction_speed",
        "a": "/dynamics/parameters/a",
        "Linear.G": "/network/coupling/Linear/parameters/G",
        "Twice.k": None,
        "noise.sigma": [f"/dynamics/state_variables/{variable}/noise/parameters/sigma" for variable in "xy"],
        "time": None,
    }
    description = bids.read_description(tmp_path / "bids", "7")
    assert description["network"]["coupling"]["Linear"]["parameters"]["G"] == {"value": 1.0}


def test_subjects_share_one_description_and_state_only_what_differs(tmp_path):
    records = {}
    for subject, a in (("01", -0.02), ("02", 0.05)):
        records[subject] = copy.deepcopy(RECORD)
        records[subject]["dynamics"]["parameters"]["a"]["value"] = a
        _native(tmp_path / "native", f"sub-{subject}_exp-7_model-Hopf", records[subject], network=True)
    (tmp_path / "native" / "sub-02_exp-7_model-Hopf_network.h5").write_bytes(b"another connectome")
    out = tmp_path / "bids"
    bep034.export_results(tmp_path / "native", out)

    shared = json.loads((out / "spec" / "sim-7_experiment.json").read_text())
    assert shared["dynamics"] == {"iri": "bids::spec/desc-Hopf_dynamics.json"} and "network" not in shared
    assert json.loads((out / "spec" / "desc-Hopf_dynamics.json").read_text()) == records["01"]["dynamics"]
    assert json.loads((out / "sub-02" / "spec" / "sub-02_sim-7_experiment.json").read_text()) == {
        "dynamics": {"parameters": {"a": {"value": 0.05}}},
        "network": {"iri": "bids::sub-02/spec/sub-02_sim-7_network.json"},
    }
    described = {"01": out / "spec" / "desc-DK_network.json", "02": out / "sub-02" / "spec" / "sub-02_sim-7_network.json"}
    for subject, record in records.items():
        description = bids.read_description(out, "7", subject)
        assert description["dynamics"] == record["dynamics"]
        assert description["network"]["data_file"] == str(described[subject].resolve())
        assert (out / f"sub-{subject}" / f"sub-{subject}_sim-7_result.json").is_file()


def test_subjects_that_ran_on_one_connectome_share_its_file(tmp_path):
    native, out = tmp_path / "native", tmp_path / "bids"
    _native(native, "exp-7_model-Hopf", RECORD, network=True)
    for subject in ("01", "02"):
        for suffix in ("h5", "yaml"):
            (native / f"sub-{subject}_exp-7_model-Hopf_result.{suffix}").write_bytes(
                (native / f"exp-7_model-Hopf_result.{suffix}").read_bytes()
            )
    for suffix in ("h5", "yaml"):
        (native / f"exp-7_model-Hopf_result.{suffix}").unlink()
    bep034.export_results(native, out)

    assert {name for name in _files(out) if "network" in name or "spec" in name} == {
        "sourcedata/networks/desc-DK_network.h5",
        "spec/desc-DK_network.json",
        "spec/desc-Hopf_dynamics.json",
        "spec/sim-7_experiment.json",
    }
    described = str(out.resolve() / "spec" / "desc-DK_network.json")
    assert bids.read_description(out, "7", "02")["network"]["data_file"] == described


def test_experiments_share_one_dynamics_and_state_only_what_differs(tmp_path):
    native, out = tmp_path / "native", tmp_path / "bids"
    for simulation, a in ((7, -0.02), (8, -0.02), (9, 0.05)):
        record = copy.deepcopy(RECORD) | {"id": simulation}
        record["dynamics"]["parameters"]["a"]["value"] = a
        _native(native, f"exp-{simulation}_model-Hopf", record)
    bep034.export_results(native, out)

    assert json.loads((out / "spec" / "desc-Hopf_dynamics.json").read_text())["parameters"]["a"]["value"] == -0.02
    assert json.loads((out / "spec" / "sim-9_experiment.json").read_text())["dynamics"] == {
        "iri": "bids::spec/desc-Hopf_dynamics.json",
        "parameters": {"a": {"value": 0.05}},
    }
    for simulation, a in (("8", -0.02), ("9", 0.05)):
        assert SimulationExperiment.from_bids(out, simulation).dynamics.parameters["a"].value == a


def test_networks_share_a_file_only_where_they_hold_one_connectome(tmp_path):
    native, out = tmp_path / "native", tmp_path / "bids"
    for simulation, connectome in ((7, b"group"), (8, b"group"), (9, b"other")):
        _native(native, f"exp-{simulation}_model-Hopf", RECORD | {"id": simulation}, network=True)
        (native / f"exp-{simulation}_model-Hopf_network.h5").write_bytes(connectome)
    bep034.export_results(native, out)

    named = {
        simulation: json.loads((out / "spec" / f"sim-{simulation}_experiment.json").read_text())["network"]["iri"]
        for simulation in (7, 8, 9)
    }
    assert named == {
        7: "bids::spec/desc-DK_network.json",
        8: "bids::spec/desc-DK_network.json",
        9: "bids::spec/sim-9_network.json",
    }
    assert (out / "sourcedata" / "networks" / "desc-DK_network.h5").read_bytes() == b"group"
    assert (out / "sourcedata" / "networks" / "sim-9_network.h5").read_bytes() == b"other"


def test_a_coupling_its_network_description_states_reads_as_the_one_stated_inline(tmp_path):
    """The record holds the coupling as written, and the default post-expression it is given where it is elaborated is the same from either place."""
    record = copy.deepcopy(RECORD)
    record["network"]["coupling"] = {"long_range": {"name": "Scaled", "pre_expression": {"rhs": "x_j"}}}
    _native(tmp_path / "native", "exp-7_model-Hopf", record)
    bep034.export_results(tmp_path / "native", tmp_path / "bids")

    stated = SimulationExperiment.from_dict(copy.deepcopy(record)).network.coupling["long_range"]
    read = SimulationExperiment.from_bids(tmp_path / "bids", "7").network.coupling["long_range"]
    assert read == stated
    assert read.fill_post_expression().post_expression is not None


def test_the_study_modules_an_experiment_names_are_copied_and_found_on_loading(tmp_path, monkeypatch):
    code = tmp_path / "study" / "code"
    code.mkdir(parents=True)
    (code / "bep034_study_analysis.py").write_text(
        "import numpy\nfrom bep034_study_helper import twice\n\n\ndef edge(x):\n    return twice(x)\n"
    )
    (code / "bep034_study_helper.py").write_text(
        "from bep034_study_pkg.scale import factor\n\n\ndef twice(x):\n    return factor * x\n"
    )
    (code / "bep034_study_pkg").mkdir()
    (code / "bep034_study_pkg" / "__init__.py").write_text("")
    (code / "bep034_study_pkg" / "scale.py").write_text("factor = 2\n")
    (code / "bep034_study_figures.py").write_text("")
    record = copy.deepcopy(RECORD)
    record["observations"]["edge"] = {
        "source": ["bold"],
        "pipeline": [{"callable": {"name": "edge", "module": "bep034_study_analysis"}}],
    }
    _native(tmp_path / "native", "exp-7_model-Hopf", record)
    out = tmp_path / "bids"
    bep034.export_results(tmp_path / "native", out, code=code)

    assert sorted(path.name for path in (out / "code").iterdir()) == [
        "bep034_study_analysis.py",
        "bep034_study_helper.py",
        "bep034_study_pkg",
    ]
    assert (out / "code" / "bep034_study_pkg" / "scale.py").is_file()
    monkeypatch.setattr(sys, "path", list(sys.path))
    SimulationExperiment.from_bids(out, "7")
    try:
        assert importlib.import_module("bep034_study_analysis").edge(2) == 4
    finally:
        for name in ("bep034_study_analysis", "bep034_study_helper", "bep034_study_pkg", "bep034_study_pkg.scale"):
            sys.modules.pop(name, None)


def test_a_code_directory_that_does_not_exist_is_refused(tmp_path):
    _native(tmp_path / "native", "exp-7_model-Hopf", copy.deepcopy(RECORD))

    with pytest.raises(FileNotFoundError):
        bep034.export_results(tmp_path / "native", tmp_path / "bids", code=tmp_path / "no-such-code")
    assert not (tmp_path / "bids").exists()


def _dumped(component) -> dict:
    """A loaded dynamics or network as data, without the file a network was read from."""
    dumped = component.model_dump(mode="json", exclude_none=True)
    dumped.pop("data_file", None)
    return dumped


def _pair(simulation: int) -> dict:
    """`RECORD` as experiment `simulation`, on a labelled network of three nodes that states its edges."""
    record = copy.deepcopy(RECORD) | {"id": simulation}
    record["dynamics"]["iri"] = "tvbo:Hopf"
    record["network"] |= {"label": "Pair", "number_of_nodes": 3, "edges": [{"source": 0, "target": 1}]}
    return record


def test_an_experiment_that_changes_a_shared_network_keeps_the_rest_of_it(tmp_path):
    native, out = tmp_path / "native", tmp_path / "bids"
    records = {simulation: _pair(simulation) for simulation in (7, 8, 9)}
    for simulation, record in records.items():
        if simulation == 9:
            record["network"]["coupling"] = {"Linear": {"iri": "tvbo:Linear", "parameters": {"G": {"value": 2.0}}}}
            record["network"]["parameters"]["conduction_speed"]["value"] = 5.0
        else:
            record["network"]["coupling"] = {"Linear": {"iri": "tvbo:Linear", "parameters": {"G": {"value": 1.0}}}}
        _native(native, f"exp-{simulation}_model-Hopf", record)
    bep034.export_results(native, out)

    assert json.loads((out / "spec" / "sim-9_experiment.json").read_text())["network"] == {
        "iri": "bids::spec/desc-Pair_network.json",
        "parameters": {"conduction_speed": {"value": 5.0}},
        "coupling": {"Linear": {"parameters": {"G": {"value": 2.0}}}},
    }
    read = SimulationExperiment.from_bids(out, "9").network
    assert _dumped(read) == _dumped(SimulationExperiment.from_dict(copy.deepcopy(records[9])).network)


@pytest.mark.parametrize("change", ["a value left out", "another iri", "other edges"])
def test_a_component_that_differs_beyond_its_values_gets_a_description_of_its_own(tmp_path, change):
    native, out = tmp_path / "native", tmp_path / "bids"
    records = {simulation: _pair(simulation) for simulation in (7, 8, 9)}
    if change == "a value left out":
        del records[9]["network"]["parameters"]["conduction_speed"]["description"]
    elif change == "another iri":
        records[9]["dynamics"]["iri"] = "tvbo:SupHopf"
    else:
        records[9]["network"]["edges"] = [{"source": 0, "target": 2}]
    for simulation, record in records.items():
        _native(native, f"exp-{simulation}_model-Hopf", record)
    bep034.export_results(native, out)

    part = "dynamics" if change == "another iri" else "network"
    assert json.loads((out / "spec" / "sim-9_experiment.json").read_text())[part] == {"iri": f"bids::spec/sim-9_{part}.json"}
    stated = SimulationExperiment.from_dict(copy.deepcopy(records[9]))
    assert _dumped(getattr(SimulationExperiment.from_bids(out, "9"), part)) == _dumped(getattr(stated, part))


@pytest.mark.parametrize("connectome", ["h5", "pconn"])
def test_a_layer_the_run_read_by_reference_is_read_from_the_dataset(tmp_path, connectome):
    """The cohort a `used:` names is no part of the dataset, so the description states the layer as the matrix the run froze, and the export lists the layer the run never read."""
    if connectome == "pconn":
        pytest.importorskip("nibabel")
    weights = np.array([[0.0, 0.5], [0.5, 0.0]])
    data, native, stem = tmp_path / "data", tmp_path / "native", "sub-01_exp-7_model-Hopf"
    (data / "sub-01" / "dwi").mkdir(parents=True)
    Network.from_matrix(weights, weights, labels=["A", "B"]).save(
        data / "sub-01" / "dwi" / "sub-01_atlas-Toy_desc-SC_relmat.yaml"
    )
    used = {
        "cohort": "all",
        "query": {"atlas": "Toy", "desc": "SC", "suffix": "relmat"},
        "output": "weight",
        "reconcile": "by_label",
    }
    network = Network(
        nodes=[{"id": i, "label": label} for i, label in enumerate("AB")],
        edges=[{"label": "weight", "used": used}, {"label": "length", "used": used | {"output": "length"}}],
    )
    network.bind_references(
        subject="01",
        datasets=[Dataset(dataset_id="toy", bids_root=str(data), cohorts=[{"cohort_id": "all", "members": ["01"]}])],
    )
    network.matrix("weight")
    _native(native, stem, RECORD, network=True)
    network.save(native / f"{stem}_network.yaml")
    assert "used" in yaml.safe_load((native / f"{stem}_network.yaml").read_text())["edges"][0]

    out = tmp_path / "bids"
    export = bep034.export_results(native, out, connectome=connectome)
    described = out / "spec" / "sim-7_network.json"
    weight, length = json.loads(described.read_text())["edges"]
    assert "used" not in weight and length["used"]["output"] == "length"
    assert export.references == {described: ["/edges/1"]}
    np.testing.assert_array_equal(np.asarray(SimulationExperiment.from_bids(out, "7", "01").network.matrix("weight")), weights)


def test_a_result_the_layout_cannot_name_is_reported(tmp_path):
    native = tmp_path / "native"
    _native(native, "exp-7_model-Hopf", RECORD)
    _native(native, "exp-7_model-Hopf_split-0001", RECORD)
    _native(native, "ana-spectrum", RECORD)
    export = bep034.export_results(native, tmp_path / "bids")

    assert {path.name: reason for path, reason in export.skipped.items()} == {
        "exp-7_model-Hopf_split-0001_result.h5": "its entities split have no place in the layout",
        "ana-spectrum_result.h5": "not the result of a simulation experiment",
    }
    assert "sim-7_result.h5" in _files(tmp_path / "bids")


def test_what_cannot_be_exported_is_refused(tmp_path):
    native = tmp_path / "native"
    _native(native, "ana-spectrum", RECORD)
    with pytest.raises(ValueError, match="holds no result of a simulation experiment"):
        bep034.export_results(native, tmp_path / "bids")
    _native(native, "exp-7_model-Hopf", RECORD)
    _native(native, "sub-01_exp-7_model-Hopf", RECORD)
    with pytest.raises(ValueError, match="with and without a subject"):
        bep034.export_results(native, tmp_path / "bids")
    with pytest.raises(ValueError, match="`h5` or `pconn`"):
        bep034.export_results(native, tmp_path / "bids", connectome="tsv")
    (tmp_path / "taken").mkdir()
    (tmp_path / "taken" / "file").touch()
    with pytest.raises(FileExistsError):
        bep034.export_results(native, tmp_path / "taken")


def test_two_results_of_one_experiment_for_one_subject_are_refused(tmp_path):
    native = tmp_path / "native"
    _native(native, "exp-7_model-Hopf", RECORD)
    _native(native, "exp-7_model-Kuramoto", RECORD)
    with pytest.raises(
        ValueError, match="two results for one subject.*exp-7_model-Hopf_result.h5 and exp-7_model-Kuramoto_result.h5"
    ):
        bep034.export_results(native, tmp_path / "bids")


@pytest.mark.parametrize("existed", [False, True])
def test_a_failed_export_leaves_the_target_as_it_was_found(tmp_path, existed):
    native, out = tmp_path / "native", tmp_path / "bids"
    _native(native, "exp-7_model-Hopf", RECORD, network=True)
    (native / "exp-7_model-Hopf_network.h5").unlink()
    if existed:
        out.mkdir()
    with pytest.raises(FileNotFoundError):
        bep034.export_results(native, out)
    assert out.exists() == existed and not _files(out)


def test_a_subject_the_dataset_does_not_hold_is_refused(tmp_path):
    _native(tmp_path / "native", "sub-01_exp-7_model-Hopf", RECORD)
    out = tmp_path / "bids"
    bep034.export_results(tmp_path / "native", out)

    description = bids.read_description(out, "7", "01")
    assert description["dynamics"] == RECORD["dynamics"]
    assert description["network"] == RECORD["network"] | {"data_file": str(out.resolve() / "spec" / "sim-7_network.json")}
    with pytest.raises(FileNotFoundError, match="no subject sub-02"):
        bids.read_description(out, "7", "02")


def test_a_session_of_a_subject_is_written_below_the_subject_and_read_last(tmp_path):
    native, out = tmp_path / "native", tmp_path / "bids"
    for session, a in (("pre", -0.02), ("post", 0.05)):
        record = copy.deepcopy(RECORD)
        record["dynamics"]["parameters"]["a"]["value"] = a
        _native(native, f"sub-01_ses-{session}_exp-7_model-Hopf", record)
    export = bep034.export_results(native, out)

    assert export.skipped == {}
    assert _files(out) == {
        "dataset_description.json",
        "spec/sim-7_experiment.json",
        "spec/desc-Hopf_dynamics.json",
        "spec/sim-7_network.json",
        "sub-01/ses-pre/spec/sub-01_ses-pre_sim-7_experiment.json",
        *(
            f"sub-01/ses-{session}/sub-01_ses-{session}_sim-7_result.{extension}"
            for session in ("pre", "post")
            for extension in ("h5", "json")
        ),
    }
    own = json.loads((out / "sub-01" / "ses-pre" / "spec" / "sub-01_ses-pre_sim-7_experiment.json").read_text())
    assert own == {"dynamics": {"parameters": {"a": {"value": -0.02}}}}
    assert bids.read_description(out, "7", "01", "post")["dynamics"]["parameters"]["a"]["value"] == 0.05
    assert SimulationExperiment.from_bids(out, "7", "01", "pre").dynamics.parameters["a"].value == -0.02

    (out / "sub-01" / "spec").mkdir()
    (out / "sub-01" / "spec" / "sub-01_sim-7_experiment.json").write_text(json.dumps({"id": 8, "dynamics": {"name": "Other"}}))
    merged = bids.read_description(out, "7", "01", "post")
    assert merged["id"] == 8 and merged["dynamics"]["name"] == "Other"
    assert merged["dynamics"]["parameters"]["a"]["value"] == 0.05

    with pytest.raises(FileNotFoundError, match="no session sub-01/ses-rest"):
        bids.read_description(out, "7", "01", "rest")
    with pytest.raises(ValueError, match="name the subject too"):
        bids.read_description(out, "7", session="post")


def test_results_of_a_subject_with_and_without_a_session_are_refused(tmp_path):
    """The description of the subject would be read into each of its sessions, which never ran with it."""
    native = tmp_path / "native"
    _native(native, "sub-01_exp-7_model-Hopf", RECORD)
    _native(native, "sub-01_ses-pre_exp-7_model-Hopf", RECORD)
    _native(native, "sub-02_ses-pre_exp-7_model-Hopf", RECORD)
    with pytest.raises(ValueError, match="with and without a session for sub-01 in"):
        bep034.export_results(native, tmp_path / "bids")


def test_a_session_without_a_subject_has_no_place_in_the_layout(tmp_path):
    native = tmp_path / "native"
    _native(native, "exp-7_model-Hopf", RECORD)
    _native(native, "ses-pre_exp-7_model-Hopf", RECORD)
    export = bep034.export_results(native, tmp_path / "bids")

    assert {path.name: reason for path, reason in export.skipped.items()} == {
        "ses-pre_exp-7_model-Hopf_result.h5": "its session has no subject"
    }


def test_the_command_lists_what_it_wrote_and_skipped(tmp_path):
    native = tmp_path / "native"
    _native(native, "exp-7_model-Hopf", RECORD)
    _native(native, "ana-spectrum", RECORD)
    result = CliRunner().invoke(app, ["study", "bep034", str(native), str(tmp_path / "bids")])

    assert result.exit_code == 0, result.output
    assert "write    spec/sim-7_experiment.json" in result.output
    assert "skip     ana-spectrum_result.h5 (not the result of a simulation experiment)" in result.output
    assert CliRunner().invoke(app, ["study", "bep034", str(native), str(tmp_path / "bids")]).exit_code != 0


def test_an_experiment_loads_from_the_dataset_with_its_connectome(tmp_path):
    experiment, native = _frozen(tmp_path)
    bep034.export_results(native, tmp_path / "bids")

    loaded = SimulationExperiment.from_bids(tmp_path / "bids", str(experiment.id))
    assert loaded.dynamics.name == "Kuramoto" and list(loaded.explorations) == ["speed_sweep"]
    for layer in ("weight", "length", "fc"):
        np.testing.assert_array_equal(np.asarray(loaded.network.matrix(layer)), np.asarray(experiment.network.matrix(layer)))


def test_a_connectome_written_as_cifti_loads_with_the_same_matrices(tmp_path):
    pytest.importorskip("nibabel")
    experiment, native = _frozen(tmp_path)
    out = tmp_path / "bids"
    bep034.export_results(native, out, connectome="pconn")

    uri = json.loads((out / "spec" / f"sim-{experiment.id}_experiment.json").read_text())["network"]["iri"]
    name = uri.removeprefix("bids::spec/").removesuffix("_network.json")
    layers = {f"sourcedata/networks/{name}_meas-{layer}_network.pconn.nii" for layer in ("weight", "length", "fc")}
    assert layers <= _files(out) and not any(file.endswith(".h5") and "network" in file for file in _files(out))
    described = json.loads((out / "spec" / f"{name}_network.json").read_text())
    assert {edge["data_file"] for edge in described["edges"]} == {f"bids::{layer}" for layer in layers}
    loaded = SimulationExperiment.from_bids(out, str(experiment.id))
    for layer in ("weight", "length", "fc"):
        np.testing.assert_array_equal(np.asarray(loaded.network.matrix(layer)), np.asarray(experiment.network.matrix(layer)))


def test_a_non_finite_number_is_spelled_by_name_and_read_back(tmp_path):
    record = copy.deepcopy(RECORD)
    record["dynamics"]["domain"] = {"lo": float("-inf"), "hi": float("inf"), "grid": [0.0, float("nan")]}
    _native(tmp_path / "native", "exp-7_model-Hopf", record)
    bep034.export_results(tmp_path / "native", tmp_path / "bids")

    written = json.loads((tmp_path / "bids" / "spec" / "desc-Hopf_dynamics.json").read_text(), parse_constant=pytest.fail)
    assert written["domain"] == {"lo": "-Infinity", "hi": "Infinity", "grid": [0.0, "NaN"]}
    domain = bids.read_description(tmp_path / "bids", "7")["dynamics"]["domain"]
    assert domain["lo"] == float("-inf") and domain["hi"] == float("inf") and np.isnan(domain["grid"][1])


def test_a_text_that_only_begins_like_a_bids_uri_is_read_as_written(tmp_path):
    label = "bids: the layout this experiment was first stored in"
    _native(tmp_path / "native", "exp-7_model-Hopf", RECORD | {"label": label})
    bep034.export_results(tmp_path / "native", tmp_path / "bids")

    assert bids.read_description(tmp_path / "bids", "7")["label"] == label


def test_a_bids_uri_names_a_file_of_its_dataset_or_of_a_linked_one(tmp_path):
    from tvbo.specify.sources.bids import bids_uri, bids_uri_path

    here, there = tmp_path / "simulations", tmp_path / "connectomes"
    (here / "spec").mkdir(parents=True)
    links = {"dwi": "../connectomes", "remote": "https://example.org/ds"}
    (here / "dataset_description.json").write_text(json.dumps({"DatasetLinks": links}))

    assert bids_uri_path("bids::sourcedata/a.h5", here / "spec" / "sim-1_network.json") == here / "sourcedata" / "a.h5"
    assert bids_uri("sourcedata/fc 1.h5") == "bids::sourcedata/fc%201.h5"
    assert bids_uri_path(bids_uri("sourcedata/fc 1.h5"), here) == here / "sourcedata" / "fc 1.h5"
    assert bids_uri_path("bids:dwi:sub-01/dwi/a.pconn.nii", here) == there / "sub-01" / "dwi" / "a.pconn.nii"
    with pytest.raises(ValueError, match="names the dataset 'fmri'"):
        bids_uri_path("bids:fmri:a.tsv", here)
    with pytest.raises(ValueError, match="only a `file:` URI or a path"):
        bids_uri_path("bids:remote:a.tsv", here)
    with pytest.raises(ValueError, match="lies in no BIDS dataset"):
        bids_uri_path("bids::a.tsv", tmp_path)
    with pytest.raises(ValueError, match="is no BIDS URI"):
        bids_uri_path("sourcedata/a.h5", here)
