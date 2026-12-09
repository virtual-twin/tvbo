"""Finished results written as a BIDS dataset in the layout the revised BEP034 proposes (`tvbo.adapters.bep034`), and an experiment read back from one."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest
import xarray as xr
import yaml
from typer.testing import CliRunner

from tvbo import SimulationExperiment
from tvbo.adapters import bep034
from tvbo.cli import app
from tvbo.data.registry import DATABASE_ROOT
from tvbo.datamodel.pydantic import version as schema_version

pytestmark = pytest.mark.backend_core

RECORD = {
    "id": 7,
    "dynamics": {
        "name": "Hopf",
        "parameters": {"a": {"value": -0.02, "unit": "per_ms", "description": "Bifurcation parameter."}},
    },
    "network": {"parameters": {"conduction_speed": {"value": 3.0, "unit": "mm_per_ms", "description": "Conduction speed."}}},
    "observations": {"bold": {"description": "Simulated BOLD signal."}},
}


def _native(folder: Path, stem: str, record: dict, network: bool = False) -> None:
    """One result as a run leaves it in `folder`: the container, its frozen recipe, and a connectome companion with its sidecar when `network` is set."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "dataset_description.json").write_text(
        json.dumps({"Name": "Native", "BIDSVersion": "1.11.1", "DatasetType": "derivative"})
    )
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


def _files(root: Path) -> set[str]:
    return {path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file()}


def test_a_result_becomes_a_dataset_with_its_description_in_spec(tmp_path):
    _native(tmp_path / "native", "exp-7_model-Hopf", RECORD, network=True)
    out = tmp_path / "bids"
    export = bep034.export_results(tmp_path / "native", out)

    assert _files(out) == {
        ".bidsignore",
        "dataset_description.json",
        "spec/sim-7_experiment.json",
        "sim-7_result.h5",
        "sim-7_result.json",
        "sim-7_network.h5",
        "sim-7_network.yaml",
    }
    assert {path.relative_to(out).as_posix() for path in export.written} == _files(out)
    assert export.skipped == {}
    description = json.loads((out / "dataset_description.json").read_text())
    assert description["ModelFormat"] == "TVBO" and description["ModelFormatVersion"] == schema_version
    assert description["Name"] == "Native"
    experiment = json.loads((out / "spec" / "sim-7_experiment.json").read_text())
    assert experiment["network"]["data_file"] == "bids::sim-7_network.h5"
    assert yaml.safe_load((out / "sim-7_network.yaml").read_text())["data_file"] == "sim-7_network.h5"
    assert (out / ".bidsignore").read_text().split() == ["*_network.h5", "*_network.yaml"]


def test_a_network_stated_in_its_sidecar_is_addressed_without_a_container(tmp_path):
    native, out = tmp_path / "native", tmp_path / "bids"
    _native(native, "exp-7_model-Hopf", RECORD, network=True)
    (native / "exp-7_model-Hopf_network.h5").unlink()
    (native / "exp-7_model-Hopf_network.yaml").write_text(
        yaml.safe_dump({"label": "Pair", "edges": [{"source": 0, "target": 1}]})
    )
    bep034.export_results(native, out)

    assert "sim-7_network.yaml" in _files(out) and "sim-7_network.h5" not in _files(out)
    assert bep034.read_description(out, "7")["network"]["data_file"] == str(out.resolve() / "sim-7_network.yaml")
    assert yaml.safe_load((out / "sim-7_network.yaml").read_text()) == {"label": "Pair", "edges": [{"source": 0, "target": 1}]}


def test_the_sidecar_describes_every_array(tmp_path):
    _native(tmp_path / "native", "exp-7_model-Hopf", RECORD)
    out = tmp_path / "bids"
    bep034.export_results(tmp_path / "native", out)

    assert json.loads((out / "sim-7_result.json").read_text()) == {
        "bold": {"Description": "Simulated BOLD signal.", "Dimensions": ["network.conduction_speed", "time"]},
        "results": {"Description": "Peak frequency.", "Units": "Hz", "Dimensions": ["a"]},
        "network.conduction_speed": {
            "Description": "Conduction speed.",
            "Units": "mm/ms",
            "Dimensions": ["network.conduction_speed"],
        },
        "a": {"Description": "Bifurcation parameter.", "Units": "1/ms", "Dimensions": ["a"]},
    }
    assert not (out / ".bidsignore").exists()


def test_subjects_share_one_description_and_state_only_what_differs(tmp_path):
    records = {}
    for subject, a in (("01", -0.02), ("02", 0.05)):
        records[subject] = copy.deepcopy(RECORD)
        records[subject]["dynamics"]["parameters"]["a"]["value"] = a
        _native(tmp_path / "native", f"sub-{subject}_exp-7_model-Hopf", records[subject], network=True)
    out = tmp_path / "bids"
    bep034.export_results(tmp_path / "native", out)

    shared = json.loads((out / "spec" / "sim-7_experiment.json").read_text())
    assert "value" not in shared["dynamics"]["parameters"]["a"] and "data_file" not in shared["network"]
    assert shared["dynamics"]["parameters"]["a"]["unit"] == "per_ms"
    assert json.loads((out / "sub-02" / "spec" / "sub-02_sim-7_experiment.json").read_text()) == {
        "dynamics": {"parameters": {"a": {"value": 0.05}}},
        "network": {"data_file": "bids::sub-02/sub-02_sim-7_network.h5"},
    }
    for subject, record in records.items():
        record["network"]["data_file"] = str(out / f"sub-{subject}" / f"sub-{subject}_sim-7_network.h5")
        assert bep034.read_description(out, "7", subject) == record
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
        "sim-7_network.h5",
        "sim-7_network.yaml",
        "spec/sim-7_experiment.json",
    }
    assert bep034.read_description(out, "7", "02")["network"]["data_file"] == str(out.resolve() / "sim-7_network.h5")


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

    assert bep034.read_description(out, "7", "01") == RECORD
    with pytest.raises(FileNotFoundError, match="no subject sub-02"):
        bep034.read_description(out, "7", "02")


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
        *(
            f"sub-01/ses-{session}/{name}"
            for session in ("pre", "post")
            for name in (
                f"sub-01_ses-{session}_sim-7_result.h5",
                f"sub-01_ses-{session}_sim-7_result.json",
                f"spec/sub-01_ses-{session}_sim-7_experiment.json",
            )
        ),
    }
    own = json.loads((out / "sub-01" / "ses-post" / "spec" / "sub-01_ses-post_sim-7_experiment.json").read_text())
    assert own == {"dynamics": {"parameters": {"a": {"value": 0.05}}}}
    assert bep034.read_description(out, "7", "01", "post")["dynamics"]["parameters"]["a"]["value"] == 0.05
    assert bep034.load_experiment(out, "7", "01", "pre").dynamics.parameters["a"].value == -0.02

    (out / "sub-01" / "spec").mkdir()
    (out / "sub-01" / "spec" / "sub-01_sim-7_experiment.json").write_text(json.dumps({"id": 8, "dynamics": {"name": "Other"}}))
    merged = bep034.read_description(out, "7", "01", "post")
    assert merged["id"] == 8 and merged["dynamics"]["name"] == "Other"
    assert merged["dynamics"]["parameters"]["a"]["value"] == 0.05

    with pytest.raises(FileNotFoundError, match="no session sub-01/ses-rest"):
        bep034.read_description(out, "7", "01", "rest")
    with pytest.raises(ValueError, match="name the subject too"):
        bep034.read_description(out, "7", session="post")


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
    experiment = SimulationExperiment.from_file(DATABASE_ROOT / "experiments" / "Delay_Speed_Synchronization.yaml")
    native = tmp_path / "native"
    stem = experiment.get_result_stem()
    _native(native, stem.removesuffix("_result"), {})
    (native / f"{stem}.yaml").write_text(experiment.freeze_yaml(native, network_stem=experiment.get_network_stem()))
    bep034.export_results(native, tmp_path / "bids")

    loaded = bep034.load_experiment(tmp_path / "bids", str(experiment.id))
    assert loaded.dynamics.name == "Kuramoto" and list(loaded.explorations) == ["speed_sweep"]
    for layer in ("weight", "length"):
        np.testing.assert_array_equal(np.asarray(loaded.network.matrix(layer)), np.asarray(experiment.network.matrix(layer)))


def test_a_non_finite_number_is_spelled_by_name_and_read_back(tmp_path):
    record = copy.deepcopy(RECORD)
    record["dynamics"]["domain"] = {"lo": float("-inf"), "hi": float("inf"), "grid": [0.0, float("nan")]}
    _native(tmp_path / "native", "exp-7_model-Hopf", record)
    bep034.export_results(tmp_path / "native", tmp_path / "bids")

    written = json.loads((tmp_path / "bids" / "spec" / "sim-7_experiment.json").read_text(), parse_constant=pytest.fail)
    assert written["dynamics"]["domain"] == {"lo": "-Infinity", "hi": "Infinity", "grid": [0.0, "NaN"]}
    domain = bep034.read_description(tmp_path / "bids", "7")["dynamics"]["domain"]
    assert domain["lo"] == float("-inf") and domain["hi"] == float("inf") and np.isnan(domain["grid"][1])
