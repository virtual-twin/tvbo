"""The experiment saved beside a result names the subjects of its dataset and states no detail of a person unless asked.

Every person here is invented.
"""

import logging

import numpy as np
import pytest
import yaml

from tests.test_openminds import _cli
from tvbo import Network
from tvbo.run.provenance import digests_of_a_run, experiment_digest
from tvbo.specify.datamodel import SimulationExperiment

DETAILS = ("female", "83.25", "49049000", "Parkinson", "patient", "Ada", "UPDRS", "medication", "tremor")
"""Every value of a detail that :data:`DATASET` states."""

DATASET = {
    "dataset_id": "toy",
    "repository": "https://example.org/toy",
    "age_category": "adult",
    "subjects": {
        "01": {
            "sex": "female",
            "age": 83.25,
            "diagnosis": ["sct:49049000"],
            "label": "Ada",
            "group": "patient",
            "metadata": "UPDRS 31",
            "species": "homo sapiens",
            "network": "sc.yaml",
            "sessions": {"pre": {"label": "Off medication", "empirical_data": ["bold.h5"]}},
        },
        "02": {"iri": "https://example.org/02"},
    },
    "cohorts": {
        "all": {"members": ["01", "02"], "label": "Parkinson patients", "diagnosis": ["sct:49049000"]},
        "first": {"members": ["01"], "description": "Admitted with tremor"},
    },
}

SHARED = {
    "dataset_id": "toy",
    "repository": "https://example.org/toy",
    "age_category": "adult",
    "subjects": {
        "01": {
            "species": "homo sapiens",
            "network": "sc.yaml",
            "sessions": {"pre": {"empirical_data": ["bold.h5"]}},
        },
        "02": {"iri": "https://example.org/02"},
    },
    "cohorts": {"all": {"members": ["01", "02"]}, "first": {"members": ["01"]}},
}
"""What a result may say of :data:`DATASET`."""


@pytest.fixture
def spec(tmp_path):
    """Writes the experiment, with the slots given beside its own, and returns its path."""

    def write(**slots):
        x = {"equation": {"rhs": "k - x"}, "initial_value": 0.0}
        experiment = {
            "tvbo_class": "tvbo:SimulationExperiment",
            "id": 1,
            "label": "toy",
            "dynamics": {"name": "Relaxation", "parameters": {"k": {"value": 1.0}}, "state_variables": {"x": x}},
            "integration": {"method": "Euler", "step_size": 0.1, "duration": 2.0},
            "dataset": DATASET,
            **slots,
        }
        path = tmp_path / "toy.yaml"
        path.write_text(yaml.safe_dump(experiment, sort_keys=False), encoding="utf-8")
        return path

    return write


def _states(dataset) -> dict:
    """The mapping *dataset*, a record's own spelling of one, holds once read back."""
    from tvbo.specify.datamodel import Dataset

    return Dataset(**dataset).model_dump(exclude_none=True)


@pytest.mark.parametrize("network", [False, True], ids=["no network", "two nodes"])
def test_a_frozen_experiment_states_no_detail_of_a_person_unless_asked(spec, tmp_path, network):
    experiment = SimulationExperiment.from_file(str(spec()))
    if network:
        experiment.network = Network.from_matrix(weights=np.eye(2)[::-1], lengths=np.ones((2, 2)), labels=["a", "b"])
    declared, digest = experiment.to_yaml(), experiment_digest(experiment)
    frozen = experiment.freeze_yaml(tmp_path / "frozen")
    assert (tmp_path / "frozen" / "network.h5").is_file() == network
    assert not [detail for detail in DETAILS if detail in frozen]
    assert _states(yaml.safe_load(frozen)["dataset"]) == _states(SHARED)
    asked = experiment.freeze_yaml(tmp_path / "asked", subject_details=True)
    assert _states(yaml.safe_load(asked)["dataset"]) == _states(DATASET)
    assert (experiment.to_yaml(), experiment_digest(experiment)) == (declared, digest), "the experiment is as declared"


def test_the_digest_of_an_experiment_tells_nothing_of_its_subjects(spec):
    """It is saved beside a result, so one that covered a detail would let it be found by trying values."""

    def held(dataset):
        return SimulationExperiment.from_file(str(spec(dataset=dataset)))

    stated, shared = experiment_digest(held(DATASET)), experiment_digest(held(SHARED))
    assert stated == shared
    assert len(digests_of_a_run(held(DATASET))) == 2, "a record of an earlier release covers the details"
    other = {**SHARED, "subjects": {**SHARED["subjects"], "02": {"network": "other.yaml"}}}
    assert experiment_digest(held(other)) != shared, "what a run computes from is covered"


def test_an_exported_result_states_no_detail_of_a_person_unless_asked(spec, tmp_path):
    from tvbo.run.results.experiment import ExperimentResult

    result = ExperimentResult(source=SimulationExperiment.from_file(str(spec())))
    for asked, stated in ((False, SHARED), (True, DATASET)):
        (written,) = result.export(tmp_path / str(asked), subject_details=asked).rglob("*_experiment.yaml")
        assert _states(yaml.safe_load(written.read_text(encoding="utf-8"))["dataset"]) == _states(stated)


def test_a_frozen_experiment_does_not_state_the_condition_of_a_session(spec, tmp_path):
    """Checked on the record, since a run reads a session's condition as an expression and refuses words."""
    experiment = SimulationExperiment.from_file(str(spec()))
    experiment.dataset.subjects["01"].sessions["pre"].condition = "unmedicated"
    assert "unmedicated" not in experiment.freeze_yaml(tmp_path)
    assert "unmedicated" in experiment.freeze_yaml(tmp_path, subject_details=True)


CELLS = {"k": {"each_cell": "run", "space": {"Relaxation.k": {"explored_values": [1.0, 2.0]}}}}
"""A sweep whose every cell is a run of its own, gathered into one result."""


@pytest.mark.backend_tvboptim
@pytest.mark.parametrize("slots", [{}, {"explorations": CELLS}], ids=["one run", "gathered cells"])
def test_a_run_saves_no_detail_of_a_person_unless_asked(spec, tmp_path, caplog, slots):
    """Read as text over every file the run wrote, its containers included, and its log; the record still matches the study's file."""
    pytest.importorskip("tvboptim")
    path = spec(**slots)
    with caplog.at_level(logging.DEBUG, logger="tvbo"):
        printed = _cli("run", path, "-o", tmp_path / "shared", "--no-compress")
    files = [file for file in (tmp_path / "shared").rglob("*") if file.is_file()]
    said = printed.encode() + caplog.text.encode() + b"".join(file.read_bytes() for file in files)
    assert not [detail for detail in DETAILS if detail.encode() in said]
    (sidecar,) = (tmp_path / "shared").glob("*_result.yaml")
    assert _states(yaml.safe_load(sidecar.read_text(encoding="utf-8"))["dataset"]) == _states(SHARED)
    _cli("run", path, "-o", tmp_path / "asked", "--subject-details")
    asked = (tmp_path / "asked" / sidecar.name).read_text(encoding="utf-8")
    assert _states(yaml.safe_load(asked)["dataset"]) == _states(DATASET)
