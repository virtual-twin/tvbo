"""A run of one session of a subject: it reads that session's data, names its result by subject and session, and a session without a subject is refused."""

from __future__ import annotations

import numpy as np
import pytest

from tvbo import Network, SimulationExperiment

pytestmark = pytest.mark.backend_core

QUERY = {"atlas": "Toy", "desc": "FC", "suffix": "relmat"}
LABELS = ["A", "B"]
STRENGTH = {"pre": 1.0, "post": 0.5}


@pytest.fixture
def root(tmp_path):
    """One subject's FC for two sessions, stored as the `weight` layer, the coupling between its two nodes differing by session."""
    for session, strength in STRENGTH.items():
        w = strength * (np.ones((2, 2)) - np.eye(2))
        folder = tmp_path / "sub-01" / f"ses-{session}" / "func"
        folder.mkdir(parents=True)
        Network.from_matrix(w, w, labels=LABELS).save(folder / f"sub-01_ses-{session}_atlas-Toy_desc-FC_relmat.yaml")
    return tmp_path


def _experiment(root, subjects=("01",)):
    """An experiment fitting a two-node model to the FC of each of *subjects* under *root*."""
    w = np.ones((2, 2)) - np.eye(2)
    return SimulationExperiment(
        id=7,
        network=Network.from_matrix(w, w, labels=LABELS),
        dataset={"dataset_id": "toy", "bids_root": str(root), "subjects": [{"subject_id": subject} for subject in subjects]},
        observations={"fc_target": {"source": ["dataset.subject.weight"], "query": QUERY, "reconcile": "by_label"}},
    )


@pytest.mark.parametrize("session", STRENGTH)
def test_a_fit_target_is_read_from_the_running_session(root, session):
    target = _experiment(root).resolve_dataset_observations("01", session)["fc_target"]
    assert float(target.sel(node_i="A", node_j="B")) == STRENGTH[session]


def test_a_fit_target_of_a_subject_with_several_sessions_needs_one(root):
    with pytest.raises(ValueError, match="sessions post, pre.*--session"):
        _experiment(root).resolve_dataset_observations("01")


def test_the_gather_of_a_session_run_reads_that_sessions_node_labels(root):
    """Rendering the code of a session's run must not stop at the subject's other sessions."""
    experiment = _experiment(root)
    with pytest.raises(ValueError, match="sessions post, pre"):
        experiment.dataset_reconcile_indices()
    experiment._active_subject, experiment._active_session = "01", "post"
    assert experiment.dataset_reconcile_indices() == {"fc_target": [0, 1]}


def test_the_gather_of_a_subjects_run_reads_that_subjects_node_labels(root):
    """Another subject's sessions are no obstacle to a subject that has one file."""
    w = np.ones((2, 2)) - np.eye(2)
    folder = root / "sub-02" / "func"
    folder.mkdir(parents=True)
    Network.from_matrix(w, w, labels=LABELS).save(folder / "sub-02_atlas-Toy_desc-FC_relmat.yaml")
    experiment = _experiment(root, subjects=("01", "02"))
    with pytest.raises(ValueError, match="ambiguous for sub-01"):
        experiment.dataset_reconcile_indices()
    experiment._active_subject = "02"
    assert experiment.dataset_reconcile_indices() == {"fc_target": [0, 1]}


def test_a_session_without_a_subject_is_refused(root):
    with pytest.raises(ValueError, match="with the session 'pre' and no subject"):
        _experiment(root).run(active_session="pre")


def test_a_run_of_a_session_names_its_result_and_its_references_by_it(root):
    experiment = _experiment(root)
    experiment._active_subject, experiment._active_session = "01", "pre"
    assert experiment.get_result_stem().startswith("sub-01_ses-pre_exp-7_")
    assert experiment.get_network_stem().startswith("sub-01_ses-pre_exp-7_") and experiment.get_network_stem().endswith(
        "_network"
    )
    assert experiment._reference_context()["session"] == "pre"
