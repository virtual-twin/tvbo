"""A per-subject cohort is read per subject by a per-subject run, and as a whole cohort by everything else.

The fan-out writes one `sub-<id>_exp-<N>_…_result.h5` shard per subject into one directory. A per-subject experiment that sources another per-subject experiment (a forward run reading the same subject's fit) must get its own subject's shard; before this, `locate_exp_container` returned the first shard for every subject, so subject B's run silently used subject A's parameters. A study analysis, which has no subject of its own, gets the whole cohort stacked on a `subject` axis instead of one subject posing as the cohort.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr

from tvbo.specify.sources import dataref as dr
from tvbo.specify.sources.containers import AmbiguousContainerError, cohort_shards, locate_exp_container, saved_per_subject
from tvbo.specify.sources.result_records import source_producers


def _ref(**kw):
    """A minimal DataRef stand-in matching the resolver's duck-typing."""
    for key in ("experiment", "iri", "output", "sel", "reconcile", "analysis", "transform"):
        kw.setdefault(key, None)
    return SimpleNamespace(**kw)


def _shards(folder, prefixes):
    """Experiment 30's shard for each of *prefixes* in *folder*, the n-th holding the per-node estimate n."""
    for value, prefix in enumerate(prefixes, start=1):
        ds = xr.Dataset({"estimate__J_i": (("node",), np.full(4, float(value)))}, coords={"node": list("ABCD")})
        ds.to_netcdf(folder / f"{prefix}_exp-30_desc-Model_result.h5", engine="h5netcdf")
    return folder


@pytest.fixture
def cohort(tmp_path):
    """Three subjects' shards of experiment 30, each holding a per-node estimate that identifies its subject."""
    return _shards(tmp_path, ("sub-01", "sub-02", "sub-03"))


def test_a_subject_reads_its_own_shard(cohort):
    assert locate_exp_container(cohort, 30, subject="02").name == "sub-02_exp-30_desc-Model_result.h5"
    assert locate_exp_container(cohort, 30, subject="sub-03").name == "sub-03_exp-30_desc-Model_result.h5"


def test_a_subject_without_a_shard_is_refused(cohort):
    """Falling back to another subject's shard is the plausible wrong answer this exists to prevent."""
    with pytest.raises(FileNotFoundError, match="no shard for subject '99'"):
        locate_exp_container(cohort, 30, subject="99")


def test_a_source_is_not_looked_for_where_no_results_directory_is_known():
    """Reading whatever lies below the working directory would take another study's result."""
    with pytest.raises(FileNotFoundError, match="no results directory is known"):
        locate_exp_container(None, 30)


def test_a_group_source_serves_every_subject(tmp_path):
    """A per-subject fit warm-starts from ONE group fit, which carries no subject entity."""
    (tmp_path / "exp-34_desc-Model_result.h5").write_bytes(b"")
    assert locate_exp_container(tmp_path, 34, subject="02").name == "exp-34_desc-Model_result.h5"


def test_resolve_dataref_selects_the_subject(cohort):
    da = dr.resolve_dataref(_ref(experiment=30, output="J_i"), results_root=cohort, subject="03")
    assert da.dims == ("node",)
    np.testing.assert_array_equal(da.values, 3.0)


def test_without_a_subject_the_cohort_is_stacked(cohort):
    """An analysis reading a per-subject experiment sees every subject, keyed by id, not the first shard."""
    da = dr.resolve_dataref(_ref(experiment=30, output="J_i"), results_root=cohort)
    assert da.dims == ("subject", "node")
    assert list(da.subject.values) == ["01", "02", "03"]
    np.testing.assert_array_equal(da.sel(subject="02").values, 2.0)


@pytest.mark.parametrize("n_nodes", [4, 6])
def test_reconciling_a_stacked_cohort_leaves_subjects_named_like_nodes_in_place(tmp_path, n_nodes):
    """Subject identifiers that are also node labels stay subjects: only the node axis is laid out on the model's order."""
    subjects = ["1", "2", "3", "4"]
    nodes = [str(k + 1) for k in range(n_nodes)]
    for sid in subjects:
        ds = xr.Dataset({"estimate__J_i": (("node",), 10.0 * int(sid) + np.arange(n_nodes))}, coords={"node": nodes})
        ds.to_netcdf(tmp_path / f"sub-{sid}_exp-30_desc-Model_result.h5", engine="h5netcdf")
    ref = _ref(experiment=30, output="J_i", reconcile="by_label")
    da = dr.resolve_dataref(ref, results_root=tmp_path, node_order=lambda: (nodes[::-1], {}))
    assert da.dims == ("subject", "node")
    assert list(da.subject.values) == subjects and list(da.node.values) == nodes[::-1]
    np.testing.assert_array_equal(da.sel(subject="2").values, 20.0 + np.arange(n_nodes)[::-1])


def test_a_single_run_is_not_stacked(tmp_path):
    xr.Dataset({"g": (("node",), np.arange(3.0))}).to_netcdf(tmp_path / "exp-5_desc-M_result.h5", engine="h5netcdf")
    da = dr.resolve_dataref(_ref(experiment=5, output="g"), results_root=tmp_path)
    assert da.dims == ("node",)


def test_cohort_shards_is_none_for_a_single_run(tmp_path, cohort):
    (tmp_path / "exp-5_desc-M_result.h5").write_bytes(b"")
    assert cohort_shards(tmp_path, 5) is None
    assert list(cohort_shards(cohort, 30)) == ["01", "02", "03"]


@pytest.fixture
def sessions(tmp_path):
    """Experiment 30's shards of subject 01 for two sessions and of subject 02 for one, each holding an estimate that identifies its run."""
    return _shards(tmp_path, ("sub-01_ses-pre", "sub-01_ses-6month", "sub-02_ses-pre"))


def test_a_session_reads_its_own_shard_of_its_subject(sessions):
    assert locate_exp_container(sessions, 30, subject="01", session="pre").name.startswith("sub-01_ses-pre_")
    da = dr.resolve_dataref(_ref(experiment=30, output="J_i"), results_root=sessions, subject="01", session="ses-6-month")
    assert da.dims == ("node",)
    np.testing.assert_array_equal(da.values, 2.0)


def test_a_subject_with_one_session_is_read_without_naming_it(sessions):
    assert locate_exp_container(sessions, 30, subject="02").name.startswith("sub-02_ses-pre_")


def test_several_sessions_of_a_subject_with_none_named_are_refused_by_name(sessions):
    """Reading the first would bind one session's run to another's result."""
    with pytest.raises(AmbiguousContainerError, match="one per session \\(ses-6month, ses-pre\\)"):
        locate_exp_container(sessions, 30, subject="01")


def test_a_session_without_a_shard_is_refused(sessions):
    with pytest.raises(FileNotFoundError, match="no shard for session 'post' of subject '01'.*it has ses-6month, ses-pre"):
        locate_exp_container(sessions, 30, subject="01", session="post")
    with pytest.raises(FileNotFoundError, match="no shard for session '6month' of subject '02'"):
        locate_exp_container(sessions, 30, subject="02", session="6month")


def test_a_subjects_shard_without_a_session_serves_every_session_of_that_subject(cohort):
    """As a group source serves every subject: a fit run once per subject warm-starts each of its sessions."""
    assert locate_exp_container(cohort, 30, subject="02", session="pre").name == "sub-02_exp-30_desc-Model_result.h5"


def test_a_session_without_a_shard_reads_the_subjects_shard_without_a_session(sessions):
    """A subject fitted once and again for one session: every other session, and a run of the subject as a whole, still reads the fit of the subject."""
    shared = sessions / "sub-01_exp-30_desc-Model_result.h5"
    (sessions / "sub-02_ses-pre_exp-30_desc-Model_result.h5").rename(shared)
    assert locate_exp_container(sessions, 30, subject="01", session="post") == shared
    assert locate_exp_container(sessions, 30, subject="01") == shared
    assert locate_exp_container(sessions, 30, subject="01", session="pre").name.startswith("sub-01_ses-pre_")


def test_shards_by_session_are_one_run_and_are_not_stacked(sessions):
    assert saved_per_subject(sessions, 30)
    with pytest.raises(AmbiguousContainerError, match="stacking over subject and session is not supported"):
        dr.resolve_dataref(_ref(experiment=30, output="J_i"), results_root=sessions)


def test_source_producers_reads_the_declared_algorithm_order(tmp_path):
    """A forward run that declares no algorithm reads which one the source finished with from the source's own sidecar."""
    h5 = tmp_path / "exp-34_desc-M_result.h5"
    h5.write_bytes(b"")
    h5.with_suffix(".yaml").write_text("algorithms:\n  fic: {name: fic}\n  fic_eib: {name: fic_eib}\n", encoding="utf-8")
    assert source_producers(h5) == ["fic_eib", "fic"]
    assert source_producers(tmp_path / "missing.h5") == []
