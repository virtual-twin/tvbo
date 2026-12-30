"""A cohort is a named subset of a dataset's subjects, and a reference to it reads each member's own file.

Three things are held here. A cohort read returns every member on a ``subject`` axis, aligned by node label, and inside a per-subject run only that run's own member. A group-level quantity over a cohort is an ordinary equation analysis that uses it, whose container is pinned to the cohort's members. And a network can declare where a layer and a transform argument come from, so a normalisation that depends on the whole cohort is stated in the recipe and applied on read to raw per-subject connectomes.

The worked case is a cohort-relative connectome normalisation: keep the pairs connected in at least a given share of members, scale by the largest square-rooted cohort-mean weight among them, and zero the rest. Every expected value is computed directly in numpy from the same raw matrices.
"""

from __future__ import annotations

import copy
import shutil

import h5py
import numpy as np
import pytest
import xarray as xr
import yaml

pytest.importorskip("jax")

from tvbo import Network  # noqa: E402
from tvbo.run.analysis.container import container_path
from tvbo.run.analysis.execute import run_analyses, run_analysis
from tvbo.run.analysis.order import used_cohorts
from tvbo.run.study.errors import StudyRunError
from tvbo.run.study.manifest import analysis_fingerprint  # noqa: E402
from tvbo.specify.datamodel import Analysis, DataRef, Dataset  # noqa: E402
from tvbo.specify.sources import cohort, dataref
from tvbo.specify.sources.containers import locate_analysis_container, locate_exp_container
from tvbo.specify.sources.matrix_io import read_matrix  # noqa: E402
from tvbo.specify.sources.node_order import reconcile_mode
from tvbo.specify.sources.result_records import sidecar_path  # noqa: E402

LABELS = ["A", "B", "C", "D"]
QUERY = {"atlas": "Toy", "desc": "SC", "suffix": "relmat"}
MEMBERS = ["01", "02", "03", "04"]
SHUFFLED = "03"
OUTSIDER = "05"


def _raw(subject: str):
    """Symmetric raw weights and lengths for one subject, with a pair that only some subjects connect."""
    rng = np.random.default_rng(int(subject))
    w = np.triu(rng.uniform(1.0, 400.0, (4, 4)), 1).astype(np.float32)
    if subject in ("02", "04"):
        w[0, 3] = 0.0
    if subject == "02":
        w[1, 2] = 0.0
    length = np.triu(rng.uniform(10.0, 150.0, (4, 4)), 1).astype(np.float32)
    return w + w.T, length + length.T


def _write_subject(root, subject: str, order=None, atlas: str = "Toy", labels=LABELS):
    """Save one subject's connectome under a BIDS datatype folder, optionally with its nodes stored in another order or under other labels."""
    w, length = _raw(subject)
    order = list(range(4)) if order is None else order
    net = Network.from_matrix(
        weights=w[np.ix_(order, order)], lengths=length[np.ix_(order, order)], labels=[labels[i] for i in order]
    )
    folder = root / f"sub-{subject}" / "dwi"
    folder.mkdir(parents=True, exist_ok=True)
    net.save(folder / f"sub-{subject}_atlas-{atlas}_desc-SC_relmat.yaml")


@pytest.fixture
def root(tmp_path):
    """Five subjects' raw connectomes; one is stored with its nodes permuted and each carries a decoy of another atlas."""
    data = tmp_path / "structural_connectomes"
    for subject in [*MEMBERS, OUTSIDER]:
        _write_subject(data, subject, order=[2, 0, 3, 1] if subject == SHUFFLED else None)
        _write_subject(data, subject, atlas="Decoy")
    return data


def _dataset(root, members=MEMBERS, **extra):
    return Dataset(
        dataset_id="toy_sc", bids_root=str(root), cohorts=[{"cohort_id": "four", "members": list(members)}], **extra
    )


def _member(output: str, **extra):
    return {"cohort": "four", "query": QUERY, "output": output, **extra}


def _stack(layer: int):
    return np.stack([_raw(s)[layer] for s in MEMBERS]).astype(float)


def test_a_cohort_read_stacks_its_members_by_label_in_declared_order(root):
    da = dataref.resolve_dataref(DataRef(**_member("weight")), datasets=[_dataset(root)])
    assert da.dims == ("subject", "node_i", "node_j")
    assert list(da["subject"].values) == MEMBERS and list(da["node_i"].values) == LABELS
    np.testing.assert_array_equal(da.values, _stack(0))


def test_member_order_is_the_cohorts_not_the_directory_listing(root):
    reverse = MEMBERS[::-1]
    da = dataref.resolve_dataref(DataRef(**_member("weight")), datasets=[_dataset(root, reverse)])
    assert list(da["subject"].values) == reverse
    np.testing.assert_array_equal(da.values, _stack(0)[::-1])


def test_reconciling_a_cohort_read_leaves_members_named_like_nodes_in_declared_order(tmp_path):
    """Member identifiers that are also node labels stay members: only the node axes are laid out on the model's order."""
    data = tmp_path / "numbered_nodes"
    for subject in MEMBERS:
        _write_subject(data, subject, labels=MEMBERS)
    ref = DataRef(**_member("weight", reconcile="by_label"))
    da = dataref.resolve_dataref(ref, datasets=[_dataset(data)], node_order=lambda: (MEMBERS[::-1], {}))
    assert list(da["subject"].values) == MEMBERS and list(da["node_i"].values) == MEMBERS[::-1]
    np.testing.assert_array_equal(da.values, _stack(0)[:, ::-1, ::-1])


def test_a_run_reads_its_own_member_and_refuses_a_subject_outside_the_cohort(root):
    one = dataref.resolve_dataref(DataRef(**_member("length")), datasets=[_dataset(root)], subject="sub-02")
    assert one.dims == ("node_i", "node_j")
    np.testing.assert_array_equal(one.values, _raw("02")[1])
    with pytest.raises(LookupError, match="not a member of cohort 'four'"):
        dataref.resolve_dataref(DataRef(**_member("length")), datasets=[_dataset(root)], subject=OUTSIDER)


def test_an_undeclared_or_twice_declared_cohort_is_named_in_the_error(root):
    with pytest.raises(LookupError, match=r"not declared by any dataset.*\['four'\]"):
        dataref.resolve_dataref(DataRef(cohort="five", query=QUERY, output="weight"), datasets=[_dataset(root)])
    other = Dataset(dataset_id="toy_sc_copy", bids_root=str(root), cohorts=[{"cohort_id": "four", "members": MEMBERS}])
    with pytest.raises(LookupError, match="declared by 2 datasets"):
        dataref.resolve_dataref(DataRef(**_member("weight")), datasets=[_dataset(root), other])
    # One dataset reached twice, as an experiment's own that its study also lists, is one declaration.
    assert cohort.find_cohort([_dataset(root), _dataset(root)], "four")[0].dataset_id == "toy_sc"
    with pytest.raises(ValueError, match="one WHERE"):
        dataref.resolve_dataref(DataRef(experiment=3, **_member("weight")), datasets=[_dataset(root)])


def test_a_member_the_dataset_does_not_list_is_refused(root):
    listed = _dataset(root, subjects=[{"subject_id": s} for s in MEMBERS[:3]])
    with pytest.raises(ValueError, match="does not list as subjects"):
        dataref.resolve_dataref(DataRef(**_member("weight")), datasets=[listed])


def test_a_query_matching_several_of_a_subjects_files_is_refused(root):
    with pytest.raises(ValueError, match="ambiguous for sub-01"):
        cohort.subject_file(root, "01", {"desc": "SC"}, "relmat")
    assert cohort.subject_file(root, "sub-01", {"atlas": "Toy", "desc": "SC"}, "relmat").parent.name == "dwi"


SESSION_SCALE = {"pre": 1.0, "post": 2.0}


@pytest.fixture
def two_sessions(tmp_path):
    """Subject 01 with one connectome per session, the second session's weights doubled, and subject 02 with one that carries no session."""
    data = tmp_path / "sessions"
    w, length = _raw("01")
    for session, scale in SESSION_SCALE.items():
        folder = data / "sub-01" / f"ses-{session}" / "dwi"
        folder.mkdir(parents=True)
        net = Network.from_matrix(weights=scale * w, lengths=length, labels=LABELS)
        net.save(folder / f"sub-01_ses-{session}_atlas-Toy_desc-SC_relmat.yaml")
    _write_subject(data, "02")
    return data


def _both(root):
    return Dataset(dataset_id="toy_sessions", bids_root=str(root), cohorts=[{"cohort_id": "four", "members": ["01", "02"]}])


def test_a_run_of_a_session_reads_that_sessions_file_of_its_subject(two_sessions):
    for session, scale in SESSION_SCALE.items():
        one = dataref.resolve_dataref(
            DataRef(**_member("weight")), datasets=[_both(two_sessions)], subject="01", session=session
        )
        np.testing.assert_array_equal(one.values, np.float32(scale) * _raw("01")[0])


def test_a_file_without_a_session_serves_every_session_of_its_subject(two_sessions):
    one = dataref.resolve_dataref(DataRef(**_member("weight")), datasets=[_both(two_sessions)], subject="02", session="post")
    np.testing.assert_array_equal(one.values, _raw("02")[0])


def test_a_query_that_fixes_the_session_is_read_as_written_whichever_session_runs(two_sessions):
    """A follow-up session's run reads the baseline connectome by naming its session in the query."""
    baseline = DataRef(**_member("weight", query={**QUERY, "session": "pre"}))
    one = dataref.resolve_dataref(baseline, datasets=[_both(two_sessions)], subject="01", session="post")
    np.testing.assert_array_equal(one.values, _raw("01")[0])


def test_several_sessions_with_none_running_are_refused_naming_them(two_sessions):
    with pytest.raises(ValueError, match="ambiguous for sub-01.*sessions post, pre.*--session"):
        dataref.resolve_dataref(DataRef(**_member("weight")), datasets=[_both(two_sessions)], subject="01")


def test_a_session_its_subject_has_no_file_of_is_refused(two_sessions):
    with pytest.raises(FileNotFoundError, match="sub-01 of session 'rest'.*ses-post, ses-pre"):
        dataref.resolve_dataref(DataRef(**_member("weight")), datasets=[_both(two_sessions)], subject="01", session="rest")


def test_a_pinned_member_is_read_the_same_whichever_session_runs(two_sessions):
    """The running session is its own subject's: it does not choose among another member's files."""
    pinned = DataRef(**_member("weight", sel={"subject": "01"}))
    with pytest.raises(ValueError, match="ambiguous for sub-01"):
        dataref.resolve_dataref(pinned, datasets=[_both(two_sessions)], subject="02", session="post")


def test_a_member_named_by_another_result_is_read_as_a_written_one(root, tmp_path):
    """`sel: {subject: {used: ...}}` reads the one member that result names, whichever subject runs."""
    xr.Dataset({"observation__member": ((), "02")}).to_netcdf(container_path("drawn", tmp_path), engine="h5netcdf")
    referenced = DataRef(**_member("length", sel={"subject": {"used": {"analysis": "drawn", "output": "member"}}}))
    read = dataref.resolve_dataref(referenced, datasets=[_dataset(root)], results_root=tmp_path, subject="sub-03")
    np.testing.assert_array_equal(read.values, _raw("02")[1])


@pytest.mark.parametrize("drawn", [True, False], ids=["result-there", "result-not-run-yet"])
def test_validate_reads_a_member_named_by_another_result_as_its_run_does(root, tmp_path, drawn):
    """`tvbo validate study` reads the member `sel: {subject: {used: ...}}` takes from `drawn` as the run does, before the member's files are looked for: the analysis passes where `drawn` was run, as its run does, and waits for `drawn` where it was not."""
    from types import SimpleNamespace

    from tvbo.report.checks import study as study_checks

    if drawn:
        xr.Dataset({"observation__member": ((), "02")}).to_netcdf(container_path("drawn", tmp_path), engine="h5netcdf")
    picked = _member("length", sel={"subject": {"used": {"analysis": "drawn", "output": "member"}}})
    analyses = [
        Analysis(name="drawn", callable={"module": "numpy", "name": "mean"}, arguments={"a": {"value": 1}}),
        Analysis(name="picked", callable={"module": "numpy", "name": "mean"}, arguments={"a": {"used": picked}}),
    ]
    study = SimpleNamespace(experiments=[], analyses=analyses, datasets=[_dataset(root)])
    assert study_checks.binding_problems(study, tmp_path) == ([], 0, 0 if drawn else 1)
    if drawn:
        run_analysis(analyses[1], tmp_path, datasets=[_dataset(root)])


def _analyses():
    common = {
        "execution": {"backend": "tvboptim"},
        "aggregate": {"over": "subject", "type": "mean"},
        "arguments": {"weight": {"used": _member("weight")}},
    }
    return [
        Analysis(name="toy_mean", equation={"rhs": "weight"}, **common),
        Analysis(name="toy_presence", equation={"rhs": "Ne(weight, 0)"}, **common),
    ]


def test_cohort_aggregates_are_equation_analyses_at_the_declared_precision(root, tmp_path):
    mean_path, presence_path = run_analyses(_analyses(), tmp_path / "results", datasets=[_dataset(root)])
    mean = xr.open_dataset(mean_path, engine="h5netcdf")["observation__toy_mean"].load()
    presence = xr.open_dataset(presence_path, engine="h5netcdf")["observation__toy_presence"].load()
    assert mean.dims == ("node_i", "node_j") and list(mean["node_i"].values) == LABELS
    assert mean.dtype == np.float64
    np.testing.assert_array_equal(mean.values, _stack(0).mean(0))
    np.testing.assert_array_equal(presence.values, (_stack(0) != 0).mean(0))
    assert presence.values[0, 3] == 0.5 and presence.values[1, 2] == 0.75


def test_the_container_states_its_equation_and_its_cohort(root, tmp_path):
    (path, _) = run_analyses(_analyses(), tmp_path / "results", datasets=[_dataset(root)])
    record = yaml.safe_load(sidecar_path(path).read_text())
    assert record["equation"] == {"rhs": "weight"} and record["aggregate"] == {"over": "subject", "type": "mean"}
    assert "callable" not in record
    assert record["arguments"]["weight"]["used"] == {
        "cohort": "four",
        "output": "weight",
        "query": {"atlas": "Toy", "desc": "SC", "suffix": "relmat"},
    }
    assert record["cohorts"] == {"four": {"dataset": "toy_sc", "n_members": 4}}


def test_changing_a_cohorts_members_changes_the_analysis_digest(root):
    analysis = _analyses()[0]
    four = used_cohorts(analysis, [_dataset(root)])
    three = used_cohorts(analysis, [_dataset(root, MEMBERS[:3])])
    assert analysis_fingerprint(analysis, four) != analysis_fingerprint(analysis, three)
    assert analysis_fingerprint(analysis, {}) == analysis_fingerprint(analysis)


def test_verify_names_an_analysis_whose_cohort_the_spec_no_longer_declares(root, tmp_path):
    """A cohort renamed after its container was written is one problem ``verify`` reports for that analysis, not a traceback."""
    from types import SimpleNamespace

    from tvbo.run.study.manifest import stale_or_missing_analyses

    results = tmp_path / "results"
    analyses = _analyses()[:1]
    run_analyses(analyses, results, datasets=[_dataset(root)])
    renamed = Dataset(dataset_id="toy_sc", bids_root=str(root), cohorts=[{"cohort_id": "renamed", "members": MEMBERS}])

    problems = stale_or_missing_analyses(
        SimpleNamespace(analyses=analyses, datasets=[renamed]), results, tmp_path / "spec.yaml"
    )

    assert len(problems) == 1 and problems[0].startswith("toy_mean: ") and "four" in problems[0]


KEEP = "cohort_presence >= min_presence"
WEIGHT_RULE = f"Piecewise((sqrt(weight) / max(sqrt(cohort_mean), {KEEP}) / 10, {KEEP}), (0, True))"
LENGTH_RULE = f"Piecewise((length, {KEEP}), (0, True))"


def _network_spec(min_presence: float = 0.75):
    """A model network on its own node order whose layers are the bound subject's and whose transforms read the cohort aggregates."""
    aggregates = {
        "cohort_mean": {"used": {"analysis": "toy_mean", "output": "toy_mean", "reconcile": "by_label"}},
        "cohort_presence": {"used": {"analysis": "toy_presence", "output": "toy_presence", "reconcile": "by_label"}},
        "min_presence": {"value": min_presence},
    }
    return {
        "nodes": [{"id": i, "label": lbl} for i, lbl in enumerate(reversed(LABELS))],
        "edges": [
            {"label": "weight", "used": _member("weight", reconcile="by_label")},
            {"label": "length", "used": _member("length", reconcile="by_label")},
        ],
        "transforms": [
            {"name": "weight", "equation": {"rhs": WEIGHT_RULE}, "arguments": aggregates},
            {
                "name": "length",
                "equation": {"rhs": LENGTH_RULE},
                "arguments": {k: v for k, v in aggregates.items() if k != "cohort_mean"},
            },
        ],
    }


def _expected(subject: str, min_presence: float = 0.75):
    """The normalisation evaluated directly, on the model network's reversed node order."""
    w, length = (m.astype(float)[::-1, ::-1] for m in _raw(subject))
    stack = _stack(0)[:, ::-1, ::-1]
    keep = (stack != 0).mean(0) >= min_presence
    scale = np.sqrt(np.where(keep, stack.mean(0), 0.0)).max()
    return np.where(keep, np.sqrt(w) / scale / 10.0, 0.0), np.where(keep, length, 0.0), w


@pytest.fixture
def results(root, tmp_path):
    out = tmp_path / "results"
    run_analyses(_analyses(), out, datasets=[_dataset(root)])
    return out


@pytest.mark.parametrize("subject", ["01", SHUFFLED])
def test_a_declared_rule_normalises_the_bound_subject_on_read(root, results, subject):
    net = Network(**_network_spec()).bind_references(subject=subject, datasets=[_dataset(root)], results_root=results)
    weight, length, raw = _expected(subject)
    np.testing.assert_allclose(net.matrix("weight", format="dense"), weight, rtol=1e-6, atol=0)
    np.testing.assert_array_equal(net.matrix("length", format="dense"), length)
    np.testing.assert_array_equal(net.matrix("weight", format="dense", apply_transforms=False), raw)
    assert net.matrix("weight", format="dense")[3, 0] == 0.0 and raw[3, 0] != 0.0


def test_rebinding_another_subject_rereads_every_sourced_layer(root, results):
    net = Network(**_network_spec())
    for subject in ("01", "04", "01"):
        net.bind_references(subject=subject, datasets=[_dataset(root)], results_root=results)
        np.testing.assert_allclose(net.matrix("weight", format="dense"), _expected(subject)[0], rtol=1e-6)


def test_the_threshold_is_the_declared_argument(root, results):
    net = Network(**_network_spec(min_presence=0.5)).bind_references(
        subject="01", datasets=[_dataset(root)], results_root=results
    )
    np.testing.assert_allclose(net.matrix("weight", format="dense"), _expected("01", 0.5)[0], rtol=1e-6)
    assert net.matrix("weight", format="dense")[3, 0] != 0.0


def test_a_sourced_layer_with_nothing_bound_raises_instead_of_reading_something_else(root, results):
    net = Network(**_network_spec())
    with pytest.raises(LookupError, match="not declared by any dataset"):
        net.matrix("weight", format="dense")
    net.bind_references(datasets=[_dataset(root)], results_root=results)
    with pytest.raises(ValueError, match="no subject bound"):
        net.matrix("weight", format="dense")


GROUP = np.arange(16, dtype=float).reshape(4, 4)


def _over_a_group_companion(tmp_path, *edges):
    """A network spec naming a saved group connectome as its ``data_file`` (weights ``GROUP``, lengths ``GROUP + 100``, on the model's node order), with *edges* authored over it."""
    Network.from_matrix(weights=GROUP, lengths=GROUP + 100.0, labels=LABELS[::-1]).save(tmp_path / "group_relmat.yaml")
    base = yaml.safe_load((tmp_path / "group_relmat.yaml").read_text())
    return {**base, "data_file": str(tmp_path / base["data_file"]), "edges": list(edges)}


def test_an_authored_layer_survives_on_a_network_that_also_names_a_data_file(root, results, tmp_path):
    spec = _over_a_group_companion(tmp_path, _network_spec()["edges"][0], {"label": "length"})
    net = Network(**spec).bind_references(subject="01", datasets=[_dataset(root)], results_root=results)
    np.testing.assert_array_equal(net.matrix("weight", format="dense"), _expected("01")[2])
    np.testing.assert_array_equal(net.matrix("length", format="dense"), GROUP + 100.0)


def test_reading_a_companion_layer_asks_nothing_of_a_sourced_one(root, tmp_path):
    net = Network(**_over_a_group_companion(tmp_path, _network_spec()["edges"][0], {"label": "length"}))
    np.testing.assert_array_equal(net.matrix("length", format="dense"), GROUP + 100.0)
    assert net.sources_layer("weight") and not net.sources_layer("length") and net.declares_references()
    with pytest.raises(LookupError, match="not declared by any dataset"):
        net.matrix("weight", format="dense")


def _sourced_as_declared_weights(tmp_path, root, results):
    """The group companion's network with its weight layer declared as ``sc``, the edge its ``primary_weight`` names, bound to subject 01."""
    spec = _over_a_group_companion(tmp_path, {**_network_spec()["edges"][0], "label": "sc"})
    return Network(**spec, primary_weight="sc").bind_references(subject="01", datasets=[_dataset(root)], results_root=results)


def _frozen_as_declared_weights(tmp_path, root, results):
    """`_sourced_as_declared_weights` after its weights were read, saved, and loaded again with nothing bound."""
    net = _sourced_as_declared_weights(tmp_path, root, results)
    net.matrix("weight")
    net.save(tmp_path / "frozen_network.yaml")
    return Network.from_file(tmp_path / "frozen_network.yaml")


def test_a_sourced_layer_replaces_the_companions_under_the_other_name_of_the_weights(root, results, tmp_path):
    """``sc`` is the weight layer, so the companion's ``weight`` leaves the edges and its other layers stay."""
    net = _sourced_as_declared_weights(tmp_path, root, results)
    assert sorted(str(edge.label) for edge in net.edges) == ["length", "sc"]
    np.testing.assert_array_equal(net.matrix("length", format="dense"), GROUP + 100.0)


def test_a_run_materialises_the_sourced_layer_and_not_the_companions_other_name_for_it(root, results, tmp_path):
    net = _sourced_as_declared_weights(tmp_path, root, results)
    np.testing.assert_array_equal(net.materialize("weight").arrays["edges/weight"], _expected("01")[2])


def test_a_frozen_companion_holds_the_sourced_layer_and_not_the_one_it_replaced(root, results, tmp_path):
    back = _frozen_as_declared_weights(tmp_path, root, results)
    with h5py.File(tmp_path / "frozen_network.h5") as companion:
        assert sorted(companion["edges"]) == ["length", "sc"]
    back.bind_references(subject="01", datasets=[_dataset(root)], results_root=results)
    np.testing.assert_array_equal(back.materialize("weight").arrays["edges/weight"], _expected("01")[2])


def test_a_frozen_network_holds_the_layers_its_companion_stores(root, results, tmp_path):
    """Without the cohort at hand, a layer a run read is the matrix it froze; a reference the companion holds nothing for stays."""
    back = _frozen_as_declared_weights(tmp_path, root, results)
    with pytest.raises(LookupError, match="cohort 'four' is not declared"):
        back.matrix("weight")
    assert back.hold_stored_layers() == ["sc"] and back.unread_sourced_layers() == []
    np.testing.assert_array_equal(back.materialize("weight").arrays["edges/weight"], _expected("01")[2])

    Network(**_network_spec()).save(tmp_path / "spec_network.yaml")
    spec = Network.from_file(tmp_path / "spec_network.yaml")
    assert spec.hold_stored_layers() == [] and spec.unread_sourced_layers() == ["weight", "length"]


def test_a_sourced_layer_beats_the_one_a_graph_generator_builds(root, results):
    spec = _network_spec()
    net = Network(nodes=spec["nodes"], edges=[spec["edges"][0]], graph_generator={"name": "ring", "type": "Cycle"})
    net.bind_references(subject="01", datasets=[_dataset(root)], results_root=results)
    np.testing.assert_array_equal(net.matrix("weight", format="dense"), _expected("01")[2])


def test_a_frozen_reference_reopens_its_companion_when_explicit_edges_sit_beside_an_unread_layer(root, results, tmp_path):
    """The reference carries template edges only, so the reload reads the stored layer and the explicit edges from the companion and the unread layer per run."""
    from tvbo.specify.records import to_dict

    spec = _network_spec()
    explicit = [{"source": 0, "target": 1, "weight": 0.5}, {"source": 2, "target": 3, "weight": 0.25}]
    net = Network(nodes=spec["nodes"], edges=[*explicit, spec["edges"][1]])
    net.set_matrix("gain", GROUP)
    net.save(tmp_path / "network.yaml")

    ref = net.as_data_file_reference(str(tmp_path / "network.h5"))
    assert [str(edge.label) for edge in ref.edges] == ["length", "gain"]
    back = Network(**to_dict(ref))
    np.testing.assert_array_equal(back.matrix("gain", format="dense"), GROUP)
    np.testing.assert_array_equal(back.matrix("weight", format="dense"), net.matrix("weight", format="dense"))
    back.bind_references(subject="01", datasets=[_dataset(root)], results_root=results)
    np.testing.assert_array_equal(back.matrix("length", format="dense"), _raw("01")[1][::-1, ::-1])


def test_one_argument_name_means_one_reference_within_a_chain(root):
    spec = _network_spec()
    second = {"name": "cohortScale", "output": "weight", "equation": {"rhs": "weight * cohort_mean"}, "arguments": {}}
    second["arguments"]["cohort_mean"] = {"used": {"analysis": "toy_presence", "output": "toy_presence"}}
    spec["transforms"].insert(1, second)
    with pytest.raises(ValueError, match="'cohort_mean' twice with different `used:` references"):
        Network(**spec).sourced_transform_arguments("weight")
    assert sorted(Network(**_network_spec()).sourced_transform_arguments("weight")) == ["cohort_mean", "cohort_presence"]
    assert list(Network(**_network_spec()).sourced_transform_arguments("length")) == ["cohort_presence"]


def _study_file(root, tmp_path, dataset=None, observations=None, **network_extra):
    """A study whose one experiment relaxes ``dx/dt = 1 - x + sum_j w_ij x_j`` on the bound subject's normalised connectome, optionally with its own *dataset* of subjects to fan over and *observations*."""
    spec = {
        "key": "ToyCohort",
        "datasets": [yaml.safe_load(yaml.safe_dump({"dataset_id": "toy_sc", "bids_root": str(root)}))],
        "experiments": [
            {
                "id": 1,
                "label": "relaxation on the subject's own connectome",
                "dynamics": {
                    "name": "Relaxation",
                    "system_type": "continuous",
                    "output": ["x"],
                    "coupling_inputs": {"c": {}},
                    "state_variables": {
                        "x": {"equation": {"rhs": "1 - x + c"}, "initial_value": 0.0, "coupling_variable": True}
                    },
                },
                "network": {
                    **_network_spec(),
                    **network_extra,
                    "coupling": {
                        "c": {
                            "delayed": False,
                            "incoming_states": ["x"],
                            "pre_expression": {"rhs": "x"},
                            "post_expression": {"rhs": "gx"},
                        }
                    },
                },
                "integration": {"method": "heun", "step_size": 0.05, "duration": 40.0, "transient_time": 0.0, "unit": "ms"},
                "execution": {"precision": "float64"},
            }
        ],
    }
    spec["datasets"][0]["cohorts"] = [{"cohort_id": "four", "members": list(MEMBERS)}]
    if dataset is not None:
        spec["experiments"][0]["dataset"] = dataset
    if observations is not None:
        spec["experiments"][0]["observations"] = observations
    path = tmp_path / "ToyCohort.yaml"
    path.write_text(yaml.safe_dump(spec, sort_keys=False))
    return path


def test_generated_solver_code_takes_cohort_arguments_from_its_run_and_needs_no_subject_to_render(root, tmp_path):
    pytest.importorskip("tvboptim")
    from tvbo import SimulationStudy

    experiment = SimulationStudy.from_file(str(_study_file(root, tmp_path))).get_experiment(1)
    code = experiment.render("tvboptim")
    assert (
        'cohort_mean = _network_datum("cohort_mean")' in code and 'cohort_presence = _network_datum("cohort_presence")' in code
    )
    assert "DenseGraph(" in code

    plain = SimulationStudy.from_file(str(_study_file(root, tmp_path, transforms=[]))).get_experiment(1)
    assert "_network_datum" not in plain.render("tvboptim") and "_NETWORK_DATA" not in plain.render("tvboptim")


@pytest.mark.parametrize("subject", ["01", SHUFFLED])
def test_a_per_subject_run_integrates_that_subjects_normalised_connectome(root, results, tmp_path, subject):
    pytest.importorskip("tvboptim")
    from tvbo import SimulationStudy

    experiment = SimulationStudy.from_file(str(_study_file(root, tmp_path))).get_experiment(1)
    result = experiment.run(format="tvboptim", active_subject=subject, results_root=results)
    settled = np.asarray(result.integration.data.isel(time=-1)).ravel()
    weight = _expected(subject)[0]
    np.testing.assert_allclose(settled, np.linalg.solve(np.eye(4) - weight, np.ones(4)), rtol=1e-6)
    assert not np.allclose(settled, np.linalg.solve(np.eye(4) - _expected("02")[0], np.ones(4)), rtol=1e-3)


def test_a_run_of_a_session_saves_a_shard_named_by_subject_and_session(root, results, tmp_path):
    """The subject's connectome carries no session, so it serves the session that runs; the result is the session's own."""
    pytest.importorskip("tvboptim")
    from tvbo import SimulationStudy

    experiment = SimulationStudy.from_file(str(_study_file(root, tmp_path))).get_experiment(1)
    result = experiment.run(format="tvboptim", active_subject="01", active_session="pre", results_root=results)
    settled = np.asarray(result.integration.data.isel(time=-1)).ravel()
    np.testing.assert_allclose(settled, np.linalg.solve(np.eye(4) - _expected("01")[0], np.ones(4)), rtol=1e-6)

    result.save(str(tmp_path / "out"))
    name = "sub-01_ses-pre_exp-1_model-Relaxation_result.h5"
    assert (tmp_path / "out" / name).is_file() and (tmp_path / "out" / name).with_suffix(".yaml").is_file()
    assert locate_exp_container(tmp_path / "out", 1, subject="01", session="pre").name == name


def test_a_run_with_no_subject_refuses_a_connectome_that_is_one_subjects(root, results, tmp_path):
    pytest.importorskip("tvboptim")
    from tvbo import SimulationStudy

    experiment = SimulationStudy.from_file(str(_study_file(root, tmp_path))).get_experiment(1)
    with pytest.raises(ValueError, match="no subject bound"):
        experiment.run(format="tvboptim", results_root=results)
    with pytest.raises(LookupError, match="not a member of cohort 'four'"):
        experiment.run(format="tvboptim", active_subject=OUTSIDER, results_root=results)


THREE_NODES = {
    "nodes": [{"id": i, "label": lbl} for i, lbl in enumerate(LABELS[:3])],
    "edges": [{"label": "length", "used": _member("length", reconcile="none")}],
    "transforms": [],
}


@pytest.mark.parametrize(
    ("subject", "network_extra", "error", "message"),
    [
        pytest.param(OUTSIDER, {}, LookupError, "not a member of cohort 'four'", id="a-subject-outside-the-cohort"),
        pytest.param("01", THREE_NODES, ValueError, r"shape \(4, 4\) for a network of 3 nodes", id="another-shape"),
    ],
)
def test_configure_raises_what_a_bound_length_layer_cannot_read(
    root, results, tmp_path, subject, network_extra, error, message
):
    """Declared delay flags stand while no run has bound the network, and its longest delay reads as none; once one has, lengths that cannot be read are an error at configure instead of a skipped step."""
    from tvbo import SimulationStudy

    experiment = SimulationStudy.from_file(str(_study_file(root, tmp_path, **network_extra))).get_experiment(1)
    experiment = experiment.elaborate()
    assert experiment.integration.delayed
    assert experiment.max_delay == 0.0 and experiment.horizon == 1
    experiment._active_subject = subject
    experiment.bind_network_references(results_root=results)
    with pytest.raises(error, match=message):
        experiment = experiment.elaborate()


LISTED = ["04", OUTSIDER, "01", "07"]


def _fan_out_experiment(root, tmp_path, fc_root=None, **network_extra):
    """The relaxation experiment with its own dataset listing two cohort members and two subjects outside the cohort, fitting each subject's FC under *fc_root* when one is given."""
    from tvbo import SimulationStudy

    dataset = {"dataset_id": "toy_fc", "subjects": [{"subject_id": s} for s in LISTED]}
    observations = None
    if fc_root is not None:
        dataset["bids_root"] = str(fc_root)
        query = {"atlas": "Toy", "desc": "FC", "suffix": "relmat"}
        observations = {"fc_target": {"source": ["dataset.subject.fc"], "query": query, "reconcile": "by_label"}}
    path = _study_file(root, tmp_path, dataset=dataset, observations=observations, **network_extra)
    return SimulationStudy.from_file(str(path)).get_experiment(1)


def test_a_network_read_per_subject_fans_over_the_cohort_members_among_the_dataset_subjects(root, tmp_path):
    experiment = _fan_out_experiment(root, tmp_path)
    assert experiment.network.per_subject_cohorts() == ["four"]
    assert experiment.dataset_subject_ids() == ["04", "01"]
    assert experiment.subject_selection() == {
        "dataset": 4,
        "cohorts": {"four": 4},
        "subjects": ["04", "01"],
        "excluded": [OUTSIDER, "07"],
    }


def test_a_network_reading_no_cohort_fans_over_every_dataset_subject(root, tmp_path):
    experiment = _fan_out_experiment(root, tmp_path, edges=[{"label": "weight"}], transforms=[])
    assert experiment.network.per_subject_cohorts() == []
    assert experiment.dataset_subject_ids() == LISTED
    assert experiment.subject_selection()["cohorts"] == {} and experiment.subject_selection()["excluded"] == []


def test_the_fan_out_follows_a_change_of_the_dataset_subjects_or_of_the_cohort_members(root, tmp_path):
    """A selection answers for the subjects and members it was reached from: a dataset narrowed afterwards, as a frozen kit's is, or a cohort redeclared, is selected again."""
    from tvbo.run.workflow.kit.files import fan_out_subjects

    experiment = _fan_out_experiment(root, tmp_path)
    assert experiment.subject_selection() is experiment.subject_selection()

    experiment.dataset.subjects = fan_out_subjects(experiment.dataset.subjects, ["01", OUTSIDER])
    assert experiment.subject_selection() == {
        "dataset": 2,
        "cohorts": {"four": 4},
        "subjects": ["01"],
        "excluded": [OUTSIDER],
    }

    experiment._study_datasets = [_dataset(root, ["02", "03"])]
    assert experiment.dataset_subject_ids() == []
    assert experiment.subject_selection()["cohorts"] == {"four": 2}


def test_the_workflow_plan_and_kit_readme_state_the_cohort_restriction(root, tmp_path):
    from tvbo.cli.workflow import _plan_payload
    from tvbo.run.workflow.kit.written import write_readme
    from tvbo.run.workflow.planner import plan

    built = plan(study_key="ToyCohort", experiment=_fan_out_experiment(root, tmp_path), backend="tvboptim", engine="slurm")
    (axis,) = [ax for ax in built.workflow_axes if ax.name == "subject"]
    assert axis.values == ("04", "01")
    assert _plan_payload(built)["subject_selection"]["excluded"] == [OUTSIDER, "07"]
    line = "2 of 4 dataset subjects, the members of four (4 members); 2 excluded"
    assert built.subject_selection_text == line
    write_readme(tmp_path, engine="slurm", plans=[built], script_relpath=None, spec_layout="spec/")
    assert f"- subjects      : {line}" in (tmp_path / "README.md").read_text()


def test_a_network_layer_read_from_another_experiment_orders_the_plan_after_it(root, tmp_path):
    from tvbo.run.workflow.planner import plan

    edges = [{"label": "weight", "used": {"experiment": 3, "output": "weight"}}, _network_spec()["edges"][1]]
    experiment = _fan_out_experiment(root, tmp_path, edges=edges, transforms=[])
    built = plan(study_key="ToyCohort", experiment=experiment, backend="tvboptim", engine="slurm")
    assert built.depends_on == ["3"]


def test_planning_a_per_subject_network_whose_cohort_no_dataset_declares_raises(root, tmp_path):
    from tvbo.run.workflow.planner import plan

    experiment = _fan_out_experiment(root, tmp_path)
    experiment._study_datasets = None
    with pytest.raises(LookupError, match="cohort 'four' is not declared by any dataset"):
        plan(study_key="ToyCohort", experiment=experiment, backend="tvboptim", engine="slurm")


def _write_fc(fc_root, subject: str):
    """One subject's functional connectome, a decoy for the structural query to tell apart from its own file."""
    net = Network.from_matrix(weights=np.eye(4), labels=LABELS)
    net.set_matrix("fc", np.full((4, 4), int(subject) / 10.0))
    folder = fc_root / f"sub-{subject}" / "func"
    folder.mkdir(parents=True, exist_ok=True)
    net.save(folder / f"sub-{subject}_atlas-Toy_desc-FC_relmat.yaml")


def _kit_study_experiment(root, tmp_path):
    """The fan-out experiment of a study under *tmp_path* that holds the cohort aggregates in its results and each listed subject's FC target."""
    from tvbo.specify.sources.study_layout import study_path

    (tmp_path / "dataset_description.json").write_text('{"Name": "ToyCohort", "BIDSVersion": "1.9.0"}')
    run_analyses(_analyses(), study_path("results", root=tmp_path), datasets=[_dataset(root)])
    fc_root = tmp_path / "functional_connectomes"
    for subject in LISTED:
        _write_fc(fc_root, subject)
    return _fan_out_experiment(root, tmp_path, fc_root=fc_root)


def test_a_bundled_kit_carries_the_cohort_each_members_connectome_and_the_aggregates(root, tmp_path):
    from tvbo import SimulationExperiment
    from tvbo.run.workflow.kit.files import bundle_dataset, stage_reference_containers
    from tvbo.run.workflow.kit.frozen import (
        _freeze_spec_yaml,
    )

    experiment = _kit_study_experiment(root, tmp_path)

    out = tmp_path / "kit"
    spec_dir = out / "spec"
    bundle = bundle_dataset(experiment, out, spec_dir, {})
    (spec_dir / "experiment.yaml").write_text(_freeze_spec_yaml(experiment, spec_dir, dataset_bids_root=bundle))
    assert stage_reference_containers(experiment, out / "derivatives/tvbo") == ["toy_mean", "toy_presence"]

    data = out / "data/toy_fc"
    assert sorted(p.name for p in data.iterdir()) == ["sub-01", "sub-04"]
    assert sorted(p.name for p in (data / "sub-04").glob("*.yaml")) == [
        "sub-04_atlas-Toy_desc-FC_relmat.yaml",
        "sub-04_atlas-Toy_desc-SC_relmat.yaml",
    ]
    frozen = yaml.safe_load((spec_dir / "experiment.yaml").read_text())
    assert frozen["dataset"]["bids_root"] == "../data/toy_fc"
    assert list(frozen["dataset"]["subjects"]) == ["04", "01"]
    assert [(c["cohort_id"], c["members"]) for c in frozen["dataset"]["cohorts"].values()] == [("four", ["04", "01"])]

    rerun = SimulationExperiment.from_file(str(spec_dir / "experiment.yaml"))
    assert rerun.dataset_subject_ids() == ["04", "01"]
    rerun._active_subject = "01"
    rerun.bind_network_references(results_root=out / "derivatives/tvbo")
    np.testing.assert_allclose(rerun.network.matrix("weight", format="dense"), _expected("01")[0], rtol=1e-6)
    np.testing.assert_array_equal(rerun.network.matrix("length", format="dense"), _expected("01")[1])

    rerun.freeze_yaml(str(tmp_path / "provenance"), network_stem="sub-01_network")
    with h5py.File(tmp_path / "provenance/sub-01_network.h5") as companion:
        for layer in ("weight", "length"):
            stored = read_matrix(companion[f"edges/{layer}"])
            np.testing.assert_array_equal(
                np.asarray(stored.todense() if hasattr(stored, "todense") else stored), rerun.network.array(layer)
            )


def test_a_kit_freezes_the_script_of_a_network_read_per_subject_with_no_subject_bound(root, tmp_path, monkeypatch):
    """The script is frozen before any subject runs and a subject's run binds its own member, so the freeze binds nothing and reads no member's tract lengths: the script is frozen, with no warning."""
    pytest.importorskip("tvboptim")
    from tvbo.run.workflow.kit.files import bundle_dataset
    from tvbo.run.workflow.kit.frozen import (
        authoring_results,
        freeze_backend_script,
        freeze_experiment_spec,
    )

    warned = []
    monkeypatch.setattr("tvbo.run.workflow.kit.frozen.logger.warning", warned.append)
    experiment = _kit_study_experiment(root, tmp_path)
    out = tmp_path / "kit"
    spec = out / "spec" / "1.yaml"
    spec.parent.mkdir(parents=True)
    bundle = bundle_dataset(experiment, out, spec.parent, {})
    freeze_experiment_spec(experiment, spec, out, workflow_spec={}, bundle_root=bundle, written=set())
    assert freeze_backend_script(spec, authoring_results(experiment), out, "tvboptim", "1") == "scripts/1.py"
    assert warned == []


def test_a_bundle_carries_a_network_read_per_subject_without_a_dataset_target(root, tmp_path):
    """A dataset that only lists its subjects has no target to bundle, and its fan-out still needs each member's own connectome."""
    manifest = _fan_out_experiment(root, tmp_path).dataset_bundle_files({})
    assert {s: [f.name for f in files if f.suffix == ".yaml"] for s, files in manifest.items()} == {
        "04": ["sub-04_atlas-Toy_desc-SC_relmat.yaml"],
        "01": ["sub-01_atlas-Toy_desc-SC_relmat.yaml"],
    }


def test_a_kit_stages_the_results_its_experiment_reads_from_experiments_it_does_not_run(root, tmp_path):
    from tvbo.run.workflow.kit.files import stage_reference_containers
    from tvbo.specify.sources.study_layout import study_path

    (tmp_path / "dataset_description.json").write_text('{"Name": "ToyCohort", "BIDSVersion": "1.9.0"}')
    results = study_path("results", root=tmp_path)
    run_analyses(_analyses(), results, datasets=[_dataset(root)])
    group = [f"exp-9_model-Toy_{part}" for part in ("result.h5", "result.yaml", "network.h5", "network.yaml")]
    shards = [f"sub-{s}_exp-8_model-Toy_result.h5" for s in LISTED]
    for name in [*group, *shards, "exp-90_model-Toy_result.h5"]:
        (results / name).write_bytes(name.encode())
    experiment = _fan_out_experiment(root, tmp_path)

    staged_dir = tmp_path / "kit/derivatives/tvbo"
    staged = stage_reference_containers(experiment, staged_dir, depends_on=["9", "8", "7"], in_kit=["7"])
    assert staged == ["toy_mean", "toy_presence", "exp-9", "exp-8"]
    held = sorted(p.name for p in staged_dir.rglob("*exp-*"))
    assert held == sorted([*group, "sub-01_exp-8_model-Toy_result.h5", "sub-04_exp-8_model-Toy_result.h5"])
    assert locate_exp_container(staged_dir, "8", subject="01").read_bytes() == b"sub-01_exp-8_model-Toy_result.h5"
    with pytest.raises(StudyRunError):
        stage_reference_containers(experiment, staged_dir, depends_on=["6"])


def test_a_kit_carries_the_layer_a_network_reads_per_subject_without_any_dataset_target(root, tmp_path):
    from tvbo.run.workflow.kit.files import bundle_dataset

    out = tmp_path / "kit"
    assert bundle_dataset(_fan_out_experiment(root, tmp_path), out, out / "spec") == "../data/toy_fc"
    assert sorted(p.name for p in (out / "data/toy_fc/sub-04").iterdir()) == [
        "sub-04_atlas-Toy_desc-SC_relmat.h5",
        "sub-04_atlas-Toy_desc-SC_relmat.yaml",
    ]


def _on_a_dynamics_parameter(experiment, ref):
    experiment["dynamics"]["parameters"] = {"gain": {"value": 1.0, "used": ref}}


def _on_a_coupling_parameter(experiment, ref):
    experiment["network"]["coupling"]["c"]["parameters"] = {"gx": {"value": 1.0, "used": ref}}


def _on_a_stimulus_recording(experiment, ref):
    experiment["events"] = {"drive": {"event_type": "stimulus", "parameters": {"data": {"used": ref}}}}


def _on_a_builder_argument(experiment, ref):
    builder = {"callable": {"name": "scaled", "module": "toy_builder"}, "arguments": {"reference": {"used": ref}}}
    experiment["explorations"] = [{"name": "scan", "space": [{"parameter": "network.edges.weight", "builder": builder}]}]


DECLARED = [_on_a_dynamics_parameter, _on_a_coupling_parameter, _on_a_stimulus_recording, _on_a_builder_argument]


def _reading_outside_its_network(root, tmp_path, declare, ref=None, subjects=LISTED):
    """The relaxation experiment on a network that reads no cohort, with one reference declared by *declare* (the member's weights unless *ref* is given) and its own dataset listing *subjects*."""
    from tvbo import SimulationStudy

    dataset = {"dataset_id": "toy_fc", "subjects": [{"subject_id": s} for s in subjects]} if subjects else None
    path = _study_file(root, tmp_path, dataset=dataset, edges=[{"label": "weight"}], transforms=[])
    spec = yaml.safe_load(path.read_text())
    declare(spec["experiments"][0], ref or _member("weight"))
    path.write_text(yaml.safe_dump(spec, sort_keys=False))
    return SimulationStudy.from_file(str(path)).get_experiment(1)


@pytest.mark.parametrize("declare", DECLARED)
def test_a_cohort_read_anywhere_in_the_experiment_narrows_its_fan_out(root, tmp_path, declare):
    """A subject outside the cohort has nothing to read there, whichever part of the experiment declares the reference, so it gets no job."""
    from tvbo.run.workflow.planner import plan

    experiment = _reading_outside_its_network(root, tmp_path, declare)
    assert experiment.network.per_subject_cohorts() == []
    assert experiment.dataset_subject_ids() == ["04", "01"]
    assert experiment.subject_selection() == {
        "dataset": 4,
        "cohorts": {"four": 4},
        "subjects": ["04", "01"],
        "excluded": [OUTSIDER, "07"],
    }
    assert experiment.referenced_cohorts() == ["four"]
    built = plan(study_key="ToyCohort", experiment=experiment, backend="tvboptim", engine="slurm")
    (axis,) = [ax for ax in built.workflow_axes if ax.name == "subject"]
    assert axis.values == ("04", "01")
    assert built.subject_selection_text == "2 of 4 dataset subjects, the members of four (4 members); 2 excluded"


@pytest.mark.parametrize("declare", DECLARED)
def test_a_kit_carries_the_cohort_and_each_members_file_a_reference_reads(root, tmp_path, declare):
    """A frozen kit has no study to look the cohort up in, so it holds the cohort and the files its members are read from, and the frozen experiment reads its own subject's there."""
    from tvbo import SimulationExperiment
    from tvbo.run.workflow.kit.files import bundle_dataset
    from tvbo.run.workflow.kit.frozen import (
        _freeze_spec_yaml,
    )

    experiment = _reading_outside_its_network(root, tmp_path, declare)
    out = tmp_path / "kit"
    spec_dir = out / "spec"
    bundle = bundle_dataset(experiment, out, spec_dir, {})
    assert bundle == "../data/toy_fc"
    (spec_dir / "experiment.yaml").write_text(_freeze_spec_yaml(experiment, spec_dir, dataset_bids_root=bundle))
    assert sorted(p.name for p in (out / "data/toy_fc").iterdir()) == ["sub-01", "sub-04"]
    text = (spec_dir / "experiment.yaml").read_text()
    assert "reconcile" not in text  # an unset mode is not written out as a stated one
    frozen = yaml.safe_load(text)
    assert [(c["cohort_id"], c["members"]) for c in frozen["dataset"]["cohorts"].values()] == [("four", ["04", "01"])]

    rerun = SimulationExperiment.from_file(str(spec_dir / "experiment.yaml"))
    rerun._active_subject = "01"
    (ref,) = rerun.declared_references()
    read = dataref.resolve_dataref(ref, **rerun.reference_context())
    np.testing.assert_array_equal(read.values, _raw("01")[0][::-1, ::-1])  # on the model's nodes, which come reversed


def test_a_dataset_whose_subjects_are_all_outside_a_cohort_read_per_subject_is_refused(root, tmp_path):
    """A fan-out narrowed to nobody would otherwise plan as one group run, which reads every member at once."""
    from tvbo.run.workflow.planner import plan

    experiment = _reading_outside_its_network(root, tmp_path, _on_a_dynamics_parameter, subjects=[OUTSIDER, "07"])
    with pytest.raises(ValueError, match=r"reads cohort\(s\) \['four'\] per subject, but its dataset yields no subject"):
        plan(study_key="ToyCohort", experiment=experiment, backend="tvboptim", engine="slurm")


def test_a_group_run_reading_a_whole_cohort_outside_its_network_plans_without_a_fan_out(root, tmp_path):
    from tvbo.run.workflow.planner import plan

    experiment = _reading_outside_its_network(root, tmp_path, _on_a_dynamics_parameter, subjects=None)
    built = plan(study_key="ToyCohort", experiment=experiment, backend="tvboptim", engine="slurm")
    assert [ax.name for ax in built.workflow_axes] == [] and built.subject_selection == {}


def test_a_kit_stages_an_analysis_a_parameter_reads(root, tmp_path):
    """A parameter sourced from an analysis reads a container the kit has no rule to make, as a network transform's argument does."""
    from tvbo.run.workflow.kit.files import stage_reference_containers
    from tvbo.specify.sources.study_layout import study_path

    (tmp_path / "dataset_description.json").write_text('{"Name": "ToyCohort", "BIDSVersion": "1.9.0"}')
    run_analyses(_analyses(), study_path("results", root=tmp_path), datasets=[_dataset(root)])
    ref = {"analysis": "toy_mean", "output": "toy_mean"}
    experiment = _reading_outside_its_network(root, tmp_path, _on_a_dynamics_parameter, ref=ref)
    assert experiment.network.referenced_analyses() == []
    staged_dir = tmp_path / "kit/derivatives/tvbo"
    assert stage_reference_containers(experiment, staged_dir) == ["toy_mean"]
    assert locate_analysis_container(staged_dir, "toy_mean").is_file()


def _on_an_observer_producer_argument(experiment, ref):
    """An observer constant built by a producer that reads *ref*, as a mesh producer reads its parcel mesh."""
    producer = {"callable": {"name": "operators", "module": "toy_mesh"}, "arguments": {"vertices": {"used": ref}}}
    observer = {"name": "waves", "parameters": {"faces": {"producer": {**producer, "output": "faces"}}}}
    experiment["observations"] = {"waves": {"source": ["x"], "dynamics": observer}}


def test_a_kit_stages_an_analysis_a_producer_argument_reads_and_its_run_reads_it_there(root, tmp_path):
    """A producer's `used:` argument is a reference of the experiment: the kit stages its container, and a run of the kit binds the network the producer reads through to the kit's results."""
    from tvbo.run.workflow.kit.files import stage_reference_containers
    from tvbo.specify.sources.study_layout import study_path

    (tmp_path / "dataset_description.json").write_text('{"Name": "ToyCohort", "BIDSVersion": "1.9.0"}')
    run_analyses(_analyses(), study_path("results", root=tmp_path), datasets=[_dataset(root)])
    ref = {"analysis": "toy_mean", "output": "toy_mean"}
    experiment = _reading_outside_its_network(root, tmp_path, _on_an_observer_producer_argument, ref=ref)
    assert experiment.referenced_analyses() == ["toy_mean"]
    staged_dir = tmp_path / "kit/derivatives/tvbo"
    assert stage_reference_containers(experiment, staged_dir) == ["toy_mean"]

    experiment.bind_network_references(staged_dir)

    assert experiment.network.reference_results_root() == staged_dir


def test_a_producer_argument_read_from_another_experiment_orders_the_plan_after_it(root, tmp_path):
    from tvbo.specify.elaboration.references import result_dependencies

    ref = {"experiment": 3, "output": "weight"}
    experiment = _reading_outside_its_network(root, tmp_path, _on_an_observer_producer_argument, ref=ref)

    assert result_dependencies(experiment) == ["3"]


def _pinned(member, **extra):
    """A reference to the cohort's weights pinned to *member*: one subject, or a list of them."""
    return _member("weight", sel={"subject": member}, **extra)


def test_a_reference_pinned_to_one_member_reads_it_whichever_subject_runs(root):
    ref = DataRef(**_pinned("02"))
    for subject in (None, "01", OUTSIDER):
        da = dataref.resolve_dataref(ref, datasets=[_dataset(root)], subject=subject)
        assert da.dims == ("node_i", "node_j")
        np.testing.assert_array_equal(da.values, _raw("02")[0])
    with pytest.raises(LookupError, match="pins sub-05, not a member of cohort 'four'"):
        dataref.resolve_dataref(DataRef(**_pinned(OUTSIDER)), datasets=[_dataset(root)])


def test_a_reference_pinned_to_several_members_reads_their_files_and_no_other(root):
    """The listed members come back stacked in the listed order, on the first one's node labels, and a member the list leaves out is never opened."""
    shutil.rmtree(root / "sub-02")
    da = dataref.resolve_dataref(DataRef(**_pinned([SHUFFLED, "01"])), datasets=[_dataset(root)], subject="04")
    assert da.dims == ("subject", "node_i", "node_j") and list(da.subject.values) == [SHUFFLED, "01"]
    for member in (SHUFFLED, "01"):
        np.testing.assert_array_equal(da.sel(subject=member, node_i=LABELS, node_j=LABELS).values, _raw(member)[0])


@pytest.mark.parametrize("declare", DECLARED)
def test_a_pinned_reference_narrows_no_fan_out(root, tmp_path, declare):
    """A reference pinned to a member reads it for every subject, so a dataset subject outside the cohort has all it needs and keeps its job."""
    from tvbo.run.workflow.planner import plan

    experiment = _reading_outside_its_network(root, tmp_path, declare, ref=_pinned("01"))
    assert experiment.dataset_subject_ids() == LISTED
    assert experiment.subject_selection()["cohorts"] == {} and experiment.subject_selection()["excluded"] == []
    assert experiment.referenced_cohorts() == ["four"] and experiment.per_subject_cohorts() == []
    built = plan(study_key="ToyCohort", experiment=experiment, backend="tvboptim", engine="slurm")
    (axis,) = [ax for ax in built.workflow_axes if ax.name == "subject"]
    assert axis.values == tuple(LISTED) and built.subject_selection == {}


def _frozen_kit(experiment, out, **options):
    """Bundle and freeze *experiment* into a kit under *out* as the emitters do, with *options* of the freeze; returns the bundle's root as the frozen spec records it, the frozen spec as plain data and its path."""
    from tvbo.run.workflow.kit.files import bundle_dataset
    from tvbo.run.workflow.kit.frozen import (
        _freeze_spec_yaml,
    )

    spec_dir = out / "spec"
    spec_dir.mkdir(parents=True)
    bundle = bundle_dataset(experiment, out, spec_dir, {})
    path = spec_dir / "experiment.yaml"
    path.write_text(_freeze_spec_yaml(experiment, spec_dir, dataset_bids_root=bundle, **options))
    return bundle, yaml.safe_load(path.read_text()), path


def test_a_kit_carries_a_pinned_members_file_once_and_every_subject_reads_it(root, tmp_path):
    from tvbo import SimulationExperiment

    experiment = _reading_outside_its_network(root, tmp_path, _on_a_dynamics_parameter, ref=_pinned("01"))
    bundle, frozen, path = _frozen_kit(experiment, tmp_path / "kit")
    assert sorted(p.name for p in (tmp_path / "kit/data/toy_fc").iterdir()) == ["sub-01"]
    assert list(frozen["dataset"]["subjects"]) == LISTED
    assert [(c["cohort_id"], c["members"]) for c in frozen["dataset"]["cohorts"].values()] == [("four", ["01"])]

    rerun = SimulationExperiment.from_file(str(path))
    assert rerun.dataset_subject_ids() == LISTED
    (ref,) = rerun.declared_references()
    for subject in LISTED:
        rerun._active_subject = subject
        read = dataref.resolve_dataref(ref, **rerun.reference_context())
        np.testing.assert_array_equal(read.values, _raw("01")[0][::-1, ::-1])  # on the model's nodes, which come reversed


def test_a_kit_refuses_a_pinned_member_its_experiment_does_not_fan_over(root, tmp_path):
    """A frozen dataset lists the subjects its experiment runs, and a cohort's members have to be among a dataset's subjects, so the kit cannot declare this member; making it says so, where the run on the node would have."""
    experiment = _reading_outside_its_network(root, tmp_path, _on_a_dynamics_parameter, ref=_pinned("02"))
    assert experiment.dataset_subject_ids() == LISTED
    with pytest.raises(ValueError, match="reads sub-02 through a reference pinned to it and does not fan over it"):
        experiment.dataset_bundle_files({})


def test_a_group_kit_carries_every_member_a_whole_cohort_read_takes(root, tmp_path):
    """A run with no subject reads the whole cohort, so its kit holds every member's file, the cohort, and a dataset to find them in, though the experiment declares none of its own."""
    from tvbo import SimulationExperiment

    experiment = _reading_outside_its_network(root, tmp_path, _on_a_dynamics_parameter, subjects=None)
    bundle, frozen, path = _frozen_kit(experiment, tmp_path / "kit")
    assert bundle == "../data/toy_sc" and experiment.dataset is None
    assert sorted(p.name for p in (tmp_path / "kit/data/toy_sc").iterdir()) == [f"sub-{m}" for m in MEMBERS]
    assert frozen["dataset"]["bids_root"] == "../data/toy_sc" and not frozen["dataset"].get("subjects")
    assert [(c["cohort_id"], c["members"]) for c in frozen["dataset"]["cohorts"].values()] == [("four", MEMBERS)]

    rerun = SimulationExperiment.from_file(str(path))
    assert rerun.dataset_subject_ids() == []
    (ref,) = rerun.declared_references()
    stack = dataref.resolve_dataref(ref, **rerun.reference_context())
    assert list(stack.subject.values) == MEMBERS
    np.testing.assert_array_equal(stack.sel(node_i=LABELS, node_j=LABELS).values, _stack(0))


def test_a_group_run_on_one_pinned_members_connectome_plans_and_travels(root, results, tmp_path):
    """A network layer pinned to one member needs no subject: the experiment plans as one run and its kit holds that member's file alone."""
    from tvbo import SimulationExperiment, SimulationStudy
    from tvbo.run.workflow.planner import plan

    edges = [{"label": "weight", "used": _pinned("02", reconcile="by_label")}]
    study = SimulationStudy.from_file(str(_study_file(root, tmp_path, edges=edges, transforms=[])))
    experiment = study.get_experiment(1)
    assert experiment.network.per_subject_cohorts() == []
    built = plan(study_key="ToyCohort", experiment=experiment, backend="tvboptim", engine="slurm")
    assert [ax.name for ax in built.workflow_axes] == []

    bundle, frozen, path = _frozen_kit(experiment, tmp_path / "kit")
    assert sorted(p.name for p in (tmp_path / "kit/data/toy_sc").iterdir()) == ["sub-02"]
    rerun = SimulationExperiment.from_file(str(path))
    rerun.bind_network_references(results_root=results)
    np.testing.assert_array_equal(rerun.network.matrix("weight", format="dense"), _raw("02")[0][::-1, ::-1])


def _on_device(root, tmp_path, declare=None, ref=None, **network_extra):
    """The relaxation experiment fitting every listed subject's FC as one on-device cohort job, on a network that reads no cohort unless *network_extra* declares one, with one reference declared by *declare* (the member's weights unless *ref* is given)."""
    from tvbo import SimulationStudy

    fc_root = tmp_path / "functional_connectomes"
    for subject in LISTED:
        _write_fc(fc_root, subject)
    dataset = {
        "dataset_id": "toy_fc",
        "bids_root": str(fc_root),
        "batch_mode": "on_device",
        "subjects": [{"subject_id": s} for s in LISTED],
    }
    query = {"atlas": "Toy", "desc": "FC", "suffix": "relmat"}
    observations = {"fc_target": {"source": ["dataset.subject.fc"], "query": query, "reconcile": "by_label"}}
    network = {"edges": [{"label": "weight"}], "transforms": [], **network_extra}
    path = _study_file(root, tmp_path, dataset=dataset, observations=observations, **network)
    if declare is not None:
        spec = yaml.safe_load(path.read_text())
        declare(spec["experiments"][0], ref or _member("weight"))
        path.write_text(yaml.safe_dump(spec, sort_keys=False))
    return SimulationStudy.from_file(str(path)).get_experiment(1)


@pytest.mark.parametrize("declare", DECLARED)
def test_an_on_device_cohort_refuses_a_cohort_read_per_subject_wherever_it_is_declared(root, tmp_path, declare):
    """The cohort job has no subject, so a reference that follows the run would hand it every member at once, in the cohort's order, for a batch that runs in the dataset's."""
    from tvbo.run.workflow.planner import plan

    experiment = _on_device(root, tmp_path, declare)
    assert experiment.dataset_on_device()
    with pytest.raises(ValueError, match="on_device.* reads cohort 'four' one subject at a time"):
        plan(study_key="ToyCohort", experiment=experiment, backend="tvboptim", engine="slurm")


@pytest.mark.parametrize("pinned_in", ["a parameter", "the network"])
def test_an_on_device_cohort_takes_a_value_pinned_to_one_member(root, tmp_path, pinned_in):
    """A pinned reference reads the same member for every subject of the batch, so nothing about it is per subject: the cohort plans, over every dataset subject."""
    from tvbo.run.workflow.planner import plan

    if pinned_in == "the network":
        experiment = _on_device(root, tmp_path, edges=[{"label": "weight", "used": _pinned("02", reconcile="by_label")}])
    else:
        experiment = _on_device(root, tmp_path, _on_a_dynamics_parameter, _pinned("02"))
    built = plan(study_key="ToyCohort", experiment=experiment, backend="tvboptim", engine="slurm")
    assert built.cohort_subjects == LISTED


def _reading_another_experiment(root, tmp_path, source_fans_out: bool):
    """The on-device experiment with a parameter read from experiment 2 of its study, which fans over the same subjects or is one group run; returns the study, the reading experiment and the recipe's path."""
    from tvbo import SimulationStudy

    _on_device(root, tmp_path)
    path = tmp_path / "ToyCohort.yaml"
    spec = yaml.safe_load(path.read_text())
    reader, source = spec["experiments"][0], copy.deepcopy(spec["experiments"][0])
    source.update(id=2, label="the experiment whose result is read")
    if source_fans_out:
        source["dataset"]["batch_mode"] = "fan_out"
    else:
        del source["dataset"], source["observations"]
    _on_a_dynamics_parameter(reader, {"experiment": 2, "output": "x"})
    spec["experiments"].append(source)
    path.write_text(yaml.safe_dump(spec, sort_keys=False))
    study = SimulationStudy.from_file(str(path))
    return study, study.get_experiment(1), path


@pytest.mark.parametrize("source_fans_out", [True, False])
def test_an_on_device_cohort_reads_another_experiments_result_only_from_a_group_run(root, tmp_path, source_fans_out):
    """A per-subject experiment leaves one shard per subject, which a job with no subject would read all at once or as the first one; a group run leaves one result for every subject of the batch."""
    from tvbo.run.workflow.config import Overrides
    from tvbo.run.workflow.planner import plan_under

    study, reader, path = _reading_another_experiment(root, tmp_path, source_fans_out)

    def planned():
        return plan_under(
            study,
            reader,
            Overrides(),
            source_spec=str(path),
            study_key="ToyCohort",
            backend="tvboptim",
            engine="slurm",
            experiment_selector=None,
        )

    if source_fans_out:
        with pytest.raises(ValueError, match="reads the result of per-subject experiment 2 one subject at a time"):
            planned()
    else:
        built = planned()
        assert built.depends_on == ["2"] and built.cohort_subjects == LISTED


def test_an_on_device_run_started_without_a_plan_is_refused_the_same(root, results, tmp_path):
    """The refusal holds for a run started directly: for a cohort read that follows the run, and for an experiment whose saved result is one shard per subject."""
    pytest.importorskip("tvboptim")
    experiment = _on_device(root, tmp_path, _on_a_dynamics_parameter)
    with pytest.raises(ValueError, match="reads cohort 'four' one subject at a time"):
        experiment.run(format="tvboptim", results_root=results)

    reader = _on_device(root, tmp_path, _on_a_dynamics_parameter, {"experiment": 8, "output": "x"})
    for subject in LISTED:
        (results / f"sub-{subject}_exp-8_model-Toy_result.h5").write_bytes(b"")
    with pytest.raises(ValueError, match="reads the result of per-subject experiment 8 one subject at a time"):
        reader.run(format="tvboptim", results_root=results)


def test_held_lengths_masked_through_a_reference_keep_their_delay_flags_until_bound(root, results, tmp_path):
    """Lengths a network holds, masked by a transform whose argument is read through a reference, are lengths before any run binds it: configure leaves the declared delays on, computes them once bound, and raises when the bound argument cannot be read."""
    from tvbo import SimulationStudy

    network = _over_a_group_companion(tmp_path, {"label": "weight"}, {"label": "length"})
    path = _study_file(root, tmp_path, **network, transforms=[_network_spec()["transforms"][1]])
    experiment = SimulationStudy.from_file(str(path)).get_experiment(1)
    assert not experiment.network.sources_layer("length")
    experiment = experiment.elaborate()
    assert experiment.integration.delayed
    assert experiment.network.reads_references("length") and not experiment.network.reads_references("weight")

    experiment.bind_network_references(results_root=results)
    experiment = experiment.elaborate()
    assert experiment.integration.delayed

    experiment.bind_network_references(results_root=tmp_path / "nowhere")
    with pytest.raises((FileNotFoundError, LookupError)):
        experiment = experiment.elaborate()


def test_a_network_built_from_a_datamodel_record_keeps_its_enumerations_and_its_own_copy(root, results):
    """A record's enumerations, its `reconcile: by_label` among them, reach the Network as enumerations, and the Network reads through its own copy of each reference."""
    from tvbo.specify import datamodel

    record = datamodel.Network(**_network_spec())
    net = Network.from_datamodel(record)
    assert isinstance(net, Network) and net.per_subject_cohorts() == ["four"]
    assert reconcile_mode(net.edges[0].used) == "by_label" and net.edges[0] is not record.edges[0]
    net.bind_references(subject="01", datasets=[_dataset(root)], results_root=results)
    np.testing.assert_allclose(net.matrix("weight", format="dense"), _expected("01")[0], rtol=1e-6)


def test_configure_reads_a_network_held_as_a_datamodel_record(root, tmp_path, recwarn):
    """A network that reached the experiment as a plain datamodel record is read like any other: with no lengths its delays are switched off, and nothing is skipped behind a warning."""
    from tvbo import SimulationStudy
    from tvbo.specify import datamodel

    path = _study_file(root, tmp_path, edges=[{"label": "weight"}], transforms=[])
    experiment = SimulationStudy.from_file(str(path)).get_experiment(1)
    experiment.network = datamodel.Network(nodes=[{"id": i, "label": lbl} for i, lbl in enumerate(LABELS)])
    experiment = experiment.elaborate()
    assert not [w for w in recwarn if "Could not configure delays" in str(w.message)]
    assert not experiment.integration.delayed


def test_a_dataset_names_its_subjects_one_way(root, tmp_path):
    """The fan-out, a cohort's member check and a kit's frozen subject list read a `subjects` slot through one helper, so an id is the same string in all three: the `sub-` prefix comes off the front and nothing else is touched."""
    from tvbo.run.workflow.kit.files import fan_out_subjects

    listed = ["sub-01", "04", "resub-07"]
    experiment = _reading_outside_its_network(root, tmp_path, _on_a_dynamics_parameter, ref=_pinned("01"), subjects=listed)
    ids = ["01", "04", "resub-07"]
    assert experiment.dataset_subject_ids() == ids
    assert list(cohort.subject_entries(experiment.dataset.subjects)) == ids
    assert list(fan_out_subjects(experiment.dataset.subjects, ids)) == ids
