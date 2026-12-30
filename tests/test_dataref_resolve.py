"""Unit tests for the shared cross-experiment DataRef resolver (``tvbo/specify/sources/dataref.py``).

Light — synthetic xarray datasets written to a temp HDF5, no JAX, no big grids. Covers every resolution path the design enumerates: intra-study ``experiment`` id, ``iri`` (trailing number and filesystem path), the ``source_experiment`` fallback, the local no-WHERE guard, ``sel`` nearest on an indexed *and* a non-index coordinate, the ``output`` ``__``-suffix matcher, and ``by_label`` reconcile (identity + permuted).
"""

from __future__ import annotations

import shutil
from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr

from tvbo.specify.sources import dataref as dr
from tvbo.specify.sources.containers import (
    AmbiguousContainerError,
    analysis_container_path,
    legacy_analysis_container_path,
    locate_analysis_container,
    locate_container,
    locate_exp_container,
)
from tvbo.specify.sources.node_order import reconcile_by_label, reconcile_mode
from tvbo.specify.sources.references import experiment_id, is_local_ref
from tvbo.specify.sources.result_records import match_output
from tvbo.specify.sources.selection import sel_dict, select_labeled


def _ref(**kw):
    """A minimal DataRef stand-in (SimpleNamespace) matching the resolver's duck-typing."""
    kw.setdefault("experiment", None)
    kw.setdefault("iri", None)
    kw.setdefault("output", None)
    kw.setdefault("sel", None)
    kw.setdefault("reconcile", None)
    return SimpleNamespace(**kw)


def _sel(**pairs):
    """``DataRef.sel`` as a list of Argument stand-ins (name = dim, value = coord)."""
    return [SimpleNamespace(name=k, value=v) for k, v in pairs.items()]


@pytest.fixture
def sweep_h5(tmp_path):
    """A swept container: dims (branch_point, node); K a non-index coord along branch_point."""
    K = np.array([700.0, 900.0, 1100.0, 1300.0, 1500.0])
    xi = np.arange(5)[:, None] + np.array([0.0, 0.1, 0.2])[None, :]  # row r -> r + {0,.1,.2}
    ds = xr.Dataset(
        {"observation__lyapunov_xi": (("branch_point", "node"), xi)},
        coords={"KuramotoInertia.K": ("branch_point", K), "node": ["A", "B", "C"]},
    )
    p = tmp_path / "exp-32_model-KuramotoInertia_result.h5"
    ds.to_netcdf(p, engine="h5netcdf")
    return tmp_path, p


@pytest.fixture
def vec_h5(tmp_path):
    """A per-node vector with string node labels, for reconcile tests."""
    ds = xr.Dataset({"g": (("node",), np.array([10.0, 20.0, 30.0]))}, coords={"node": ["A", "B", "C"]})
    p = tmp_path / "exp-5_model-M_result.h5"
    ds.to_netcdf(p, engine="h5netcdf")
    return tmp_path, p


# --------------------------------------------------------------------------- WHERE


def test_experiment_id_from_iri():
    assert experiment_id("tvbo:exp/Study/exp-32") == "32"
    assert experiment_id("exp32") == "32"
    assert experiment_id("32") == "32"
    assert experiment_id("curated-result") is None
    assert experiment_id(None) is None
    # A curated/dataset iri whose last segment merely contains digits is NOT an experiment.
    assert experiment_id("tvbo:net/rec-avgMatrix_atlas-HCPMMP1") is None
    assert experiment_id("rec-avgMatrix_atlas-HCPMMP1") is None
    assert experiment_id("exp-32_desc-Foo") is None


def test_locate_container_by_experiment(sweep_h5):
    root, path = sweep_h5
    got = locate_container(_ref(experiment="32"), results_root=root)
    assert got == path


def test_locate_container_by_experiment_exp_dash_spelling(sweep_h5):
    """The ``exp-N`` spelling (as written in a recipe's ``used: {experiment: exp-32}``) resolves at resolve time, matching the planner — it must not raise on ``int('exp-32')``.

    Covers both the direct ``experiment`` path and the from_experiment fallback path.
    """
    root, path = sweep_h5
    assert locate_container(_ref(experiment="exp-32"), results_root=root) == path
    assert locate_container(_ref(), results_root=root, fallback_experiment="exp-32") == path


def test_locate_container_by_iri_number(sweep_h5):
    root, path = sweep_h5
    got = locate_container(_ref(iri="tvbo:exp/Study/exp-32"), results_root=root)
    assert got == path


def test_locate_container_by_iri_path(sweep_h5):
    _, path = sweep_h5
    got = locate_container(_ref(iri=str(path)), results_root=None)
    assert got == path


def test_locate_container_fallback(sweep_h5):
    root, path = sweep_h5
    got = locate_container(_ref(), results_root=root, fallback_experiment=32)
    assert got == path


def test_locate_container_local_raises():
    with pytest.raises(ValueError):
        locate_container(_ref(), results_root=None)


def test_locate_container_missing_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        locate_container(_ref(experiment="99"), results_root=tmp_path)


def test_is_local_ref():
    assert is_local_ref(_ref(output="observations.solitary"))
    assert not is_local_ref(_ref(experiment="32"))
    assert not is_local_ref(_ref(iri="tvbo:exp/S/exp-1"))


def test_experiment_zero_is_a_where_not_a_local_reference():
    """Experiment id 0 names an experiment; read by truthiness it read as no WHERE, and the reference fell out of plans and kits (G208)."""
    assert not is_local_ref(_ref(experiment=0))


def test_skip_network_sidecar(tmp_path):
    """The frozen connectome companion shares the directory and must never be opened as the result."""
    (tmp_path / "exp-7_model-M_network.h5").write_bytes(b"")
    xr.Dataset({"g": (("node",), [1.0])}, coords={"node": ["A"]}).to_netcdf(
        tmp_path / "exp-7_model-M_result.h5", engine="h5netcdf"
    )
    got = locate_container(_ref(experiment="7"), results_root=tmp_path)
    assert got.name == "exp-7_model-M_result.h5"


# --------------------------------------------------------------------------- WHICH


def test_match_output_exact():
    assert match_output(["theta_final", "g"], "g") == "g"


def test_match_output_suffix():
    assert match_output(["observation__lyapunov_xi", "theta"], "lyapunov_xi") == "observation__lyapunov_xi"
    assert match_output(["estimate__wLRE"], "wLRE") == "estimate__wLRE"


def test_match_output_missing():
    with pytest.raises(KeyError):
        match_output(["a", "b"], "nope")


# A run with two algorithms records every observation twice — `algorithm__fic__S_e_final` beside `algorithm__fic_eib__S_e_final`. A caller that cannot tolerate an arbitrary pick passes `prefer`.
_TWO_ALGORITHMS = [
    "algorithm__fic__S_e_final",
    "algorithm__fic_eib__S_e_final",
    "estimate__wLRE",
]


def test_prefer_picks_the_named_producer():
    assert match_output(_TWO_ALGORITHMS, "S_e_final", prefer=["fic_eib", "fic"]) == "algorithm__fic_eib__S_e_final"
    assert match_output(_TWO_ALGORITHMS, "S_e_final", prefer=["fic", "fic_eib"]) == "algorithm__fic__S_e_final"


def test_prefer_raises_rather_than_guess_when_none_matches():
    with pytest.raises(KeyError, match="recorded by 2 producers"):
        match_output(_TWO_ALGORITHMS, "S_e_final", prefer=["nesterov"])


def test_prefer_is_inert_when_unambiguous():
    """One candidate needs no preference — and a preference must not turn it into a failure."""
    assert match_output(_TWO_ALGORITHMS, "wLRE", prefer=["fic_eib"]) == "estimate__wLRE"
    assert match_output(_TWO_ALGORITHMS, "wLRE", prefer=["nothing_like_it"]) == "estimate__wLRE"


def test_ambiguous_bare_name_raises_without_prefer():
    """No caller may resolve a duplicated bare name by dict iteration order."""
    with pytest.raises(KeyError, match="recorded by 2 producers"):
        match_output(_TWO_ALGORITHMS, "S_e_final")


def test_single_producer_still_resolves_bare():
    """The common case — one algorithm, or none — is untouched."""
    one = ["algorithm__fic_eib__S_e_final", "observation__fc", "estimate__wLRE"]
    assert match_output(one, "S_e_final") == "algorithm__fic_eib__S_e_final"
    assert match_output(one, "fc") == "observation__fc"


# --------------------------------------------------------------------------- SLICE


def test_select_nearest_on_non_index_coord(sweep_h5):
    _, path = sweep_h5
    da = xr.open_dataset(path, engine="h5netcdf")["observation__lyapunov_xi"]
    out = select_labeled(da, {"KuramotoInertia.K": 1307})  # nearest -> K=1300 (row 3)
    np.testing.assert_allclose(out.values, [3.0, 3.1, 3.2])


def test_select_nearest_on_index_dim():
    da = xr.DataArray([10.0, 20.0, 30.0], dims=["k"], coords={"k": [1.0, 2.0, 3.0]})
    assert float(select_labeled(da, {"k": 2.2})) == 20.0


def test_select_nearest_on_an_axis_whose_values_are_declared_in_no_order():
    da = xr.DataArray([10.0, 20.0, 30.0], dims=["sigma"], coords={"sigma": [0.01, 0.0, 0.00283]})
    assert float(select_labeled(da, {"sigma": 0.01})) == 10.0
    assert float(select_labeled(da, {"sigma": 0.003})) == 30.0
    kept = select_labeled(da, {"sigma": [0.0, 0.01]})
    np.testing.assert_array_equal(kept, [20.0, 10.0])
    np.testing.assert_array_equal(kept.sigma, [0.0, 0.01])


@pytest.mark.parametrize("labels", [[2.0, 1.0, 2.0], [1.0, 1.0, 2.0]], ids=["unordered", "ordered"])
def test_a_number_an_axis_repeats_is_refused(labels):
    da = xr.DataArray([10.0, 20.0, 30.0], dims=["sigma"], coords={"sigma": labels})
    with pytest.raises(Exception, match="unique"):
        select_labeled(da, {"sigma": 1.0})


def test_select_exact_label():
    da = xr.DataArray([10.0, 20.0], dims=["node"], coords={"node": ["A", "B"]})
    assert float(select_labeled(da, {"node": "B"})) == 20.0


def test_select_numeric_list_on_non_index_coord():
    # A numeric list on a non-dimension coordinate uses nearest per element (not exact isin, which would silently miss on a continuous sweep).
    da = xr.DataArray(np.arange(5.0), dims=["point"], coords={"K": ("point", [700.0, 900.0, 1100.0, 1300.0, 1500.0])})
    out = select_labeled(da, {"K": [817, 1307]})  # nearest -> 900 (idx1), 1300 (idx3)
    np.testing.assert_allclose(out.values, [1.0, 3.0])


def test_select_sees_through_the_containers_per_variable_dim_prefix():
    """A spec says `node`, whatever the container had to rename the axis to.

    A saved result renames an axis to `<variable>__<axis>` when two of its variables carry same-named axes at different sizes. That prefix is a storage detail — a figure binding `sel: {node: PFC}` must not have to know which sibling observation forced it, nor fall back to selecting the module by index.
    """
    da = xr.DataArray([10.0, 20.0], dims=["winner__node"], coords={"winner__node": ["PPC", "PFC"]})
    assert float(select_labeled(da, {"node": "PFC"})) == 20.0


def test_select_raises_rather_than_guess_between_two_prefixed_axes():
    da = xr.DataArray(
        np.arange(4.0).reshape(2, 2),
        dims=["winner__node", "t_A__node"],
        coords={"winner__node": ["PPC", "PFC"], "t_A__node": ["PPC", "PFC"]},
    )
    with pytest.raises(KeyError, match="more than one axis"):
        select_labeled(da, {"node": "PFC"})


def test_an_unprefixed_axis_still_wins_over_a_prefixed_one():
    """The exact name is never overridden by a suffix match."""
    da = xr.DataArray(
        np.arange(4.0).reshape(2, 2),
        dims=["node", "other__node"],
        coords={"node": ["PPC", "PFC"], "other__node": ["x", "y"]},
    )
    out = select_labeled(da, {"node": "PFC"})
    assert list(out.dims) == ["other__node"]
    np.testing.assert_allclose(out.values, [2.0, 3.0])


def test_select_empty_is_identity():
    da = xr.DataArray([1.0, 2.0], dims=["x"])
    assert select_labeled(da, None) is da


def test_select_unknown_key_raises():
    da = xr.DataArray([1.0], dims=["x"], coords={"x": [0.0]})
    with pytest.raises(KeyError):
        select_labeled(da, {"y": 1.0})


# --------------------------------------------------------------------------- RECONCILE


def test_reconcile_identity():
    da = xr.DataArray([10.0, 20.0, 30.0], dims=["node"], coords={"node": ["A", "B", "C"]})
    out = reconcile_by_label(da, {"A": "A", "B": "B", "C": "C"}, ["A", "B", "C"])
    np.testing.assert_allclose(out.values, [10.0, 20.0, 30.0])


def test_reconcile_permuted_and_aliased():
    da = xr.DataArray([10.0, 20.0, 30.0], dims=["node"], coords={"node": ["A", "B", "C"]})
    amap = {"A": "A", "B": "B", "C": "C", "ALIAS_C": "C"}
    out = reconcile_by_label(da, amap, ["C", "A", "B"])
    np.testing.assert_allclose(out.values, [30.0, 10.0, 20.0])


def test_reconcile_matrix_both_axes():
    m = np.arange(9.0).reshape(3, 3)
    da = xr.DataArray(m, dims=["node_i", "node_j"], coords={"node_i": ["A", "B", "C"], "node_j": ["A", "B", "C"]})
    out = reconcile_by_label(da, {k: k for k in "ABC"}, ["C", "B", "A"])
    # rows and cols both reversed -> element [i,j] becomes original [2-i, 2-j]
    np.testing.assert_allclose(out.values, m[::-1, ::-1])


def test_reconcile_leaves_unlabelled_axis():
    da = xr.DataArray([1.0, 2.0, 3.0], dims=["x"])  # no coords -> untouched
    out = reconcile_by_label(da, {}, ["Z"])
    np.testing.assert_allclose(out.values, [1.0, 2.0, 3.0])


def test_reconcile_skips_non_node_string_axis():
    # A labelled NON-node axis ('pop') must be left alone; only the node axis is reordered.
    da = xr.DataArray(np.arange(6.0).reshape(2, 3), dims=["pop", "node"], coords={"pop": ["E", "I"], "node": ["A", "B", "C"]})
    out = reconcile_by_label(da, {k: k for k in "ABC"}, ["C", "A", "B"])
    assert list(out.coords["pop"].values) == ["E", "I"]  # untouched (no label overlap)
    assert list(out.coords["node"].values) == ["C", "A", "B"]  # reconciled
    np.testing.assert_allclose(out.sel(node="A").values, [0.0, 3.0])


@pytest.mark.parametrize("node_dims", [None, ["node"]], ids=["found-node-axes", "named-node-axes"])
def test_reconcile_on_a_network_with_no_nodes_is_refused_by_name(node_dims):
    """An empty node order matched no axis, so the array came back in its source's order, or the named axis came back empty, and nothing raised (G210)."""
    da = xr.DataArray([10.0, 20.0, 30.0], dims=["node"], coords={"node": ["A", "B", "C"]})
    with pytest.raises(ValueError, match=r"`reconcile: by_label` on the reference to experiment '5'.* has no nodes"):
        reconcile_by_label(da, {}, [], node_dims=node_dims, what="the reference to experiment '5'")


# --------------------------------------------------------------------------- sel/mode helpers


def test_sel_dict_and_reconcile_mode():
    ref = _ref(sel=_sel(**{"KuramotoInertia.K": 817}), reconcile="by_label")
    assert sel_dict(ref) == {"KuramotoInertia.K": 817}
    assert reconcile_mode(ref) == "by_label"
    assert reconcile_mode(_ref()) is None


def test_sel_dict_reads_the_keyed_dict_spelling():
    """A study writes ``sel: {variable: phi}`` — a NAME-KEYED collection, which is what the loader hands back. Reading only the list spelling silently dropped the selection, so a sourced argument arrived unsliced (whole trajectory instead of one state variable)."""
    sel = {
        "variable": SimpleNamespace(name="variable", value="phi"),
        "time": SimpleNamespace(name="time", value=[0.006, 0.016]),
    }
    assert sel_dict(_ref(sel=sel)) == {"variable": "phi", "time": [0.006, 0.016]}


# --------------------------------------------------------------------------- full pipeline


def test_resolve_dataref_end_to_end(sweep_h5):
    root, _ = sweep_h5
    ref = _ref(experiment="32", output="lyapunov_xi", sel=_sel(**{"KuramotoInertia.K": 1307}))
    out = dr.resolve_dataref(ref, results_root=root)
    assert list(out.coords["node"].values) == ["A", "B", "C"]
    np.testing.assert_allclose(out.values, [3.0, 3.1, 3.2])


def test_resolve_dataref_with_reconcile(vec_h5):
    root, _ = vec_h5
    ref = _ref(experiment="5", output="g", reconcile="by_label")
    out = dr.resolve_dataref(ref, results_root=root, node_order=lambda: (["C", "A", "B"], {}))
    np.testing.assert_allclose(out.values, [30.0, 10.0, 20.0])
    assert list(out.coords["node"].values) == ["C", "A", "B"]


def test_by_label_with_no_node_order_to_lay_out_on_is_refused_by_name(vec_h5):
    """Given no network's order, a `by_label` reference came back in its source's order as if aligned (G207)."""
    root, _ = vec_h5
    with pytest.raises(ValueError, match=r"`reconcile: by_label` on the reference to experiment '5', output 'g'"):
        dr.resolve_dataref(_ref(experiment="5", output="g", reconcile="by_label"), results_root=root)


def test_a_caller_that_lays_out_by_label_itself_gets_the_source_order(vec_h5):
    root, _ = vec_h5
    out = dr.resolve_dataref(_ref(experiment="5", output="g", reconcile="by_label"), results_root=root, reconcile=False)
    assert list(out.coords["node"].values) == ["A", "B", "C"]


# --------------------------------------------------------------------------- transform


def test_apply_transform_and_none():
    from tvbo.report.figures.registry import register_transform

    @register_transform("_xsrc_test_last_point")
    def _last(da):
        return da.isel({da.dims[0]: -1})

    da = xr.DataArray(np.arange(6.0).reshape(3, 2), dims=["point", "node"])
    np.testing.assert_allclose(dr.apply_transform(da, "_xsrc_test_last_point").values, [4.0, 5.0])
    assert dr.apply_transform(da, None) is da


def test_resolve_dataref_with_transform(sweep_h5):
    root, _ = sweep_h5
    from tvbo.report.figures.registry import register_transform

    @register_transform("_xsrc_test_endpoint")
    def _endpoint(da):
        return da.isel({da.dims[0]: -1})  # last branch point (the operating-point pattern)

    ref = _ref(experiment="32", output="lyapunov_xi", transform="_xsrc_test_endpoint")
    out = dr.resolve_dataref(ref, results_root=root)
    np.testing.assert_allclose(out.values, [4.0, 4.1, 4.2])  # row 4 (last of 5 points)


# --------------------------------------------------------------------------- table fallback


@pytest.fixture
def table_h5(tmp_path):
    """A DataFrame-backed container: one variable per column over a single ``<analysis>_row`` dim."""
    ds = xr.Dataset(
        {"stats__r": (("stats_row",), np.array([0.1, 0.2])), "stats__p": (("stats_row",), np.array([0.5, 0.6]))},
        coords={"stats_row": ["alpha", "beta"]},
    )
    p = tmp_path / "out" / "nc" / "exp7" / "study_exp-7_result.h5"
    p.parent.mkdir(parents=True)
    ds.to_netcdf(p, engine="h5netcdf")
    return tmp_path, p


def test_resolve_dataref_returns_the_whole_table(table_h5):
    """``output`` naming the analysis itself means the frame it wrote, columns unprefixed."""
    root, _ = table_h5
    out = dr.resolve_dataref(_ref(experiment="7", output="stats"), results_root=root)
    assert list(out.columns) == ["r", "p"]
    assert list(out.index) == ["alpha", "beta"]


@pytest.mark.parametrize("extra", [{"sel": _sel(metric="r")}, {"transform": "_xsrc_test_endpoint"}, {"reconcile": "by_label"}])
def test_table_refuses_a_directive_it_cannot_apply(table_h5, extra):
    """SLICE / transform / RECONCILE have no meaning on a table, so declaring one raises rather than returning an array the directive never touched."""
    root, _ = table_h5
    with pytest.raises(ValueError, match="whole table"):
        dr.resolve_dataref(_ref(experiment="7", output="stats", **extra), results_root=root)


# --------------------------------------------------------------------------- one run per experiment


def test_two_runs_of_one_experiment_under_the_root_raise_rather_than_pick_one(tmp_path):
    """Different runs of the same experiment are not interchangeable.

    A study whose results root also holds retrieved archives has many `exp-34_*_result.h5` under it — thirteen, in the case that found this, with fc_corr spanning NaN to 0.903. Returning the first sorted hit bound a figure to whichever path sorted first and reported 0.070 as the fit: a wrong number that reads as a finding.
    """
    (tmp_path / "nc").mkdir()
    (tmp_path / "nc" / "exp-34_desc-Model_result.h5").write_bytes(b"")
    (tmp_path / "archive" / "kit_a" / "results" / "34").mkdir(parents=True)
    (tmp_path / "archive" / "kit_a" / "results" / "34" / "exp-34_desc-Model_result.h5").write_bytes(b"")

    with pytest.raises(AmbiguousContainerError, match="different runs of the same experiment"):
        locate_exp_container(tmp_path, 34)

    # Narrowing the root to the canonical container resolves it.
    assert locate_exp_container(tmp_path / "nc", 34).name == "exp-34_desc-Model_result.h5"


def test_the_network_sidecar_is_not_a_second_candidate(tmp_path):
    """A container ships beside its `*_network.h5`; that pair is ONE run, not an ambiguity."""
    (tmp_path / "exp-7_desc-Model_result.h5").write_bytes(b"")
    (tmp_path / "exp-7_desc-Model_result_network.h5").write_bytes(b"")
    assert locate_exp_container(tmp_path, 7).name == "exp-7_desc-Model_result.h5"


def test_a_per_subject_cohort_is_one_run_not_many(tmp_path):
    """`_save_per_subject` writes one shard per subject into ONE directory.

    A `dataset.batch_mode: on_device` cohort of N subjects produces N files matching `*exp-<id>_*.h5` that differ only in their `sub-` entity — the BIDS result pattern is `[sub-{subject}_]exp-{experiment}[_desc-{description}]_result.h5`. That is one run of the experiment, so every `used:` DataRef and warm start against it must still resolve; only genuinely different runs are the ambiguity worth refusing.
    """
    for sid in ("01", "02", "03"):
        (tmp_path / f"sub-{sid}_exp-34_desc-Model_result.h5").write_bytes(b"")
    assert locate_exp_container(tmp_path, 34).name == "sub-01_exp-34_desc-Model_result.h5"


def test_the_same_subject_shard_in_two_directories_still_raises(tmp_path):
    """Two copies of one shard are two runs, whatever the `sub-` entity says."""
    for sub in ("nc", "archive"):
        (tmp_path / sub).mkdir()
        (tmp_path / sub / "sub-01_exp-34_desc-Model_result.h5").write_bytes(b"")

    with pytest.raises(AmbiguousContainerError, match="different runs of the same experiment"):
        locate_exp_container(tmp_path, 34)


def test_an_aggregate_container_beside_a_shard_still_raises(tmp_path):
    """Stripping the `sub-` entity collapses these to one stem, but they are two runs.

    A whole-cohort container and a per-subject shard of the same experiment describe different runs — one non-sharded, one sharded — so returning either would be the silent choice the ambiguity check exists to refuse. Only an all-shards set is a cohort.
    """
    (tmp_path / "exp-34_desc-Model_result.h5").write_bytes(b"")
    (tmp_path / "sub-01_exp-34_desc-Model_result.h5").write_bytes(b"")

    with pytest.raises(AmbiguousContainerError, match="different runs of the same experiment"):
        locate_exp_container(tmp_path, 34)


def test_select_sees_through_the_prefix_on_a_non_dimension_coordinate():
    """The prefix rule applies to coordinates too, not only to dims.

    A branch-point array is dimmed by `branch_point` with `K` a 1-D coordinate along it — the case `select_labeled` exists to support. The container renames that coordinate by the same collision rule it applies to axes, so a suffix search over dims alone leaves the spec's `sel: {K: ...}` unresolvable.
    """
    da = xr.DataArray(
        [1.0, 2.0, 3.0],
        dims=["branch_point"],
        coords={"winner__K": ("branch_point", [0.1, 0.2, 0.3])},
    )
    out = select_labeled(da, {"K": 0.2})
    assert float(out) == 2.0


def test_analysis_container_path_flat_default(tmp_path):
    """A fresh root (neither layout on disk) resolves to the flat ana- container."""
    p = analysis_container_path(tmp_path, "edf9_lag_wave")
    assert p.parent == tmp_path
    assert p.name.startswith("ana-") and p.name.endswith("_result.h5")


def test_the_write_target_is_flat_even_beside_a_legacy_container(tmp_path):
    """A write never lands in the pre-record layout: the figure adapter globs the root flat."""
    legacy = tmp_path / "results" / "edf9_lag_wave" / "result.h5"
    legacy.parent.mkdir(parents=True)
    legacy.write_bytes(b"")
    resolved = analysis_container_path(tmp_path, "edf9_lag_wave")
    assert resolved.parent == tmp_path and resolved.name.startswith("ana-")


def test_locate_falls_back_to_the_legacy_container(tmp_path):
    """A container produced under results/<name>/ keeps resolving there mid-migration."""
    legacy = legacy_analysis_container_path(tmp_path, "edf9_lag_wave")
    legacy.parent.mkdir(parents=True)
    legacy.write_bytes(b"")
    assert locate_analysis_container(tmp_path, "edf9_lag_wave") == legacy


def test_locate_prefers_the_flat_container_over_the_legacy_one(tmp_path):
    """Once the analysis is rewritten flat, that container shadows the legacy one."""
    legacy = legacy_analysis_container_path(tmp_path, "edf9_lag_wave")
    legacy.parent.mkdir(parents=True)
    legacy.write_bytes(b"")
    flat = analysis_container_path(tmp_path, "edf9_lag_wave")
    flat.write_bytes(b"")
    assert locate_analysis_container(tmp_path, "edf9_lag_wave") == flat


# ------------------------------------------------------- cross-STUDY, not just cross-experiment


@pytest.fixture
def two_studies(tmp_path):
    """A study-of-studies holding two members, each with its own `exp-1` under its own results root."""
    from tvbo.specify.sources.study_layout import file_relpath, study_path

    marker = file_relpath("dataset_description")
    (tmp_path / marker).write_text('{"Name": "Holder", "BIDSVersion": "1.10.1", "DatasetType": "study"}')
    for name, value in (("Alpha", 1.0), ("Beta", 2.0)):
        root = tmp_path / "members" / name
        results = study_path("results", root=root)
        results.mkdir(parents=True)
        (root / marker).write_text(f'{{"Name": "{name}", "BIDSVersion": "1.10.1", "DatasetType": "study"}}')
        (root / f"{name}.yaml").write_text("tvbo_class: tvbo:SimulationStudy\n")
        xr.Dataset({"signal": xr.DataArray(np.full(3, value), dims=["time"])}).to_netcdf(
            results / "exp-1_result.h5", engine="h5netcdf"
        )
    return tmp_path


def _results(root):
    from tvbo.specify.sources.study_layout import study_path

    return study_path("results", root=root)


def test_a_reference_naming_another_study_reads_that_studys_run(two_studies):
    """Both members have an `exp-1`; the study segment is the only thing that tells them apart."""
    beta = _results(two_studies / "members" / "Beta")
    da = dr.resolve_dataref(_ref(iri="tvbo:exp/Alpha/exp-1", output="signal"), results_root=beta)
    assert float(da.values[0]) == 1.0


def test_a_reference_naming_its_own_study_still_reads_locally(two_studies):
    """The same-study spelling is what an in-study figure already uses, so it cannot change meaning."""
    beta = _results(two_studies / "members" / "Beta")
    da = dr.resolve_dataref(_ref(iri="tvbo:exp/Beta/exp-1", output="signal"), results_root=beta)
    assert float(da.values[0]) == 2.0


def test_a_reference_with_no_study_segment_reads_locally(two_studies):
    """A bare `exp-1` means this study's, which is the ergonomic the short forms exist for."""
    beta = _results(two_studies / "members" / "Beta")
    da = dr.resolve_dataref(_ref(iri="exp-1", output="signal"), results_root=beta)
    assert float(da.values[0]) == 2.0


def test_a_study_outside_the_tree_raises_rather_than_binding_locally(two_studies):
    """Silently reading the referring study's own `exp-1` is the failure this resolution exists to prevent."""
    beta = _results(two_studies / "members" / "Beta")
    with pytest.raises(FileNotFoundError, match="Nowhere"):
        dr.resolve_dataref(_ref(iri="tvbo:exp/Nowhere/exp-1", output="signal"), results_root=beta)


def test_an_ambiguous_study_name_raises_rather_than_picking(two_studies):
    """Two members answering to one name is a tree the reference cannot disambiguate, so neither can the resolver."""
    from tvbo.specify.sources.study_layout import file_relpath, sibling_study_root

    duplicate = two_studies / "members" / "Gamma"
    duplicate.mkdir()
    (duplicate / file_relpath("dataset_description")).write_text('{"Name": "Gamma", "BIDSVersion": "1.10.1"}')
    (duplicate / "Alpha.yaml").write_text("tvbo_class: tvbo:SimulationStudy\n")
    sibling_study_root.cache_clear()
    with pytest.raises(FileNotFoundError, match="more than one member"):
        sibling_study_root("Alpha", str(_results(two_studies / "members" / "Beta")))


def test_a_copy_of_a_study_in_a_hidden_folder_is_no_second_member(two_studies):
    """A working copy under a dot folder leaves the name with its one member."""
    from tvbo.specify.sources.study_layout import sibling_study_root

    alpha = two_studies / "members" / "Alpha"
    shutil.copytree(alpha, two_studies / ".staging" / "Alpha")
    sibling_study_root.cache_clear()
    assert sibling_study_root("Alpha", _results(two_studies / "members" / "Beta")) == alpha.resolve()


def test_a_copy_of_a_tree_in_a_hidden_folder_reads_its_own_members(two_studies):
    """A worktree under a dot folder resolves a name among its own members, never in the tree around it."""
    from tvbo.specify.sources.study_layout import sibling_study_root

    copy = shutil.copytree(two_studies, two_studies / ".staging" / "tree")
    sibling_study_root.cache_clear()
    assert sibling_study_root("Alpha", _results(copy / "members" / "Beta")) == (copy / "members" / "Alpha").resolve()


def test_a_study_is_named_by_the_citekey_it_declares(tmp_path):
    """A study answers to the identity it states, not only to where it happens to sit.

    The manuscript root is the case in the wild: the directory and the recipe are both `tvbo-manuscript`, the recipe declares `citekey: tvbo_manuscript`, and every one of its own bindings names it by that. Matching only the directory and the stem made a study unable to name its own results.
    """
    from tvbo.specify.sources.study_layout import file_relpath, study_path

    marker = file_relpath("dataset_description")
    root = tmp_path / "hyphen-named"
    results = study_path("results", root=root)
    results.mkdir(parents=True)
    (root / marker).write_text('{"Name": "Root", "BIDSVersion": "1.10.1", "DatasetType": "study"}')
    (root / "hyphen-named.yaml").write_text("citekey: underscore_named\ntvbo_class: tvbo:SimulationStudy\n")
    xr.Dataset({"signal": xr.DataArray(np.full(3, 7.0), dims=["time"])}).to_netcdf(
        results / "ana-fidelity_result.h5", engine="h5netcdf"
    )

    da = dr.resolve_dataref(_ref(iri="tvbo:ana/underscore_named/fidelity", output="signal"), results_root=results)
    assert float(da.values[0]) == 7.0


def test_a_nested_citekey_is_not_mistaken_for_the_documents(tmp_path):
    """Only a root-level `citekey` names the document; one indented under a member describes that member."""
    from tvbo.specify.sources.study_layout import file_relpath, study_names

    root = tmp_path / "outer"
    root.mkdir()
    (root / file_relpath("dataset_description")).write_text('{"Name": "Outer", "BIDSVersion": "1.10.1"}')
    (root / "outer.yaml").write_text("citekey: outer_study\nstudies:\n  - citekey: inner_study\n")
    assert "outer_study" in study_names(root)
    assert "inner_study" not in study_names(root)
