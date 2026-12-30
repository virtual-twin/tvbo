"""A `sel` entry that takes its label from another result: `sel: {repetition: {used: {analysis: drawn, output: seed}}}`.

A label known only after a run, such as the repetition an analysis drew, selects a field of another run in one reference, where it took one analysis per field. The label's reference is resolved first and is a dependency of whatever reads the outer reference. A reference of several values selects at each of them, the result lying along that reference's own axes, so the cells one container lists select those cells of another's grid. A label the outer array does not hold, a float one beyond roundoff included, is refused by name instead of the nearest label being taken.
"""

import numpy as np
import pytest
import xarray as xr

from tvbo import SimulationExperiment
from tvbo.run.analysis.container import container_path
from tvbo.run.analysis.order import dependencies
from tvbo.specify.datamodel import Analysis, DataRef
from tvbo.specify.sources import dataref
from tvbo.specify.sources.labelled import HOLDS
from tvbo.specify.sources.result_records import network_trial
from tvbo.specify.sources.selection import Label, sel_dict, select_labeled

RATE = np.arange(12.0).reshape(3, 4)
"""Exp 7's rate on (repetition, time), repetitions labelled 10, 20 and 30."""


@pytest.fixture
def results(tmp_path):
    """A results root holding Exp 7's rates and the analysis `drawn`, whose `seed` is 20 and whose `seeds` are 10 and 20."""
    xr.Dataset({"observation__rate": (("repetition", "time"), RATE)}, coords={"repetition": [10, 20, 30]}).to_netcdf(
        tmp_path / "exp-7_model-Toy_result.h5", engine="h5netcdf"
    )
    xr.Dataset(
        {"observation__seed": ((), 20), "observation__seeds": (("pick",), [10, 20]), "observation__absent": ((), 25)}
    ).to_netcdf(container_path("drawn", tmp_path), engine="h5netcdf")
    return tmp_path


def _rate(output="seed"):
    return DataRef(
        experiment=7, output="observation__rate", sel={"repetition": {"used": {"analysis": "drawn", "output": output}}}
    )


def test_the_label_is_read_from_the_reference(results):
    da = dataref.resolve_dataref(_rate(), results_root=results)
    assert da.dims == ("time",)
    np.testing.assert_array_equal(da.values, RATE[1])


def test_a_label_is_read_from_the_shard_of_the_running_session(results):
    """A label read from a per-subject experiment comes from the shard of the session the reader runs, as any reference of that run is."""
    for session, seed in (("pre", 10), ("post", 30)):
        xr.Dataset({"observation__seed": ((), seed)}).to_netcdf(
            results / f"sub-01_ses-{session}_exp-3_desc-Model_result.h5", engine="h5netcdf"
        )
    ref = DataRef(experiment=7, output="observation__rate", sel={"repetition": {"used": {"experiment": 3, "output": "seed"}}})
    da = dataref.resolve_dataref(ref, results_root=results, subject="01", session="post")
    np.testing.assert_array_equal(da.values, RATE[2])


def test_labels_of_several_values_select_each_along_their_own_axis(results):
    da = dataref.resolve_dataref(_rate("seeds"), results_root=results)
    assert da.dims == ("pick", "time")
    np.testing.assert_array_equal(da.values, RATE[[0, 1]])
    np.testing.assert_array_equal(da["repetition"].values, [10, 20])


GRID = np.arange(12.0).reshape(3, 4)
"""Exp 6's loss on a (G, w) grid, G at 0.1, 0.2 and 0.3 and w at 0.5 to 2.0, as linspace computes them."""


@pytest.fixture
def cells(tmp_path):
    """Exp 6's grid; the analysis `listed` that lists three of its cells, G and w along `cell`, each a few epsilons off the grid's labels, `off`, a cell between its points, and `one`, a listing of one cell; `relabelled`, the same w on cells labelled otherwise, and `short`, the first two of them."""
    xr.Dataset(
        {"observation__loss": (("G", "w"), GRID)}, coords={"G": np.linspace(0.1, 0.3, 3), "w": np.linspace(0.5, 2.0, 4)}
    ).to_netcdf(tmp_path / "exp-6_model-Toy_result.h5", engine="h5netcdf")
    g, w = np.array([0.1 * 3, 0.1, 0.2]), np.array([2.0, 0.5 * 3 / 3, 1.0 + 1e-15])
    xr.Dataset(
        {
            "observation__g": ("cell", g),
            "observation__w": ("cell", w),
            "observation__off": ("cell", [0.1, 0.15, 0.3]),
            "observation__one": ("single", [0.3]),
        },
        coords={"cell": [7, 8, 9], "single": [7]},
    ).to_netcdf(container_path("listed", tmp_path), engine="h5netcdf")
    for name, labels in (("relabelled", [1, 2, 3]), ("short", [7, 8])):
        xr.Dataset({"observation__w": ("cell", w[: len(labels)])}, coords={"cell": labels}).to_netcdf(
            container_path(name, tmp_path), engine="h5netcdf"
        )
    return tmp_path


def _at_cells(g="g", w_from="listed"):
    sel = {"G": {"used": {"analysis": "listed", "output": g}}, "w": {"used": {"analysis": w_from, "output": "w"}}}
    return DataRef(experiment=6, output="observation__loss", sel=sel)


def test_the_cells_one_container_lists_select_those_of_another_grid_pointwise(cells):
    """Labels read from two references along one axis pick one grid point each, as xarray's pointwise selection does, the float labels matched within roundoff; the cells keep the listing's own labels."""
    da = dataref.resolve_dataref(_at_cells(), results_root=cells)
    assert da.dims == ("cell",) and da["cell"].values.tolist() == [7, 8, 9]
    np.testing.assert_array_equal(da.values, [GRID[2, 3], GRID[0, 0], GRID[1, 1]])


def test_a_listing_of_one_cell_keeps_its_axis(cells):
    """A reference holding one value along an axis of its own selects as one of several does, along that axis, so a listing of one cell reads as a listing of two."""
    ref = DataRef(experiment=6, output="observation__loss", sel={"G": {"used": {"analysis": "listed", "output": "one"}}})
    da = dataref.resolve_dataref(ref, results_root=cells)
    assert da.dims == ("single", "w") and da["single"].values.tolist() == [7]
    np.testing.assert_array_equal(da.values, GRID[[2]])


@pytest.mark.parametrize("other", ["relabelled", "short"])
def test_two_listings_along_one_axis_that_label_it_otherwise_are_refused(cells, other):
    """Labels read from two references along one axis are paired by that axis's labels, never by position: listings on cells 7 to 9 and 1 to 3, or of three cells and two, are refused, naming both references."""
    with pytest.raises(ValueError, match=rf"'w' takes .*'{other}'.*'cell'.*'listed'.*paired by position"):
        dataref.resolve_dataref(_at_cells(w_from=other), results_root=cells)


def _grid(g):
    return xr.DataArray(np.arange(len(g) * 2.0).reshape(len(g), 2), dims=["G", "w"], coords={"G": np.asarray(g, dtype=float)})


@pytest.mark.parametrize("label", [np.array([0.1, 0.3]), [0.1, 0.3]], ids=["array", "list"])
def test_a_label_of_several_values_without_axes_of_its_own_is_refused(label):
    """Several labels that carry no axis would select along none; they are refused rather than read at the first."""
    with pytest.raises(ValueError, match=r"'G' takes 2 labels .*labelled array"):
        select_labeled(_grid([0.1, 0.2, 0.3]), {"G": Label(label)})


def test_a_float_label_within_roundoff_of_two_held_labels_is_refused_as_held_twice():
    """0.3000000000000001 lies within roundoff of both 0.3 and 0.1 + 0.2; it names two entries, so it is refused rather than read at the nearer."""
    with pytest.raises(ValueError, match=r"0\.3000000000000001.*held more than once"):
        select_labeled(_grid([0.1, 0.3, 0.1 + 0.2]), {"G": Label(0.3000000000000001)})


def test_labels_along_the_axis_they_select_take_its_place():
    """Labels read along the axis they select, such as a `coordinate:` of a result sliced along it, pair with nothing: the selection replaces that axis by theirs, rows 0.1 and 0.3 of three."""
    picked = xr.DataArray([0.1, 0.3], dims=["G"], coords={"G": [0.1, 0.3]})
    da = select_labeled(_grid([0.1, 0.2, 0.3]), {"G": Label(picked)})
    assert da.dims == ("G", "w") and da["G"].values.tolist() == [0.1, 0.3]
    np.testing.assert_array_equal(da.values, [[0.0, 1.0], [4.0, 5.0]])


def test_a_label_matches_an_axis_label_within_roundoff_of_the_axis_scale():
    """`arange(-0.3, 0.31, 0.1)` holds 2.8e-17 where 0 is meant; the label 0.0 names it, as two axes within roundoff of the axis' largest label are the same labels."""
    axis = np.arange(-0.3, 0.31, 0.1)
    assert axis[3] != 0.0
    da = select_labeled(_grid(axis), {"G": Label(0.0)})
    np.testing.assert_array_equal(da.values, [6.0, 7.0])


def test_a_label_on_an_empty_float_axis_is_refused_by_name():
    with pytest.raises(ValueError, match=r"'G' takes the label 0\.1 .*not among"):
        select_labeled(_grid([]), {"G": Label(0.1)})


def test_labels_missing_and_labels_held_twice_are_named_apart():
    """Of the labels 0.15 and 0.3, the first is not held and the second held twice; the refusal names each with its own reason."""
    label = xr.DataArray([0.15, 0.3], dims=["cell"])
    with pytest.raises(ValueError, match=r"0\.15 .*not among.*0\.3 .*held more than once"):
        select_labeled(_grid([0.1, 0.3, 0.3]), {"G": Label(label)})


def test_a_listed_cell_the_grid_does_not_hold_is_refused(cells):
    """G = 0.15 lies between the grid's 0.1 and 0.2; it is refused rather than read at the nearest of them."""
    with pytest.raises(ValueError, match=r"'G' takes the labels .*0\.15.*not among the labels 0\.1, 0\.2"):
        dataref.resolve_dataref(_at_cells("off"), results_root=cells)


def test_a_label_the_array_does_not_hold_is_refused(results):
    """25 lies between the stored repetitions 20 and 30; it is refused rather than read as the nearest of them."""
    with pytest.raises(ValueError, match=r"25.*not among the labels 10, 20, 30 "):
        dataref.resolve_dataref(_rate("absent"), results_root=results)


def test_the_label_reference_is_a_dependency_of_an_analysis():
    analysis = Analysis(name="field", arguments={"x": {"used": _rate()}}, equation={"rhs": "x"}, dims=["time"])
    deps = dependencies(analysis)
    assert deps["analyses"] == {"drawn"} and 7 in {int(e) for e in deps["experiments"]}


def test_the_label_reference_is_a_dependency_of_an_experiment():
    experiment = SimulationExperiment.from_string(
        """
id: 1
dynamics:
  name: Relax
  parameters:
    k: {value: 0.5, used: {experiment: 7, output: observation__rate, sel: {repetition: {used: {analysis: drawn, output: seed}}, time: 0}}}
  state_variables:
    x: {equation: {rhs: "k - x"}, initial_value: 0.0}
integration: {method: euler, step_size: 1.0, duration: 10.0}
"""
    )
    assert {getattr(ref, "analysis", None) for ref in experiment.declared_references()} >= {"drawn"}


@pytest.fixture
def gathered(results):
    """Exp 8, gathered from whole-run cells whose repetition 30 holds three time samples and the others four, and Exp 9, a branch whose points carry a `K` coordinate and an unlabelled `seedpos` axis."""
    rate = RATE.copy()
    rate[2, 3] = np.nan
    holds = np.ones((3, 4), bool)
    holds[2, 3] = False
    xr.Dataset(
        {"observation__rate": (("repetition", "time"), rate)},
        coords={"repetition": [10, 20, 30], "time": [0, 1, 2, 3], f"{HOLDS}time": (("repetition", "time"), holds)},
    ).to_netcdf(results / "exp-8_model-Toy_result.h5", engine="h5netcdf")
    xr.Dataset(
        {"observation__x": (("branch_point",), [1.0, 2.0, 3.0]), "observation__bare": (("seedpos", "time"), RATE)},
        coords={"K": (("branch_point",), [0.1, 0.2, 0.3])},
    ).to_netcdf(results / "exp-9_model-Toy_result.h5", engine="h5netcdf")
    xr.Dataset({"observation__k": ((), 0.2), "observation__one": ((), 1)}).to_netcdf(
        container_path("picked", results), engine="h5netcdf"
    )
    return results


def _picked(experiment, output, dim, label, analysis="picked"):
    """Exp *experiment*'s *output* at the label along *dim* that *analysis* stores as *label*."""
    return DataRef(experiment=experiment, output=output, sel={dim: {"used": {"analysis": analysis, "output": label}}})


def test_a_gathered_cell_is_read_at_the_referenced_label_as_at_a_written_one(gathered):
    """The cell is selected before the gather's padding is taken off, so the cells' different time extents do not refuse the read."""
    plain = dataref.resolve_dataref(
        DataRef(experiment=8, output="observation__rate", sel={"repetition": 20}), results_root=gathered
    )
    referenced = dataref.resolve_dataref(_picked(8, "observation__rate", "repetition", "seed", "drawn"), results_root=gathered)
    np.testing.assert_array_equal(referenced.values, plain.values)
    np.testing.assert_array_equal(referenced.values, RATE[1])


def test_the_transform_takes_the_selected_label_as_after_a_written_one(gathered):
    from tvbo.specify.sources.array_transforms import TRANSFORMS

    TRANSFORMS["peak_normalised_test"] = lambda da: da / da.max()
    try:
        ref = _picked(7, "observation__rate", "repetition", "seed", "drawn")
        ref.transform = "peak_normalised_test"
        np.testing.assert_allclose(dataref.resolve_dataref(ref, results_root=gathered).values, RATE[1] / RATE[1].max())
    finally:
        del TRANSFORMS["peak_normalised_test"]


def test_a_label_of_a_coordinate_that_is_no_dimension_is_selected_exactly(gathered):
    assert float(dataref.resolve_dataref(_picked(9, "observation__x", "K", "k"), results_root=gathered)) == 2.0


def test_a_label_on_an_axis_without_labels_is_refused(gathered):
    """`seedpos` holds no labels, so a label read from another result would be matched against positions."""
    with pytest.raises(
        ValueError,
        match=r"'seedpos' takes the label 1 from the reference to analysis 'picked', output 'one', and the array holds no labels along it",
    ):
        dataref.resolve_dataref(_picked(9, "observation__bare", "seedpos", "one"), results_root=gathered)


def test_a_reader_that_does_not_resolve_references_refuses_a_referenced_label_by_name():
    """A figure layer reads its `sel` as written; a label that only a resolved reference holds is refused there, naming it, rather than met as `None`."""
    from tvbo.report.figures.containers import plain_sel

    for read in (sel_dict, plain_sel):
        with pytest.raises(ValueError, match=r"'repetition' takes its label from .*'drawn'.*resolve"):
            read(_rate())


def test_the_label_reference_is_a_dependency_of_a_network_layer():
    from tvbo import Network

    network = Network(number_of_nodes=2, edges=[{"label": "weight", "used": _rate()}])
    assert {getattr(ref, "analysis", None) for ref in network.declared_references()} >= {"drawn"}


def test_a_cohort_reference_with_a_referenced_label_off_subject_follows_the_run():
    """Planning a per-subject fan-out reads only a cohort reference's `subject` entry; a referenced label on another axis neither pins a member nor stops the plan."""
    from tvbo.specify.sources.cohort import follows_run, pinned_members

    ref = DataRef(cohort="hcp", output="fc", sel={"repetition": {"used": {"analysis": "drawn", "output": "seed"}}})
    assert pinned_members(ref) is None
    assert follows_run(ref)


REFERENCED_MEMBER = DataRef(cohort="hcp", output="fc", sel={"subject": {"used": {"analysis": "drawn", "output": "seed"}}})
"""A cohort reference whose `subject` is the member another result names."""


def test_a_cohort_reference_whose_subject_label_is_referenced_pins_one_member_when_planned():
    """Planning reads the `subject` entry as a pin to the one member the result names, without reading that result, so the reference follows no run and narrows no fan-out."""
    from tvbo.specify.sources.cohort import follows_run

    assert not follows_run(REFERENCED_MEMBER)


def test_the_member_a_referenced_subject_names_is_refused_where_planning_needs_it(tmp_path):
    """A kit's bundle is planned before any run, so it cannot tell which member's files to carry; the refusal names the way out."""
    from tvbo.specify.datamodel import Dataset
    from tvbo.specify.sources.cohort import members_read

    dataset = Dataset(dataset_id="d", bids_root=str(tmp_path), cohorts=[{"cohort_id": "hcp", "members": ["01", "02"]}])
    with pytest.raises(
        ValueError, match=r"cohort 'hcp' takes its `subject` from .*'drawn'.*planning.*`sel: \{subject: <member>\}`"
    ):
        members_read(REFERENCED_MEMBER, [dataset])


def test_a_local_network_reference_reads_its_label_from_a_reference(tmp_path):
    """`output: network.weight` names the run's own network; a `sel` label read from another result selects on it as a written one does."""
    from tvbo import Network

    xr.Dataset({"observation__node": ((), "B")}).to_netcdf(container_path("hub", tmp_path), engine="h5netcdf")
    network = Network.from_matrix(weights=np.arange(9.0).reshape(3, 3), labels=["A", "B", "C"])
    referenced = DataRef(output="network.weight", sel={"node_i": {"used": {"analysis": "hub", "output": "node"}}})
    written = DataRef(output="network.weight", sel={"node_i": "B"})
    got = dataref.network_reference_array(referenced, network, "probe", results_root=tmp_path)
    xr.testing.assert_equal(got, dataref.network_reference_array(written, network, "probe", results_root=tmp_path))


def test_a_local_network_reference_reads_several_labels_from_a_reference(tmp_path):
    """A reference of several node labels selects the run's network at each of them, along the reference's own axis, as it selects any array."""
    from tvbo import Network

    xr.Dataset({"observation__node": ("hub", ["C", "A"])}).to_netcdf(container_path("hub", tmp_path), engine="h5netcdf")
    weights = np.arange(9.0).reshape(3, 3)
    network = Network.from_matrix(weights=weights, labels=["A", "B", "C"])
    referenced = DataRef(output="network.weight", sel={"node_i": {"used": {"analysis": "hub", "output": "node"}}})
    got = dataref.network_reference_array(referenced, network, "probe", results_root=tmp_path)
    assert got.dims[0] == "hub"
    np.testing.assert_array_equal(got.values, weights[[2, 0]])


@pytest.mark.parametrize("held", [2, xr.DataArray([2], dims="pick")], ids=["scalar", "one-along-an-axis"])
def test_a_trial_read_from_a_reference_goes_to_the_trial_check_as_its_value(held):
    """A trial read from a reference holding one value, a scalar or one entry along an axis of its own, is that value for the trial check, which takes one trial."""
    assert network_trial("network.weight", {"trial": Label(held), "node": "A"}) == (2, {"node": "A"})


def test_a_subject_read_from_a_reference_of_one_value_pins_that_member_read_as_its_own():
    """A `subject` read from a reference holding one member along an axis of its own pins that member, read as its own array as a written one is, not as a list of one stacked on `subject`."""
    from tvbo.specify.sources.cohort import pinned_members

    resolved = dataref.with_referenced_labels(REFERENCED_MEMBER, lambda used: xr.DataArray(["01"], dims="pick"))
    assert pinned_members(resolved) == (["01"], False)
