"""A `sel` entry that takes its label from another result: `sel: {repetition: {used: {analysis: drawn, output: seed}}}`.

A label known only after a run, such as the repetition an analysis drew, selects a field of another run in one reference, where it took one analysis per field. The label's reference is resolved first and is a dependency of whatever reads the outer reference; a label of several values, and one the outer array does not hold, are refused by name instead of the nearest label being taken.
"""

import numpy as np
import pytest
import xarray as xr

from tvbo import SimulationExperiment
from tvbo.data import analysis_io, dataref
from tvbo.datamodel import Analysis, DataRef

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
    ).to_netcdf(analysis_io.container_path("drawn", tmp_path), engine="h5netcdf")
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


def test_a_label_of_several_values_is_refused(results):
    with pytest.raises(ValueError, match=r"'repetition' takes its label from .*'seeds'.*2 values"):
        dataref.resolve_dataref(_rate("seeds"), results_root=results)


def test_a_label_the_array_does_not_hold_is_refused(results):
    """25 lies between the stored repetitions 20 and 30; it is refused rather than read as the nearest of them."""
    with pytest.raises(ValueError, match=r"25.*not among the labels 10, 20, 30 "):
        dataref.resolve_dataref(_rate("absent"), results_root=results)


def test_the_label_reference_is_a_dependency_of_an_analysis():
    analysis = Analysis(name="field", arguments={"x": {"used": _rate()}}, equation={"rhs": "x"}, dims=["time"])
    deps = analysis_io.dependencies(analysis)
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
        coords={"repetition": [10, 20, 30], "time": [0, 1, 2, 3], f"{dataref.HOLDS}time": (("repetition", "time"), holds)},
    ).to_netcdf(results / "exp-8_model-Toy_result.h5", engine="h5netcdf")
    xr.Dataset(
        {"observation__x": (("branch_point",), [1.0, 2.0, 3.0]), "observation__bare": (("seedpos", "time"), RATE)},
        coords={"K": (("branch_point",), [0.1, 0.2, 0.3])},
    ).to_netcdf(results / "exp-9_model-Toy_result.h5", engine="h5netcdf")
    xr.Dataset({"observation__k": ((), 0.2), "observation__one": ((), 1)}).to_netcdf(
        analysis_io.container_path("picked", results), engine="h5netcdf"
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
    from tvbo.adapters.bsplot import TRANSFORMS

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
        ValueError, match=r"'seedpos' takes the label 1 from a reference, and the array holds no labels along it"
    ):
        dataref.resolve_dataref(_picked(9, "observation__bare", "seedpos", "one"), results_root=gathered)


def test_a_reader_that_does_not_resolve_references_refuses_a_referenced_label_by_name():
    """A figure layer reads its `sel` as written; a label that only a resolved reference holds is refused there, naming it, rather than met as `None`."""
    from tvbo.adapters.bsplot import _sel_dict

    for read in (dataref.sel_dict, _sel_dict):
        with pytest.raises(ValueError, match=r"'repetition' takes its label from .*'drawn'.*resolve"):
            read(_rate())


def test_the_label_reference_is_a_dependency_of_a_network_layer():
    from tvbo import Network

    network = Network(number_of_nodes=2, edges=[{"label": "weight", "used": _rate()}])
    assert {getattr(ref, "analysis", None) for ref in network.declared_references()} >= {"drawn"}


def test_a_cohort_reference_with_a_referenced_label_off_subject_follows_the_run():
    """Planning a per-subject fan-out reads only a cohort reference's `subject` entry; a referenced label on another axis neither pins a member nor stops the plan."""
    from tvbo.data.cohort import follows_run, pinned_members

    ref = DataRef(cohort="hcp", output="fc", sel={"repetition": {"used": {"analysis": "drawn", "output": "seed"}}})
    assert pinned_members(ref) is None
    assert follows_run(ref)


REFERENCED_MEMBER = DataRef(cohort="hcp", output="fc", sel={"subject": {"used": {"analysis": "drawn", "output": "seed"}}})
"""A cohort reference whose `subject` is the member another result names."""


def test_a_cohort_reference_whose_subject_label_is_referenced_pins_one_member_when_planned():
    """Planning reads the `subject` entry as a pin to the one member the result names, without reading that result, so the reference follows no run and narrows no fan-out."""
    from tvbo.data.cohort import follows_run

    assert not follows_run(REFERENCED_MEMBER)


def test_the_member_a_referenced_subject_names_is_refused_where_planning_needs_it(tmp_path):
    """A kit's bundle is planned before any run, so it cannot tell which member's files to carry; the refusal names the way out."""
    from tvbo.data.cohort import members_read
    from tvbo.datamodel import Dataset

    dataset = Dataset(dataset_id="d", bids_root=str(tmp_path), cohorts=[{"cohort_id": "hcp", "members": ["01", "02"]}])
    with pytest.raises(
        ValueError, match=r"cohort 'hcp' takes its `subject` from .*'drawn'.*planning.*`sel: \{subject: <member>\}`"
    ):
        members_read(REFERENCED_MEMBER, [dataset])


def test_a_local_network_reference_reads_its_label_from_a_reference(tmp_path):
    """`output: network.weight` names the run's own network; a `sel` label read from another result selects on it as a written one does."""
    from tvbo import Network

    xr.Dataset({"observation__node": ((), "B")}).to_netcdf(analysis_io.container_path("hub", tmp_path), engine="h5netcdf")
    network = Network.from_matrix(weights=np.arange(9.0).reshape(3, 3), labels=["A", "B", "C"])
    referenced = DataRef(output="network.weight", sel={"node_i": {"used": {"analysis": "hub", "output": "node"}}})
    written = DataRef(output="network.weight", sel={"node_i": "B"})
    got = dataref.network_reference_array(referenced, network, "probe", results_root=tmp_path)
    xr.testing.assert_equal(got, dataref.network_reference_array(written, network, "probe", results_root=tmp_path))


def test_a_trial_read_from_a_reference_goes_to_the_trial_check_as_its_value():
    assert dataref.network_trial("network.weight", {"trial": dataref.Label(2), "node": "A"}) == (2, {"node": "A"})
