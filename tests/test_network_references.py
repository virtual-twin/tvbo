"""A reference whose ``iri`` names a network reads one of that network's arrays, as the network delivers it.

Two things are held here. A network on disk, by its sidecar path or its exact curated id, hands a reference any edge layer or per-node quantity by name, labelled by node. A network that itself reads per subject, a declared layer under a declared rule, hands over what a run on it integrates: the bound subject's layer with the rule applied, or every member's stacked along ``subject`` when nothing is bound. An analysis over such a reference therefore measures the network instead of restating its rule, and it is ordered after, and goes stale with, whatever the network reads.

The cohort, the rule and every expected value are those of ``test_cohort_references``: computed in numpy from the same raw matrices.
"""

from __future__ import annotations

import traceback

import numpy as np
import pytest
import xarray as xr
import yaml

pytest.importorskip("jax")

from tests import test_cohort_references as cohort_case  # noqa: E402
from tests.test_cohort_references import (  # noqa: E402
    LABELS,
    MEMBERS,
    SHUFFLED,
    _analyses,
    _dataset,
    _expected,
    _network_spec,
    _raw,
    _study_file,
)
from tvbo import Network  # noqa: E402
from tvbo.run.analysis import digests
from tvbo.run.analysis.container import container_path
from tvbo.run.analysis.digests import network_digests, networks_read_once
from tvbo.run.analysis.execute import run_analyses
from tvbo.run.analysis.order import dependencies, dependents_of, schedule, used_cohorts
from tvbo.run.study.analyses import run_named_analyses
from tvbo.run.study.errors import StudyRunError
from tvbo.run.study.manifest import analysis_fingerprint, container_problems  # noqa: E402
from tvbo.run.study.run import run_study
from tvbo.run.workflow.config import Overrides
from tvbo.run.workflow.kit.snakemake import SnakemakeKit
from tvbo.specify.datamodel import Analysis, DataRef, Dataset, Parameter  # noqa: E402
from tvbo.specify.elaboration.analyses import analysis_name
from tvbo.specify.sources import dataref, network_io
from tvbo.specify.sources.files import network_file
from tvbo.specify.sources.result_records import sidecar_path  # noqa: E402

root, results = cohort_case.root, cohort_case.results  # the cohort on disk and its two aggregate containers
CURATED = "tvbo:tpl-MNI152NLin2009cAsym_cohort-HCPYA_rec-dTOR_atlas-Lobar_desc-SC_relmat"


def _member_file(root, subject: str = "01"):
    return root / f"sub-{subject}" / "dwi" / f"sub-{subject}_atlas-Toy_desc-SC_relmat.yaml"


@pytest.fixture
def ruled(tmp_path):
    """The model network of ``test_cohort_references`` written as a file: its layers are the bound subject's and its transforms the cohort-relative rule."""
    path = tmp_path / "toy_network.yaml"
    path.write_text(yaml.safe_dump(_network_spec(), sort_keys=False))
    return path


def _through(ruled, output: str = "weight"):
    return DataRef(iri=str(ruled), output=output)


def _ruled_mean(ruled, name: str = "toy_ruled_mean"):
    """The cohort mean of the connectome a run integrates: an analysis over the network's own delivered layer."""
    return Analysis(
        name=name,
        equation={"rhs": "weight"},
        execution={"backend": "tvboptim", "precision": "float64"},
        aggregate={"over": "subject", "type": "mean"},
        arguments={"weight": {"used": {"iri": str(ruled), "output": "weight"}}},
    )


@pytest.mark.parametrize("layer", [0, 1], ids=["weight", "length"])
def test_a_reference_reads_a_layer_of_a_network_file_by_its_edge_name(root, layer):
    name = ["weight", "length"][layer]
    da = dataref.resolve_dataref(DataRef(iri=str(_member_file(root)), output=name))
    assert da.dims == ("node_i", "node_j") and list(da["node_i"].values) == LABELS
    np.testing.assert_array_equal(da.values, _raw("01")[layer])


def test_a_layer_read_from_a_network_is_reconciled_by_node_label_like_any_other(root):
    """The member stored with its nodes permuted comes back on the consumer's order when the reference asks for ``by_label``."""
    ref = DataRef(iri=str(_member_file(root, SHUFFLED)), output="weight", reconcile="by_label")
    da = dataref.resolve_dataref(ref, node_order=lambda: (LABELS, {}))
    np.testing.assert_array_equal(np.asarray(da), _raw(SHUFFLED)[0])


def test_a_network_path_written_against_the_study_is_found_from_any_directory(root, tmp_path, monkeypatch):
    study = tmp_path / "Study"
    (study / "sourcedata" / "networks").mkdir(parents=True)
    (study / "dataset_description.json").write_text('{"Name": "Study", "BIDSVersion": "1.9.0"}')
    net = Network.from_matrix(weights=_raw("01")[0], lengths=_raw("01")[1], labels=LABELS)
    net.save(study / "sourcedata" / "networks" / "group.yaml")
    monkeypatch.chdir(tmp_path)
    ref = DataRef(iri="sourcedata/networks/group.yaml", output="weight")
    da = dataref.resolve_dataref(ref, source_dir=str(study / "spec"))
    np.testing.assert_array_equal(da.values, _raw("01")[0])
    assert network_file("sourcedata/networks/group.yaml") is None, "with no study named, a path is read as written"


def test_a_curated_network_is_named_by_its_exact_id_and_by_nothing_looser():
    da = dataref.resolve_dataref(DataRef(iri=CURATED, output="weight"))
    curated = Network.from_db(CURATED.split(":", 1)[1])
    np.testing.assert_array_equal(da.values, curated.matrix("weight", format="dense"))
    assert list(da["node_i"].values) == [str(lbl) for lbl in curated.node_labels]
    with pytest.raises(ValueError, match=r"^Several curated networks have the BIDS entities atlas-Lobar, rec-dTOR"):
        network_file("tvbo:Lobar")


@pytest.mark.parametrize("iri", ["tvbo:exp/Study/exp-3", "tvbo:ana/Study/toy_mean", "exp-3", "3"])
def test_an_iri_that_names_a_result_is_no_network(iri):
    assert network_file(iri) is None


def test_a_result_container_named_by_path_is_still_read_as_a_container(root, results):
    container = container_path("toy_mean", results)
    assert network_file(str(container)) is None
    da = dataref.resolve_dataref(DataRef(iri=str(container), output="toy_mean"))
    assert da.dims == ("node_i", "node_j")


@pytest.mark.parametrize("subject", ["01", SHUFFLED])
def test_a_reference_through_a_network_reads_the_bound_subjects_layer_as_the_network_delivers_it(
    root, results, ruled, subject
):
    """The rule is applied by the network, so the array is what a run of that subject integrates, on the network's own node order."""
    kwargs = {"subject": subject, "datasets": [_dataset(root)], "results_root": results}
    weight = dataref.resolve_dataref(_through(ruled), **kwargs)
    assert list(weight["node_i"].values) == LABELS[::-1]
    np.testing.assert_allclose(weight.values, _expected(subject)[0], rtol=1e-6, atol=0)
    np.testing.assert_array_equal(dataref.resolve_dataref(_through(ruled, "length"), **kwargs).values, _expected(subject)[1])
    assert not np.allclose(weight.values, _expected(subject)[2]), "the raw layer would mean the rule was skipped"


def test_with_no_subject_a_reference_through_a_network_is_every_member_stacked(root, results, ruled):
    da = dataref.resolve_dataref(_through(ruled), datasets=[_dataset(root)], results_root=results)
    assert da.dims == ("subject", "node_i", "node_j") and list(da["subject"].values) == MEMBERS
    for subject in MEMBERS:
        np.testing.assert_allclose(da.sel(subject=subject).values, _expected(subject)[0], rtol=1e-6, atol=0)


def test_an_analysis_over_a_network_measures_what_the_network_delivers(root, results, ruled):
    """The cohort mean of the ruled connectome, with the rule written once, in the network."""
    (path,) = run_analyses([_ruled_mean(ruled)], results, datasets=[_dataset(root)])
    mean = xr.open_dataset(path, engine="h5netcdf")["observation__toy_ruled_mean"].load()
    np.testing.assert_allclose(mean.values, np.mean([_expected(s)[0] for s in MEMBERS], axis=0), rtol=1e-6, atol=0)
    record = yaml.safe_load(sidecar_path(path).read_text())
    assert record["cohorts"] == {"four": {"dataset": "toy_sc", "n_members": 4}}, (
        "the cohort the network reads is the analysis's"
    )


def test_an_analysis_that_reads_through_a_network_runs_after_what_the_network_reads(root, ruled):
    analysis = _ruled_mean(ruled)
    assert dependencies(analysis)["analyses"] == {"toy_mean", "toy_presence"}
    before, after = schedule([analysis, *_analyses()])
    assert [analysis_name(a) for a in before] == ["toy_mean", "toy_presence", "toy_ruled_mean"] and not after
    assert dependents_of([analysis, *_analyses()], changed_analyses={"toy_presence"}) == [
        "toy_ruled_mean",
        "toy_presence",
    ]
    with pytest.raises(KeyError, match="toy_mean"):
        schedule([analysis])


def test_ordering_loads_a_network_once_in_a_run_and_the_next_run_sees_its_edit(ruled, monkeypatch):
    """Ordering asks every analysis what it reads, several times over; the network they share is read for the first of them."""
    reads, load = [], network_io.load_declared_network
    monkeypatch.setattr(network_io, "load_declared_network", lambda path: reads.append(path) or load(path))
    analyses = [*(_ruled_mean(ruled, name) for name in ("first", "second", "third")), *_analyses()]
    with networks_read_once():
        assert [analysis_name(a) for a in schedule(analyses)[0]][:2] == ["toy_mean", "toy_presence"]
        with networks_read_once():
            assert set(dependents_of(analyses, changed_analyses={"toy_mean"})) == {"toy_mean", "first", "second", "third"}
        assert len(reads) == 1
        ruled.write_text(ruled.read_text().replace("toy_presence", "toy_mean"))
    with networks_read_once():
        assert dependencies(analyses[0])["analyses"] == {"toy_mean"}
    assert len(reads) == 2


@pytest.mark.parametrize("command", ["run", "run --analysis third", "verify", "kit"])
def test_a_command_on_a_study_finds_what_its_analyses_read_from_one_load_of_their_network(tmp_path, monkeypatch, command):
    from tvbo import SimulationStudy

    Network.from_matrix(weights=_raw("01")[0], labels=LABELS).save(tmp_path / "group.yaml")
    mean = {
        "equation": {"rhs": "mean(weight)"},
        "execution": {"backend": "tvboptim"},
        "arguments": {"weight": {"used": {"iri": "group.yaml", "output": "weight"}}},
    }
    spec = tmp_path / "Toy.yaml"
    spec.write_text(yaml.safe_dump({"key": "Toy", "analyses": [{"name": n, **mean} for n in ("first", "second", "third")]}))
    study, reads, read = SimulationStudy.from_file(str(spec)), [], network_io.load_declared_network

    def counted(path):
        """A load, counted where it answers what an analysis reads; one that computes with the network loads its own."""
        reads.extend(1 for frame, _ in traceback.walk_stack(None) if frame.f_code is digests.networks_read.__code__)
        return read(path)

    monkeypatch.setattr(network_io, "load_declared_network", counted)
    if command == "kit":
        with pytest.raises(StudyRunError, match="gives a kit nothing to run"):
            SnakemakeKit(study, [], "Toy", spec=str(spec), backend=None, overrides=Overrides()).write(tmp_path / "kit")
    elif command == "run --analysis third":
        run_named_analyses(study, str(spec), "third")
    else:
        assert run_study(study, str(spec), out_dir=tmp_path / "results", figures=False)
    if command == "verify":
        reads.clear()
        assert set(container_problems(study, tmp_path / "results", spec).values()) == {None}
    assert len(reads) == 1


def _digest(analysis, root, members=MEMBERS):
    datasets = [_dataset(root, members=members)]
    return analysis_fingerprint(analysis, used_cohorts(analysis, datasets), network_digests(analysis))


def test_an_analysis_goes_stale_with_the_networks_rule_its_cohort_and_its_arrays(root, ruled, tmp_path):
    analysis = _ruled_mean(ruled)
    written = _digest(analysis, root)
    assert _digest(analysis, root) == written
    assert _digest(analysis, root, members=MEMBERS[:3]) != written, "the cohort the network reads per subject"
    ruled.write_text(yaml.safe_dump(_network_spec(min_presence=0.5), sort_keys=False))
    assert _digest(analysis, root) != written, "the rule the network declares"

    held = tmp_path / "group.yaml"
    Network.from_matrix(weights=_raw("01")[0], labels=LABELS).save(held)
    over_a_file = _ruled_mean(held, name="toy_group")
    before = _digest(over_a_file, root)
    Network.from_matrix(weights=_raw("02")[0], labels=LABELS).save(held)
    assert _digest(over_a_file, root) != before, "the arrays a network holds itself"


def test_a_network_reading_cohorts_with_different_members_has_no_one_set_of_subjects(root, results, tmp_path):
    spec = _network_spec()
    spec["edges"][1]["used"] = {**spec["edges"][1]["used"], "cohort": "three"}
    path = tmp_path / "two_cohorts.yaml"
    path.write_text(yaml.safe_dump(spec, sort_keys=False))
    cohorts = [{"cohort_id": "four", "members": MEMBERS}, {"cohort_id": "three", "members": MEMBERS[:3]}]
    dataset = Dataset(dataset_id="toy_sc", bids_root=str(root), cohorts=cohorts)
    with pytest.raises(ValueError, match="whose members differ"):
        dataref.resolve_dataref(_through(path), datasets=[dataset], results_root=results)


def test_a_reference_to_a_network_needs_the_array_it_takes(root):
    with pytest.raises(
        ValueError, match="needs `output:`, the edge layer, per-node quantity or network array to take from it"
    ):
        dataref.resolve_dataref(DataRef(iri=str(_member_file(root))))
    with pytest.raises(KeyError, match="no edge matrix, per-node quantity or network array named 'tracts'"):
        dataref.resolve_dataref(DataRef(iri=str(_member_file(root)), output="tracts"))


def _with_network_array(tmp_path, held: bool, dims=None):
    """A network on disk whose network parameter ``hist`` declares the array at ``fcd/hist``, on the axes *dims* where given, held in its companion or not."""
    net = Network.from_matrix(weights=_raw("01")[0], lengths=_raw("01")[1], labels=LABELS)
    net.parameters["hist"] = Parameter(name="hist", measure="fcd/hist", dims=dims)
    if held:
        net.set_array("fcd/hist", np.arange(5.0))
    path = tmp_path / "declared.yaml"
    net.save(path)
    return path


def test_a_reference_reads_a_network_array_as_stored_on_placeholder_axes_where_its_parameter_names_none(tmp_path):
    da = dataref.resolve_dataref(DataRef(iri=str(_with_network_array(tmp_path, held=True)), output="hist"))
    np.testing.assert_array_equal(da.values, np.arange(5.0))
    assert da.dims == ("hist_d0",)


def test_a_network_array_lies_on_the_axes_its_parameter_declares_after_a_save(tmp_path):
    da = dataref.resolve_dataref(DataRef(iri=str(_with_network_array(tmp_path, held=True, dims=["bin"])), output="hist"))
    assert da.dims == ("bin",)
    np.testing.assert_array_equal(da.values, np.arange(5.0))


def test_a_network_array_declared_on_another_number_of_axes_is_refused_naming_both(tmp_path):
    ref = DataRef(iri=str(_with_network_array(tmp_path, held=True, dims=["bin", "window"])), output="hist")
    with pytest.raises(
        ValueError,
        match=r"network parameter `hist` declares its array at fcd/hist on 2 axes \['bin', 'window'\], and the companion holds it on 1, shape \(5,\)",
    ):
        dataref.resolve_dataref(ref)


def test_a_network_array_the_companion_does_not_hold_is_refused_naming_where_it_is_declared(tmp_path):
    ref = DataRef(iri=str(_with_network_array(tmp_path, held=False)), output="hist")
    with pytest.raises(
        KeyError, match="network parameter `hist` declares its array at fcd/hist, and the companion holds nothing there"
    ):
        dataref.resolve_dataref(ref)


def test_a_spec_fragment_is_read_as_the_study_that_includes_it_reads_it(root, tmp_path, monkeypatch):
    """A fragment under ``spec/`` names its data file from the study root, as the recipe that includes it does, wherever the reader stands."""
    study = tmp_path / "Study"
    (study / "spec").mkdir(parents=True)
    (study / "sourcedata").mkdir()
    (study / "dataset_description.json").write_text('{"Name": "Study", "BIDSVersion": "1.9.0"}')
    Network.from_matrix(weights=_raw("01")[0], labels=LABELS).save(study / "sourcedata" / "group.yaml")
    fragment = study / "spec" / "desc-group_network.yaml"
    fragment.write_text("tvbo_class: tvbo:Network\ndata_file: sourcedata/group.yaml\nlabel: the group connectome\n")
    monkeypatch.chdir(tmp_path)
    np.testing.assert_array_equal(network_io.load_declared_network(fragment).matrix("weight", format="dense"), _raw("01")[0])
    np.testing.assert_array_equal(dataref.resolve_dataref(DataRef(iri=str(fragment), output="weight")).values, _raw("01")[0])
    with pytest.raises(
        FileNotFoundError, match="spec/sourcedata/group.yaml"
    ):  # read where it stands, the path means a sidecar beside the fragment, and none is there
        network_io.load_network(fragment)


def test_the_cohort_scale_of_a_ruled_connectome_is_one_number_from_one_expression(root, results, ruled, tmp_path):
    """The use the reference was built for: scale the cohort's ruled connectomes to a reference connectome's mean weight, with neither the rule nor the reference's value restated. The expression reduces every axis, so it names none."""
    reference = tmp_path / "reference.yaml"
    Network.from_matrix(weights=_raw("04")[0] / 1000.0, labels=LABELS).save(reference)
    scale = Analysis(
        name="toy_scale",
        equation={"rhs": "mean(reference) / mean(weight)"},
        execution={"backend": "tvboptim", "precision": "float64"},
        arguments={
            "weight": {"used": {"iri": str(ruled), "output": "weight"}},
            "reference": {"used": {"iri": str(reference), "output": "weight"}},
        },
    )
    (path,) = run_analyses([scale], results, datasets=[_dataset(root)])
    value = xr.open_dataset(path, engine="h5netcdf")["observation__toy_scale"].load()
    assert value.dims == ()
    expected = (_raw("04")[0].astype(float) / 1000.0).mean() / np.mean([_expected(s)[0] for s in MEMBERS])
    np.testing.assert_allclose(float(value), expected, rtol=1e-6)

    scaled = _network_spec()
    scaled["transforms"].insert(
        1,
        {
            "name": "cohortScale",
            "output": "weight",
            "equation": {"rhs": "weight * scale"},
            "arguments": {"scale": {"used": {"analysis": "toy_scale", "output": "toy_scale"}}},
        },
    )
    net = Network(**scaled).bind_references(subject="01", datasets=[_dataset(root)], results_root=results)
    np.testing.assert_allclose(net.matrix("weight", format="dense"), _expected("01")[0] * expected, rtol=1e-6, atol=0)


def test_a_kit_refuses_an_experiment_that_reads_a_network_file_through_a_reference(root, ruled, tmp_path):
    """A kit carries dataset files and result containers, and no network a reference names, so it says so before it is written instead of failing on the node."""
    from tvbo import SimulationStudy
    from tvbo.run.workflow.kit.refusals import refuse_network_references

    plain = SimulationStudy.from_file(str(_study_file(root, tmp_path))).get_experiment(1)
    refuse_network_references(plain, [])
    through = {
        "name": "scaledByOther",
        "output": "weight",
        "equation": {"rhs": "weight * mean(other)"},
        "arguments": {"other": {"used": {"iri": str(ruled), "output": "weight"}}},
    }
    spec = _network_spec()
    reading = SimulationStudy.from_file(
        str(_study_file(root, tmp_path, transforms=[*spec["transforms"], through]))
    ).get_experiment(1)
    with pytest.raises(StudyRunError):
        refuse_network_references(reading, [])


def test_a_kit_accepts_an_experiment_that_reads_a_curated_network_through_a_reference(root, tmp_path):
    """A curated network is installed with the package on the node, so a reference to it by id is not a file the kit would have to carry."""
    from tvbo import SimulationStudy
    from tvbo.run.workflow.kit.refusals import refuse_network_references

    curated = "tvbo:tpl-MNI152NLin2009cAsym_cohort-HCPYA_rec-dTOR_atlas-DesikanKilliany_desc-SC_relmat"
    through = {
        "name": "scaledByOther",
        "output": "weight",
        "equation": {"rhs": "weight * mean(other)"},
        "arguments": {"other": {"used": {"iri": curated, "output": "weight"}}},
    }
    spec = _network_spec()
    reading = SimulationStudy.from_file(
        str(_study_file(root, tmp_path, transforms=[*spec["transforms"], through]))
    ).get_experiment(1)
    refuse_network_references(reading, [])


def test_a_function_fragment_is_a_spec_file_the_validator_knows(tmp_path):
    """A transform shared by two networks is one fragment each includes, named for the class it declares like every other fragment."""
    from tvbo.cli.validate import _suffix_problems

    fragment = tmp_path / "desc-publishedRule_function.yaml"
    fragment.write_text('tvbo_class: tvbo:Function\nname: weight\nequation: {rhs: "sqrt(weight)"}\n')
    assert _suffix_problems(fragment) == []
    network = tmp_path / "desc-ruled_network.yaml"
    network.write_text(
        "tvbo_class: tvbo:Network\nnumber_of_nodes: 2\ntransforms:\n  - !include desc-publishedRule_function.yaml\n"
    )
    assert [str(t.name) for t in network_io.load_network(network).transforms] == ["weight"]
