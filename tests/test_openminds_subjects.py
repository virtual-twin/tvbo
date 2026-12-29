"""An openMINDS graph says whose data its runs read: each run's input holds a ``FileBundle`` grouped by the subject or the cohort whose files it read, described from the study document or referred to by the openMINDS record it names.

The study is run once: an experiment for three subjects on their own connectomes, one of them in one of its two sessions, and an analysis over a whole cohort whose members a file lists. What a dataset does not state, and what is not on the exporting host, is left out with a warning, and the graph goes back to the same study either way.
"""

from __future__ import annotations

import logging
import shutil
from pathlib import Path

import pytest
import yaml

import tvbo
from tests.test_cohort_references import LABELS, MEMBERS, _member, _network_spec, _raw, _study_file, _write_subject
from tests.test_openminds import LONE, OM, _cli, _needs_runs, _nodes, _paths, _round_trips
from tvbo.run.provenance import digests_of_a_run
from tvbo.run.workflow.kit.frozen import _freeze_spec_yaml
from tvbo.specify.datamodel import AgeCategory, DataRef, Dataset, SexEnum
from tvbo.specify.sources.study_layout import study_path

REPOSITORY = "https://example.org/repository"
RECORD = "https://example.org/subject-02"
PARKINSON = "sct:49049000"
SUBJECTS = {
    "01": {"sex": "female", "age": 83.25, "diagnosis": [PARKINSON, "http://purl.obolibrary.org/obo/DOID_14330"]},
    "02": {"iri": RECORD},
    "03": {"sex": "other", "age_category": "late_adult", "sessions": {"pre": {}, "post": {}}},
}


def _write_study(folder: Path) -> Path:
    """The study of three subjects under *folder*; its recipe path."""
    data = folder / "connectomes"
    for subject in ("01", "02"):
        _write_subject(data, subject)
    weights, lengths = _raw("03")
    for session in SUBJECTS["03"]["sessions"]:
        place = data / "sub-03" / f"ses-{session}" / "dwi"
        place.mkdir(parents=True)
        network = tvbo.Network.from_matrix(weights=weights, lengths=lengths, labels=LABELS)
        network.save(place / f"sub-03_ses-{session}_atlas-Toy_desc-SC_relmat.yaml")
    (folder / "study").mkdir()
    spec = _study_file("../connectomes", folder / "study", transforms=[])
    study = {"tvbo_class": "tvbo:SimulationStudy", **yaml.safe_load(spec.read_text(encoding="utf-8"))}
    study["datasets"][0] |= {
        "repository": REPOSITORY,
        "age_category": "adult",
        "subjects": SUBJECTS,
        "cohorts": [
            {"cohort_id": "four", "label": "Patients", "members": MEMBERS[:3], "diagnosis": [PARKINSON]},
            {"cohort_id": "pair", "members_file": "pair.txt"},
        ],
    }
    (folder / "study" / "pair.txt").write_text("01\n02\n", encoding="utf-8")
    study["analyses"] = [
        {
            "name": "pair_mean",
            "equation": {"rhs": "weight"},
            "execution": {"backend": "tvboptim"},
            "aggregate": {"over": "subject", "type": "mean"},
            "arguments": {"weight": {"used": _member("weight") | {"cohort": "pair"}}},
        }
    ]
    spec.write_text(yaml.safe_dump(study, sort_keys=False), encoding="utf-8")
    return spec


@pytest.fixture(scope="module")
def ran(tmp_path_factory) -> Path:
    """The study of three subjects, run; its recipe path."""
    _needs_runs()
    spec = _write_study(tmp_path_factory.mktemp("subjects"))
    _cli("run", spec, "--subject", "01")
    _cli("run", spec, "--subject", "02")
    _cli("run", spec, "--subject", "03", "--session", "post")
    _cli("run", spec, "--analysis", "pair_mean")
    return spec


@pytest.fixture(scope="module")
def graph(ran) -> dict:
    """The study's graph with the details of its subjects, written beside it."""
    return tvbo.SimulationStudy.from_file(str(ran)).to_openminds(ran.parent / "Toy.jsonld", subject_details=True)


@pytest.fixture
def edited(ran, tmp_path):
    """A copy of the study that ran whose dataset *change* edits in place; its recipe path."""

    def edit(change) -> Path:
        shutil.copytree(ran.parents[1], tmp_path / "copy")
        spec = tmp_path / "copy" / "study" / ran.name
        study = yaml.safe_load(spec.read_text(encoding="utf-8"))
        change(study["datasets"][0])
        spec.write_text(yaml.safe_dump(study, sort_keys=False), encoding="utf-8")
        return spec

    return edit


def _term(kind: str) -> dict:
    return {"@id": f"{OM}instances/{kind}"}


def _by_id(graph: dict, ref: dict) -> dict:
    return next(node for node in graph["@graph"] if node["@id"] == ref["@id"])


def _bundles(graph: dict) -> dict[str, dict]:
    return {node["name"]: node for node in _nodes(graph, "FileBundle")}


def _inputs(graph: dict, run: str) -> list[dict]:
    """The input nodes of the run whose IRI ends in *run*."""
    (node,) = [n for kind in ("Simulation", "DataAnalysis") for n in _nodes(graph, kind) if run in n["@id"]]
    return [_by_id(graph, ref) for ref in node["input"]]


def test_a_run_reads_the_files_of_its_subject_and_says_whose_they_are(graph):
    for run, bundle, folder in (("sub-01", "sub-01", "sub-01"), ("sub-03", "sub-03_ses-post", "sub-03/ses-post")):
        document, *files, whose = _inputs(graph, run)
        assert document["path"] == "ToyCohort.yaml"
        stem = f"../connectomes/{folder}/dwi/{bundle}_atlas-Toy_desc-SC_relmat"
        assert [file["path"] for file in files] == [f"{stem}.yaml", f"{stem}.h5"]
        assert [file["format"] for file in files] == [
            _term("contentTypes/application_yaml"),
            _term("contentTypes/application_x-hdf"),
        ]
        assert whose == _bundles(graph)[bundle]
        assert whose["isPartOf"] == {"@id": REPOSITORY}
        assert whose["groupingType"] == [_term("fileBundleGrouping/subject")]


def test_a_subject_is_described_as_its_entry_states_it(graph):
    first, third = sorted(_nodes(graph, "Subject"), key=lambda node: node["internalIdentifier"])
    assert (first["lookupLabel"], first["biologicalSex"]) == ("sub-01", _term("biologicalSex/female"))
    assert first["species"] == third["species"] == _term("species/homoSapiens")
    assert "biologicalSex" not in third
    (state,) = (_by_id(graph, ref) for ref in first["studiedState"])
    assert state["ageCategory"] == _term("ageCategory/adult")
    assert state["age"]["age"]["value"] == 83.25 and state["age"]["reference"] == _term("ageReference/birth")
    coded, known = state["pathology"]
    assert known == _term("disease/parkinsonsDisease")
    assert _by_id(graph, coded)["name"] == PARKINSON


def test_a_subject_has_one_state_per_session_and_a_sessions_files_are_of_its_state(graph):
    (subject,) = (node for node in _nodes(graph, "Subject") if node["internalIdentifier"] == "03")
    states = [_by_id(graph, ref) for ref in subject["studiedState"]]
    assert [state["lookupLabel"] for state in states] == ["sub-03_ses-pre", "sub-03_ses-post"]
    assert {state["ageCategory"]["@id"] for state in states} == {_term("ageCategory/lateAdult")["@id"]}
    assert _bundles(graph)["sub-03_ses-post"]["groupedBy"] == [{"@id": subject["@id"]}, {"@id": states[1]["@id"]}]


def test_a_subject_with_an_openminds_record_is_referred_to_and_not_described_again(graph):
    assert _bundles(graph)["sub-02"]["groupedBy"] == [{"@id": RECORD}]
    assert not [node for node in graph["@graph"] if node["@id"] == RECORD]
    assert len(_nodes(graph, "Subject")) == 2


def test_a_cohort_is_a_group_of_its_members_and_names_none_of_them(graph):
    (patients,) = (node for node in _nodes(graph, "SubjectGroup") if node["internalIdentifier"] == "four")
    assert (patients["lookupLabel"], patients["numberOfSubjects"]) == ("Patients", 3)
    assert patients["biologicalSex"] == [_term("biologicalSex/female")]
    state = _by_id(graph, patients["studiedState"][0])
    assert state["ageCategory"] == [_term("ageCategory/adult"), _term("ageCategory/lateAdult")]
    assert [_by_id(graph, ref)["name"] for ref in state["pathology"]] == [PARKINSON]
    assert all(subject["isPartOf"] == [{"@id": patients["@id"]}] for subject in _nodes(graph, "Subject"))

    document, whose = _inputs(graph, "pair_mean")
    (pair,) = (_by_id(graph, ref) for ref in whose["groupedBy"])
    assert document["path"] == "ToyCohort.yaml" and whose["name"] == "cohort-pair"
    assert whose["groupingType"] == [_term("fileBundleGrouping/subjectGroup")]
    assert pair["numberOfSubjects"] == 2 and "sub-" not in str(pair)


def test_the_graph_goes_back_to_the_study_and_its_experiment(ran, graph):
    study = tvbo.SimulationStudy.from_file(str(ran))
    _round_trips(study, ran.parent / "Toy.jsonld", subject_details=True)
    study.get_experiment(1).to_openminds(ran.parent / "exp-1.jsonld")
    _round_trips(study.get_experiment(1), ran.parent / "exp-1.jsonld")


@pytest.mark.parametrize("missing, told", [("repository", set()), ("age_category", {"sub-02", "sub-03_ses-post"})])
def test_a_dataset_that_does_not_state_what_openminds_requires_is_named_in_a_warning(edited, caplog, missing, told):
    """Without a repository nobody's files are bundled; without a common age category those who state their own, or have a record, still are."""
    spec = edited(lambda dataset: dataset.pop(missing))
    with caplog.at_level(logging.WARNING, logger="tvbo.share.openminds"):
        graph = tvbo.SimulationStudy.from_file(str(spec)).to_openminds(spec.parent / "Toy.jsonld")
    (message,) = [text for record in caplog.records if "states no" in (text := record.getMessage())]
    assert "dataset 'toy_sc'" in message and f"`{missing}`" in message and "sub-" not in message
    assert set(_bundles(graph)) == told and not _nodes(graph, "SubjectGroup")
    (first,) = (node for node in _nodes(graph, "Simulation") if "sub-01" in node["@id"])
    assert len(_paths(graph, first, "input")) == 3
    _round_trips(tvbo.SimulationStudy.from_file(str(spec)), spec.parent / "Toy.jsonld")


def test_results_without_the_data_still_say_whose_they_are(edited, caplog):
    spec = edited(lambda dataset: None)
    shutil.move(spec.parents[1] / "connectomes", spec.parents[1] / "elsewhere")
    with caplog.at_level(logging.WARNING, logger="tvbo.share.openminds"):
        graph = tvbo.SimulationStudy.from_file(str(spec)).to_openminds(spec.parent / "Toy.jsonld")
    assert "does not say" in caplog.text
    assert [node.get("name") for node in _inputs(graph, "sub-01")] == ["ToyCohort.yaml", "sub-01"]


def test_a_cohort_with_an_openminds_record_is_referred_to(edited):
    spec = edited(lambda dataset: dataset["cohorts"][0].update(iri="https://example.org/group"))
    graph = tvbo.SimulationStudy.from_file(str(spec)).to_openminds(spec.parent / "Toy.jsonld", subject_details=True)
    assert [node["internalIdentifier"] for node in _nodes(graph, "SubjectGroup")] == ["pair"]
    assert all(subject["isPartOf"] == [{"@id": "https://example.org/group"}] for subject in _nodes(graph, "Subject"))


def test_the_species_a_dataset_states_is_that_of_its_subjects(edited):
    spec = edited(lambda dataset: dataset.update(species="mus musculus"))
    graph = tvbo.SimulationStudy.from_file(str(spec)).to_openminds(spec.parent / "Toy.jsonld")
    assert {node["species"]["@id"] for node in _nodes(graph, "Subject")} == {f"{OM}instances/species/musMusculus"}


def test_every_age_category_and_sex_names_its_openminds_term():
    """The adapter finds a term by its name; the schema maps the same value to the term's IRI."""
    pytest.importorskip("openminds")
    from tvbo.share.openminds import _age_category, _sex

    schema = yaml.safe_load((Path(__file__).parents[1] / "schema" / "tvbo_study.yaml").read_text(encoding="utf-8"))["enums"]
    for value in AgeCategory:
        (mapped,) = schema["AgeCategory"]["permissible_values"][value.value]["exact_mappings"]
        assert _age_category(Dataset(dataset_id="d", age_category=value), None).id == f"{OM}instances/{mapped[4:]}"
    for value in SexEnum:
        mapped = schema["SexEnum"]["permissible_values"][value.value].get("exact_mappings")
        term = _sex(Dataset(dataset_id="d", subjects={"01": {"sex": value}}).subjects["01"])
        assert (term and [term.id]) == (mapped and [f"{OM}instances/{mapped[0][4:]}"])


def test_a_run_reads_the_cohort_a_network_it_names_reads(tmp_path):
    pytest.importorskip("openminds")
    from tvbo.share.openminds import _Declared, _reads, _Run

    (tmp_path / "net.yaml").write_text(yaml.safe_dump(_network_spec()), encoding="utf-8")
    dataset = Dataset(dataset_id="toy", bids_root="data", cohorts=[{"cohort_id": "four", "members": MEMBERS}])
    run = _Run("mean", {}, None, tmp_path / "ana-mean_result.h5", tmp_path / "ana-mean_result.yaml", ())
    named = DataRef(iri=str(tmp_path / "net.yaml"), output="weight")
    assert {read.label for read in _reads(run, _Declared([named], [], [dataset], tmp_path))} == {"cohort-four"}


def test_datasets_of_one_name_in_two_studies_are_not_mixed_up(tmp_path):
    pytest.importorskip("openminds")
    from tvbo.share.openminds import _Participants, _Read

    def read(folder: str, sex: str, members: list[str]):
        dataset = Dataset(
            dataset_id="toy",
            bids_root="data",
            repository=REPOSITORY,
            age_category="adult",
            subjects={member: {"sex": sex} for member in members},
            cohorts=[{"cohort_id": "all", "members": members}],
        )
        return _Read(dataset, dataset.cohorts["all"], None, tmp_path / folder, "01")

    reads = [read("a", "female", ["01"]), read("b", "male", ["01", "02"])]
    participants = _Participants(reads, subject_details=True)
    assert [participants.subject(each).biological_sex.name for each in reads] == ["female", "male"]
    assert [participants.group(each).number_of_subjects for each in reads] == [1, 2]
    assert participants.bundle(reads[0]) is not participants.bundle(reads[1])


def test_a_session_the_query_fixes_is_the_one_the_files_are_of(tmp_path):
    pytest.importorskip("openminds")
    from tvbo.share.openminds import _Declared, _reads, _Run

    query = DataRef(cohort="four", query={"session": "post"}).query
    dataset = Dataset(dataset_id="toy", bids_root="data")
    run = _Run("run", {}, None, tmp_path / "exp-1_sub-03_ses-pre_result.h5", tmp_path / "exp-1_sub-03_ses-pre_result.yaml", ())
    (read,) = _reads(run, _Declared([], [(dataset, query)], [dataset], tmp_path))
    assert (read.session, read.label) == ("post", "sub-03_ses-post")


def test_a_subject_does_not_name_a_cohort_whose_members_a_file_lists(tmp_path):
    pytest.importorskip("openminds")
    from tvbo.share.openminds import _Participants, _Read

    (tmp_path / "pair.txt").write_text("01\n02\n", encoding="utf-8")
    dataset = Dataset(dataset_id="toy", age_category="adult", cohorts=[{"cohort_id": "pair", "members_file": "pair.txt"}])
    read = _Read(dataset, dataset.cohorts["pair"], None, tmp_path, "01")
    participants = _Participants([read])
    participants.join(read)
    assert not participants.subject(read).is_part_of


def test_the_species_a_participants_table_states_is_that_of_its_subjects(tmp_path):
    from tvbo.specify.sources.cohort import dataset_subjects

    (tmp_path / "participants.tsv").write_text(
        "participant_id\tspecies\nsub-01\tmus musculus\nsub-02\tn/a\n", encoding="utf-8"
    )
    listed = dataset_subjects(Dataset(dataset_id="toy", subjects_file="participants.tsv"), tmp_path)
    assert {name: getattr(entry, "species", None) for name, entry in listed.items()} == {"01": "mus musculus", "02": None}


DETAILS = (
    "female",
    "biologicalSex",
    "83.25",
    "specimenAge",
    "SpecimenAge",
    "49049000",
    "parkinson",
    "DOID_14330",
    "Disease",
    "pathology",
)
"""Every spelling of the sex, age and diagnosis the study states, and of the openMINDS terms for them."""


def _says_none_of(text: str, details=DETAILS) -> None:
    assert not [detail for detail in details if detail.casefold() in text.casefold()]


def test_a_graph_says_nothing_of_a_persons_sex_age_or_diagnosis_unless_asked(ran, caplog):
    """The written graph is read as text, the study document it is configured by included, and still goes back to the study and its experiment."""
    study = tvbo.SimulationStudy.from_file(str(ran))
    path = ran.parent / "Default.jsonld"
    with caplog.at_level(logging.DEBUG, logger="tvbo"):
        graph = study.to_openminds(path)
    _says_none_of(path.read_text(encoding="utf-8") + caplog.text, [*DETAILS, "Patients"])
    assert f"names {ran.name} and does not quote it" in caplog.text
    _round_trips(study, path)
    assert {node["internalIdentifier"] for node in _nodes(graph, "Subject")} == {"01", "03"}
    assert not any("isPartOf" in node for node in _nodes(graph, "Subject")), "a cohort's name can say what its members have"
    study.get_experiment(1).to_openminds(ran.parent / "Default-1.jsonld")
    _says_none_of((ran.parent / "Default-1.jsonld").read_text(encoding="utf-8"))
    _round_trips(study.get_experiment(1), ran.parent / "Default-1.jsonld")


def test_a_condition_the_study_states_in_words_only_is_left_out_unless_asked(edited, tmp_path):
    """No cohort has a coded diagnosis: its label and description and a session's label name the condition, and its identifier could."""
    words = ("Parkinson patients", "Admitted with tremor", "Off medication")

    def in_words(dataset):
        dataset["subjects"] = {"01": {}, "02": {}, "03": {"sessions": {"post": {"label": words[2]}}}}
        dataset["cohorts"][0].pop("diagnosis")
        dataset["cohorts"][0].update(label=words[0], description=words[1])

    spec = edited(in_words)
    study, path = tvbo.SimulationStudy.from_file(str(spec)), spec.parent / "Toy.jsonld"
    graph = study.to_openminds(path)
    _says_none_of(path.read_text(encoding="utf-8"), words)
    assert len(_nodes(graph, "Subject")) == 3 and not any("isPartOf" in node for node in _nodes(graph, "Subject"))
    frozen = _freeze_spec_yaml(study.get_experiment(1), tmp_path, dataset_bids_root="../data")
    _says_none_of(frozen, words)
    assert set(yaml.safe_load(frozen)["dataset"]["cohorts"]) == {"four"}
    asked = study.to_openminds(path, subject_details=True)
    (group,) = (node for node in _nodes(asked, "SubjectGroup") if node["internalIdentifier"] == "four")
    assert (group["lookupLabel"], group["additionalRemarks"]) == words[:2]
    assert all(subject["isPartOf"] == [{"@id": group["@id"]}] for subject in _nodes(asked, "Subject"))


def test_a_graph_holds_no_checksum_that_tells_the_details_a_document_states(edited):
    """The graph is the same whatever the age, so nobody finds the age by trying values, and it still goes back to the study."""
    spec = edited(lambda dataset: None)
    stated = spec.read_text(encoding="utf-8")

    def graph(age, details):
        spec.write_text(stated.replace("83.25", str(age)), encoding="utf-8")
        study, path = tvbo.SimulationStudy.from_file(str(spec)), spec.parent / "Toy.jsonld"
        held = study.to_openminds(path, subject_details=details)
        if not details:
            _round_trips(study, path)
        (document,) = (node for node in _nodes(held, "LocalFile") if node["path"] == spec.name)
        (configuration,) = (node for node in _nodes(held, "Configuration") if node.get("lookupLabel") == spec.name)
        return document.get("hash"), configuration["configuration"]

    assert graph(61, False) == graph(62, False)
    assert graph(61, False)[0] is None
    assert graph(61, True)[0]["digest"] != graph(62, True)[0]["digest"]


def test_a_study_changed_since_is_refused_where_its_graph_does_not_quote_it(edited):
    spec = edited(lambda dataset: None)
    tvbo.SimulationStudy.from_file(str(spec)).to_openminds(spec.parent / "Toy.jsonld")
    changed = yaml.safe_load(spec.read_text(encoding="utf-8"))
    changed["title"] = "Another study"
    spec.write_text(yaml.safe_dump(changed, sort_keys=False), encoding="utf-8")
    with pytest.raises(ValueError, match="has changed since"):
        tvbo.SimulationStudy.from_openminds(spec.parent / "Toy.jsonld")


def test_the_checksum_of_a_study_is_the_same_wherever_tvbo_is_installed(tmp_path, monkeypatch):
    """A curated experiment names its files in the database of the installation, a study read elsewhere names them there."""
    from tvbo.explore import database
    from tvbo.share.openminds import _without_details
    from tvbo.specify.sources import yaml_loader

    def checksum(root, name="net.yaml"):
        monkeypatch.setattr(database, "DATABASE_ROOT", root)
        declared = {"experiments": {1: {"network": {"data_file": str(root.resolve() / "networks" / name)}}}}
        monkeypatch.setattr(yaml_loader, "load_as_dict", lambda source: declared)
        return _without_details(tmp_path / "Toy.yaml")

    assert checksum(tmp_path / "here") == checksum(tmp_path / "there")
    assert checksum(tmp_path / "here") != checksum(tmp_path / "here", "other.yaml")


@pytest.mark.parametrize("stated", [{"sex": "female"}, {"group": "patient"}, {"metadata": "UPDRS 31"}, {"label": "Ada"}])
def test_a_document_that_states_details_of_a_person_is_told_apart(stated):
    from tvbo.specify.sources.cohort import states_subject_details

    def told(entry):
        spellings = ({"01": entry}, [{"01": entry}], [{"subject_id": "01", **(entry or {})}])
        return {
            states_subject_details({"studies": [{"datasets": [{"dataset_id": "toy", "subjects": subjects}]}]})
            for subjects in spellings
        }

    assert told(stated) == {True}
    assert told({"species": "mus musculus", "sessions": {"pre": {}}}) == told(None) == {False}
    for stated in ({"members": ["01"]}, {"diagnosis": [PARKINSON]}, {"label": "Patients"}, {"description": "All patients"}):
        assert states_subject_details({"cohorts": {"all": stated}})
    for stated in ({"label": "Off medication"}, {"condition": "off"}):
        assert told({"sessions": {"pre": stated}}) == {True}
    assert not states_subject_details({"cohorts": [{"cohort_id": "low", "rule": {"measure": "score", "group": 1}}]})


def test_a_run_reads_the_table_that_admits_its_cohort_and_the_graph_names_it_alone(edited):
    """The rule admits the members the run read, so the run is still current."""
    rule = {"measure": "score", "grouping": "equal_width", "n_groups": 2, "group": 1}
    spec = edited(lambda dataset: dataset.update(phenotype_file="scores.tsv", cohorts=[{"cohort_id": "pair", "rule": rule}]))
    table = "participant_id\tscore\n01\t17.125\n02\t18.125\n03\t99.125\n"
    (spec.parent / "scores.tsv").write_text(table, encoding="utf-8")
    study = tvbo.SimulationStudy.from_file(str(spec))
    graph = study.to_openminds(spec.with_suffix(".jsonld"))
    (scores,) = [node for node in _inputs(graph, "pair_mean") if node.get("path") == "scores.tsv"]
    assert scores["format"] == _term("contentTypes/text_tab-separated-values")
    assert not scores.get("hash"), "one of few people would let their scores be found by trying values"
    assert ".125" not in spec.with_suffix(".jsonld").read_text(encoding="utf-8")
    assert not [node for node in _inputs(graph, "sub-01") if node.get("path") == "scores.tsv"]
    _round_trips(study, spec.with_suffix(".jsonld"))


def test_a_result_is_told_by_its_digest_whatever_that_covers_of_a_person(tmp_path):
    """A detail corrected after the run makes it no run of another experiment, and a record whose digest covers the details, as an earlier release wrote it, is recognised by the document that states them as they were."""
    _needs_runs()
    spec = tmp_path / "Lone.yaml"

    def declare(**corrected):
        dataset = {"dataset_id": "toy", "subjects": {"01": SUBJECTS["01"] | corrected}}
        spec.write_text(yaml.safe_dump(yaml.safe_load(LONE) | {"dataset": dataset}, sort_keys=False), encoding="utf-8")
        return tvbo.SimulationExperiment.from_file(str(spec))

    def is_exported(experiment, graph):
        assert len(_nodes(experiment.to_openminds(graph), "Simulation")) == 1
        _round_trips(experiment, graph)

    declare()
    _cli("run", spec)
    is_exported(declare(age=84.5), tmp_path / "corrected.jsonld")
    (sidecar,) = study_path("results", root=tmp_path).glob("*_result.yaml")
    record = yaml.safe_load(sidecar.read_text(encoding="utf-8"))
    experiment = declare()
    (covering,) = digests_of_a_run(experiment) - {record["provenance"]["experiment_yaml_hash"]}
    record["provenance"]["experiment_yaml_hash"] = covering
    sidecar.write_text(yaml.safe_dump(record, sort_keys=False), encoding="utf-8")
    is_exported(experiment, tmp_path / "earlier.jsonld")
    with pytest.raises(ValueError, match="is not the one this run ran"):
        declare(age=84.5).to_openminds()


def test_the_command_line_leaves_the_details_out_unless_asked(ran):
    _cli("export", "openminds", ran, "-o", ran.parent / "cli.jsonld")
    _says_none_of((ran.parent / "cli.jsonld").read_text(encoding="utf-8"))
    _cli("export", "openminds", ran, "-o", ran.parent / "cli.jsonld", "--subject-details")
    assert "83.25" in (ran.parent / "cli.jsonld").read_text(encoding="utf-8")


@pytest.mark.parametrize("age_category", ["adult", None])
def test_details_a_subjects_file_states_are_left_out_unless_asked(edited, caplog, age_category):
    """A file beside the study states them, with an age category of each person, which is left out too: of no subject and no cohort does the graph, or a message, say any of it."""

    def keep_in_a_file(dataset):
        person = {"sex": "female", "age": 83.25, "diagnosis": [PARKINSON], "age_category": "late_adult"}
        listed = {"01": {**person, "species": "mus musculus"}, "02": {"iri": RECORD, **person}, "03": person}
        people.append(yaml.safe_dump(listed))
        dataset.pop("subjects")
        dataset["cohorts"][0].pop("diagnosis")
        dataset.update(subjects_file="people.yaml", age_category=age_category)

    people: list[str] = []
    spec = edited(keep_in_a_file)
    (spec.parent / "people.yaml").write_text(people[0], encoding="utf-8")
    study, path = tvbo.SimulationStudy.from_file(str(spec)), spec.parent / "Toy.jsonld"
    with caplog.at_level(logging.DEBUG, logger="tvbo"):
        graph = study.to_openminds(path)
    _says_none_of(path.read_text(encoding="utf-8") + caplog.text, [*DETAILS, "lateAdult", "late_adult", RECORD])
    species = {node["internalIdentifier"]: node["species"] for node in _nodes(graph, "Subject")}
    human = _term("species/homoSapiens")
    described = {"01": _term("species/musMusculus"), "02": human, "03": human}
    assert species == (described if age_category else {})
    assert ("states no `age_category`" in caplog.text) == (age_category is None)
    asked = study.to_openminds(path, subject_details=True)
    assert _bundles(asked)["sub-02"]["groupedBy"] == [{"@id": RECORD}]
    assert {node["biologicalSex"]["@id"] for node in _nodes(asked, "Subject")} == {_term("biologicalSex/female")["@id"]}
