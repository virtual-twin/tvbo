"""A reference that names an experiment of its study by label reads the result of that experiment.

Loading the study writes the label as the experiment's id, so the plan, every reader of results and a kit's frozen analyses see one spelling; a label no experiment has, or several have, is refused at load.
"""

import typing

import pytest
import yaml
from pydantic import BaseModel
from typer.testing import CliRunner

import tvbo.specify.datamodel.pydantic as datamodel
from tvbo import SimulationStudy
from tvbo.cli import app
from tvbo.run.workflow.kit.names import STUDY_SPEC
from tvbo.specify.sources import yaml_loader
from tvbo.specify.sources.containers import locate_analysis_container

STUDY = """tvbo_class: tvbo:SimulationStudy
key: Labels
title: Analyses that name their experiment
experiments:
  - id: 1
    label: slow
    dynamics: &decay
      name: Decay
      state_variables:
        x: {equation: {rhs: "-k * x"}, initial_value: 1.0}
      parameters:
        k: {value: 0.1}
    integration: {duration: 1.0, step_size: 0.1}
  - id: 2
    label: fast
    dynamics:
      <<: *decay
      parameters:
        k: {value: 2.0}
    integration: {duration: 1.0, step_size: 0.1}
analyses:
  - name: by_label
    callable: {module: label_stats, name: mean}
    arguments:
      x: {used: {experiment: fast, output: integration__trajectory}}
  - name: by_id
    callable: {module: label_stats, name: mean}
    arguments:
      x: {used: {experiment: 2, output: integration__trajectory}}
"""

STATS = """import numpy as np


def mean(x):
    return {"m": np.asarray(x).mean(keepdims=True)}
"""


def _loaded(experiments: str, rest: str) -> dict:
    return yaml_loader.load_as_dict(f"key: S\nexperiments: {experiments}\n{rest}")


@pytest.mark.backend_jax
def test_an_analysis_reads_the_experiment_its_label_names_in_a_run_and_in_a_kit(tmp_path):
    (tmp_path / "code").mkdir()
    (tmp_path / "code" / "label_stats.py").write_text(STATS)
    spec = tmp_path / "Labels.yaml"
    spec.write_text(STUDY)
    ran = CliRunner().invoke(app, ["run", str(spec), "-o", str(tmp_path / "results")])
    assert ran.exit_code == 0, ran.output

    import xarray as xr

    def mean_of(results, name):
        with xr.open_dataset(locate_analysis_container(results, name), engine="h5netcdf") as ds:
            return ds["observation__m"].values.copy()

    assert (mean_of(tmp_path / "results", "by_label") == mean_of(tmp_path / "results", "by_id")).all()

    emitted = CliRunner().invoke(app, ["workflow", "snakemake", str(spec), "-o", str(tmp_path / "kit")])
    assert emitted.exit_code == 0, emitted.output
    rule = ["--analysis=by_label", "--results-root", str(tmp_path / "results"), "-o", str(tmp_path / "from_kit")]
    from_kit = CliRunner().invoke(app, ["run", str(tmp_path / "kit" / STUDY_SPEC), *rule])
    assert from_kit.exit_code == 0, from_kit.output
    assert (mean_of(tmp_path / "from_kit", "by_label") == mean_of(tmp_path / "results", "by_id")).all()


def test_a_label_is_read_as_the_id_in_the_record_and_in_the_experiment_built_from_it(tmp_path):
    spec = tmp_path / "Labels.yaml"
    document = yaml.safe_load(STUDY)
    document["experiments"][1]["dynamics"]["parameters"]["k"] = {"used": {"experiment": "slow", "output": "k"}}
    spec.write_text(yaml.safe_dump(document, sort_keys=False))
    study = SimulationStudy.from_file(spec)
    assert study.analyses[0].arguments["x"].used.experiment == 2
    assert study.get_experiment(2).dynamics.parameters["k"].used.experiment == 1
    assert SimulationStudy.from_string(study.to_yaml()).model_dump() == study.model_dump()


@pytest.mark.parametrize("written", [3, "3", "exp-3", 7])
def test_a_reference_by_number_stays_as_written(written):
    data = _loaded("[{id: 3, label: decay}]", f"analyses: [{{arguments: {{x: {{used: {{experiment: {written!r}}}}}}}}}]")
    assert data["analyses"][0]["arguments"]["x"]["used"]["experiment"] == written


def test_a_number_no_experiment_has_is_not_read_as_a_label_that_ends_on_it():
    data = _loaded(
        "[{id: 1, label: fig/3}, {id: 2, label: net/3}]",
        "figures: [{a: {used: {experiment: 3}}, b: {used: {experiment: net/3}}}]",
    )
    assert data["figures"][0] == {"a": {"used": {"experiment": 3}}, "b": {"used": {"experiment": 2}}}


def test_an_id_wins_over_a_label_that_spells_it():
    data = _loaded(
        "[{id: 1, label: '2'}, {id: 2, label: '5'}]", "figures: [{a: {used: {experiment: '2'}}, b: {used: {experiment: '5'}}}]"
    )
    assert data["figures"][0] == {"a": {"used": {"experiment": "2"}}, "b": {"used": {"experiment": 2}}}


def test_a_label_a_reference_selects_by_is_read_too():
    data = _loaded(
        "[{id: 4, label: seeds}]", "figures: [{used: {analysis: a, sel: {s: {used: {experiment: seeds, output: o}}}}}]"
    )
    assert data["figures"][0]["used"]["sel"]["s"]["used"]["experiment"] == 4


def test_a_mapping_of_labels_that_names_no_output_is_no_reference():
    stack = {"entries": [{"labels": {"experiment": "tuned"}, "used": {"experiment": "decay", "output": "x"}}]}
    data = _loaded("[{id: 3, label: decay}]", yaml.safe_dump({"stack": stack}))
    assert data["stack"]["entries"][0] == {"labels": {"experiment": "tuned"}, "used": {"experiment": 3, "output": "x"}}


def test_a_reference_two_studies_share_by_an_anchor_names_the_experiment_of_each():
    data = yaml_loader.load_as_dict(
        "experiments: [{id: 3, label: decay}]\n"
        "figures: &shared [{used: {experiment: decay}}]\n"
        "studies: [{experiments: [{id: 9, label: decay}], figures: *shared}]\n"
    )
    assert data["figures"][0]["used"]["experiment"] == 3
    assert data["studies"][0]["figures"][0]["used"]["experiment"] == 9


def test_a_label_of_an_experiment_without_an_id_is_refused_at_load():
    with pytest.raises(ValueError, match="reads experiment 'decay', which states no `id`"):
        _loaded("[{label: decay}]", "figures: [{used: {experiment: decay}}]")


@pytest.mark.parametrize(
    ("name", "refusal"),
    [
        (
            "decya",
            r"reads experiment 'decya', which the study does not declare; it declares \['1 \(decay\)', '2 \(twin\)', '3 \(twin\)'\]",
        ),
        ("twin", r"'twin' names several experiments, \[2, 3\]"),
    ],
    ids=["unknown", "ambiguous"],
)
def test_a_name_of_no_one_experiment_is_refused_at_load(name, refusal):
    with pytest.raises(ValueError, match=refusal):
        _loaded(
            "[{id: 1, label: decay}, {id: 2, label: twin}, {id: 3, label: twin}]",
            f"figures: [{{used: {{experiment: {name}}}}}]",
        )


def test_validating_a_directory_reports_an_unknown_label_and_reads_on(tmp_path):
    (tmp_path / "a.yaml").write_text(STUDY.replace("experiment: fast", "experiment: fsat"))
    (tmp_path / "b.yaml").write_text(STUDY)
    checked = CliRunner().invoke(app, ["validate", "all", str(tmp_path)])
    assert checked.exit_code == 1 and isinstance(checked.exception, SystemExit)
    assert "reads experiment 'fsat'" in checked.output and "1 file(s) failed validation" in checked.output


def test_the_reference_slots_are_those_the_schema_declares():
    def holds_a_reference(annotation) -> bool:
        return annotation is datamodel.DataRef or any(map(holds_a_reference, typing.get_args(annotation)))

    classes = [c for c in vars(datamodel).values() if isinstance(c, type) and issubclass(c, BaseModel)]
    declared = {name for c in classes for name, field in c.model_fields.items() if holds_a_reference(field.annotation)}
    assert declared == set(yaml_loader.REFERENCE_SLOTS)
