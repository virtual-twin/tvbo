"""Names asked for on the command line and in the library: several in either form, and none dropped."""

import pytest
import typer
from typer.testing import CliRunner

from tests.test_provenance_records import STUDY
from tvbo import SimulationStudy
from tvbo.cli import app
from tvbo.common.names import known_names, listed_names
from tvbo.run.study.errors import StudyRunError
from tvbo.run.study.selection import select_experiments
from tvbo.run.workflow.kit.launch import Submission, experiment_targets


@pytest.mark.parametrize("given", ["a,b", " a , b ,", ["a", "b"], ["a,b"], ["a", "b,a"]])
def test_a_comma_and_a_repetition_say_the_same(given):
    assert listed_names(given) == known_names(given, "abc", "letter") == ["a", "b"]


def test_nothing_given_is_no_name_and_an_empty_text_is_refused():
    assert known_names(None, "ab", "letter") == known_names([], "ab", "letter") == []
    for empty in ("", ",", [""]):
        with pytest.raises(LookupError, match="No letter is named"):
            known_names(empty, "ab", "letter")


def test_every_unknown_name_is_told_with_what_there_is():
    with pytest.raises(typer.BadParameter, match="no letter named 'x', 'y'. Known: 1, 2"):
        known_names("a,x,y", {"a": 1, "b": 2, "c": 2}, "letter", typer.BadParameter)


@pytest.fixture
def study_file(tmp_path):
    """The provenance smoke study with its run twice, as experiments 3 and 4, and three analyses that need no run."""
    head, run = STUDY.split("  - id: 3\n")
    analyses = "".join(
        f"  - {{name: {name}, callable: {{module: numpy, name: ones}}, arguments: {{shape: {{value: 2}}}}}}\n"
        for name in ("first", "second", "third")
    )
    path = tmp_path / "Demo.yaml"
    path.write_text(f"{head}  - id: 3\n{run}  - id: 4\n{run}analyses:\n{analyses}")
    return path


def test_one_unknown_experiment_among_known_ones_is_refused(study_file):
    study = SimulationStudy.from_file(str(study_file))
    assert [record.id for record in select_experiments(study, ["3,4"])] == [3, 4]
    with pytest.raises(StudyRunError, match="no experiment named '99'"):
        select_experiments(study, "3,99")


@pytest.mark.parametrize("options", [["--analysis", "first,third"], ["--analysis", "first", "--analysis", "third"]])
def test_every_analysis_named_is_run(study_file, options):
    result = CliRunner().invoke(app, ["run", str(study_file), *options])
    assert result.exit_code == 0, result.output
    written = {path.name for path in study_file.parent.rglob("ana-*.h5")}
    assert written == {"ana-first_result.h5", "ana-third_result.h5"}


@pytest.mark.parametrize(
    ("engine", "asked"),
    [
        ("slurm", {"experiment": ["41"]}),
        ("slurm", {"cores": "2"}),
        ("slurm", {"code_source": "frozen"}),
        ("snakemake", {"array": "0"}),
        ("nextflow", {"profile": "cluster"}),
        ("nextflow", {"experiment": ["41"], "dry_run": True}),
    ],
)
def test_an_option_an_engine_does_not_act_on_is_refused(engine, asked):
    with pytest.raises(StudyRunError, match=f"A {engine} kit does not act on --"):
        Submission(engine, **asked)


def test_a_throttle_without_an_array_is_refused():
    assert Submission("slurm", array="0-3", array_throttle=1).array_spec == "0-3%1"
    with pytest.raises(StudyRunError, match="give both"):
        Submission("slurm", array_throttle=1)


def test_a_kit_asked_for_no_name_does_not_run_whole(tmp_path):
    """As an unset shell variable leaves the option."""
    (tmp_path / "Snakefile").write_text("rule all:\n    input: []\nrule exp_41:\n    shell: 'true'\n")
    with pytest.raises(StudyRunError, match="No experiment in the kit is named"):
        experiment_targets(tmp_path, [""])


@pytest.mark.parametrize(
    ("options", "said"),
    [
        (["-n"], "--dry-run"),
        (["--limit", "1", "--set", "integration.step_size=2", "--no-figures"], "--limit, --set, --no-figures"),
        (["--skip", "nope"], "--skip"),
    ],
)
def test_a_run_on_an_engine_refuses_what_its_kit_would_drop(study_file, monkeypatch, options, said):
    monkeypatch.setattr("tvbo.cli.run._dispatch_to_engine", lambda *a, **k: pytest.fail("the run was started"))
    result = CliRunner().invoke(app, ["run", str(study_file), "--engine", "snakemake", *options])
    assert result.exit_code and f"does not act on {said}." in result.output


def test_nothing_is_submitted_where_one_of_several_experiments_is_unknown(study_file, monkeypatch):
    monkeypatch.setattr("tvbo.cli.workflow.execute_emitted", lambda *a: pytest.fail("a kit was submitted"))
    result = CliRunner().invoke(app, ["workflow", "run", "slurm", str(study_file), "--experiment", "3,99"])
    assert result.exit_code and "no experiment named '99'" in result.output


def test_a_single_experiment_has_none_to_select(tmp_path):
    result = CliRunner().invoke(app, ["workflow", "plan", "experiment:ThreeNode_JansenRit1995_Parity", "--experiment", "99"])
    assert result.exit_code and "is a single experiment" in result.output
