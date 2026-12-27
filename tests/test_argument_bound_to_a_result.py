"""An argument bound with ``used:`` to another run's or an analysis's output is read when the code is rendered or run, and the code carries the value as it carries the literal it replaces.

A function's argument and an observation step's argument take a value another experiment stored, such as a loss term at the start of a fit, or one a search over published data selected, such as a window length. The reference is resolved through the one reading of an argument (:func:`tvbo.specify.sources.arguments.argument_value`) when the experiment is materialised for rendering, against the study's results or a run's results root, and the source is a dependency of the experiment, so a run and a kit order it first. A value read from the experiment's own result, through any chain of analyses, is refused when the study loads.
"""

from __future__ import annotations

import ast
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import xarray as xr
from typer.testing import CliRunner

from tvbo import SimulationStudy
from tvbo.run.study.analyses import warn_stale_analyses
from tvbo.run.study.errors import StudyRunError
from tvbo.run.study.run import run_study
from tvbo.run.study.selection import in_dependency_order, runtime_experiment, select_experiments
from tvbo.specify.elaboration.references import result_dependencies
from tvbo.specify.sources.containers import analysis_container_path
from tvbo.specify.sources.result_records import sidecar_path
from tvbo.specify.sources.study_layout import study_path

pytestmark = [pytest.mark.backend_tvboptim, pytest.mark.usefixtures("jax_float64")]

L_S = 0.5207833415629152
SHIFT = 3
TARGET = [0.25, 0.5]

_EXPERIMENT = """
  - id: {id}
    dynamics:
      name: Rotor
      parameters:
        w: {{value: 0.0628}}
      state_variables:
        x: {{initial_value: 1.0, equation: {{rhs: "w * y"}}}}
        y: {{initial_value: 0.0, equation: {{rhs: "-w * x"}}}}
      output: [x]
    integration: {{method: rk4, step_size: 1.0, duration: 50.0, transient_time: 0.0, unit: ms}}
    execution: {{random_seed: 0, precision: float64}}
    functions:
      scaled:
        equation: {{rhs: "x / s_start"}}
        arguments:
          x: {{description: "The trace"}}
          s_start: {s_start}
    observations:
      x_trace: {{source: [x], aggregation: none}}
      x_scaled:
        source: [x_trace]
        record: true
        pipeline:
          - function: scaled
            arguments: {{x: {{value: x_trace}}}}
      x_rolled:
        source: [x_trace]
        record: true
        pipeline:
          - callable: {{module: jax.numpy, name: roll}}
            arguments: {{a: {{value: x_trace}}, shift: {shift}}}
      target_read:
        source: [x_trace]
        record: true
        pipeline:
          - callable: {{module: jax.numpy, name: asarray}}
            arguments: {{a: {target}}}
"""

_BOUND = {
    "s_start": "{used: {experiment: 7, output: observation__l_s}}",
    "target": "{used: {analysis: search, output: selected_target}}",
    "shift": "{used: {analysis: search, output: selected_shift}}",
}
_LITERAL = {"s_start": f"{{value: {L_S!r}}}", "target": f"{{value: {TARGET}}}", "shift": f"{{value: {SHIFT}}}"}


def _study(root, experiments: str, analyses: str = "", containers: bool = True):
    """A study at *root* holding *experiments* and *analyses*, with the results the bound arguments read: Exp 7's `l_s` and the analysis `search`'s selected shift and target."""
    root.mkdir(parents=True, exist_ok=True)
    (root / "dataset_description.json").write_text('{"Name": "Toy", "BIDSVersion": "1.9.0"}')
    spec = root / "Toy.yaml"
    spec.write_text(
        f"tvbo_class: SimulationStudy\ntitle: Toy\nexperiments:{experiments}" + (f"analyses:{analyses}" if analyses else "")
    )
    if containers:
        results = study_path("results", root=root)
        results.mkdir(parents=True, exist_ok=True)
        xr.Dataset({"observation__l_s": ((), L_S)}).to_netcdf(results / "exp-7_model-Rotor_result.h5", engine="h5netcdf")
        selected = xr.Dataset(
            {"observation__selected_shift": ((), np.int64(SHIFT)), "observation__selected_target": (("node",), TARGET)}
        )
        selected.to_netcdf(analysis_container_path(results, "search"), engine="h5netcdf")
        sidecar_path(analysis_container_path(results, "search")).write_text("{}\n")
    return spec


@pytest.fixture(autouse=True)
def _scratch_home(tmp_path, monkeypatch):
    """Every array these tests stage lands under a scratch HOME, never in the real produced-constant store."""
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.delenv("TVBO_CONSTANTS_DIR", raising=False)


def _shard_per_subject(root):
    """Replace Exp 7's container under the study at *root* by one shard per subject, `l_s` 1.0 for sub-01 and 2.0 for sub-02."""
    results = study_path("results", root=root)
    (results / "exp-7_model-Rotor_result.h5").unlink()
    for subject, value in (("01", 1.0), ("02", 2.0)):
        xr.Dataset({"observation__l_s": ((), value)}).to_netcdf(
            results / f"sub-{subject}_exp-7_model-Rotor_result.h5", engine="h5netcdf"
        )


def _kit(spec, kit):
    """The result of emitting the Snakemake kit of the study *spec* into *kit*."""
    from tvbo.cli import app

    return CliRunner().invoke(app, ["workflow", "snakemake", str(spec), "--backend", "tvboptim", "-o", str(kit)])


def _experiment(spec, experiment_id=1):
    study = SimulationStudy.from_file(str(spec))
    return runtime_experiment(study, select_experiments(study, str(experiment_id))[0])


def test_a_bound_scalar_renders_the_code_its_literal_renders(tmp_path):
    """A float and an int64 read from two containers render exactly as the literals they equal."""
    scalars = {**_BOUND, "target": _LITERAL["target"]}
    bound = _experiment(_study(tmp_path / "bound", _EXPERIMENT.format(id=1, **scalars)))
    literal = _experiment(_study(tmp_path / "literal", _EXPERIMENT.format(id=1, **_LITERAL), containers=False))
    code = bound.render("tvboptim")
    assert code == literal.render("tvboptim")
    assert f"s_start={L_S!r}" in code and f"shift={SHIFT}" in code


def test_a_bound_array_is_a_module_constant_read_from_the_file_it_is_staged_in(tmp_path):
    """The array is staged once under the run's results directory, named by its whole digest, and the script reads it into a module constant instead of carrying it as a literal."""
    from tvbo.specify.sources.matrix_io import read_staged

    code = _experiment(_study(tmp_path / "study", _EXPERIMENT.format(id=1, **_BOUND))).render("tvboptim")
    ((name, path),) = re.findall(r'(_bound_a_\w+) = read_staged\(\s*"([^"]+)",\s*"value",?\s*\)', code)
    assert re.fullmatch(r"_bound_a_[0-9a-f]{16}", name) and Path(path).name == f"bound.{name[-16:]}.h5"
    assert f"a={name})" in code and "0.25" not in code
    assert Path(path).parent == study_path("results", root=tmp_path / "study") / "constants"
    np.testing.assert_array_equal(read_staged(path, "value"), TARGET)


def test_a_render_on_a_node_without_a_writable_home_stages_where_the_kit_says(tmp_path, monkeypatch):
    """HOME is read-only, as under Apptainer: the array goes to `$TVBO_CONSTANTS_DIR`, which a kit rule points at its `constants/`, and nothing is written under HOME."""
    home = tmp_path / "home"
    home.mkdir()
    home.chmod(0o500)
    monkeypatch.setenv("TVBO_CONSTANTS_DIR", str(tmp_path / "kit" / "constants"))
    try:
        code = _experiment(_study(tmp_path / "study", _EXPERIMENT.format(id=1, **_BOUND))).render("tvboptim")
    finally:
        home.chmod(0o700)
    (path,) = re.findall(r'read_staged\(\s*"([^"]+)"', code)
    assert Path(path).parent == tmp_path / "kit" / "constants" and not any(home.iterdir())


def test_rendering_keeps_the_reference_in_the_specification(tmp_path):
    """The value is held only while the code is rendered: the experiment, and the YAML it writes, keep the reference."""
    experiment = _experiment(_study(tmp_path, _EXPERIMENT.format(id=1, **_BOUND)))
    experiment.render("tvboptim")
    argument = experiment.functions["scaled"].arguments["s_start"]
    assert argument.value is None and argument.used.experiment == 7
    assert "observation__l_s" in experiment.render("yaml")


def test_a_run_reads_the_value_under_its_results_root(tmp_path, observation_values):
    """A run reads its sources under the results root it is given, as a kit's run reads what the kit staged."""
    experiment = _experiment(_study(tmp_path / "study", _EXPERIMENT.format(id=1, **_BOUND)))
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    xr.Dataset({"observation__l_s": ((), 2.0)}).to_netcdf(elsewhere / "exp-7_model-Rotor_result.h5", engine="h5netcdf")
    selected = xr.Dataset(
        {"observation__selected_shift": ((), np.int64(1)), "observation__selected_target": (("node",), [0.0, 0.0])}
    )
    selected.to_netcdf(analysis_container_path(elsewhere, "search"), engine="h5netcdf")
    observed = experiment.run("tvboptim", results_root=elsewhere, quiet=True).observations
    trace = observation_values(observed.x_trace)
    np.testing.assert_allclose(observation_values(observed.x_scaled), trace / 2.0)
    np.testing.assert_array_equal(observation_values(observed.x_rolled), np.roll(trace, 1))
    np.testing.assert_array_equal(observation_values(observed.target_read), [0.0, 0.0])


def test_a_saved_run_states_the_references_it_read_and_not_their_values(tmp_path):
    """The re-run recipe beside a result names the source of every bound argument, a number's as an array's, and loads to the arguments declared."""
    experiment = _experiment(_study(tmp_path / "study", _EXPERIMENT.format(id=1, **_BOUND)))
    result = experiment.run("tvboptim", quiet=True)
    assert [path for path, _ in result.source.bound_arguments()] == [path for path, _ in experiment.bound_arguments()]
    result.save(str(tmp_path / "saved"))
    recipe = next(path for path in (tmp_path / "saved").glob("*_result.yaml")).read_text()
    assert "observation__l_s" in recipe and "selected_target" in recipe and "selected_shift" in recipe
    assert repr(L_S) not in recipe


def test_the_source_is_a_dependency_of_the_experiment(tmp_path):
    """The experiment and the analysis an argument reads order the run and travel with a kit."""
    experiment = _experiment(_study(tmp_path, _EXPERIMENT.format(id=1, **_BOUND)))
    assert result_dependencies(experiment) == ["7"]
    assert experiment.referenced_analyses() == ["search"]
    assert sorted(path for path, _ in experiment.bound_arguments()) == [
        "functions.scaled.arguments.s_start",
        "observations.target_read.pipeline.0.arguments.a",
        "observations.x_rolled.pipeline.0.arguments.shift",
    ]


def test_a_missing_source_is_refused_naming_the_argument(tmp_path):
    experiment = _experiment(_study(tmp_path, _EXPERIMENT.format(id=1, **_BOUND), containers=False))
    with pytest.raises(
        FileNotFoundError, match=r"argument `[\w.]+` of experiment 1: .*no saved result for (experiment 7|analysis 'search')"
    ):
        experiment.render("tvboptim")


def test_an_experiment_outside_a_study_reads_no_result(tmp_path, monkeypatch):
    """An experiment with no study file and no results root has nowhere to read Exp 7 from, so an unrelated `exp-7` container under the working directory is not read."""
    import yaml

    from tvbo import SimulationExperiment

    unrelated = tmp_path / "unrelated" / "deep"
    unrelated.mkdir(parents=True)
    xr.Dataset({"observation__l_s": ((), 9.0)}).to_netcdf(unrelated / "exp-7_model-Other_result.h5", engine="h5netcdf")
    monkeypatch.chdir(tmp_path)
    scalar = {**_LITERAL, "s_start": _BOUND["s_start"]}
    record = yaml.safe_load("experiments:" + _EXPERIMENT.format(id=1, **scalar))["experiments"][0]
    with pytest.raises(
        ValueError,
        match=r"argument `functions\.scaled\.arguments\.s_start` of experiment 1: .*no results directory is known.*Load the experiment from its study",
    ):
        SimulationExperiment.from_dict(record).render("tvboptim")


def test_a_value_saved_per_subject_is_read_for_the_running_subject_only(tmp_path):
    """Exp 7 is one shard per subject: with no subject running the render is refused rather than reading both stacked, and subject 01 reads its own."""
    spec = _study(tmp_path, _EXPERIMENT.format(id=1, **{**_LITERAL, "s_start": _BOUND["s_start"]}))
    _shard_per_subject(tmp_path)
    experiment = _experiment(spec)
    with pytest.raises(
        ValueError, match=r"s_start` of experiment 1: its source is saved per subject and no subject is running"
    ):
        experiment.render("tvboptim")
    object.__setattr__(experiment, "_active_subject", "01")
    assert "s_start=1.0" in experiment.render("tvboptim")


def test_a_run_of_a_subject_and_session_binds_the_value_of_that_shard(tmp_path, observation_values):
    """Exp 7 is one shard per session of sub-01: a run is told its subject and session before it reads its bound arguments, and a session spelled `ses-post` is the session `post`, in what it reads and in the name it writes."""
    spec = _study(tmp_path, _EXPERIMENT.format(id=1, **{**_LITERAL, "s_start": _BOUND["s_start"]}))
    results = study_path("results", root=tmp_path)
    (results / "exp-7_model-Rotor_result.h5").unlink()
    for session, value in (("pre", 2.0), ("post", 4.0)):
        xr.Dataset({"observation__l_s": ((), value)}).to_netcdf(
            results / f"sub-01_ses-{session}_exp-7_model-Rotor_result.h5", engine="h5netcdf"
        )
    experiment = _experiment(spec)
    for session, value in (("pre", 2.0), ("ses-post", 4.0)):
        observed = experiment.run("tvboptim", active_subject="01", active_session=session, quiet=True).observations
        np.testing.assert_allclose(observation_values(observed.x_scaled), observation_values(observed.x_trace) / value)
    assert experiment.get_result_stem().startswith("sub-01_ses-post_exp-1_")


def test_a_result_of_another_study_is_not_checked_against_this_studys_shards(tmp_path):
    """This study's Exp 7 is saved per subject; a reference to Exp 7 of the study `Other` reads none of it, so it is not refused as per subject."""
    from types import SimpleNamespace

    from tvbo.specify.methods.experiment.references import _refuse_unanchored

    spec = _study(tmp_path, _EXPERIMENT.format(id=1, **_LITERAL))
    _shard_per_subject(tmp_path)
    results = study_path("results", root=tmp_path)
    ours = SimpleNamespace(iri="tvbo:exp/Toy/exp-7", analysis=None, experiment=None, cohort=None)
    with pytest.raises(ValueError, match="saved per subject"):
        _refuse_unanchored(ours, results, None, "here", spec)
    _refuse_unanchored(SimpleNamespace(**{**vars(ours), "iri": "tvbo:exp/Other/exp-7"}), results, None, "here", spec)


def test_a_kit_refuses_an_experiment_run_without_subjects_that_binds_a_value_saved_per_subject(tmp_path):
    """Exp 1 runs once, for no subject, and binds Exp 7, which is saved per subject: no rule of the kit could read one value, so the kit is refused when it is written, naming both."""
    spec = _study(tmp_path, _EXPERIMENT.format(id=1, **{**_LITERAL, "s_start": _BOUND["s_start"]}))
    _shard_per_subject(tmp_path)
    result = _kit(spec, tmp_path / "kit")
    assert result.exit_code != 0
    assert re.search(r"Experiment 1 binds .*experiment 7.* saved per subject", f"{result.output}{result.exception}")


def test_an_experiment_dumped_while_an_array_is_bound_fails_loudly(tmp_path):
    """The staged array stands for the reference only inside the block; a dump there has no spelling for it and raises."""
    experiment = _experiment(_study(tmp_path, _EXPERIMENT.format(id=1, **_BOUND)))
    with experiment.arguments_bound(), pytest.raises(Exception, match="cannot represent an object"):
        experiment.render("yaml")


def test_a_run_of_the_study_orders_each_experiment_after_the_one_it_reads(tmp_path):
    """Exp 2 is declared before the experiment whose result it reads, and runs after it."""
    reads_one = {**_BOUND, "s_start": "{used: {experiment: 1, output: observation__x_scaled}}"}
    spec = _study(tmp_path, _EXPERIMENT.format(id=2, **reads_one) + _EXPERIMENT.format(id=1, **_LITERAL))
    study = SimulationStudy.from_file(str(spec))
    assert [e.id for e in in_dependency_order(select_experiments(study))] == [1, 2]


_READS_ONE = """
  - name: search
    callable: {module: numpy, name: asarray}
    arguments:
      a: {used: {experiment: 1, output: observation__x_rolled}}
"""


def test_a_value_read_from_the_experiments_own_result_is_refused_at_load(tmp_path):
    """Exp 1's argument reads the analysis `search`, which reads Exp 1."""
    spec = _study(tmp_path, _EXPERIMENT.format(id=1, **_BOUND), _READS_ONE, containers=False)
    with pytest.raises(ValueError, match=r"A circular binding: experiment 1 → analysis 'search' → experiment 1\."):
        SimulationStudy.from_file(str(spec))


def test_a_parameter_read_from_the_experiments_own_result_is_refused_at_load(tmp_path):
    """A parameter's value is a binding too: Exp 1's `w` reads the analysis that reads Exp 1."""
    experiment = _EXPERIMENT.format(id=1, **_LITERAL).replace("w: {value: 0.0628}", "w: {used: {analysis: search, output: a}}")
    spec = _study(tmp_path, experiment, _READS_ONE, containers=False)
    with pytest.raises(ValueError, match=r"A circular binding: experiment 1 → analysis 'search' → experiment 1\."):
        SimulationStudy.from_file(str(spec))


def test_an_experiment_reading_an_analysis_of_another_experiment_loads(tmp_path):
    """Exp 2 reads the analysis over Exp 1: a chain, not a ring."""
    spec = _study(
        tmp_path, _EXPERIMENT.format(id=2, **_BOUND) + _EXPERIMENT.format(id=1, **_LITERAL), _READS_ONE, containers=False
    )
    assert [e.id for e in SimulationStudy.from_file(str(spec)).experiments] == [2, 1]


def test_a_whole_run_refuses_an_experiment_that_reads_an_analysis_run_after_the_experiments(tmp_path):
    spec = _study(
        tmp_path, _EXPERIMENT.format(id=2, **_BOUND) + _EXPERIMENT.format(id=1, **_LITERAL), _READS_ONE, containers=False
    )
    study = SimulationStudy.from_file(str(spec))
    with pytest.raises(StudyRunError, match=r"Experiment 2 reads analysis 'search', which reads an experiment's result"):
        run_study(study, str(spec), figures=False)
    assert not study_path("results", root=tmp_path).exists()


@pytest.mark.parametrize("spelling", ["1", "exp-1"])
def test_a_kit_renders_on_the_node_an_experiment_bound_to_a_result_of_the_kit(tmp_path, spelling):
    """Exp 2 reads Exp 1's result, which exists only once Exp 1's rule has run: Exp 2 gets no frozen script and its rule waits for Exp 1, however the recipe spells Exp 1."""
    reads_one = {**_LITERAL, "s_start": f"{{used: {{experiment: {spelling}, output: observation__x_scaled}}}}"}
    spec = _study(tmp_path / "study", _EXPERIMENT.format(id=1, **_LITERAL) + _EXPERIMENT.format(id=2, **reads_one))
    kit = tmp_path / "kit"
    result = _kit(spec, kit)
    assert result.exit_code == 0, result.stdout
    assert sorted(p.stem for p in (kit / "scripts").iterdir()) == ["1"]
    inputs = (kit / "Snakefile").read_text().split("rule Toy_exp_2:")[1].split("output:")[0]
    assert 'f"{OUT_DIR}/1/exp-1_model-Rotor_result.h5"' in inputs


def test_a_kit_freezes_a_bound_array_with_the_file_it_reads_and_reruns_when_a_staged_source_changes(tmp_path):
    """Exp 1's frozen script reads the analysis's array from the kit's `constants/`, and its rule takes the staged analysis container as an input."""
    array = {**_LITERAL, "target": _BOUND["target"]}
    spec = _study(tmp_path / "study", _EXPERIMENT.format(id=1, **array))
    kit = tmp_path / "kit"
    result = _kit(spec, kit)
    assert result.exit_code == 0, result.stdout
    (staged,) = re.findall(r'read_staged\(\s*"([^"]+)"', (kit / "scripts" / "1.py").read_text())
    assert (kit / "constants" / Path(staged).name).is_file()
    inputs = (kit / "Snakefile").read_text().split("rule Toy_exp_1:")[1].split("output:")[0]
    assert '"derivatives/tvbo/ana-search_result.h5"' in inputs


def test_a_kit_freezes_the_script_of_an_experiment_whose_producer_reads_an_analysis(tmp_path):
    """The frozen spec's producer reads its argument from the authoring study's results, as a run on the node reads it from the kit's, so the script that spec renders is frozen and the kit carries the array the producer makes."""
    producer = "{producer: {callable: {module: numpy, name: mean}, arguments: {a: {used: {analysis: search, output: selected_target}}}}}"
    spec = _study(tmp_path / "study", _EXPERIMENT.format(id=1, **_LITERAL).replace("{value: 0.0628}", producer))
    kit = tmp_path / "kit"
    result = _kit(spec, kit)
    assert result.exit_code == 0, result.stdout
    (produced,) = re.findall(r'_load_param\(\s*"([^"]+)"', (kit / "scripts" / "1.py").read_text())
    assert (kit / "constants" / Path(produced).name).is_file()


def test_a_source_that_is_not_finite_is_refused_naming_the_argument(tmp_path):
    spec = _study(tmp_path, _EXPERIMENT.format(id=1, **_BOUND))
    xr.Dataset({"observation__l_s": ((), np.nan)}).to_netcdf(
        study_path("results", root=tmp_path) / "exp-7_model-Rotor_result.h5", engine="h5netcdf"
    )
    with pytest.raises(
        ValueError, match=r"argument `functions\.scaled\.arguments\.s_start` of experiment 1: its source holds nan"
    ):
        _experiment(spec).render("tvboptim")


def test_a_source_in_another_unit_than_the_argument_is_refused(tmp_path):
    """Exp 7 stored `l_s` in seconds and the argument declares milliseconds: the value is not converted, and not passed on as if it were."""
    bound = {**_BOUND, "s_start": "{used: {experiment: 7, output: observation__l_s}, unit: ms}"}
    spec = _study(tmp_path, _EXPERIMENT.format(id=1, **bound))
    stored = xr.Dataset({"observation__l_s": ((), L_S, {"units": "s"})})
    stored.to_netcdf(study_path("results", root=tmp_path) / "exp-7_model-Rotor_result.h5", engine="h5netcdf")
    with pytest.raises(
        ValueError, match=r"argument `functions\.scaled\.arguments\.s_start` of experiment 1: its source is in 's'"
    ):
        _experiment(spec).render("tvboptim")


@pytest.mark.parametrize("spelling", ["7", "exp-7"])
def test_a_kit_renders_on_the_node_an_experiment_whose_bound_source_is_per_subject(tmp_path, spelling):
    """Exp 7 is saved as one shard per subject, so the value is the running subject's and no script frozen before a subject runs can hold it, however the recipe spells Exp 7."""
    from tvbo.run.workflow.kit.refusals import binds_per_subject

    bound = {**_BOUND, "s_start": f"{{used: {{experiment: {spelling}, output: observation__l_s}}}}"}
    spec = _study(tmp_path, _EXPERIMENT.format(id=1, **bound))
    assert not binds_per_subject(_experiment(spec))
    _shard_per_subject(tmp_path)
    assert binds_per_subject(_experiment(spec))


def test_a_partial_run_names_the_experiments_that_read_what_it_recomputed(tmp_path, caplog):
    """Exp 1 is re-run alone: Exp 2, whose saved result took a value from Exp 1's, and Exp 4, which starts from Exp 1's end, are named, and Exp 3, which reads nothing, is not."""
    reads_one = {**_LITERAL, "s_start": "{used: {experiment: 1, output: observation__x_scaled}}"}
    experiments = (
        _EXPERIMENT.format(id=1, **_LITERAL)
        + _EXPERIMENT.format(id=2, **reads_one)
        + _EXPERIMENT.format(id=3, **_LITERAL)
        + _EXPERIMENT.format(id=4, **_LITERAL)
        + "    initial_state: {method: from_experiment, source_experiment: 1}\n"
    )
    spec = _study(tmp_path, experiments)
    results = study_path("results", root=tmp_path)
    for saved in (2, 3, 4):
        xr.Dataset({"observation__x_scaled": ((), 0.0)}).to_netcdf(
            results / f"exp-{saved}_model-Rotor_result.h5", engine="h5netcdf"
        )
    study = SimulationStudy.from_file(str(spec))
    with caplog.at_level("WARNING", logger="tvbo.run.study"):
        warn_stale_analyses([], str(spec), None, experiments={"1"}, records=study.experiments)
    assert "2 experiment(s) read a result this run re-computed and were NOT re-run: 2, 4." in caplog.text


def test_a_value_produced_from_the_experiments_own_result_is_refused_at_load(tmp_path):
    """Exp 1's parameter is produced from the analysis that reads Exp 1, a ring its producer closes."""
    experiment = _EXPERIMENT.format(id=1, **_LITERAL).replace(
        "w: {value: 0.0628}",
        "w: {producer: {callable: {module: numpy, name: asarray}, arguments: {a: {used: {analysis: search, output: a}}}}}",
    )
    spec = _study(tmp_path, experiment, _READS_ONE, containers=False)
    with pytest.raises(ValueError, match=r"A circular binding: experiment 1 → analysis 'search' → experiment 1\."):
        SimulationStudy.from_file(str(spec))


def test_the_ring_check_reads_no_network(tmp_path, monkeypatch):
    """An analysis's edges are its arguments' references; the networks it reads are not loaded to find them."""
    from tvbo.run.analysis import digests
    from tvbo.specify.elaboration.references import refuse_circular_bindings

    spec = _study(
        tmp_path, _EXPERIMENT.format(id=2, **_BOUND) + _EXPERIMENT.format(id=1, **_LITERAL), _READS_ONE, containers=False
    )
    study = SimulationStudy.from_file(str(spec))
    monkeypatch.setattr(digests, "networks_read", lambda *_a, **_k: pytest.fail("a network was loaded"))
    refuse_circular_bindings(study)


def _rule_line(rule: str, marker: str) -> str:
    """The shell line of *rule* holding *marker*, as the shell receives it once Snakemake has formatted it."""
    (line,) = [line.strip() for line in rule.splitlines() if marker in line]
    return ast.literal_eval(line).format().removesuffix(" && ")


def _check_with(line: str, python: str, tmp_path, **env) -> subprocess.CompletedProcess:
    """Run the rule's check *line* with `python` on the path being *python*."""
    bin_dir = tmp_path / f"bin-{len(list(tmp_path.glob('bin-*')))}"
    bin_dir.mkdir()
    (bin_dir / "python").write_text(f'#!/bin/sh\nexec {python} "$@"\n')
    (bin_dir / "python").chmod(0o755)
    return subprocess.run(
        ["bash", "-c", line], env={"PATH": f"{bin_dir}:/usr/bin:/bin", **env}, capture_output=True, text=True
    )


def test_a_kit_rule_that_renders_a_bound_experiment_runs_only_under_a_tvbo_that_binds(tmp_path):
    """Exp 2's rule renders a bound argument on the node: it first checks that the node's tvbo binds arguments, refusing one that does not unless told to skip the check, and stages what it binds in the kit's `constants/`. Exp 1 binds nothing and checks nothing."""
    reads_one = {**_LITERAL, "s_start": "{used: {experiment: 1, output: observation__x_scaled}}"}
    spec = _study(tmp_path / "study", _EXPERIMENT.format(id=1, **_LITERAL) + _EXPERIMENT.format(id=2, **reads_one))
    kit = tmp_path / "kit"
    result = _kit(spec, kit)
    assert result.exit_code == 0, result.stdout
    one, two = (kit / "Snakefile").read_text().split("rule Toy_exp_1:")[1].split("rule Toy_exp_2:")
    assert "TVBO_SKIP_BINDING_CHECK" not in one and "TVBO_CONSTANTS_DIR" not in one
    assert _rule_line(two, "TVBO_CONSTANTS_DIR") == 'export TVBO_CONSTANTS_DIR="$PWD/constants"'
    check = _rule_line(two, "TVBO_SKIP_BINDING_CHECK")
    assert _check_with(check, sys.executable, tmp_path, PYTHONPATH=os.environ.get("PYTHONPATH", "")).returncode == 0
    refused = _check_with(check, "/usr/bin/false", tmp_path)
    assert refused.returncode == 1 and "does not bind" in refused.stderr
    assert _check_with(check, "/usr/bin/false", tmp_path, TVBO_SKIP_BINDING_CHECK="1").returncode == 0


def test_a_kit_refuses_a_result_of_another_study(tmp_path):
    """A kit stages this study's results only, so Exp 1 reading Exp 3 of the study `Other` is refused when the kit is written, naming the reference, rather than reading this study's Exp 3 on the node."""
    foreign = {**_LITERAL, "s_start": '{used: {iri: "tvbo:exp/Other/exp-3", output: observation__l_s}}'}
    result = _kit(_study(tmp_path / "study", _EXPERIMENT.format(id=1, **foreign)), tmp_path / "kit")
    assert result.exit_code != 0
    assert "tvbo:exp/Other/exp-3" in f"{result.output}{result.exception}"


def test_only_the_slots_their_reader_resolves_are_left_out(tmp_path):
    """A parameter's producer reads its own references when the experiment runs; a working point's ramp builder has no such reader, so its argument is bound."""
    experiment = _EXPERIMENT.format(id=1, **_LITERAL).replace(
        "w: {value: 0.0628}",
        "w: {producer: {callable: {module: numpy, name: asarray}, arguments: {a: {used: {analysis: search, output: selected_target}}}}}",
    )
    experiment += "    initial_state: {method: from_working_point, ramp: {parameter: w, builder: {callable: {module: numpy, name: asarray}, arguments: {a: {used: {analysis: search, output: selected_shift}}}}}}\n"
    assert [path for path, _ in _experiment(_study(tmp_path, experiment)).bound_arguments()] == [
        "initial_state.ramp.builder.arguments.a"
    ]


def test_the_run_order_keeps_the_declared_order_where_nothing_forces_it(monkeypatch):
    """Exp 0 reads Exp 4 and nothing else is read; Exp 3 reads `2`, which is Exp 2's id and Exp 1's name, and an id names its own experiment."""
    from types import SimpleNamespace

    from tvbo.run.study import selection

    reads = {0: ["4"], 3: ["2"]}
    monkeypatch.setattr(selection, "result_dependencies", lambda record, source_file=None: reads.get(record.id, []))
    records = [SimpleNamespace(id=i) for i in range(5)]
    assert [r.id for r in in_dependency_order(records)] == [1, 2, 3, 4, 0]
    named = [SimpleNamespace(id=3), SimpleNamespace(id=2), SimpleNamespace(id=1, name="2")]
    assert [r.id for r in in_dependency_order(named)] == [2, 3, 1]


def test_an_experiment_of_another_study_is_not_one_of_this_studys(tmp_path):
    """An `iri` scoped to another study names that study's Exp 3, never this study's."""
    from types import SimpleNamespace

    from tvbo.specify.elaboration.references import reference_experiment

    spec = _study(tmp_path, _EXPERIMENT.format(id=1, **_LITERAL), containers=False)
    assert reference_experiment(SimpleNamespace(iri="tvbo:exp/Other/exp-3"), spec) is None
    assert reference_experiment(SimpleNamespace(iri="tvbo:exp/Toy/exp-3"), spec) == "3"
