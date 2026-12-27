"""A study, its analyses, its experiments and the functions and solvers they use each declare the packages their code needs in one ``environment`` slot; every reader takes the union of all of them, and a run refuses to start without those of what it runs."""

from __future__ import annotations

from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

import tvbo
from tvbo.cli import app

pytestmark = pytest.mark.backend_core

STUDY = """tvbo_class: tvbo:SimulationStudy
key: Geometry
title: "Declared environments"
environment:
  name: geometry-study
  requirements:
    - {name: nibabel, version_spec: ">=5"}
analyses:
  - name: eigenmodes
    callable: {module: geometry, name: surface_eigenmodes}
    environment:
      name: eigensolve
      requirements:
        - {name: lapy, version_spec: ">=1.6"}
experiments:
  - &first
    id: 3
    environment:
      name: run
      requirements:
        - {name: lapy, version_spec: ">=1.6"}
        - {name: scipy}
    dynamics:
      name: Kuramoto
      label: Kuramoto
      parameters:
        omega: {name: omega, value: 0.0628, unit: rad_per_ms}
      coupling_inputs:
        c: {name: c, description: "coupling"}
      state_variables:
        theta:
          name: theta
          unit: rad
          equation: {lhs: "Derivative(theta, t)", rhs: "omega + c"}
          variable_of_interest: true
          coupling_variable: true
      output: [theta]
      number_of_modes: 1
    network:
      number_of_nodes: 2
      nodes:
        - {id: 0, label: r0}
        - {id: 1, label: r1}
      edges:
        - {source: 0, target: 1, weight: 0.5}
        - {source: 1, target: 0, weight: 0.5}
    integration: {method: RungeKutta4thOrder, duration: 10.0, step_size: 1.0, transient_time: 0.0}
  - <<: *first
    id: 4
    environment:
      name: second
      requirements:
        - {name: pandas}
"""

GEOMETRY = '''"""An analysis callable that imports its package only when it runs, as Pang2023's eigensolve does."""


def surface_eigenmodes():
    from lapy import Solver  # noqa: F401

    return {}
'''


@pytest.fixture
def recipe(tmp_path: Path) -> Path:
    """The study written beside the ``code/`` its analysis callable lives in."""
    (tmp_path / "code").mkdir()
    (tmp_path / "code" / "geometry.py").write_text(GEOMETRY, encoding="utf-8")
    path = tmp_path / "Geometry.yaml"
    path.write_text(STUDY, encoding="utf-8")
    return path


def test_the_study_analysis_and_experiment_environments_reach_the_kits_requirements(recipe: Path, tmp_path: Path):
    """An analysis whose callable imports lapy declares it on the analysis, and the kit provisions it with the study's and every experiment's own, each once, whichever experiment's rule comes first."""
    kit = tmp_path / "kit"
    result = CliRunner().invoke(app, ["workflow", "snakemake", str(recipe), "--backend", "tvb", "-o", str(kit)])
    assert result.exit_code == 0, result.output
    specs = [line for line in (kit / "requirements.txt").read_text().splitlines() if line and not line.startswith("#")]
    assert sorted(specs) == ["lapy>=1.6", "nibabel>=5", "pandas", "scipy"]


@pytest.mark.parametrize(
    ("declared", "pip"),
    [
        ({"name": "BifurcationKit", "ecosystem": "julia_registry"}, []),
        ({"name": "fooof", "version": "1.1.1"}, ["fooof==1.1.1"]),
        ({"name": "fooof", "version": "1.1.1", "version_spec": ">=1"}, ["fooof>=1"]),
        ({"name": "lapy", "url": "https://github.com/Deep-MI/LaPy"}, ["lapy"]),
        ({"name": "lapy", "source_url": "git+https://github.com/Deep-MI/LaPy"}, ["git+https://github.com/Deep-MI/LaPy"]),
        ({"name": "black", "role": "dev"}, []),
        ({"name": "fooof", "role": "optional"}, ["fooof"]),
    ],
    ids=[
        "julia-package-not-pip",
        "version-pins-exactly",
        "version-spec-wins",
        "homepage-not-installed",
        "source-installed",
        "dev-not-installed",
        "optional-installed",
    ],
)
def test_the_kit_installs_with_pip_what_pip_installs_as_declared(declared: dict, pip: list):
    """Only a ``pypi`` package a run may use is a pip line: a ``dev`` one, needed to build, is not, and an ``optional`` one is. The deprecated ``version`` pins exactly, and the deprecated ``url``, a homepage, is not installed from."""
    from tvbo.run.requirements import required
    from tvbo.run.workflow.planner import WorkflowPlan
    from tvbo.specify.datamodel.pydantic import SoftwareRequirement

    plan = WorkflowPlan.__new__(WorkflowPlan)
    plan.requirements = required(None, {"requirements": [SoftwareRequirement(**declared)]})
    assert plan.pip_specs == pip


def test_a_run_records_every_declared_package(recipe: Path):
    """Provenance compares what the study declared against what ran, so the analyses' packages are among those it looks up."""
    from tvbo.run.study.recording import provenance_ctx

    study = tvbo.SimulationStudy.from_file(str(recipe))
    assert set(provenance_ctx(str(recipe), study)["declared"]) == {"nibabel", "lapy", "scipy", "pandas"}


def _packages(owner) -> list[str]:
    from tvbo.run.requirements import declared_requirements

    return [r["package"] for r in declared_requirements(owner)]


def test_a_function_and_a_pde_solver_declare_their_packages_in_their_own_environment():
    """The packages a curated function or a PDE solver needs travel with it and reach every reader of the experiment or PDE that uses it."""
    from tvbo.specify import datamodel

    fooof = {"name": "spectral-fit", "requirements": [{"name": "fooof", "version_spec": "==1.1.1"}]}
    experiment = tvbo.SimulationExperiment(id=1, functions={"aperiodic": {"name": "aperiodic", "environment": fooof}})
    pde = datamodel.PDE(solver=datamodel.PDESolver(environment={"name": "fem", "requirements": [{"name": "scikit-fem"}]}))
    assert _packages(experiment) == ["fooof"]
    assert _packages(pde) == ["scikit-fem"]


def test_a_provenance_record_is_not_a_declaration():
    """A record lists the packages a run loaded, not the ones its code needs."""
    from tvbo.specify import datamodel

    network = tvbo.Network(provenance=datamodel.Provenance(environment={"name": "ran", "requirements": [{"name": "nibabel"}]}))
    assert _packages(network) == []


def test_an_analysis_run_in_an_interpreter_of_its_own_asks_this_one_for_none_of_its_packages():
    """An environment that names its own interpreter holds the packages it lists, so neither the kit nor the up-front check asks this interpreter for them."""
    from tvbo.run.requirements import unmet_requirements

    interpreter = {
        "name": "r-env",
        "environment_type": "conda",
        "dataLocation": "/opt/r-env",
        "requirements": [{"name": "tvbo-test-absent-package"}],
    }
    study = tvbo.SimulationStudy(key="Needs", analyses=[{"name": "fit", "environment": interpreter}])
    assert _packages(study) == []
    assert unmet_requirements(study) == []


def test_a_function_built_from_a_callable_declares_its_package_and_reimports_it_from_its_source():
    from scipy.signal import welch

    from tvbo.specify import datamodel

    assert [r.name for r in datamodel.Function.from_python(welch).environment.requirements] == ["scipy"]
    double = datamodel.Function(
        name="double",
        source_code="def double(x):\n    return numpy.asarray(x) * 2",
        environment={"name": "double", "requirements": [{"name": "numpy"}]},
    )
    assert double.resolved_callable([1, 2]).tolist() == [2, 4]


@pytest.mark.parametrize(
    ("declared", "unmet"),
    [
        ({"name": "numpy"}, []),
        ({"name": "numpy", "version_spec": ">=1"}, []),
        ({"name": "numpy", "version_spec": "<1"}, [("numpy<1", f"{version('numpy')} installed")]),
        ({"name": "tvbo-test-absent-package"}, [("tvbo-test-absent-package", "not installed")]),
        ({"name": "tvbo-test-absent-package", "role": "optional"}, []),
        ({"name": "tvbo-test-absent-package", "role": "dev"}, []),
        ({"name": "numpy", "version_spec": "latest"}, [("numpylatest", "`latest` is not a version specifier")]),
        ({"name": "BifurcationKit", "ecosystem": "julia_registry"}, []),
    ],
    ids=["installed", "version-met", "version-excluded", "absent", "optional", "dev-role", "not-a-specifier", "not-pip"],
)
def test_a_declared_pip_package_is_unmet_when_absent_or_at_an_excluded_version(declared: dict, unmet: list):
    from tvbo.run.requirements import unmet_requirements

    study = tvbo.SimulationStudy(key="Needs", environment={"name": "needs", "requirements": [declared]})
    assert unmet_requirements(study) == unmet


def test_an_experiment_workflow_block_replaces_the_declared_packages_for_its_run():
    """A kit installs the requirements an experiment's ``workflow`` block sets in place of the declared ones, so the check asks for those."""
    from tvbo.run.requirements import unmet_requirements

    study = tvbo.SimulationStudy(
        key="Needs",
        environment={"name": "needs", "requirements": [{"name": "tvbo-test-absent-package"}]},
        experiments=[{"id": 1, "workflow": {"requirements": [{"name": "numpy"}]}}],
    )
    assert unmet_requirements(study) == []


def test_the_requirements_an_analysis_workflow_block_sets_are_asked_for_as_the_kit_installs_them():
    """A kit installs the requirements an analysis's ``workflow`` block sets beside the experiments', so the check asks for those too."""
    from tvbo.run.requirements import unmet_requirements

    study = tvbo.SimulationStudy(
        key="Needs",
        experiments=[{"id": 1}],
        analyses=[{"name": "fit", "workflow": {"requirements": [{"name": "tvbo-test-absent-package"}]}}],
    )
    assert unmet_requirements(study) == [("tvbo-test-absent-package", "not installed")]


@pytest.mark.parametrize(
    ("written", "role"),
    [
        ({"optional": True}, "optional"),
        ({"optional": False}, "runtime"),
        ({"optional": "false"}, "runtime"),
        ({"optional": True, "role": "dev"}, "dev"),
    ],
    ids=["optional", "not-optional", "not-optional-as-text", "dev-keeps-its-role"],
)
def test_the_optional_flag_an_older_tvbo_wrote_reads_as_the_role(written: dict, role: str):
    """Every run sidecar an older tvbo wrote carries ``optional`` on each requirement, so the flag still loads, as the role that says the same."""
    from tvbo.specify.datamodel.pydantic import SoftwareRequirement

    requirement = SoftwareRequirement(name="fooof", **written)
    assert requirement.role == role
    assert "optional" not in requirement.model_dump(exclude_none=True)


def _needs(key: str, package: str) -> dict:
    return {"key": key, "environment": {"name": key, "requirements": [{"name": package}]}}


def test_a_tree_run_asks_before_its_first_study_for_the_packages_of_every_study_it_runs(monkeypatch, tmp_path: Path):
    """A sub-study ``--skip`` drops runs nothing, so its packages are not asked for; those of every study the tree runs are, before the first one starts."""
    from tvbo.run.study.errors import StudyRunError
    from tvbo.run.study.run import run_tree

    ran = []
    monkeypatch.setattr("tvbo.run.study.run.run_study", lambda study, *_, **__: ran.append(study.key) or True)
    paper = tvbo.SimulationStudy(
        key="Paper", studies=[_needs("Pang2023", "tvbo-test-absent-package"), _needs("Kept", "numpy")]
    )
    spec = str(tmp_path / "Paper.yaml")
    with pytest.raises(StudyRunError, match="tvbo-test-absent-package"):
        run_tree(paper, spec)
    assert ran == []
    run_tree(paper, spec, skip=("Pang2023",))
    assert ran == ["Kept", "Paper"]


def _needing_absent_package():
    """An experiment that declares a package no interpreter has."""
    return tvbo.SimulationExperiment(environment={"name": "needs", "requirements": [{"name": "tvbo-test-absent-package"}]})


def test_an_experiment_run_directly_asks_for_its_packages():
    """`SimulationExperiment.run()` called on its own refuses an experiment whose declared package is missing before it builds anything, as `tvbo run` does."""
    from tvbo.run.study.errors import StudyRunError

    with pytest.raises(StudyRunError, match="tvbo-test-absent-package"):
        _needing_absent_package().run()


def test_an_experiment_run_inside_a_checked_run_asks_for_nothing_again(monkeypatch):
    """A study checks the packages its run needs up front, and its ``workflow`` may replace those an experiment declares, so an experiment the study runs does not ask for its own again."""
    from tvbo.run.requirements import declared_checked

    experiment = _needing_absent_package()
    ran = SimpleNamespace(source=None)
    monkeypatch.setattr("tvbo.run.experiment.run", lambda *a, **k: ran)
    monkeypatch.setattr("tvbo.generate.backends.base.require_observations", lambda *a: None)
    with declared_checked():
        assert experiment.run() is ran


@pytest.fixture
def fourth_needs_absent(recipe: Path, monkeypatch) -> list:
    """The study with experiment 4 declaring a package no interpreter has, every other package one tvbo itself installs, and the experiments a run of it runs recorded in place of running them."""
    written = (
        STUDY.replace("{name: pandas}", "{name: tvbo-test-absent-package}")
        .replace('{name: lapy, version_spec: ">=1.6"}', "{name: numpy}")
        .replace('{name: nibabel, version_spec: ">=5"}', "{name: scipy}")
    )
    recipe.write_text(written, encoding="utf-8")
    ran = []
    monkeypatch.setattr("tvbo.run.study.run.run_experiment", lambda experiment, *_, **__: ran.append(experiment.id))
    return ran


def test_a_run_asks_only_for_the_packages_of_the_experiments_it_runs(recipe: Path, fourth_needs_absent: list):
    """``--experiment 3`` does not run experiment 4, so the package only experiment 4 declares is not asked for; selecting experiment 4 asks for it before anything runs."""
    from tvbo.run.study.errors import StudyRunError
    from tvbo.run.study.run import run_study

    study = tvbo.SimulationStudy.from_file(str(recipe))
    run_study(study, str(recipe), experiment="3")
    assert fourth_needs_absent == [3]
    with pytest.raises(StudyRunError, match="tvbo-test-absent-package"):
        run_study(study, str(recipe), experiment="4")
    assert fourth_needs_absent == [3]


def test_a_run_of_named_analyses_asks_for_none_of_the_experiments_packages(
    recipe: Path, fourth_needs_absent: list, monkeypatch
):
    """``--analysis`` runs no experiment, so it asks for the packages of the analyses it runs and the study's own, not experiment 4's."""
    from tvbo.run.study.analyses import run_named_analyses

    produced = []
    monkeypatch.setattr(
        "tvbo.run.study.analyses.run_study_analyses",
        lambda study, analyses, *_, **__: produced.extend(a.name for a in analyses) or True,
    )
    run_named_analyses(tvbo.SimulationStudy.from_file(str(recipe)), str(recipe), "eigenmodes")
    assert produced == ["eigenmodes"]
    assert fourth_needs_absent == []


def test_a_study_run_from_python_refuses_before_it_runs(recipe: Path, fourth_needs_absent: list, tmp_path: Path):
    """``SimulationStudy.run()`` takes the path ``tvbo run`` takes, so it refuses as the CLI does, before any experiment runs."""
    from tvbo.run.study.errors import StudyRunError

    with pytest.raises(StudyRunError, match="tvbo-test-absent-package"):
        tvbo.SimulationStudy.from_file(str(recipe)).run(root=tmp_path / "out")
    assert fourth_needs_absent == []


def test_a_dry_run_of_a_tree_runs_nothing_and_asks_for_nothing(tmp_path: Path):
    """``--dry-run`` lists what a tree would run and runs none of it, so it asks for no package."""
    tree = tmp_path / "Paper.yaml"
    tree.write_text(
        "tvbo_class: tvbo:SimulationStudy\nkey: Paper\nstudies:\n"
        "  - {key: Pang2023, environment: {name: pang, requirements: [{name: tvbo-test-absent-package}]}}\n",
        encoding="utf-8",
    )
    result = CliRunner().invoke(app, ["run", str(tree), "--dry-run"])
    assert result.exit_code == 0, result.output


def test_a_local_function_rebuilt_from_its_record_is_read_from_its_source():
    """A function local to another is not reachable by the name it records, so it is rebuilt from its source code."""
    from tvbo.specify import datamodel

    def double(x):
        return x * 2

    assert datamodel.Function.from_python(double).resolved_callable(3) == 6


def test_tvbo_run_refuses_a_spec_whose_packages_are_missing_before_it_runs(recipe: Path, tmp_path: Path):
    """The analyses would fail on their first import after the experiments had run; the run refuses up front instead, naming each package and how to install it."""
    recipe.write_text(
        STUDY.replace("{name: pandas}", "{name: tvbo-test-absent-package}").replace(
            "{name: scipy}", "{name: numpy, version_spec: '<1'}"
        ),
        encoding="utf-8",
    )
    result = CliRunner().invoke(app, ["run", str(recipe), "-o", str(tmp_path / "out")])
    assert result.exit_code == 1, result.output
    message = " ".join(result.output.split())
    assert f"numpy<1 ({version('numpy')} installed)" in message
    assert "tvbo-test-absent-package (not installed)" in message
    assert "'numpy<1' tvbo-test-absent-package`" in message
    assert not (tmp_path / "out").exists()
