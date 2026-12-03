"""A study, its analyses and its experiments each declare the packages their code needs in one ``environment`` slot, and every reader takes the union of all three."""

from __future__ import annotations

from pathlib import Path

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
    ],
    ids=["julia-package-not-pip", "version-pins-exactly", "version-spec-wins", "homepage-not-installed", "source-installed"],
)
def test_the_kit_installs_with_pip_what_pip_installs_as_declared(declared: dict, pip: list):
    """Only a ``pypi`` package is a pip line, the deprecated ``version`` pins it exactly, and the deprecated ``url``, a homepage, is not installed from."""
    from tvbo.datamodel.pydantic import SoftwareRequirement
    from tvbo.run.workflow import WorkflowPlan, _normalised

    plan = WorkflowPlan.__new__(WorkflowPlan)
    plan.requirements = _normalised([SoftwareRequirement(**declared)])
    assert plan.pip_specs == pip


def test_a_run_records_every_declared_package(recipe: Path):
    """Provenance compares what the study declared against what ran, so the analyses' packages are among those it looks up."""
    from tvbo.run.study import provenance_ctx

    study = tvbo.SimulationStudy.from_file(str(recipe))
    assert set(provenance_ctx(str(recipe), study)["declared"]) == {"nibabel", "lapy", "scipy", "pandas"}
