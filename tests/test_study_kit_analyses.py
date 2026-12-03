"""A study kit runs each analysis it can as a rule of its own, ordered by the ``used:`` edges, so nothing it reads is staged and every figure over it joins the default target.

The rule runs ``tvbo run spec/study.yaml --analysis <name>`` from the kit's frozen study, reading what the rules before it wrote. A transient analysis has no rule and is recomputed inside each rule that reads it, so no individual-level container reaches the shared results directory; an analysis that reads something only the authoring tree holds stays out of the kit, as before.
"""

from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from typer.testing import CliRunner

import tvbo.datamodel.pydantic as P
from tvbo.adapters import figure_workflow as fw
from tvbo.cli import app
from tvbo.cli.workflow import STUDY_SPEC, _render_template, _stage_reference_containers

pytestmark = pytest.mark.backend_jax

STUDY = """tvbo_class: tvbo:SimulationStudy
key: KitLines
title: Analyses as kit rules
experiments:
  - id: 1
    label: decay
    dynamics:
      name: Decay
      state_variables:
        x: {equation: {rhs: "-k * x"}}
      parameters:
        k: {value: 2.0}
    integration: {duration: 10.0, step_size: 0.1}
analyses:
  - name: mean
    callable: {module: stats, name: mean}
    arguments:
      x: {used: {experiment: 1, output: integration}}
  - name: doubled
    persist: false
    callable: {module: stats, name: twice}
    arguments:
      m: {used: {analysis: mean, output: m}}
  - name: report
    callable: {module: stats, name: twice}
    arguments:
      m: {used: {analysis: doubled, output: t}}
  - name: external
    callable: {module: stats, name: twice}
    arguments:
      m: {used: {iri: "elsewhere/ana-x_result.h5"}}
  - name: by_label
    callable: {module: stats, name: mean}
    arguments:
      x: {used: {experiment: decay, output: integration}}
"""

STATS = '''"""The callables of the kit study."""

import numpy as np


def mean(x):
    return {"m": np.asarray(x).mean(keepdims=True)}


def twice(m):
    return {"t": np.asarray(m) * 2}
'''


@pytest.fixture(scope="module")
def kit(tmp_path_factory) -> Path:
    """The Snakemake kit of the study, emitted once."""
    root = tmp_path_factory.mktemp("study")
    (root / "code").mkdir()
    (root / "code" / "stats.py").write_text(STATS, encoding="utf-8")
    (root / "KitLines.yaml").write_text(STUDY, encoding="utf-8")
    out = root / "kit"
    made = CliRunner().invoke(app, ["workflow", "snakemake", str(root / "KitLines.yaml"), "--backend", "jax", "-o", str(out)])
    assert made.exit_code == 0, made.output
    return out


def _rule(snakefile: str, name: str) -> str:
    """The text of rule *name* in *snakefile*, up to the next rule."""
    return re.search(rf"^rule {name}:\n(.*?)(?=^rule |\Z)", snakefile, re.S | re.M).group(1)


def test_each_persisted_analysis_the_kit_can_run_is_a_rule_and_a_target(kit):
    snakefile = (kit / "Snakefile").read_text()
    rules = re.findall(r"^rule (KitLines_ana_\w+):", snakefile, re.M)
    assert rules == ["KitLines_ana_mean", "KitLines_ana_by_label", "KitLines_ana_report"]
    head = _rule(snakefile, "all")
    assert 'f"{OUT_DIR}/ana-mean_result.h5"' in head
    assert 'f"{OUT_DIR}/ana-report_result.h5"' in head
    assert "ana-external" not in snakefile


def test_an_analysis_rule_waits_for_what_it_reads_through_a_transient_analysis(kit):
    """``report`` reads ``mean`` through the transient ``doubled``, which it recomputes, so it waits for ``mean``'s container and not for one ``doubled`` never writes."""
    snakefile = (kit / "Snakefile").read_text()
    mean, report = _rule(snakefile, "KitLines_ana_mean"), _rule(snakefile, "KitLines_ana_report")
    assert "rules.KitLines_exp_1.output" in mean
    assert 'f"{OUT_DIR}/ana-mean_result.h5",' in report
    assert "doubled" not in report
    assert "tvbo run spec/study.yaml --analysis=report --results-root derivatives/tvbo -o derivatives/tvbo" in report


def test_an_analysis_naming_its_experiment_by_label_waits_for_that_experiment(kit):
    assert "rules.KitLines_exp_1.output" in _rule((kit / "Snakefile").read_text(), "KitLines_ana_by_label")


def test_the_frozen_study_holds_the_declared_analyses_and_their_code(kit):
    frozen = yaml.safe_load((kit / STUDY_SPEC).read_text())
    assert [a["name"] for a in frozen["analyses"]] == ["mean", "doubled", "report", "external", "by_label"]
    assert "experiments" not in frozen
    assert (kit / "code" / "stats.py").is_file()


def test_an_experiment_waits_for_the_kit_analysis_it_reads():
    ep = {
        "key": "2",
        "rule_name": "exp_2",
        "spec_relpath": "spec/2/experiment.yaml",
        "inputs": [],
        "analyses": ["ana-mean_result.h5"],
        "backend": "jax",
        "out_dir": "derivatives/tvbo",
        "reference_root": "derivatives/tvbo",
        "result_stem": "exp-2_result",
        "axes": [],
    }
    smk = _render_template("snakemake/study.smk.mako", exp_plans=[ep], block={}, bundled_code=False)
    assert 'f"{OUT_DIR}/ana-mean_result.h5",' in _rule(smk, "exp_2")


def test_an_analysis_the_kit_runs_is_not_staged(tmp_path):
    """Its rule writes the container where the experiment reads it, so there is nothing to copy from the authoring tree."""
    reader = SimpleNamespace(id=2, network=None, referenced_analyses=lambda: ["mean"], _source_file=None)
    assert _stage_reference_containers(reader, tmp_path, made={"mean": "ana-mean_result.h5"}) == []


KIT_MEAN = {"mean": {"rule_name": "KitLines_ana_mean", "iri": "tvbo:ana/KitLines/mean", "output": "ana-mean_result.h5"}}


def _figure_over(**used) -> P.Figure:
    layer = P.Layer(used=P.DataRef(output="m", **used), encoding=P.Encoding(x="t", y="m"))
    return P.Figure(name="fig", layout="a", panels={"a": P.Panel(panel_key="a", kind="cartesian", layers=[layer])})


@pytest.mark.parametrize("used", [{"analysis": "mean"}, {"iri": "tvbo:ana/KitLines/mean"}], ids=["short", "iri"])
def test_a_figure_over_a_kit_analysis_binds_its_rule_and_joins_the_default_target(tmp_path, used):
    (context,) = fw.figure_contexts([_figure_over(**used)], base_dir=tmp_path, kit_analyses=KIT_MEAN)
    assert context["inputs"] == [{"value": "rules.KitLines_ana_mean.output", "raw": True}]
    assert context["kit_satisfiable"] is True


def test_an_analysis_of_another_study_with_the_same_name_is_not_the_kits(tmp_path):
    (context,) = fw.figure_contexts([_figure_over(iri="tvbo:ana/Other/mean")], base_dir=tmp_path, kit_analyses=KIT_MEAN)
    assert {"value": "rules.KitLines_ana_mean.output", "raw": True} not in context["inputs"]
    assert context["kit_satisfiable"] is False
