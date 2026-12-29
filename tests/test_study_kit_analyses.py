"""A study kit runs each analysis it can as a rule of its own, ordered by the ``used:`` edges, so nothing it reads is staged and every figure over it joins the default target.

The rule runs ``tvbo run spec/study.yaml --analysis <name>`` from the kit's frozen study, reading what the rules before it wrote. A transient analysis has no rule and is recomputed inside each rule that reads it, so no individual-level container reaches the shared results directory; a `table:` analysis has no rule either, since the kit converts it when it is built and carries its container; an analysis that reads something only the authoring tree holds stays out of the kit, as before.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import xarray as xr
import yaml
from typer.testing import CliRunner

import tvbo.specify.datamodel.pydantic as P
from tvbo import SimulationStudy
from tvbo.cli import app
from tvbo.run.analysis.container import container_path
from tvbo.run.study.options import results_root
from tvbo.run.workflow.kit import figures as fw
from tvbo.run.workflow.kit.files import stage_reference_containers
from tvbo.run.workflow.kit.launch import resolve_kit_dir
from tvbo.run.workflow.kit.names import STUDY_SPEC
from tvbo.run.workflow.kit.written import render_kit_template
from tvbo.run.workflow.outputs import KIT_FILES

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
      x: {used: {experiment: 1, output: integration__trajectory}}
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
      x: {used: {experiment: decay, output: integration__trajectory}}
"""

STATS = '''"""The callables of the kit study."""

import numpy as np


def mean(x):
    return {"m": np.asarray(x).mean(keepdims=True)}


def twice(m):
    return {"t": np.asarray(m) * 2}
'''


def _write_study(root: Path, key: str, study: str, stats: str) -> Path:
    """*study* saved as ``root/<key>.yaml`` beside its ``code/stats.py``; the recipe's path."""
    (root / "code").mkdir(parents=True)
    (root / "code" / "stats.py").write_text(stats, encoding="utf-8")
    (root / f"{key}.yaml").write_text(study, encoding="utf-8")
    return root / f"{key}.yaml"


def _emit(recipe: Path, out: Path, engine: str = "snakemake"):
    """The emission of the *engine* kit of the study *recipe* into *out*."""
    return CliRunner().invoke(app, ["workflow", engine, str(recipe), "--backend", "tvboptim", "-o", str(out)])


def _run_on_node(kit: Path, node: Path, monkeypatch, analysis: str, results: str = "derivatives/tvbo") -> Path:
    """*kit*, whose rules write to *results*, copied to *node*, a host that holds only the kit, and the rule of *analysis* run there as the kit runs it; the node's results directory."""
    shutil.copytree(kit, node)
    monkeypatch.chdir(node)
    monkeypatch.syspath_prepend(str(node / "code"))
    ran = CliRunner().invoke(app, ["run", "spec/study.yaml", "--analysis", analysis, "--results-root", results, "-o", results])
    assert ran.exit_code == 0, ran.output
    return node / results


def _emit_kit(root: Path, key: str, study: str, stats: str) -> Path:
    """The Snakemake kit of *study*, saved as ``<key>.yaml`` beside its ``code/stats.py``, emitted into ``root/kit``."""
    made = _emit(_write_study(root, key, study, stats), root / "kit")
    assert made.exit_code == 0, made.output
    return root / "kit"


@pytest.fixture(scope="module")
def kit(tmp_path_factory) -> Path:
    """The Snakemake kit of the study, emitted once."""
    return _emit_kit(tmp_path_factory.mktemp("study"), "KitLines", STUDY, STATS)


def _planned(kit: Path) -> set[str]:
    """The rules Snakemake would run in *kit*, by its own dry run, the default target aside."""
    command = [sys.executable, "-m", "snakemake", "--cores", "1", "--dry-run"]
    said = subprocess.run(command, cwd=kit, capture_output=True, text=True, timeout=120)
    assert said.returncode == 0, said.stderr
    return set(re.findall(r"^(\w+) +\d+$", said.stdout + said.stderr, re.M)) - {"all", "total"}


def _profile(kit: Path) -> dict:
    """The Snakemake profile *kit* ships."""
    return yaml.safe_load((kit / "profile" / "config.yaml").read_text())


def _rule(snakefile: str, name: str) -> str:
    """The text of rule *name* in *snakefile*, up to the next rule."""
    return re.search(rf"^rule {name}:\n(.*?)(?=^rule |\Z)", snakefile, re.S | re.M).group(1)


def test_each_persisted_analysis_the_kit_can_run_is_a_rule_and_a_target(kit):
    snakefile = (kit / "Snakefile").read_text()
    rules = re.findall(r"^rule (KitLines_ana_\w+):", snakefile, re.M)
    assert rules == ["KitLines_ana_mean", "KitLines_ana_report", "KitLines_ana_by_label"]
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
    assert "tvbo run spec/study.yaml --analysis=report --results-root derivatives/tvbo -o $(dirname {output})" in report


def test_an_analysis_naming_its_experiment_by_label_waits_for_that_experiment(kit):
    assert "rules.KitLines_exp_1.output" in _rule((kit / "Snakefile").read_text(), "KitLines_ana_by_label")


QUANTITY_READER = """  - name: scored
    callable: {module: stats, name: twice}
    arguments:
      m: {used: {quantity: q}}
targets:
  - id: T
    label: The number the kit's analysis reads
    claim: {statement: the number is read}
    quantities:
      - {name: q, published: {used: {experiment: 1, output: integration__trajectory}, provenance: released_array, locus: Source Data}}
"""
"""An analysis `scored` reading the quantity `q`, whose published side reads experiment 1, appended to the study's analyses."""


def test_an_analysis_reading_a_quantity_waits_for_what_its_published_side_reads(tmp_path):
    snakefile = (_emit_kit(tmp_path, "KitLines", STUDY + QUANTITY_READER, STATS) / "Snakefile").read_text()
    assert "rules.KitLines_exp_1.output" in _rule(snakefile, "KitLines_ana_scored")


def test_the_frozen_study_holds_the_targets_its_analyses_read_and_no_other(tmp_path):
    unread = "  - {id: U, claim: {statement: nothing reads it}, quantities: [{name: u, published: {value: 1.0, provenance: printed, locus: Methods}}]}\n"
    frozen = _emit_kit(tmp_path, "KitLines", STUDY + QUANTITY_READER + unread, STATS) / STUDY_SPEC
    assert [t.id for t in SimulationStudy.from_file(str(frozen)).targets] == ["T"]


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
        "backend": "tvboptim",
        "out_dir": "derivatives/tvbo",
        "reference_root": "derivatives/tvbo",
        "result_stem": "exp-2_result",
        "axes": [],
    }
    smk = render_kit_template("study.smk.mako", study_spec="spec/study.yaml", exp_plans=[ep], block={}, bundled_code=False)
    assert 'f"{OUT_DIR}/ana-mean_result.h5",' in _rule(smk, "exp_2")


def test_an_analysis_the_kit_runs_is_not_staged(tmp_path):
    """Its rule writes the container where the experiment reads it, so there is nothing to copy from the authoring tree."""
    reader = SimpleNamespace(id=2, network=None, referenced_analyses=lambda: ["mean"], _source_file=None)
    assert stage_reference_containers(reader, tmp_path, made={"mean": "ana-mean_result.h5"}) == []


KIT_MEAN = {
    "mean": {
        "rule_name": "KitLines_ana_mean",
        "iri": "tvbo:ana/KitLines/mean",
        "output": "ana-mean_result.h5",
        "axes": [],
        "gathers": False,
    }
}


def _figure_over(**used) -> P.Figure:
    layer = P.Layer(used=P.DataRef(output="m", **used), encoding=P.Encoding(x="t", y="m"))
    return P.Figure(name="fig", layout="a", panels={"a": P.Panel(panel_key="a", kind="cartesian", layers=[layer])})


@pytest.mark.parametrize("used", [{"analysis": "mean"}, {"iri": "tvbo:ana/KitLines/mean"}], ids=["short", "iri"])
def test_a_figure_over_a_kit_analysis_binds_its_rule_and_joins_the_default_target(tmp_path, used):
    (context,) = fw.figure_contexts([_figure_over(**used)], base_dir=tmp_path, kit_analyses=KIT_MEAN)
    assert context["inputs"] == [{"value": "rules.KitLines_ana_mean.output", "raw": True, "after": "KitLines_ana_mean"}]
    assert context["after"] == ["KitLines_ana_mean"]
    assert context["kit_satisfiable"] is True


def test_a_figure_renders_in_the_image_its_study_names_as_resolved_for_every_rule(tmp_path):
    """A symbolic or transport-less image is resolved for a figure's rule as for the experiments', so ``container: tvbo`` pulls tvbo's own image rather than a local file named ``tvbo``."""
    from tvbo.run.workflow.containers import resolve_container_ref

    (context,) = fw.figure_contexts(
        [_figure_over(analysis="mean")], base_dir=tmp_path, workflow={"container": "tvbo"}, kit_analyses=KIT_MEAN
    )
    assert context["container"] == resolve_container_ref("tvbo") and context["container"].startswith("docker://")


def test_a_figure_over_a_staged_conversion_names_its_file_and_joins_the_default_target(tmp_path):
    """A conversion the kit stages has no rule, so the figure waits for the staged file under the kit's results directory."""
    staged = {"grid": {"rule_name": None, "iri": "tvbo:ana/KitLines/grid", "output": "ana-grid_result.h5"}}
    (context,) = fw.figure_contexts([_figure_over(analysis="grid")], base_dir=tmp_path, kit_analyses=staged)
    assert context["inputs"] == [{"value": 'f"{OUT_DIR}/ana-grid_result.h5"', "raw": True, "after": None}]
    assert context["after"] == []
    assert context["kit_satisfiable"] is True


def test_a_figure_reads_the_analyses_its_bindings_name_in_this_study():
    """The short form and the IRI of this study name the analysis; an analysis of another study with the same name is not it."""
    figures = [_figure_over(analysis="grid"), _figure_over(iri="tvbo:ana/Other/other")]
    staged = {
        name: {"rule_name": None, "iri": f"tvbo:ana/KitLines/{name}", "output": f"ana-{name}_result.h5"}
        for name in ("grid", "other", "unread")
    }
    assert fw.analyses_read(figures, staged) == {"grid"}


def test_an_analysis_of_another_study_with_the_same_name_is_not_the_kits(tmp_path):
    (context,) = fw.figure_contexts([_figure_over(iri="tvbo:ana/Other/mean")], base_dir=tmp_path, kit_analyses=KIT_MEAN)
    assert {"value": "rules.KitLines_ana_mean.output", "raw": True, "after": "KitLines_ana_mean"} not in context["inputs"]
    assert context["kit_satisfiable"] is False


FANNED_STUDY = """tvbo_class: tvbo:SimulationStudy
key: KitFan
title: Analyses over fanned producers
workflow:
  distribute: {workflow: [Decay.k]}
experiments:
  - id: 1
    dynamics:
      name: Decay
      state_variables:
        x: {equation: {rhs: "-k * x + c"}}
      parameters:
        k: {value: 2.0}
        c: {value: 0.0}
    integration: {duration: 10.0, step_size: 0.1}
    explorations:
      grid:
        space:
          - {parameter: Decay.k, explored_values: [1.0, 2.0]}
          - {parameter: Decay.c, explored_values: [0.0, 1.0]}
analyses:
  - name: mean
    callable: {module: stats, name: mean}
    arguments:
      x: {used: {experiment: 1, output: integration__trajectory}}
  - name: scaled
    callable: {module: stats, name: scale}
    arguments:
      m: {used: {analysis: mean, output: m}}
      factor: {value: 1.0}
    explorations:
      factors:
        space:
          - {parameter: arguments.factor, explored_values: [0.5, 2.0]}
  - name: report
    callable: {module: stats, name: twice}
    arguments:
      m: {used: {analysis: scaled, output: s}}
"""


SCALE = '\n\ndef scale(m, factor, offset=0.0):\n    return {"s": np.asarray(m) * factor + offset}\n'


@pytest.fixture(scope="module")
def fanned_snakefile(tmp_path_factory) -> str:
    """The Snakefile of a study whose experiment is fanned over one of its two axes and whose analysis sweeps an argument."""
    return (_emit_kit(tmp_path_factory.mktemp("fanned"), "KitFan", FANNED_STUDY, STATS + SCALE) / "Snakefile").read_text()


def test_an_analysis_of_a_fanned_experiment_waits_for_its_gathered_result(fanned_snakefile):
    """The experiment's cells are gathered into the one container a run of the whole sweep writes, so the analysis reads that container and never one cell."""
    assert "rule KitFan_exp_1_gather:" in fanned_snakefile
    mean = _rule(fanned_snakefile, "KitFan_ana_mean")
    assert "rules.KitFan_exp_1_gather.output" in mean
    assert "rules.KitFan_exp_1.output" not in mean


@pytest.mark.parametrize("engine", ["snakemake", "nextflow"])
def test_analyses_of_a_sweep_no_job_gathers_are_left_out_with_a_warning_naming_why(tmp_path, engine):
    """The reader of the sweep and what reads that reader are named together, once, with the sweep that keeps them out."""
    every_axis = FANNED_STUDY.replace("{workflow: [Decay.k]}", "{by: workflow}")
    assert every_axis != FANNED_STUDY
    made = _emit(_write_study(tmp_path, "KitFan", every_axis, STATS + SCALE), tmp_path / "kit", engine)
    assert made.exit_code == 0, made.output
    warned = [line for line in made.output.splitlines() if "leaves out" in line]
    assert len(warned) == 1, made.output
    assert "'mean', 'report', 'scaled': experiment 1 runs Decay.k, Decay.c as separate jobs" in warned[0]


SECOND = (
    STUDY[STUDY.index("  - id: 1") : STUDY.index("analyses:")]
    .replace("id: 1", "id: 2")
    .replace("label: decay", "label: again")
)
"""The study's experiment once more, under another id and label."""


def test_a_kit_whose_experiments_write_apart_says_it_leaves_out_every_analysis(tmp_path):
    apart = STUDY.replace("analyses:\n", SECOND + "analyses:\n", 1) + "workflow: {out_dir: 'runs/{experiment}'}\n"
    made = _emit(_write_study(tmp_path, "KitLines", apart, STATS), tmp_path / "kit")
    assert "leaves out every analysis" in made.output, made.output


def test_an_analysis_reading_outside_its_study_is_left_out_with_a_warning(tmp_path):
    made = _emit(_write_study(tmp_path, "KitLines", STUDY, STATS), tmp_path / "kit")
    assert "leaves out 'external': analysis 'external' reads" in made.output


def test_an_analysis_sweep_is_one_rule_writing_one_container_its_readers_wait_for(fanned_snakefile):
    """An analysis sweeps its arguments inside its one rule, into one container keyed by value, so a reader of it waits for that container alone."""
    assert re.findall(r"^rule (KitFan_ana_scaled\w*):", fanned_snakefile, re.M) == ["KitFan_ana_scaled"]
    scaled, report = _rule(fanned_snakefile, "KitFan_ana_scaled"), _rule(fanned_snakefile, "KitFan_ana_report")
    assert "{wildcards" not in scaled
    assert 'f"{OUT_DIR}/ana-scaled_result.h5",' in report


RESOURCED_STUDY = """tvbo_class: tvbo:SimulationStudy
key: KitTiers
title: Analysis rules under the study's workflow block
workflow:
  slurm: {partition: cpu, mem: 4G}
experiments:
  - id: 1
    dynamics:
      name: Decay
      state_variables:
        x: {equation: {rhs: "-k * x"}}
      parameters:
        k: {value: 2.0}
    integration: {duration: 10.0, step_size: 0.1}
    workflow:
      slurm: {partition: gpu, gres: "gpu:1"}
analyses:
  - name: mean
    callable: {module: stats, name: mean}
    arguments:
      x: {used: {experiment: 1, output: integration__trajectory}}
  - name: scaled
    callable: {module: stats, name: scale}
    arguments:
      m: {used: {analysis: mean, output: m}}
      factor: {value: 1.0}
      offset: {value: 0.0}
    explorations:
      grid:
        space:
          - {parameter: arguments.factor, explored_values: [0.5, 2.0]}
          - {parameter: arguments.offset, explored_values: [0.0, 1.0, 3.0]}
    workflow:
      distribute: {workflow: [arguments.factor]}
      slurm: {mem: 16G, gres: "gpu:1"}
  - name: report
    callable: {module: stats, name: twice}
    arguments:
      m: {used: {analysis: scaled, output: s}}
"""


@pytest.fixture(scope="module")
def tiered_snakefile(tmp_path_factory) -> str:
    """The Snakefile of a study whose experiment asks for a GPU partition and whose analysis fans one axis of its sweep with resources of its own."""
    return (_emit_kit(tmp_path_factory.mktemp("tiers"), "KitTiers", RESOURCED_STUDY, STATS + SCALE) / "Snakefile").read_text()


def test_an_analysis_fanning_an_axis_runs_a_rule_per_cell_and_a_gather_its_readers_wait_for(tiered_snakefile):
    """Each cell rule pins the fanned axis and sweeps the rest into its own directory; the gather writes the one container a run of the whole sweep writes, which the default target and every reader name."""
    assert "KITTIERS_ANA_SCALED_FACTOR = [0.5, 2.0]" in tiered_snakefile
    cell, gather = _rule(tiered_snakefile, "KitTiers_ana_scaled"), _rule(tiered_snakefile, "KitTiers_ana_scaled_gather")
    assert 'f"{OUT_DIR}/ana-scaled_cells/factor={{factor}}/ana-scaled_result.h5"' in cell
    assert (
        "--analysis=scaled --pin=arguments.factor={wildcards.factor} --results-root derivatives/tvbo -o $(dirname {output})"
        in cell
    )
    assert "arguments.offset" not in cell
    assert (
        'expand(f"{OUT_DIR}/ana-scaled_cells/factor={{factor}}/ana-scaled_result.h5", factor=KITTIERS_ANA_SCALED_FACTOR)'
        in gather
    )
    assert 'f"{OUT_DIR}/ana-scaled_result.h5"' in gather
    assert "--analysis=scaled --parts-from {_parts:q}" in gather
    assert 'f"{OUT_DIR}/ana-scaled_result.h5",' in _rule(tiered_snakefile, "KitTiers_ana_report")
    assert 'f"{OUT_DIR}/ana-scaled_result.h5",' in _rule(tiered_snakefile, "all")


def test_an_analysis_rule_takes_the_study_block_and_holds_no_gpu_it_does_not_ask_for(tiered_snakefile):
    """The experiment's own GPU partition is that experiment's, not the study's: an analysis rule inherits the study's block, as an experiment does."""
    mean = _rule(tiered_snakefile, "KitTiers_ana_mean")
    assert 'slurm_partition="cpu"' in mean
    assert "mem_mb=4096" in mean
    assert "gres" not in mean
    assert 'slurm_partition="gpu"' in _rule(tiered_snakefile, "KitTiers_exp_1")


def test_an_analysis_workflow_block_sets_the_resources_of_its_rules(tiered_snakefile):
    """What an analysis's own block declares refines the study's for its cell rules; its gather computes nothing, so it holds no GPU, leaves the GPU rule's partition and sizes its memory by the cells on disk, as an experiment's gather does."""
    cell, gather = _rule(tiered_snakefile, "KitTiers_ana_scaled"), _rule(tiered_snakefile, "KitTiers_ana_scaled_gather")
    assert "mem_mb=16384" in cell and 'gres="gpu:1"' in cell and 'slurm_partition="cpu"' in cell
    assert "gres" not in gather and 'slurm_partition=""' in gather
    assert "mem_mb=lambda wildcards, input, attempt: max(0, 2048 + 12 * int(input.size_mb)) * attempt" in gather


def test_an_analysis_workflow_block_adds_its_requirements_to_the_kit_environment(tmp_path):
    """A kit runs every rule in one environment, so the requirements an analysis's own block sets are installed beside the experiments'."""
    study = RESOURCED_STUDY.replace(
        '      slurm: {mem: 16G, gres: "gpu:1"}\n',
        '      slurm: {mem: 16G, gres: "gpu:1"}\n      requirements:\n        - {name: lapy, version_spec: ">=1.6"}\n',
    )
    kit = _emit_kit(tmp_path, "KitTiers", study, STATS + SCALE)
    assert "lapy>=1.6" in (kit / "requirements.txt").read_text()


def test_the_study_distribute_fans_no_analysis(tmp_path):
    """The study's ``distribute`` places its experiments; an analysis that declares no fan of its own keeps its whole sweep in one rule, so a study fanning every experiment axis does not split its analyses into cell rules."""
    study = RESOURCED_STUDY.replace(
        "  slurm: {partition: cpu, mem: 4G}\n", "  slurm: {partition: cpu, mem: 4G}\n  distribute: {by: workflow}\n", 1
    ).replace("      distribute: {workflow: [arguments.factor]}\n", "")
    snakefile = (_emit_kit(tmp_path, "KitTiers", study, STATS + SCALE) / "Snakefile").read_text()
    assert "KitTiers_ana_scaled_gather" not in snakefile
    assert "--pin=arguments" not in _rule(snakefile, "KitTiers_ana_scaled")


CURATED_FAN = """  - name: curated
    arguments:
      x: {used: {analysis: mean, output: m}}
    explorations:
      grid:
        space:
          - {parameter: iri, explored_values: ["tvbo:Mean", "tvbo:Median"]}
    workflow:
      distribute: {workflow: [iri]}
"""


@pytest.mark.parametrize(
    ("study", "refusal"),
    [
        (
            RESOURCED_STUDY.replace("workflow: [arguments.factor]", "workflow: [gain]"),
            "fans gain through distribute.workflow, which its sweep does not hold",
        ),
        (RESOURCED_STUDY + CURATED_FAN, "invokes a curated function in each cell"),
        (
            RESOURCED_STUDY.replace("grid:\n        space:", "grid:\n        mode: zip\n        space:").replace(
                "[0.0, 1.0, 3.0]", "[0.0, 1.0]"
            ),
            "pairs its values with the other axes of a zip",
        ),
    ],
    ids=["unknown", "curated", "zip"],
)
def test_an_analysis_fan_no_pin_can_hold_is_refused(tmp_path, study, refusal):
    """A name in an analysis's own `distribute.workflow` that neither names nor parameterises an axis of its sweep would leave the whole sweep in one rule without a word. A cell rule holds its point with `--pin`, which sets one argument; the function a curated axis invokes is no argument, and a zip's values are paired, so neither axis is fanned on its own."""
    made = _emit(_write_study(tmp_path, "KitTiers", study, STATS + SCALE), tmp_path / "kit")
    assert made.exit_code != 0
    assert refusal in made.output


def test_an_analysis_fans_an_axis_named_by_its_name(tmp_path):
    """An analysis's `distribute.workflow` names an axis by its name or by its parameter, as an experiment's does."""
    study = RESOURCED_STUDY.replace("workflow: [arguments.factor]", "workflow: [factor]")
    snakefile = (_emit_kit(tmp_path, "KitTiers", study, STATS + SCALE) / "Snakefile").read_text()
    assert "--pin=arguments.factor={wildcards.factor}" in _rule(snakefile, "KitTiers_ana_scaled")


def test_an_analysis_under_a_gpu_study_block_runs_on_the_host(tmp_path):
    """The study's GPU allocation is the experiments'; an analysis that asks for no GPU holds neither its `gres`, the GPU partition nor the options declared with them, and takes the cluster's default partition over the profile's."""
    study = RESOURCED_STUDY.replace(
        "slurm: {partition: cpu, mem: 4G}",
        'slurm: {partition: gpu, gres: "gpu:1", mem: 4G}\n  snakemake: {options: [{name: constraint, value: a100}]}',
    )
    snakefile = (_emit_kit(tmp_path, "KitTiers", study, STATS + SCALE) / "Snakefile").read_text()
    mean = _rule(snakefile, "KitTiers_ana_mean")
    assert "gres" not in mean and 'slurm_partition=""' in mean and "mem_mb=4096" in mean
    assert 'constraint="a100"' in _rule(snakefile, "KitTiers_exp_1") and "constraint" not in mean


def test_an_analysis_stays_off_the_gpu_partition_the_kit_profile_defaults_to(tmp_path):
    """Where only an experiment asks for a GPU, the kit profile's default partition is its GPU one; an analysis that names no partition would land there, so it takes the cluster's default and keeps the study's options."""
    study = RESOURCED_STUDY.replace(
        "  slurm: {partition: cpu, mem: 4G}\n", "  slurm: {mem: 4G}\n  snakemake: {options: [{name: qos, value: long}]}\n", 1
    )
    kit = _emit_kit(tmp_path, "KitTiers", study, STATS + SCALE)
    mean = _rule((kit / "Snakefile").read_text(), "KitTiers_ana_mean")
    assert 'slurm_partition=""' in mean and "gres" not in mean
    assert 'qos="long"' in mean


def test_an_analysis_running_in_its_own_venv_is_not_shadowed_by_the_kit_requirements(tmp_path):
    """A venv is the environment it names, so the kit's requirements layer, a CPU ``jaxlib`` say, is not put ahead of it on ``PYTHONPATH``; an analysis without one still gets the layer."""
    study = RESOURCED_STUDY.replace(
        '      slurm: {mem: 16G, gres: "gpu:1"}\n',
        '      slurm: {mem: 16G, gres: "gpu:1", venv: /opt/gpu-venv}\n      requirements:\n        - {name: lapy, version_spec: ">=1.6"}\n',
    )
    snakefile = (_emit_kit(tmp_path, "KitTiers", study, STATS + SCALE) / "Snakefile").read_text()
    assert "/opt/gpu-venv" in _rule(snakefile, "KitTiers_ana_scaled")
    assert ".tvbo-extras-venv" not in _rule(snakefile, "KitTiers_ana_scaled")
    assert ".tvbo-extras-venv" in _rule(snakefile, "KitTiers_ana_mean")


def test_a_rule_keeps_the_profile_account_and_only_an_experiment_caps_its_batch_on_retry():
    """An empty account leaves the profile's; a GPU experiment keeps its host memory and caps the on-device batch it reads from ``TVBO_NVMAP_MAX``, while a GPU analysis, which reads no cap, raises its memory instead."""
    from tvbo.run.workflow.resources import rule_resources

    assert "slurm_account" not in rule_resources({"account": ""})
    gpu = {"gres": "gpu:1", "mem": "8G"}
    experiment, analysis = rule_resources(gpu, 2, caps_batch=True), rule_resources(gpu, 2)
    assert "nvmap_max" in experiment and experiment["mem_mb"] == 8192
    assert "nvmap_max" not in analysis and "attempt" in analysis["mem_mb"]


def test_a_gather_of_cells_holding_any_gres_runs_on_the_host():
    """The gather reads cells back and computes nothing, so it holds none of a ``gres`` rule's allocation, a GPU's or any other, beyond its time and account."""
    from tvbo.run.workflow.resources import gather_block

    block = {"gres": "tmpspace:100G", "partition": "big", "cpus_per_task": 8, "time": "01:00:00", "account": "lab"}
    assert gather_block({**block, "options": [{"name": "constraint", "value": "x"}]}) == {
        "time": "01:00:00",
        "account": "lab",
        "partition": "",
    }


def test_the_kit_builds_the_requirements_layer_a_rule_prepends_though_its_first_experiment_runs_in_a_venv(tmp_path):
    """The kit's first experiment runs in a venv of its own and needs no layer, but an analysis rule without one prepends the kit's requirements venv, so the kit builds it."""
    study = RESOURCED_STUDY.replace(
        '      slurm: {partition: gpu, gres: "gpu:1"}\n',
        '      slurm: {partition: gpu, gres: "gpu:1", venv: /opt/gpu-venv}\n',
        1,
    ).replace(
        '      slurm: {mem: 16G, gres: "gpu:1"}\n',
        '      slurm: {mem: 16G, gres: "gpu:1"}\n      requirements:\n        - {name: lapy, version_spec: ">=1.6"}\n',
    )
    kit = _emit_kit(tmp_path, "KitTiers", study, STATS + SCALE)
    assert ".tvbo-extras-venv" not in _rule((kit / "Snakefile").read_text(), "KitTiers_exp_1")
    assert ".tvbo-extras-venv" in _rule((kit / "Snakefile").read_text(), "KitTiers_ana_mean")
    assert (kit / "setup.sh").is_file()


@pytest.mark.parametrize(
    ("extra", "clash"),
    [
        (
            "  - name: scaled_gather\n    callable: {module: stats, name: twice}\n    arguments:\n      m: {used: {analysis: mean, output: m}}\n",
            "KitTiers_ana_scaled_gather",
        ),
        (
            "  - name: mean-x\n    callable: {module: stats, name: twice}\n    arguments:\n      m: {used: {analysis: mean, output: m}}\n  - name: mean_x\n    callable: {module: stats, name: twice}\n    arguments:\n      m: {used: {analysis: mean, output: m}}\n",
            "KitTiers_ana_mean_",
        ),
    ],
    ids=["gather", "spelling"],
)
def test_two_declarations_that_render_as_one_rule_are_refused(tmp_path, extra, clash):
    """A rule name keeps only letters and digits, and a fanned rule's gather appends `_gather`, so two declarations can meet in one Snakemake rule, which Snakemake refuses when the kit runs; the emission refuses it, naming the rule."""
    made = _emit(_write_study(tmp_path, "KitTiers", RESOURCED_STUDY + extra, STATS + SCALE), tmp_path / "kit")
    assert made.exit_code != 0
    assert clash in made.output and "rename one" in " ".join(made.output.split())


def _table_study(key: str, analyses: str) -> str:
    """A study *key* of one decay experiment, which none of its *analyses*, the items of its ``analyses:`` list, reads."""
    return f"""tvbo_class: tvbo:SimulationStudy
key: {key}
title: Tables a kit converts
experiments:
  - id: 1
    dynamics:
      name: Decay
      state_variables:
        x:
          equation:
            rhs: "-k * x"
      parameters:
        k:
          value: 2.0
    integration:
      duration: 10.0
      step_size: 0.1
analyses:
{analyses}"""


def _table_analysis(name: str, source: str, persist: bool = True) -> str:
    """The ``analyses:`` item of an analysis *name* that converts the table at *source* into its variable `loss`, persisted unless *persist* is false."""
    return f"""  - name: {name}
    persist: {str(persist).lower()}
    table:
      source: {source}
      variables:
        - name: loss
          column: loss
          dims: [G, w]
"""


GRID_CSV = "G,w,loss\n1,0.1,10\n1,0.2,20\n2,0.1,30\n2,0.2,40\n"
"""The table the `grid` analyses convert."""


def _table_reader(table: str) -> str:
    """The ``analyses:`` item of a persisted analysis `best` whose rule reads the `loss` of the table analysis *table*."""
    return f"""  - name: best
    callable: {{module: stats, name: twice}}
    arguments:
      m: {{used: {{analysis: {table}, output: loss}}}}
"""


def test_a_table_travels_as_the_container_its_conversion_writes(tmp_path):
    """The kit converts the table its rule `best` reads when it is built and carries the container under the name the analysis writes, with no rule converting it, so it carries no table and lists none to stage."""
    root = tmp_path / "study"
    (root / "sourcedata").mkdir(parents=True)
    (root / "sourcedata" / "grid.csv").write_text(GRID_CSV, encoding="utf-8")
    study = _table_study("KitTable", _table_analysis("grid", "sourcedata/grid.csv") + _table_reader("grid"))
    kit = _emit_kit(root, "KitTable", study, STATS)
    assert (kit / "derivatives" / "tvbo" / "ana-grid_result.h5").is_file()
    assert "KitTable_ana_grid" not in (kit / "Snakefile").read_text()
    assert not list(kit.rglob("*.csv"))
    assert not (kit / "external_inputs.tsv").exists()


def test_a_table_nothing_in_the_kit_reads_is_not_converted(tmp_path):
    """A persisted table no rule, experiment or figure of the kit reads, such as one only the report reads, is not converted, so the absence of its workbook does not stop the kit."""
    study = _table_study("KitUnread", _table_analysis("unread", "sourcedata/absent.xlsx"))
    kit = _emit_kit(tmp_path / "study", "KitUnread", study, STATS)
    assert not (kit / "derivatives" / "tvbo" / "ana-unread_result.h5").exists()


CLOSURE_STUDY = _table_study(
    "KitClosure",
    _table_analysis("grid", "sourcedata/grid.csv", persist=False)
    + _table_reader("grid")
    + _table_analysis("unread", "sourcedata/unread.csv", persist=False),
)
"""A rule `best` that reads the transient table analysis `grid`, and a transient table analysis `unread` that nothing reads, whose file is absent."""


def test_a_kit_converts_the_transient_table_a_rule_reads_and_no_other(tmp_path, monkeypatch):
    """The transient table `best` reads is converted when the kit is built and staged as a container, which `best` waits for and reads on a host that holds only the kit instead of recomputing it; `unread`, which nothing of the kit reads, is neither converted nor stops the kit by its file's absence."""
    root = tmp_path / "study"
    (root / "sourcedata").mkdir(parents=True)
    (root / "sourcedata" / "grid.csv").write_text(GRID_CSV, encoding="utf-8")
    kit = _emit_kit(root, "KitClosure", CLOSURE_STUDY, STATS)
    results = kit / "derivatives" / "tvbo"
    assert (results / "ana-grid_result.h5").is_file() and not (results / "ana-unread_result.h5").exists()
    assert 'f"{OUT_DIR}/ana-grid_result.h5",' in _rule((kit / "Snakefile").read_text(), "KitClosure_ana_best")
    assert not list(kit.rglob("*.csv"))
    assert (_run_on_node(kit, tmp_path / "node", monkeypatch, "best") / "ana-best_result.h5").is_file()


def test_a_study_of_analyses_alone_is_written_as_a_kit_that_runs(tmp_path, monkeypatch):
    """A study that declares no experiment gives a kit too: it states the study's name, stages the table its rule reads where that rule reads it, and runs on a host that holds only the kit."""
    root = tmp_path / "study"
    (root / "sourcedata").mkdir(parents=True)
    (root / "sourcedata" / "grid.csv").write_text(GRID_CSV, encoding="utf-8")
    analyses = _table_analysis("grid", "sourcedata/grid.csv") + _table_reader("grid")
    study = f"tvbo_class: tvbo:SimulationStudy\nkey: KitAlone\ntitle: Analyses alone\nanalyses:\n{analyses}"
    kit = _emit_kit(root, "KitAlone", study, STATS)
    snakefile = (kit / "Snakefile").read_text()
    results = re.search(r'^OUT_DIR = "(.+)"$', snakefile, re.M).group(1)
    assert (kit / "plan_study.txt").read_text() == "KitAlone\n"
    assert (kit / results / "ana-grid_result.h5").is_file()
    assert 'f"{OUT_DIR}/ana-grid_result.h5",' in _rule(snakefile, "KitAlone_ana_best")
    ran = _run_on_node(kit, tmp_path / "node", monkeypatch, "best", results)
    with xr.open_dataset(ran / "ana-best_result.h5", engine="h5netcdf") as best:
        assert best["observation__t"].values.tolist() == [[20.0, 40.0], [60.0, 80.0]]


ALONE_ON_A_CLUSTER = """tvbo_class: tvbo:SimulationStudy
key: KitAlone
title: Analyses alone, on a cluster
workflow:
  container: docker://example.org/image:1
  container_binds: [/data/shared]
  out_dir: out/{study}
  slurm: {partition: short, account: lab}
  requirements:
    - {name: lapy, version_spec: ">=1.6"}
analyses:
  - name: made
    callable: {module: stats, name: make}
  - name: report
    callable: {module: stats, name: twice}
    arguments:
      m: {used: {analysis: made, output: m}}
"""


MAKE = '\n\ndef make():\n    return {"m": np.arange(3.0)}\n'


def test_the_kit_of_a_study_of_analyses_alone_carries_the_settings_the_study_declares(tmp_path):
    """The container and its binds, the cluster identity, the requirements and the results directory come from the study's own workflow block where no experiment states them, and the README names the analyses the kit runs."""
    kit = _emit_kit(tmp_path, "KitAlone", ALONE_ON_A_CLUSTER, STATS + MAKE)
    profile = _profile(kit)
    assert profile["software-deployment-method"] == ["apptainer"]
    assert profile["apptainer-args"] == "--bind /data/shared"
    assert profile["default-resources"] == {"slurm_partition": "short", "slurm_account": "lab"}
    assert "lapy>=1.6" in (kit / "requirements.txt").read_text()
    assert yaml.safe_load((kit / "environment.yml").read_text())["name"] == "KitAlone"
    assert "singularity exec --bind /data/shared docker://example.org/image:1" in (kit / "setup.sh").read_text()
    snakefile = (kit / "Snakefile").read_text()
    assert 'OUT_DIR = "out/KitAlone"' in snakefile
    assert ".tvbo-extras-venv" in _rule(snakefile, "KitAlone_ana_made")
    readme = (kit / "README.md").read_text()
    assert readme.startswith("# KitAlone\n") and "`spec/study.yaml`" in readme
    assert "analyses      : 2 (`made`, `report`)" in readme and "backend" not in readme


def test_the_nextflow_kit_of_a_study_of_analyses_alone_carries_the_settings_the_study_declares(tmp_path):
    study = ALONE_ON_A_CLUSTER.replace("slurm: {partition: short, account: lab}", "nextflow: {executor: slurm, queue: short}")
    made = _emit(_write_study(tmp_path, "KitAlone", study, STATS + MAKE), tmp_path / "kit", "nextflow")
    assert made.exit_code == 0, made.output
    kit = tmp_path / "kit"
    pipeline, config = (kit / "main.nf").read_text(), (kit / "nextflow.config").read_text()
    assert "--results-root out/KitAlone" in pipeline and "derivatives/tvbo" not in pipeline
    assert "--bind /data/shared" in config and "example.org/image:1" in config and "short" in config
    assert "lapy>=1.6" in (kit / "requirements.txt").read_text()
    assert "analyses      : 2 (`made`, `report`)" in (kit / "README.md").read_text()


def test_a_gpu_one_analysis_alone_asks_for_reaches_the_image_it_runs_in(tmp_path):
    study = ALONE_ON_A_CLUSTER.replace("name: make}\n", 'name: make}\n    workflow:\n      slurm: {gres: "gpu:1"}\n')
    assert _profile(_emit_kit(tmp_path, "KitAlone", study, STATS))["apptainer-args"] == "--bind /data/shared --nv"


OWN_IMAGE = """tvbo_class: tvbo:SimulationStudy
key: KitAlone
title: One analysis in an image of its own
workflow:
  out_dir: "out/{study}/{experiment}"
  requirements: [{name: lapy}]
analyses:
  - name: made
    callable: {module: stats, name: mean}
    workflow: {container: "docker://example.org/own:1", container_binds: [/data/own]}
"""


def test_an_image_one_analysis_declares_brings_its_binds_and_its_requirements_venv(tmp_path):
    """The venv `setup.sh` builds is imported inside the analysis's image, so it is built there, under the binds the analysis declares, which the profile passes too."""
    kit = _emit_kit(tmp_path, "KitAlone", OWN_IMAGE, STATS)
    profile = _profile(kit)
    assert profile["software-deployment-method"] == ["apptainer"]
    assert profile["apptainer-args"] == "--bind /data/own"
    assert "singularity exec --bind /data/own docker://example.org/own:1 python -m venv" in (kit / "setup.sh").read_text()


@pytest.mark.parametrize(
    ("declared", "written"),
    [("out/{study}/{experiment}", "out/KitAlone"), ("{experiment}", "derivatives/tvbo")],
    ids=["nested", "only"],
)
def test_a_results_directory_named_for_an_experiment_leaves_it_out_where_there_is_none(tmp_path, declared, written):
    """Without an experiment, `{experiment}` names no folder, and the kit writes to the rest of the path or to the default."""
    kit = _emit_kit(tmp_path, "KitAlone", OWN_IMAGE.replace("out/{study}/{experiment}", declared), STATS)
    assert f'OUT_DIR = "{written}"' in (kit / "Snakefile").read_text()


def test_a_study_that_gives_a_kit_nothing_to_run_is_refused(tmp_path):
    """An analysis that reads another study's container has no rule, so with no experiment and no figure the kit would report success and run nothing; `--stdout` freezes no analysis and says so."""
    reader = "analyses:\n  - name: far\n    callable: {module: stats, name: twice}\n    arguments:\n      m: {used: {iri: elsewhere/ana-x_result.h5}}\n"
    recipe = _write_study(
        tmp_path, "KitAlone", f"tvbo_class: tvbo:SimulationStudy\nkey: KitAlone\ntitle: Far\n{reader}", STATS
    )
    refused = _emit(recipe, tmp_path / "kit")
    assert refused.exit_code != 0 and not (tmp_path / "kit" / "Snakefile").exists()
    recipe.write_text(OWN_IMAGE, encoding="utf-8")
    assert CliRunner().invoke(app, ["workflow", "snakemake", str(recipe), "--stdout"]).exit_code != 0


@pytest.mark.parametrize("engine", ["snakemake", "nextflow"])
def test_a_figure_the_kit_cannot_feed_gives_it_nothing_to_run(tmp_path, engine):
    """A figure over an analysis the kit leaves out has no input there, and neither has one over an analysis `--stdout` freezes nowhere, so either kit would report success and run nothing."""
    figure = "figures:\n  - {name: f1, layout: a, panels: {a: {kind: cartesian, layers: [{used: {analysis: NAME, output: m}, encoding: {x: t, y: m}}]}}}\n"
    far = "analyses:\n  - name: far\n    callable: {module: stats, name: twice}\n    arguments:\n      m: {used: {iri: elsewhere/ana-x_result.h5}}\n"
    head = "tvbo_class: tvbo:SimulationStudy\nkey: KitAlone\ntitle: Far\n"
    recipe = _write_study(tmp_path, "KitAlone", head + far + figure.replace("NAME", "far"), STATS)
    refused = _emit(recipe, tmp_path / "kit", engine)
    assert refused.exit_code != 0 and "nothing to run" in refused.output, refused.output
    recipe.write_text(ALONE_ON_A_CLUSTER + figure.replace("NAME", "made"), encoding="utf-8")
    printed = CliRunner().invoke(app, ["workflow", engine, str(recipe), "--stdout"])
    assert printed.exit_code != 0 and "leave out --stdout" in " ".join(printed.output.lower().split()), printed.output


@pytest.mark.parametrize("engine", ["snakemake", "nextflow"])
def test_an_analysis_that_declares_a_gpu_reaches_the_image_it_runs_in(tmp_path, engine):
    study = ALONE_ON_A_CLUSTER.replace("name: make}\n", "name: make}\n    execution: {accelerator: gpu}\n")
    made = _emit(_write_study(tmp_path, "KitAlone", study, STATS + MAKE), tmp_path / "kit", engine)
    assert made.exit_code == 0, made.output
    flags = (tmp_path / "kit" / {"snakemake": "profile/config.yaml", "nextflow": "nextflow.config"}[engine]).read_text()
    assert "--nv" in flags


def test_a_figure_that_renders_in_a_venv_opts_out_of_the_study_image(tmp_path):
    rules = fw.emit_figure_rules(
        [_figure_over(analysis="mean")], base_dir=tmp_path, workflow={"container": "tvbo", "slurm": {"venv": "/opt/v"}}
    )
    assert "    container:\n        None\n" in rules and "source /opt/v/bin/activate" in rules


def test_the_kit_of_a_study_of_figures_alone_describes_what_it_holds(tmp_path):
    """Its README names no frozen analyses, and an image only a figure declares turns Apptainer on."""
    figure = "figures:\n  - name: f1\n    workflow_overrides: {container: example.org/fig:1}\n    panels: []\n"
    kit = _emit_kit(
        tmp_path, "KitAlone", f"tvbo_class: tvbo:SimulationStudy\nkey: KitAlone\ntitle: Figures alone\n{figure}", STATS
    )
    readme = (kit / "README.md").read_text()
    assert "spec/study.yaml" not in readme and "analyses" not in readme
    assert (kit / "figures" / "specs" / "f1.yaml").is_file()
    assert "'docker://example.org/fig:1'" in (kit / "rules" / "figures.smk").read_text()
    assert _profile(kit)["software-deployment-method"] == ["apptainer"]


def test_a_table_outside_the_study_folder_is_converted_like_any_other(tmp_path):
    """The kit carries the container, not the file, so where the file lies on this machine is no concern of the kit's."""
    root = tmp_path / "a" / "b" / "study"
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "grid.csv").write_text(GRID_CSV, encoding="utf-8")
    study = _table_study("KitTable", _table_analysis("grid", "../../grid.csv") + _table_reader("grid"))
    kit = _emit_kit(root, "KitTable", study, STATS)
    assert (kit / "derivatives" / "tvbo" / "ana-grid_result.h5").is_file()


LABELLED_STUDY = _table_study(
    "KitLabelled",
    """  - name: labeller
    callable: {module: stats, name: mean}
    arguments:
      x: {used: {experiment: 1, output: integration__trajectory}}
  - name: grid
    table:
      source: sourcedata/sheet.csv
      variables:
        - name: loss
          column: loss
          dims: [node]
          index: {node: {labels: {analysis: labeller, output: frequency}}}
"""
    + _table_reader("grid"),
)
"""A table `grid`, read by the rule `best`, whose axis takes its labels from `labeller`, an analysis the kit runs over its experiment."""


def test_a_table_whose_axis_a_result_of_the_kit_labels_is_refused(tmp_path):
    """`grid` takes its labels from `labeller`, so its conversion would wait for that rule on the node, which holds no table file, and converting it when the kit is built would read whatever `labeller` this machine holds; the kit stops, naming both."""
    root = tmp_path / "study"
    (root / "sourcedata").mkdir(parents=True)
    (root / "sourcedata" / "sheet.csv").write_text("loss\n3\n1\n2\n", encoding="utf-8")
    recipe = _write_study(root, "KitLabelled", LABELLED_STUDY, STATS)
    held = results_root(str(recipe), None)
    held.mkdir(parents=True)
    xr.Dataset({"observation__frequency": (("node",), [9.0, 8.0, 7.0])}, coords={"node": ["A", "B", "C"]}).to_netcdf(
        container_path("labeller", held), engine="h5netcdf"
    )
    made = _emit(recipe, root / "kit")
    assert made.exit_code != 0
    assert "'grid'" in made.output and "labeller" in made.output and "labels" in made.output


def test_a_study_without_experiments_makes_no_kit_for_slurm(tmp_path):
    """A Slurm kit is the array job of one experiment."""
    made = _emit(
        _write_study(tmp_path, "Empty", "tvbo_class: tvbo:SimulationStudy\nkey: Empty\ntitle: Nothing to run\n", STATS),
        tmp_path / "kit",
        "slurm",
    )
    assert made.exit_code != 0
    assert "has no experiments" in made.output


@pytest.mark.parametrize("engine", ["snakemake", "nextflow"])
def test_a_cap_of_no_tuning_iterations_reaches_the_rules(tmp_path, engine):
    """``--set max_iterations=0`` is a cap, not an unset one."""
    recipe = _write_study(tmp_path, "KitLines", STUDY, STATS)
    made = CliRunner().invoke(
        app, ["workflow", engine, str(recipe), "--backend", "jax", "--set", "max_iterations=0", "-o", str(tmp_path / "kit")]
    )
    assert made.exit_code == 0, made.output
    written = (tmp_path / "kit" / {"snakemake": "Snakefile", "nextflow": "main.nf"}[engine]).read_text()
    assert "--max-iterations 0" in written


def test_snakemake_runs_a_kit_again_once_a_file_the_kit_carries_changed(tmp_path: Path, monkeypatch):
    """The frozen spec names the study's module and not its content, so an edit of the module reaches the rules through the kit's file of what it carries: the experiment and the analyses run again once the module changed, however old the edited file is, and none does once the kit is emitted again unchanged, though macOS left a `.DS_Store` in it."""
    pytest.importorskip("snakemake")
    monkeypatch.delitem(sys.modules, "stats", raising=False)  # another study's, which the emission would carry instead
    kit = _emit_kit(tmp_path, "KitLines", STUDY, STATS)
    recipe, module = tmp_path / "KitLines.yaml", tmp_path / "code" / "stats.py"
    every = {"KitLines_exp_1", "KitLines_ana_mean", "KitLines_ana_report", "KitLines_ana_by_label"}
    assert _planned(kit) == {"kit_files", *every}

    results = kit / "derivatives" / "tvbo"
    (results / "1").mkdir(parents=True)
    written = set(re.findall(r'^        f"\{OUT_DIR\}/(\S+\.h5)",$', (kit / "Snakefile").read_text(), re.M))
    now = time.time()
    for made in (kit / KIT_FILES, *(results / name for name in written)):
        made.write_text("made")
        os.utime(made, (now, now))
    for folder in (kit / "code", next(kit.glob("spec/*/experiment.yaml")).parent):
        (folder / ".DS_Store").write_text("left by macOS")
    assert _emit(recipe, kit).exit_code == 0
    assert _planned(kit) == set()

    module.write_text(STATS.replace("* 2", "* 20"), encoding="utf-8")
    os.utime(module, (1, 1))
    assert _emit(recipe, kit).exit_code == 0
    assert _planned(kit) == {"kit_files", *every}


def test_a_carried_file_whose_name_holds_a_brace_leaves_the_kit_runnable(tmp_path: Path):
    """Snakemake reads a brace in an input's name as a wildcard and would refuse the whole Snakefile, so such a file is named in a warning and left out of the inputs."""
    pytest.importorskip("snakemake")
    kit = _emit_kit(tmp_path, "KitLines", STUDY, STATS)
    (kit / "constants").mkdir(exist_ok=True)
    (kit / "constants" / "w{1}.txt").write_text("1")
    made = _emit(tmp_path / "KitLines.yaml", kit)
    assert made.exit_code == 0 and "constants/w{1}.txt" in made.output
    assert "kit_files" in _planned(kit)


def test_an_archive_extracted_over_a_kit_makes_only_its_changed_files_newer(tmp_path: Path):
    """An archive holds every file with the time of its emission, by which Snakemake would rerun a kit whose files are unchanged and miss a change emitted before the last results: over a kit already there, an unchanged file keeps its time and a changed one gets the current one."""
    kit = _emit_kit(tmp_path, "KitLines", STUDY, STATS)
    kept, changed = kit / "derivatives" / "tvbo" / "ana-staged_result.h5", kit / "code" / "stats.py"
    kept.parent.mkdir(parents=True)
    kept.write_text("staged")
    changed.write_text(STATS.replace("* 2", "* 20"), encoding="utf-8")
    for f in (kept, changed):
        os.utime(f, (1000, 1000))
    archive = Path(shutil.make_archive(str(tmp_path / "sent"), "gztar", root_dir=kit.parent, base_dir=kit.name))
    changed.write_text(STATS, encoding="utf-8")
    for f in (kept, changed):
        os.utime(f, (2000, 2000))
    started = time.time()
    assert resolve_kit_dir(archive, force=True, dest_override=kit.parent) == kit
    assert kept.stat().st_mtime == 2000
    assert "* 20" in changed.read_text() and changed.stat().st_mtime >= started - 1


def test_a_kit_that_carries_no_file_has_no_rule_for_them(tmp_path: Path):
    """A study without a module, a dataset or an array of its own has nothing beside its frozen specs that a change of could make a result stale."""
    kit = _emit_kit(tmp_path, "KitBare", STUDY.partition("analyses:")[0].replace("KitLines", "KitBare"), STATS)
    assert "kit_files" not in (kit / "Snakefile").read_text()
