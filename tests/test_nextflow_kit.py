"""A Nextflow kit runs the study the Snakemake kit runs, process for rule, and Nextflow can read what it holds.

Each experiment, the gather of its cells, each analysis the kit runs, the gather of an analysis's cells and each figure whose inputs the kit produces is a process. Its tasks run from the kit's root the command the Snakemake rule runs, one task per cell with one flag per fanned axis (``--pin`` for an exploration axis, ``--subject`` for the dataset fan-out), and write into the kit's results tree at the path the Snakemake kit writes (``tvbo.run.workflow.outputs.cell_out_relpath``). A task leaves a ``done`` marker, and a process waits for the markers of every task of the processes whose results it reads. Configuration (images, runtime, executor, process directives) is in ``nextflow.config`` beside the pipeline, the only place Nextflow reads it from.

The emitted text is pinned here on every run. The last test runs a kit through Nextflow itself and is skipped where the launcher is not installed.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest
import typer
from typer.testing import CliRunner

from tvbo.cli import app
from tvbo.run.workflow.kit.processes import processes

from . import test_study_kit_analyses as kit_study

runner = CliRunner()

RECIPE = """
id: 200
dynamics:
  name: Kuramoto
  label: Kuramoto
  parameters:
    omega: {name: omega, value: 0.0628, unit: rad_per_ms}
    shift: {name: shift, value: 0.0}
  coupling_inputs:
    c: {name: c, description: "coupling"}
  state_variables:
    theta:
      name: theta
      unit: rad
      equation: {lhs: "Derivative(theta, t)", rhs: "omega + shift + c"}
      variable_of_interest: true
      coupling_variable: true
  output: [theta]
  number_of_modes: 1
network:
  number_of_nodes: 2
  nodes: [{id: 0, label: r0}, {id: 1, label: r1}]
  edges: [{source: 0, target: 1, weight: 0.5}, {source: 1, target: 0, weight: 0.5}]
integration: {method: RungeKutta4thOrder, duration: 10.0, step_size: 1.0, transient_time: 0.0}
explorations:
  sweep:
    name: sweep
    mode: product
    space:
      - {parameter: Kuramoto.omega, explored_values: [0.05, 0.06, 0.07]}
      - {parameter: Kuramoto.shift, explored_values: [0.0, 0.01]}
"""
FAN = "workflow:\n  distribute:\n    workflow: [%s]\n"
STEM = "exp-200_model-Kuramoto_result"
RUN = "recipe_exp_200"


def _kit(tmp_path: Path, fanned: str = "", *extra: str) -> Path:
    tmp_path.mkdir(exist_ok=True)
    recipe = tmp_path / "recipe.yaml"
    recipe.write_text(RECIPE + (FAN % fanned if fanned else ""))
    out = tmp_path / "kit"
    r = runner.invoke(app, ["workflow", "nextflow", str(recipe), "--backend", "tvboptim", "-o", str(out), *extra])
    assert r.exit_code == 0, r.output
    return out


def _process(pipeline: str, name: str) -> str:
    """The definition of process *name* in *pipeline*."""
    start = pipeline.index(f"process {name} {{")
    return pipeline[start : pipeline.index("\n}\n", start)]


def _command(process: str, program: str = "tvbo run") -> str:
    """The command of *process* that runs *program*, its continued lines included."""
    start = process.index(program)
    return process[start : process.index("\n    touch", start)]


def _call(pipeline: str, name: str) -> str:
    """The arguments the pipeline's workflow calls process *name* with."""
    return re.search(rf"^    {name}\((.*)\)$", pipeline[pipeline.index("workflow {") :], re.M).group(1)


def test_a_task_passes_tvbo_run_only_flags_it_defines(tmp_path: Path):
    """Every option on the task's command line is one ``tvbo run`` declares, so a kit cannot ask for a flag that does not exist."""
    command = _command(_process((_kit(tmp_path, "Kuramoto.omega, Kuramoto.shift") / "main.nf").read_text(), RUN))
    passed = set(re.findall(r"(?<=\s)(--?[a-z][a-z-]*)", command))
    defined = {opt for param in typer.main.get_command(app).commands["run"].params for opt in param.opts}
    assert passed and passed <= defined, sorted(passed - defined)


def test_a_fanned_axis_is_one_pinned_task_per_value_at_the_path_the_snakemake_kit_writes(tmp_path: Path):
    """One task per value of the fanned axis, pinned there, writing under ``<axis>=<value>/`` from the kit's root; the axis left to the backend is no task input."""
    kit = _kit(tmp_path, "Kuramoto.omega")
    nf = (kit / "main.nf").read_text()
    run = _process(nf, RUN)
    assert _call(nf, RUN) == "channel.of('0.05', '0.06', '0.07'), channel.value([])"
    assert "        val omega\n        val after\n" in run and "shift" not in run[run.index("input:") : run.index("output:")]
    assert '    cd "${projectDir}"\n' in run
    command = _command(run)
    assert "--pin=Kuramoto.omega=${omega} " in command and "Kuramoto.shift" not in command
    assert command.endswith("-o 'derivatives/tvbo/200/omega=${omega}'")

    recipe = tmp_path / "recipe.yaml"
    r = runner.invoke(app, ["workflow", "snakemake", str(recipe), "--backend", "tvboptim", "-o", str(tmp_path / "smk")])
    assert r.exit_code == 0, r.output
    assert f'f"{{OUT_DIR}}/200/omega={{{{omega}}}}/{STEM}.h5"' in (tmp_path / "smk" / "Snakefile").read_text()


def test_the_cells_of_a_sweep_left_partly_to_the_backend_are_gathered_after_every_cell(tmp_path: Path):
    """Each cell sweeps the axis the backend keeps, so the gather lays every cell out into the one container a run of the whole sweep writes, once every task has run, as the Snakemake kit's gather does."""
    nf = (_kit(tmp_path, "Kuramoto.omega") / "main.nf").read_text()
    gather = _process(nf, f"{RUN}_gather")
    cells = " ".join(f"derivatives/tvbo/200/omega={v}/{STEM}.h5" for v in ("0.05", "0.06", "0.07"))
    listing = f"derivatives/tvbo/200/{STEM}.h5.parts"
    assert f"printf '%s\\\\n' {cells} > {listing}\n" in gather and f"    rm {listing}\n" in gather
    finalize = _command(gather, "tvbo workflow finalize")
    assert f"--parts-from {listing} \\\\\n        -o derivatives/tvbo/200\n" in finalize
    assert f"--stem {STEM} \\\\" in finalize
    assert _call(nf, f"{RUN}_gather") == f"{RUN}.out.done.map {{ done -> done.toString() }}.collect(sort: true)"


def test_two_fanned_axes_are_run_over_their_whole_product(tmp_path: Path):
    """Two axes are combined, so every pair of values is one task; paired element by element they would run only as many tasks as the shorter axis has values."""
    nf = (_kit(tmp_path, "Kuramoto.omega, Kuramoto.shift") / "main.nf").read_text()
    assert _call(nf, RUN).startswith("channel.of('0.05', '0.06', '0.07').combine(channel.of('0.0', '0.01')), ")
    assert "        tuple val(omega), val(shift)\n" in nf
    assert _command(_process(nf, RUN)).endswith("-o 'derivatives/tvbo/200/omega=${omega}/shift=${shift}'")
    assert f"process {RUN}_gather" not in nf


def test_a_run_with_no_fanned_axis_is_one_task_waiting_for_nothing(tmp_path: Path):
    """A group run has no value channel: its one task takes the empty list of markers and writes straight into its experiment's directory."""
    nf = (_kit(tmp_path) / "main.nf").read_text()
    run = _process(nf, RUN)
    assert run[run.index("input:") : run.index("output:")].split() == ["input:", "val", "after"]
    assert _call(nf, RUN) == "channel.value([])"
    assert _command(run).endswith("-o derivatives/tvbo/200")


def test_a_task_runs_again_on_resume_once_a_file_it_reads_changed(tmp_path: Path):
    """Nextflow decides from a task's script and inputs whether ``-resume`` may reuse it, and a task reads the frozen spec from the kit's root, not from its inputs; the script names a digest of the files the task reads, so a recipe emitted again with another value reruns the experiment and every task after it."""

    def reads(nf: str) -> str:
        return re.search(r"^    : reads (\w+)$", _process(nf, RUN), re.M).group(1)

    first = reads((_kit(tmp_path) / "main.nf").read_text())
    assert first == reads((_kit(tmp_path) / "main.nf").read_text())
    (tmp_path / "recipe.yaml").write_text(RECIPE.replace("value: 0.0628", "value: 0.07"))
    r = runner.invoke(
        app, ["workflow", "nextflow", str(tmp_path / "recipe.yaml"), "--backend", "tvboptim", "-o", str(tmp_path / "kit")]
    )
    assert r.exit_code == 0, r.output
    assert reads((tmp_path / "kit" / "main.nf").read_text()) != first


@pytest.mark.parametrize(
    ("held", "readers"),
    [
        ("code/helper.py", {"s_exp_1", "ana_fit"}),
        ("data/set/sub-01/sc.tsv", {"s_exp_1", "ana_fit"}),
        ("constants/w.h5", {"s_exp_1", "ana_fit"}),
        ("results/ana-grid_result.h5", {"s_exp_1", "ana_fit"}),
        ("scripts/1.py", {"s_exp_1"}),
        ("code/__pycache__/helper.pyc", set()),
        ("constants/bound.0123456789abcdef.h5", set()),
        ("results/ana-fit_result.h5", set()),
    ],
)
def test_a_task_runs_again_once_the_content_of_a_file_it_reads_changed(tmp_path: Path, held, readers):
    """The frozen spec names a module, a dataset, an array, a script and a staged table and not their content, so the digest covers each file itself; what a run leaves in the kit, bytecode, an array named by its content and the containers its own rules write, changes no task."""
    table = {"rule_name": None, "output": "ana-grid_result.h5"}
    reading = {"axes": [], "analyses": [table["output"]]}
    fit = {
        "rule_name": "ana_fit",
        "output": "ana-fit_result.h5",
        "experiments": [],
        "block": {},
        "reads_transform": False,
    } | reading
    plan = _rule("1", inputs=["scripts/1.py"]) | reading

    def digests() -> dict[str, str]:
        found = processes(
            [plan], {"fit": fit}, {"grid": table, "fit": fit}, [], "spec/study.yaml", [], True, tmp_path, results_dir="results"
        )
        return {p["name"]: next(line for line in p["script"] if line.startswith(": reads")) for p in found}

    (tmp_path / held).parent.mkdir(parents=True)
    before = digests()
    (tmp_path / held).write_text("one")
    first = digests()
    (tmp_path / held).write_text("two")
    second = digests()
    assert {name for name in second if second[name] != first[name]} == readers
    assert {name for name in first if first[name] != before[name]} == readers


def test_the_code_source_a_nextflow_kit_defaults_to_is_chosen_when_it_is_emitted(tmp_path: Path):
    """``--code-source frozen`` makes the pre-rendered script each task's default, which ``$TVBO_CODE_SOURCE`` still overrides when the pipeline runs."""
    run = _process((_kit(tmp_path, "", "--code-source", "frozen") / "main.nf").read_text(), RUN)
    assert '    CODE_SOURCE="\\${TVBO_CODE_SOURCE:-frozen}"\n' in run
    assert "$RENDERED" in _command(run)


def _rule(key: str, *axes: dict, **rule) -> dict:
    """The study kit's rule of experiment *key* fanned over *axes*, as :func:`tvbo.run.workflow.kit.study.StudyKit` resolves it."""
    return {
        "key": key,
        "rule_name": f"s_exp_{key}",
        "spec_relpath": f"spec/{key}/experiment.yaml",
        "backend": "tvboptim",
        "reference_root": "results",
        "out_dir": "results",
        "result_stem": f"exp-{key}_result",
        "axes": list(axes),
        **rule,
    }


SUBJECTS = {"name": "subject", "parameter": "dataset.active_subject", "values": ["01", "02"]}


def test_a_subject_fan_out_passes_each_subject_and_writes_beside_the_others():
    """The dataset fan-out is ``--subject``, not a pinned parameter, and every subject's result lands in one directory under its own ``sub-`` name, which no gather assembles."""
    (process,) = processes([_rule("30", SUBJECTS)], {}, {}, [], "spec/study.yaml", [], False, results_dir="results")
    command = _command("\n    ".join(process["script"]))
    assert "--subject=${subject} " in command and "--pin" not in command
    assert command.endswith("-o results/30")
    assert process["values"] == [["'01'", "'02'"]]


def test_an_experiment_reading_another_waits_for_every_task_of_it():
    """A run whose source is another experiment of the kit starts once every task of the source has run, a per-subject source included, and once the gather of a gathered source has."""
    plans = [
        _rule("2", SUBJECTS, depends_on=["1", "3"]),
        _rule("1", SUBJECTS),
        _rule("3", {"name": "k", "parameter": "M.k", "values": [1, 2]}, vectorized=True),
    ]
    ordered = processes(plans, {}, {}, [], "spec/study.yaml", [], False, results_dir="results")
    names = [p["name"] for p in ordered]
    assert names.index("s_exp_2") > max(names.index("s_exp_1"), names.index("s_exp_3_gather"))
    assert ordered[names.index("s_exp_2")]["after"] == ["s_exp_1", "s_exp_3_gather"]


def test_rules_reading_one_another_in_a_circle_are_refused():
    with pytest.raises(ValueError, match=r"in a circle"):
        processes(
            [_rule("1", depends_on=["2"]), _rule("2", depends_on=["1"])],
            {},
            {},
            [],
            "spec/study.yaml",
            [],
            False,
            results_dir="results",
        )


def _study_kit(tmp_path: Path, key: str, study: str, stats: str) -> str:
    """The pipeline of the Nextflow kit of *study*, saved as ``<key>.yaml`` beside its ``code/stats.py``."""
    made = kit_study._emit(kit_study._write_study(tmp_path, key, study, stats), tmp_path / "kit", "nextflow")
    assert made.exit_code == 0, made.output
    assert (tmp_path / "kit" / "spec" / "study.yaml").is_file()
    return (tmp_path / "kit" / "main.nf").read_text()


FIGURE = """figures:
  - name: fig-01
    layout: a
    panels:
      a:
        kind: cartesian
        layers:
          - used: {analysis: report, output: t}
            encoding: {y: t}
"""


@pytest.mark.backend_jax
def test_each_analysis_and_figure_runs_after_the_rules_whose_results_it_reads(tmp_path: Path):
    """An analysis runs from the frozen study once what it reads is written, the gathered container of a fanned experiment and the container of an analysis before it, and a figure once the analysis it plots has run."""
    nf = _study_kit(tmp_path, "KitFan", kit_study.FANNED_STUDY + FIGURE, kit_study.STATS + kit_study.SCALE)
    order = re.findall(r"^    (\w+)\(", nf[nf.index("workflow {") :], re.M)
    assert order == [
        "KitFan_exp_1",
        "KitFan_exp_1_gather",
        "KitFan_ana_mean",
        "KitFan_ana_scaled",
        "KitFan_ana_report",
        "fig_fig_01",
    ]
    for name, after in [
        ("KitFan_ana_mean", "KitFan_exp_1_gather"),
        ("KitFan_ana_report", "KitFan_ana_scaled"),
        ("fig_fig_01", "KitFan_ana_report"),
    ]:
        assert _call(nf, name) == f"{after}.out.done.map {{ done -> done.toString() }}.collect(sort: true)"
    mean = _command(_process(nf, "KitFan_ana_mean"))
    assert (
        mean
        == "tvbo run spec/study.yaml --analysis=mean \\\\\n        --results-root derivatives/tvbo \\\\\n        -o derivatives/tvbo"
    )
    figure = _process(nf, "fig_fig_01")
    assert "    mkdir -p figures\n    tvbo figure render figures/specs/fig-01.yaml --base-dir . -o figures\n" in figure


@pytest.mark.backend_jax
def test_an_analysis_fanning_an_axis_runs_a_task_per_cell_and_a_gather_its_readers_wait_for(tmp_path: Path):
    """Each task pins the fanned axis and sweeps the rest into the cell's own directory, and the gather lays the cells out into the one container its reader waits for."""
    nf = _study_kit(tmp_path, "KitTiers", kit_study.RESOURCED_STUDY, kit_study.STATS + kit_study.SCALE)
    cell = _command(_process(nf, "KitTiers_ana_scaled"))
    assert "--pin=arguments.factor=${factor} " in cell
    assert cell.endswith("-o 'derivatives/tvbo/ana-scaled_cells/factor=${factor}'")
    assert _call(nf, "KitTiers_ana_scaled").startswith("channel.of('0.5', '2.0'), ")
    gather = _process(nf, "KitTiers_ana_scaled_gather")
    parts = " ".join(f"derivatives/tvbo/ana-scaled_cells/factor={v}/ana-scaled_result.h5" for v in ("0.5", "2.0"))
    assert parts in gather and "--parts-from derivatives/tvbo/ana-scaled_result.h5.parts" in gather
    assert (
        _call(nf, "KitTiers_ana_report")
        == "KitTiers_ana_scaled_gather.out.done.map { done -> done.toString() }.collect(sort: true)"
    )


def test_the_pipeline_holds_no_configuration_and_the_kit_carries_it_beside(tmp_path: Path):
    """``process.x = ...`` and a runtime switch are configuration statements, which a pipeline script cannot hold; the kit writes each process's to ``nextflow.config`` under its name."""
    kit = _kit(tmp_path, "", "--set", "nextflow.executor=slurm", "--set", "nextflow.queue=long")
    nf, config = (kit / "main.nf").read_text(), (kit / "nextflow.config").read_text()
    assert not re.search(r"^\s*(process|singularity|docker|executor)\.\w+\s*=", nf, flags=re.M)
    assert f"    withName: '{RUN}' {{\n        executor = 'slurm'\n        queue = 'long'\n    }}" in config


def test_a_process_runs_in_the_image_its_rule_declares_and_only_then_with_a_runtime(tmp_path: Path):
    """An image is a process's own directive, so a study can run its experiments in one and leave a step outside; the runtime is switched on only for a kit that runs one, and a task in an image keeps tvbo's cache in the kit, the image's own being read-only."""
    plain = (_kit(tmp_path / "plain") / "nextflow.config").read_text()
    assert "singularity" not in plain and "container" not in plain
    kit = _kit(tmp_path / "image", "", "--set", "container=docker://ghcr.io/virtual-twin/tvbo:dev")
    config = (kit / "nextflow.config").read_text()
    assert (
        "singularity.enabled = true\n" in config and "        container = 'docker://ghcr.io/virtual-twin/tvbo:dev'\n" in config
    )
    assert '    export TVBO_CACHE="\\$PWD/.cache/tvbo"\n' in _process((kit / "main.nf").read_text(), RUN)


def test_shell_text_in_the_task_script_survives_the_scripts_own_interpolation(tmp_path: Path):
    """The task script is a Groovy string that reads ``$`` as its own, so an exported value holding one is escaped and reaches the shell as written."""
    nf = (_kit(tmp_path, "", "--set", "nextflow.env.SCRATCH=$TMPDIR/run") / "main.nf").read_text()
    assert "    export SCRATCH='\\$TMPDIR/run'\n" in nf


@pytest.mark.parametrize("slot", ["mem=16G", "time=02:00:00", "cpus_per_task=4", "venv=/opt/venv"])
def test_an_engine_slot_the_emitter_writes_nowhere_is_refused(tmp_path: Path, slot):
    """A resource or an activation declared for Nextflow and written into no file would leave the tasks running without it; the kit is refused, naming the slot and the passthrough that takes it."""
    recipe = tmp_path / "recipe.yaml"
    recipe.write_text(RECIPE)
    r = runner.invoke(
        app,
        [
            "workflow",
            "nextflow",
            str(recipe),
            "--backend",
            "tvboptim",
            "-o",
            str(tmp_path / "kit"),
            "--set",
            f"nextflow.{slot}",
        ],
    )
    assert r.exit_code != 0
    assert slot.split("=")[0] in r.output and "options" in r.output
    assert not (tmp_path / "kit" / "main.nf").exists()


@pytest.mark.parametrize("slot", ["mem=16G", "time=02:00:00", "cpus_per_task=4", "venv=/opt/venv"])
def test_a_slurm_resource_does_not_make_a_nextflow_kit_refuse_itself(tmp_path: Path, slot):
    """A study's Slurm block is not the Nextflow block: its resources are not inherited, so they cannot trip the refusal of a Nextflow slot the emitter writes nowhere."""
    out = _kit(tmp_path, "", "--set", f"slurm.{slot}")
    assert (out / "main.nf").exists()


@pytest.mark.slow
@pytest.mark.skipif(
    shutil.which("nextflow") is None or shutil.which("tvbo") is None,
    reason="needs the nextflow launcher and the tvbo command on PATH",
)
def test_nextflow_runs_an_emitted_kit_and_writes_every_cell_and_the_gathered_result(tmp_path: Path):
    """Nextflow itself compiles the pipeline, runs one task per cell and the gather after them, each writing where the kit says; a second run with ``-resume`` finds every task cached."""
    kit = _kit(tmp_path, "Kuramoto.omega")
    env = {**os.environ, "NXF_HOME": os.environ.get("NXF_HOME", str(tmp_path / "nxf")), "NXF_DISABLE_CHECK_LATEST": "true"}
    for resume, expected in (((), "completed=4 failed=0 cached=0"), (("-resume",), "completed=0 failed=0 cached=4")):
        done = subprocess.run(
            ["nextflow", "run", "main.nf", "-ansi-log", "false", *resume], cwd=kit, env=env, capture_output=True, text=True
        )
        assert done.returncode == 0, done.stdout + done.stderr
        assert expected in done.stdout
    results = sorted(p.relative_to(kit).as_posix() for p in (kit / "derivatives").rglob("*.h5"))
    cells = [f"derivatives/tvbo/200/omega={v}/{STEM}.h5" for v in ("0.05", "0.06", "0.07")]
    assert results == sorted([f"derivatives/tvbo/200/{STEM}.h5", *cells])
