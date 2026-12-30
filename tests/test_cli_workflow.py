"""Tests for ``tvbo workflow`` (C4) and ``tvbo validate`` stubs (C5)."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from tvbo.cli import app
from tvbo.run.study.errors import StudyRunError
from tvbo.specify.datamodel import Backend
from tvbo.specify.elaboration.exploration import axis_kind_of

runner = CliRunner()
EXP = "experiment:JR_MEG_FrequencyGradient_Optimization"


# Backend records


def test_tvboptim_vectorizes_parameters_and_seeds():
    tvboptim = Backend.of("tvboptim")
    assert tvboptim.can_vectorize("parameters")
    assert tvboptim.can_vectorize("noise_seed")
    assert tvboptim.can_vectorize("initial_conditions")


def test_tvb_does_not_vectorize_anything():
    assert Backend.of("tvb").vectorizes == []


@pytest.mark.parametrize(
    "path,kind",
    [
        ("integrator.noise.seed", "noise_seed"),
        ("model.initial_conditions", "initial_conditions"),
        ("subject", "subjects"),
        ("JansenRit.a", "parameters"),
    ],
)
def test_axis_kind_of(path, kind):
    assert axis_kind_of(path) == kind


# CLI: workflow backends / plan


def test_workflow_backends_lists_all():
    r = runner.invoke(app, ["workflow", "backends", "--json"])
    assert r.exit_code == 0
    import json

    data = json.loads(r.stdout)
    assert [row["key"] for row in data] == [backend.key for backend in Backend.every()]


def test_workflow_plan_tvboptim_vectorizes_both_axes():
    r = runner.invoke(app, ["workflow", "plan", EXP, "--backend", "tvboptim", "--json"])
    assert r.exit_code == 0, r.stdout
    import json

    p = json.loads(r.stdout)
    vec = {a["name"] for a in p["vectorize_axes"]}
    wf = {a["name"] for a in p["workflow_axes"]}
    assert vec == {"a", "b"}
    assert wf == set()
    assert p["n_workflow_cells"] == 1


@pytest.mark.parametrize("backend", ["tvb", "jax", "nd"])
def test_a_backend_that_sweeps_nothing_in_process_fans_out_both_axes(tmp_path: Path, backend):
    spec = _sweep_recipe(tmp_path, "{parameter: network.conduction_speed, explored_values: [1.0, 2.0]}")
    r = runner.invoke(app, ["workflow", "plan", str(spec), "--backend", backend, "--json"])
    assert r.exit_code == 0, r.stdout
    import json

    p = json.loads(r.stdout)
    vec = {a["name"] for a in p["vectorize_axes"]}
    wf = {a["name"] for a in p["workflow_axes"]}
    assert vec == set()
    assert wf == {"omega", "conduction_speed"}
    assert p["n_workflow_cells"] == 3 * 2


@pytest.mark.parametrize("engine", ["slurm", "snakemake", "nextflow"])
def test_a_kit_of_a_fit_is_refused_where_no_run_fits(tmp_path: Path, engine):
    r = runner.invoke(app, ["workflow", engine, EXP, "--backend", "jax", "-o", str(tmp_path / "kit")])
    assert r.exit_code != 0
    assert "runs no optimizations" in str(r.exception) + r.output
    assert not any((tmp_path / "kit" / written).exists() for written in ("run.sbatch", "Snakefile", "main.nf"))


def test_a_slurm_array_is_refused_where_the_backend_cannot_shard_the_sweep(tmp_path: Path):
    spec = _sweep_recipe(tmp_path)
    refused = runner.invoke(app, ["workflow", "slurm", str(spec), "--backend", "jax", "-o", str(tmp_path / "jax")])
    assert refused.exit_code != 0 and "tvbo workflow snakemake" in refused.output
    assert not (tmp_path / "jax").exists()
    made = runner.invoke(app, ["workflow", "slurm", str(spec), "--backend", "tvboptim", "-o", str(tmp_path / "tvboptim")])
    assert made.exit_code == 0, made.output


def test_a_paired_sweep_is_not_fanned_into_the_product_of_its_axes(tmp_path: Path):
    spec = _sweep_recipe(tmp_path, "{parameter: network.conduction_speed, explored_values: [1.0, 2.0, 3.0]}")
    spec.write_text(spec.read_text().replace("mode: product", "mode: zip"))
    r = runner.invoke(app, ["workflow", "snakemake", str(spec), "--backend", "jax", "-o", str(tmp_path / "kit")])
    assert r.exit_code != 0 and "mode: zip" in r.output


def test_a_run_venv_wins_over_a_declared_container():
    """Declaring both a container and a run venv silently ran tasks in the container and ignored the venv; an explicit slurm.venv must WIN — drop the container — so a venv/GPU run needs only `--set slurm.venv=…`, not also `--set container=`."""
    import json

    img = "docker://ghcr.io/virtual-twin/tvbo:dev"
    both = runner.invoke(
        app,
        [
            "workflow",
            "plan",
            EXP,
            "--backend",
            "tvboptim",
            "--engine",
            "snakemake",
            "--set",
            f"container={img}",
            "--set",
            "slurm.venv=/w/.venv",
            "--json",
        ],
    )
    assert both.exit_code == 0, both.stdout
    assert json.loads(both.stdout)["container"] is None  # venv won → container dropped

    solo = runner.invoke(
        app,
        [
            "workflow",
            "plan",
            EXP,
            "--backend",
            "tvboptim",
            "--engine",
            "snakemake",
            "--set",
            f"container={img}",
            "--set",
            "slurm.venv=",
            "--json",
        ],
    )
    assert solo.exit_code == 0, solo.stdout
    assert json.loads(solo.stdout)["container"] == img  # no venv → container kept


_USED_DEP_RECIPE = """
id: 100
dynamics:
  name: Kuramoto
  label: Kuramoto
  parameters:
    omega: {{name: omega, value: 0.0628, unit: rad_per_ms}}
    g: {{name: g, value: 0.0, heterogeneous: true, shape: "(n_nodes,)", used: {{iri: "{iri}", output: weights}}}}
  coupling_inputs:
    c: {{name: c, description: "coupling"}}
  state_variables:
    theta:
      name: theta
      unit: rad
      equation: {{lhs: "Derivative(theta, t)", rhs: "omega + c"}}
      variable_of_interest: true
      coupling_variable: true
  output: [theta]
  number_of_modes: 1
network:
  number_of_nodes: 2
  nodes:
    - {{id: 0, label: r0}}
    - {{id: 1, label: r1}}
  edges:
    - {{source: 0, target: 1, weight: 0.5}}
    - {{source: 1, target: 0, weight: 0.5}}
integration: {{method: RungeKutta4thOrder, duration: 10.0, step_size: 1.0, transient_time: 0.0}}
"""


def test_used_dataref_dependency_ignores_curated_entities():
    """A `used:` DataRef adds an ordering edge only for a sibling *experiment* iri.

    A curated / dataset iri that merely contains digits must not register a phantom dependency on a non-existent experiment: the old heuristic stripped non-digits, so ``tvbo:dataset/HCP1200`` became a dep on experiment '1200' (and an atlas iri on experiment '1'), deadlocking the DAG on a rule that is never emitted. A real ``…/exp-7`` still registers its edge.
    """
    from tvbo.run.workflow.planner import plan as planner_plan
    from tvbo.specify.datamodel import SimulationExperiment

    def deps(iri):
        exp = SimulationExperiment.from_string(_USED_DEP_RECIPE.format(iri=iri))
        return planner_plan(study_key="s", experiment=exp, backend="tvboptim").depends_on

    assert deps("tvbo:dataset/HCP1200") == []  # curated dataset → no phantom '1200'
    assert deps("rec-avgMatrix_atlas-HCPMMP1") == []  # curated atlas → no phantom '1'
    assert deps("tvbo:exp/s/exp-7") == ["7"]  # sibling experiment → real edge


# CLI: workflow snakemake / slurm / nextflow kit emission


def test_workflow_snakemake_emits_kit(tmp_path: Path):
    out = tmp_path / "kit"
    r = runner.invoke(app, ["workflow", "snakemake", EXP, "--backend", "tvboptim", "-o", str(out)])
    assert r.exit_code == 0, r.stdout
    assert (out / "Snakefile").is_file()
    assert (out / "README.md").is_file()
    # Each experiment is frozen into its own self-contained spec/<key>/ directory, so one Snakefile fans a whole study (per experiment, per subject / sweep cell).
    frozen = list(out.glob("spec/*/experiment.yaml"))
    assert frozen, "expected a frozen spec/<key>/experiment.yaml"
    smk = (out / "Snakefile").read_text()
    assert "rule" in smk
    # A rule runs the frozen spec through `tvbo run` (the resolution layer needed for per-subject targets), not the raw backend script.
    assert "tvbo run spec/" in smk
    # The README's Layout must describe where the specs actually are. The snakemake emitter always writes spec/<key>/experiment.yaml — including for one experiment — so a flat `spec/<key>.yaml` claim would send the reader nowhere.
    readme = (out / "README.md").read_text()
    assert "spec/<experiment>/experiment.yaml" in readme
    assert not any(line.startswith(f"- `spec/{p.parent.name}.yaml`") for p in frozen for line in readme.splitlines())


def test_snakemake_rule_emits_the_resolved_backend_never_none(tmp_path: Path):
    """Emitting WITHOUT `--backend` must pin the plan's resolved backend on each rule, not the raw ``None``. The plan resolves an unset backend to the experiment's ``execution.backend`` (else tvboptim); if the raw None leaks through, the rule renders ``--backend=None`` and every cell dies at backend resolution (``experiment.run(format="None")`` -> ValueError)."""
    out = tmp_path / "kit"
    r = runner.invoke(app, ["workflow", "snakemake", EXP, "-o", str(out)])
    assert r.exit_code == 0, r.stdout
    smk = (out / "Snakefile").read_text()
    assert "--backend=None" not in smk
    assert "--backend=tvboptim" in smk  # EXP self-selects tvboptim when none is given


def test_study_rules_do_not_share_one_experiments_resources():
    """Declared resources belong to the rule that declared them, and to no other.

    Both directions have shipped broken: with no per-rule block every rule inherited whichever experiment the freeze loop ended on, and with an empty block treated as "unset" a heavyweight experiment's 128G/24h leaked onto every trivial sibling.
    """
    from tvbo.run.workflow.kit.written import render_kit_template

    heavy = {"cpus_per_task": 2, "mem": "128G", "time": "24:00:00", "env": [{"name": "OMP_NUM_THREADS", "value": "1"}]}

    def ep(key, block):
        return {
            "key": key,
            "rule_name": f"exp_{key}",
            "spec_relpath": f"spec/{key}/experiment.yaml",
            "select": None,
            "backend": "tvboptim",
            "out_dir": "results",
            "reference_root": "results",
            "result_stem": "result",
            "container": None,
            "block": block,
            "axes": [],
            "depends_on": [],
        }

    smk = render_kit_template(
        "study.smk.mako", study_spec="spec/study.yaml", exp_plans=[ep("40", heavy), ep("1", {})], block={}, bundled_code=False
    )

    grid = smk[smk.index("rule exp_40:") : smk.index("rule exp_1:")]
    sheet = smk[smk.index("rule exp_1:") :]
    # 128 GiB, not 128_000 MB: Slurm sizes are binary, so a decimal conversion would reserve ~2.4% less than the recipe declared.
    assert "mem_mb=131072" in grid and "runtime=1440" in grid
    assert "OMP_NUM_THREADS" in grid
    # The sheet experiment declared nothing: no reservation, no borrowed env.
    assert "mem_mb" not in sheet, f"exp 1 inherited exp 40's memory:\n{sheet}"
    assert "OMP_NUM_THREADS" not in sheet
    assert "threads: 1" in sheet


@pytest.mark.parametrize(
    "walltime,minutes",
    [
        ("3-00:00:00", 4320),  # days-hours:minutes:seconds — the sbatch form that silently parsed to None
        ("7-00:00:00", 10080),
        ("1-06:30", 1830),  # days-hours:minutes
        ("2-12", 3600),  # days-hours
        ("08:00:00", 480),  # hours:minutes:seconds
        ("30:00", 30),  # minutes:seconds
        ("480", 480),  # bare minutes
        ("00:00:30", 1),  # a sub-minute request still reserves a whole minute
        (None, None),
        ("garbage", None),
    ],
)
def test_runtime_minutes_accepts_every_sbatch_walltime_spelling(walltime, minutes):
    """A declared walltime must survive into Snakemake's ``runtime`` resource.

    The day-prefixed spellings are the ones that matter: when ``3-00:00:00`` parsed to None the resource was omitted entirely and every job silently inherited the partition's default limit instead of the 3 days the study asked for.
    """
    from tvbo.run.workflow.resources import runtime_minutes

    assert runtime_minutes(walltime) == minutes


def test_declared_walltime_reaches_the_snakemake_rule():
    """End-to-end: a day-prefixed `time:` lands in the rule as `runtime=`."""
    from tvbo.run.workflow.kit.written import render_kit_template

    smk = render_kit_template(
        "study.smk.mako",
        study_spec="spec/study.yaml",
        block={},
        bundled_code=False,
        exp_plans=[
            {
                "key": "30",
                "rule_name": "exp_30",
                "spec_relpath": "spec/30/experiment.yaml",
                "select": None,
                "backend": "tvboptim",
                "out_dir": "results",
                "reference_root": "results",
                "result_stem": "result",
                "container": None,
                "axes": [],
                "depends_on": [],
                "block": {"cpus_per_task": 2, "mem": "8G", "time": "3-00:00:00"},
            }
        ],
    )
    assert "runtime=4320" in smk


def test_retries_escalation_emits_attempt_scaled_resources():
    """workflow.retries wires Snakemake retry + per-attempt escalation into the rule.

    A GPU rule (gres) must NOT raise host mem on retry; it adds an attempt-scaled `nvmap_max` RESOURCE (params callables never receive `attempt`, only resources do) and exports it as TVBO_NVMAP_MAX so the re-run shrinks the on-device vmap batch. A CPU rule scales host mem/time up instead. retries=0 emits none of it (opt-in).
    """
    from tvbo.run.workflow.kit.written import render_kit_template

    def ep(key, block, retries):
        return {
            "key": key,
            "rule_name": f"exp_{key}",
            "spec_relpath": f"spec/{key}/experiment.yaml",
            "select": None,
            "backend": "tvboptim",
            "out_dir": "results",
            "reference_root": "results",
            "result_stem": "result",
            "container": None,
            "block": block,
            "axes": [],
            "depends_on": [],
            "retries": retries,
        }

    gpu = {"cpus_per_task": 2, "mem": "128G", "time": "04:00:00", "gres": "gpu:1", "partition": "gpu"}
    cpu = {"cpus_per_task": 4, "mem": "16G", "time": "06:00:00"}
    smk = render_kit_template(
        "study.smk.mako",
        study_spec="spec/study.yaml",
        block={},
        bundled_code=False,
        exp_plans=[ep("41", gpu, 2), ep("50", cpu, 2), ep("1", {}, 0)],
    )

    g = smk[smk.index("rule exp_41:") : smk.index("rule exp_50:")]
    c = smk[smk.index("rule exp_50:") : smk.index("rule exp_1:")]
    z = smk[smk.index("rule exp_1:") :]

    assert "retries: 2" in g
    assert "mem_mb=131072," in g  # host mem FIXED on a GPU rule
    assert "runtime=lambda wildcards, attempt:" in g
    assert "nvmap_max=lambda wildcards, attempt:" in g  # a RESOURCE, not params
    assert "params:" not in g
    assert "export TVBO_NVMAP_MAX={resources.nvmap_max}" in g

    assert "retries: 2" in c
    assert "mem_mb=lambda wildcards, attempt:" in c  # CPU rule: host mem escalates
    assert "nvmap_max" not in c and "TVBO_NVMAP_MAX" not in c

    assert "retries:" not in z and "nvmap_max" not in z and "attempt" not in z

    # The nvmap_max schedule must be valid Python and shrink the batch each attempt.
    line = re.search(r"nvmap_max=(lambda wildcards, attempt: .+)", g).group(1)
    assert (eval(line)(None, 1), eval(line)(None, 2), eval(line)(None, 3)) == (0, 8, 4)


def test_fanout_snakefile_is_executable_python():
    """The emitted Snakefile must actually *run*, not merely contain the right text.

    Paths are built with f-strings (to interpolate OUT_DIR), and an f-string eats single braces — so a wildcard written as `{subject}` is evaluated as a Python name and the Snakefile dies at parse time with `NameError: name 'subject' is not defined`, before Snakemake sees a single rule. Text assertions sail straight past that, so execute the module instead. `expand`/`f-string` must yield the literal `{subject}` a wildcard needs.
    """
    from tvbo.run.workflow.kit.written import render_kit_template

    smk = render_kit_template(
        "study.smk.mako",
        study_spec="spec/study.yaml",
        block={},
        bundled_code=False,
        exp_plans=[
            {
                "key": "30",
                "rule_name": "exp_30",
                "spec_relpath": "spec/30/experiment.yaml",
                "select": None,
                "backend": "tvboptim",
                "out_dir": "results",
                "reference_root": "results",
                "result_stem": "result",
                "container": None,
                "block": {},
                "depends_on": [],
                "axes": [{"name": "subject", "parameter": "dataset.active_subject", "values": ["100206", "100307"]}],
            }
        ],
    )

    # Evaluate every path f-string the Snakefile builds, with only OUT_DIR bound — exactly the namespace Snakemake parses them in. A wildcard that leaked a single brace resolves as a Python name here and raises NameError.
    literals = re.findall(r'f"[^"\n]*"', smk)
    assert literals, "expected f-string paths in the emitted Snakefile"
    resolved = [eval(lit, {"OUT_DIR": "results"}) for lit in literals]

    # ...and the wildcard must survive that evaluation as a literal for expand()/output:.
    assert "results/30/sub-{subject}_result.h5" in resolved


def _snakemake_cmd(tmp_path, monkeypatch, *, sbatch: bool, ship_profile: bool, cores=None, profile=None):
    """Capture the snakemake argv `_execute_engine_artefact` would run for a kit.

    *sbatch* toggles whether a scheduler is discoverable; *ship_profile* whether the kit carries a SLURM `profile/`. Mocking `resolve_launcher` controls both, since `has_scheduler` consults it and it checks the venv sibling as well as `$PATH`. Returns the launched command (minus argv[0]).
    """
    from tvbo.run.workflow.kit.launch import Submission, _execute_engine_artefact

    kit = tmp_path / "kit"
    (kit / "profile").mkdir(parents=True) if ship_profile else kit.mkdir()
    if ship_profile:
        (kit / "profile" / "config.yaml").write_text("executor: slurm\n", encoding="utf-8")
    (kit / "Snakefile").write_text("rule all:\n    input: []\n", encoding="utf-8")

    monkeypatch.setattr(
        "tvbo.run.workflow.kit.launch.resolve_launcher",
        lambda n: f"/fake/{n}" if n == "snakemake" else (f"/fake/{n}" if (n == "sbatch" and sbatch) else None),
    )

    captured = {}

    def _fake_run(cmd, check=True, cwd=None, **kwargs):
        captured["cmd"] = cmd
        return subprocess.CompletedProcess(cmd, 0, stdout="")

    monkeypatch.setattr("tvbo.run.workflow.kit.launch.subprocess.run", _fake_run)
    _execute_engine_artefact(kit / "Snakefile", Submission("snakemake", profile=profile, cores=cores))
    return captured["cmd"]


def test_snakemake_explicit_cores_runs_local_but_keeps_the_profile(tmp_path, monkeypatch):
    """`--cores` forces a LOCAL run, overriding only the profile's *executor*.

    The profile carries the container deployment method and its bind mounts, retries and keep-going alongside the SLURM executor. Dropping it to run locally would silently execute every rule outside the kit's declared container.
    """
    cmd = _snakemake_cmd(tmp_path, monkeypatch, sbatch=True, ship_profile=True, cores="4")
    assert cmd[1:] == ["--profile", "profile", "--executor", "local", "--cores", "4"]


def test_snakemake_shipped_profile_used_only_when_scheduler_present(tmp_path, monkeypatch):
    """With a scheduler present the shipped SLURM profile is used as-is (submit each rule)."""
    cmd = _snakemake_cmd(tmp_path, monkeypatch, sbatch=True, ship_profile=True)
    assert cmd[1:] == ["--profile", "profile"]


def test_snakemake_falls_back_to_local_cores_without_a_scheduler(tmp_path, monkeypatch):
    """A kit's SLURM executor can't work on a machine with no `sbatch`; a bare run must still execute — auto-fall back to a local executor so the SAME kit runs natively locally, still inside the container the profile declares."""
    cmd = _snakemake_cmd(tmp_path, monkeypatch, sbatch=False, ship_profile=True)
    assert cmd[1:] == ["--profile", "profile", "--executor", "local", "--cores", "all"]


def test_snakemake_without_a_profile_just_runs_local_cores(tmp_path, monkeypatch):
    """No shipped profile and nothing to preserve: a plain local run."""
    cmd = _snakemake_cmd(tmp_path, monkeypatch, sbatch=True, ship_profile=False)
    assert cmd[1:] == ["--cores", "all"]


def test_snakemake_explicit_profile_wins_over_shipped(tmp_path, monkeypatch):
    """`--profile cubi-v1` replaces the shipped profile regardless of scheduler discovery."""
    cmd = _snakemake_cmd(tmp_path, monkeypatch, sbatch=False, ship_profile=True, profile="cubi-v1")
    assert cmd[1:] == ["--profile", "cubi-v1", "--executor", "local", "--cores", "all"]


@pytest.mark.parametrize(
    "engine,expected_tail",
    [
        ("snakemake", "--dry-run"),
        ("slurm", "--test-only"),
    ],
)
def test_submit_dry_run_reports_without_queueing(tmp_path: Path, monkeypatch, engine, expected_tail):
    """`--dry-run` must reach the engine and must not queue anything.

    Validating a kit before a large submission is the whole point, so the Slurm path must also skip the `finalize.sbatch` afterok chain — there is no array job id to depend on when nothing was submitted.
    """
    calls = []

    def _fake_run(cmd, check=True, cwd=None, **kwargs):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout="12345\n")

    monkeypatch.setattr("tvbo.run.workflow.kit.launch.subprocess.run", _fake_run)
    # Pretend the launcher is installed; keep the basename so argv[0] stays recognisable.
    monkeypatch.setattr("shutil.which", lambda n: f"/usr/bin/{n}")

    out = tmp_path / "kit"
    assert runner.invoke(app, ["workflow", engine, EXP, "--backend", "tvboptim", "-o", str(out)]).exit_code == 0
    r = runner.invoke(app, ["workflow", "submit", str(out), "--dry-run"])
    assert r.exit_code == 0, r.stdout

    submits = [c for c in calls if c and Path(c[0]).name in {"sbatch", "snakemake", "nextflow"}]
    assert submits, "expected submit to invoke the engine"
    assert expected_tail in submits[0], f"{expected_tail} missing from {submits[0]}"
    assert not any("--dependency=afterok" in a for c in submits for a in c)


def test_scalar_set_override_lands_as_one_bind(tmp_path: Path):
    """`--set container_binds=/data/cephfs-1` is ONE bind, not one per character.

    A `--set` override arrives as a string into a multivalued slot. Strings are iterable, so a naive `list()` expands `/data/cephfs-1` into 14 single-character binds and the emitted flag reads `--bind /,d,a,t,a,…` — which apptainer accepts as nonsense mounts rather than failing loudly.
    """
    from tvbo.specify.records import as_list

    assert as_list("/data/cephfs-1") == ["/data/cephfs-1"]
    assert as_list(["/a", "/b"]) == ["/a", "/b"]
    assert as_list(None) == []

    from tvbo.run.workflow.kit.snakemake import write_profile

    write_profile(tmp_path, {}, plan=_container_plan(binds=["/data/cephfs-1"]))
    cfg = (tmp_path / "profile" / "config.yaml").read_text()
    assert 'apptainer-args: "--bind /data/cephfs-1"' in cfg


def _container_plan(image="docker://ghcr.io/virtual-twin/tvbo:dev", binds=("/data/cephfs-1",), args=None):
    """Minimal stand-in for the container fields the profile writer reads."""
    from tvbo.run.workflow.planner import WorkflowPlan

    return SimpleNamespace(
        container=image,
        container_binds=list(binds),
        container_args=args,
        container_exec_flags=WorkflowPlan.container_exec_flags.fget(
            SimpleNamespace(container_binds=list(binds), container_args=args, gpu=False)
        ),
    )


def _layer_plan(container="/w/tvbo-dev.sif", reqs=({"package": "igl"},), binds=("/data/cephfs-1",), venv=None):
    """A plan-like stand-in exposing exactly what the layer templates read."""
    from tvbo.run.workflow.planner import WorkflowPlan

    p = SimpleNamespace(
        study_key="S",
        experiment_key="fig6",
        chunk=156,
        n_array_tasks=156,
        n_workflow_cells=1560,
        n_vectorize_cells=1560,
        vectorize_axes=[],
        workflow_axes=[],
        wildcards=[],
        overrides=[],
        container=container,
        container_binds=list(binds),
        container_args=None,
        gpu=False,
        requirements=list(reqs),
        experiment_selector=None,
        source_spec=None,
        out_dir="out/S/fig6",
        reference_root="out/S/fig6",
        run_spec="experiment:fig6",
        backend=Backend.of("tvboptim"),
        engine_block={
            "partition": "medium",
            "mem": "16G",
            "time": "02:00:00",
            "cpus_per_task": 4,
            **({"venv": venv} if venv else {}),
        },
    )
    for prop in ("pip_specs", "needs_env_layer", "needs_container_layer", "container_extras_venv", "container_exec_flags"):
        setattr(p, prop, getattr(WorkflowPlan, prop).fget(p))
    return p


def test_env_layer_provisions_requirements_container_or_not():
    """Requirements need provisioning wherever the tasks run: `needs_env_layer` is true as soon as requirements exist (a native venv, or one layered on a container). The narrower `needs_container_layer` only fires when a container is ALSO declared (the Slurm --env path); with requirements but no container it stays a native venv.

    A provided run venv (`slurm.venv`) IS the environment: a `--system-site-packages` venv layered on it does not chain, so pip would re-resolve the whole stack (a CPU jaxlib shadowing `jax[cuda]`). Trust the venv and emit no setup.sh.
    """
    assert _layer_plan().needs_env_layer is True
    assert _layer_plan(container=None).needs_env_layer is True  # native venv
    assert _layer_plan(reqs=()).needs_env_layer is False  # nothing to provision
    assert _layer_plan(venv="/w/tvbo-cuda").needs_env_layer is False
    assert _layer_plan(venv="/w/tvbo-cuda", container=None).needs_env_layer is False

    assert _layer_plan().needs_container_layer is True
    assert _layer_plan(container=None).needs_container_layer is False  # no image to layer onto
    assert _layer_plan(reqs=()).needs_container_layer is False


def test_concrete_container_reference_passes_through_unchanged():
    """A pinned image — local .sif path or a tagged/digested registry ref — is the author's exact choice and must survive resolution verbatim."""
    from tvbo.run.workflow.containers import resolve_container_ref

    for ref in (
        "~/work/tvbo-dev.sif",
        "/abs/img.simg",
        "tvbo-dev.sif",
        "docker://ghcr.io/virtual-twin/tvbo:dev",
        "docker://ghcr.io/virtual-twin/tvbo:0.5.3",
        "docker://ghcr.io/virtual-twin/tvbo@sha256:abc",
        "oras://ghcr.io/virtual-twin/tvbo-sif:0.5.3",
        "library://virtual-twin/tvbo/tvbo:0.5.3",
        "docker-daemon:tvbo:dev",
    ):
        assert resolve_container_ref(ref) == ref


def test_a_registry_reference_without_a_transport_is_pulled_as_a_docker_image(monkeypatch, tmp_path):
    """`ghcr.io/org/tvbo:0.7.0` is how Docker spells an image, but Singularity reads a name with no transport as a local file path, so the kit gets `docker://` in front; a local image file with no recognised suffix still passes through."""
    from tvbo.run.workflow.containers import resolve_container_ref

    monkeypatch.setenv("TVBO_CONTAINER_TAG", "9.9.9")
    assert resolve_container_ref("ghcr.io/the-virtual-brain/tvbo:0.7.0") == "docker://ghcr.io/the-virtual-brain/tvbo:0.7.0"
    assert resolve_container_ref("ghcr.io/virtual-twin/tvbo@sha256:abc") == "docker://ghcr.io/virtual-twin/tvbo@sha256:abc"
    assert resolve_container_ref("ghcr.io/virtual-twin/tvbo") == "docker://ghcr.io/virtual-twin/tvbo:9.9.9"
    local = tmp_path / "tvbo-image"
    local.write_bytes(b"")
    monkeypatch.chdir(tmp_path)
    assert resolve_container_ref("tvbo-image") == "tvbo-image"


def test_unpinned_reference_resolves_to_version_matched_image(monkeypatch):
    """A reference that leaves the version open — the symbolic `tvbo`, or tvbo's own repository with no tag — pulls the image matching the running CLI, so the kit runs the tvbo it was emitted with instead of failing to resolve."""
    from tvbo.run.workflow.containers import resolve_container_ref

    monkeypatch.delenv("TVBO_CONTAINER", raising=False)
    monkeypatch.delenv("TVBO_CONTAINER_IMAGE", raising=False)
    monkeypatch.setenv("TVBO_CONTAINER_TAG", "9.9.9")
    want = "docker://ghcr.io/virtual-twin/tvbo:9.9.9"
    assert resolve_container_ref("tvbo") == want
    assert resolve_container_ref("default") == want
    assert resolve_container_ref("docker://ghcr.io/virtual-twin/tvbo") == want


@pytest.mark.parametrize(
    "ref, want",
    [
        ("ubuntu", "docker://ubuntu"),
        ("docker://rocker/r-ver", "docker://rocker/r-ver"),
        ("ghcr.io/some-lab/tvbo", "docker://ghcr.io/some-lab/tvbo"),
        ("ghcr.io/virtual-twin/tvbo-sif", "docker://ghcr.io/virtual-twin/tvbo-sif"),
    ],
)
def test_a_third_party_reference_without_a_tag_keeps_the_registry_default(monkeypatch, ref, want):
    """The tvbo version is a tag only tvbo's own image carries, so any other untagged reference, a repository that merely ends in `tvbo` included, is pulled at the registry's default tag rather than at a tag that does not exist."""
    from tvbo.run.workflow.containers import resolve_container_ref

    monkeypatch.delenv("TVBO_CONTAINER_IMAGE", raising=False)
    monkeypatch.setenv("TVBO_CONTAINER_TAG", "9.9.9")
    assert resolve_container_ref(ref) == want


def test_a_configured_tvbo_repository_is_tvbos_own_image(monkeypatch):
    """`TVBO_CONTAINER_IMAGE` names where tvbo's image lives, so an untagged reference to it gets the version tag, and the canonical repository keeps getting it too."""
    from tvbo.run.workflow.containers import resolve_container_ref

    monkeypatch.setenv("TVBO_CONTAINER_IMAGE", "mirror.local/tvbo")
    monkeypatch.setenv("TVBO_CONTAINER_TAG", "9.9.9")
    assert resolve_container_ref("mirror.local/tvbo") == "docker://mirror.local/tvbo:9.9.9"
    assert resolve_container_ref("ghcr.io/virtual-twin/tvbo") == "docker://ghcr.io/virtual-twin/tvbo:9.9.9"
    assert resolve_container_ref("ubuntu") == "docker://ubuntu"


def test_no_container_means_none_even_with_requirements():
    """Requirements do NOT force a container: an undeclared container stays None (the deps are provisioned into a native venv by setup.sh), and no container + no requirements is a bare run. The `container` field alone chooses the substrate."""
    from tvbo.run.workflow.containers import resolve_container_ref

    assert resolve_container_ref(None) is None
    assert resolve_container_ref("") is None


def test_full_container_env_override_wins_verbatim(monkeypatch):
    """TVBO_CONTAINER supplies a complete reference — a site mirror, a pinned digest — that overrides both the default repository and tag."""
    from tvbo.run.workflow.containers import resolve_container_ref

    monkeypatch.setenv("TVBO_CONTAINER", "docker://mirror.local/tvbo:pinned")
    assert resolve_container_ref("tvbo") == "docker://mirror.local/tvbo:pinned"


def test_a_reader_of_an_experiment_plugs_into_its_rule_rather_than_its_paths():
    """A figure that reads an experiment names that experiment's rule output, never a restated path, so moving where the rule writes cannot desync the reader. A sweep fanned over some of its axes is its gather rule's output, the one container a reader opens, and one fanned over every axis the ``expand()`` of its cells; a per-subject fan-out is the ``expand()`` of the rule's output pattern over the subjects; a group run is the rule's output."""
    from tvbo.run.workflow.outputs import rule_output_expr

    fanned = {
        "key": "41",
        "rule_name": "exp_41",
        "result_stem": "exp-41_desc-Kuramoto_result",
        "axes": [
            {"name": "a", "parameter": "K.a", "values": [1, 2]},
            {"name": "conduction_speed", "parameter": "network.conduction_speed", "values": [6]},
        ],
        "vectorized": True,
    }
    assert rule_output_expr(fanned) == "rules.exp_41_gather.output"
    assert rule_output_expr({**fanned, "vectorized": False}) == (
        "expand(rules.exp_41.output[0], a=EXP_41_A, conduction_speed=EXP_41_CONDUCTION_SPEED)"
    )

    cohort = {
        "key": "30",
        "rule_name": "exp_30",
        "result_stem": "exp-30_result",
        "axes": [{"name": "subject", "parameter": "dataset.active_subject", "values": ["a", "b"]}],
    }
    assert rule_output_expr(cohort) == "expand(rules.exp_30.output[0], subject=EXP_30_SUBJECT)"

    group = {"key": "9", "rule_name": "exp_9", "result_stem": "exp-9_result", "axes": []}
    assert rule_output_expr(group) == "rules.exp_9.output"


def test_setup_sh_layers_requirements_onto_the_image_via_system_site_venv():
    """setup.sh must build the venv WITH --system-site-packages (so pip installs only the delta and reuses the image's packages) and install with the IMAGE's own pip (so a native wheel like igl is ABI-correct) — not rebuild the SIF."""
    from tvbo.run.workflow.kit.written import render_kit_template

    sh = render_kit_template("setup.sh.mako", plan=_layer_plan())
    assert "python -m venv --system-site-packages" in sh
    assert "/w/tvbo-dev.sif" in sh and "--bind /data/cephfs-1" in sh
    # install runs through the container's interpreter, into the venv
    assert "singularity exec" in sh and '${VENV}/bin/pip" install' in sh
    assert 'VENV=".tvbo-extras-venv"' in sh and "-r requirements.txt" in sh


def test_setup_sh_provisions_a_native_venv_when_no_container():
    """With requirements but NO container, setup.sh builds a NATIVE --system-site-packages venv (no `singularity exec` prefix) — so `tvbo workflow submit` provisions the study's deps on the host with no manual `pip install`."""
    from tvbo.run.workflow.kit.written import render_kit_template

    sh = render_kit_template("setup.sh.mako", plan=_layer_plan(container=None, binds=()))
    assert "python -m venv --system-site-packages" in sh
    assert "-r requirements.txt" in sh and 'VENV=".tvbo-extras-venv"' in sh
    assert "singularity exec" not in sh  # native: no container to exec into
    assert ".sif" not in sh


def test_snakemake_rule_prepends_the_native_venv_to_pythonpath():
    """A native run (no container) still prepends the requirements venv to PYTHONPATH — the Snakemake prepend is a plain shell export, substrate-agnostic — so a host observation's `import igl` resolves without any manual install."""
    from tvbo.run.workflow.kit.written import render_kit_template

    ep = {
        "key": "fig6",
        "rule_name": "exp_fig6",
        "spec_relpath": "spec/fig6/experiment.yaml",
        "select": None,
        "backend": "tvboptim",
        "out_dir": "results",
        "reference_root": "results",
        "result_stem": "result",
        "container": None,
        "needs_env_layer": True,
        "extras_venv": ".tvbo-extras-venv",
        "block": {},
        "axes": [],
        "depends_on": [],
    }
    smk = render_kit_template("study.smk.mako", study_spec="spec/study.yaml", exp_plans=[ep], block={}, bundled_code=False)
    assert "export PYTHONPATH=$(echo .tvbo-extras-venv/lib/python*/site-packages):" in smk
    assert "container:" not in smk  # native: no container directive


def test_run_sbatch_exposes_the_layer_via_pythonpath_and_guards_on_setup():
    """Each task must see the layered deps (PYTHONPATH into the venv site-packages) and fail loudly if setup.sh was never run, rather than crashing mid-import on the node."""
    from tvbo.run.workflow.kit.written import render_kit_template

    sb = render_kit_template(
        "run.sbatch.mako", plan=_layer_plan(), block=_layer_plan().engine_block, spec_relpath=None, bundled_code=False
    )
    assert 'if [ ! -d "${TVBO_EXTRAS}" ]' in sb  # guard: setup.sh must run first
    assert 'TVBO_EXTRAS=$(echo "$(pwd)/.tvbo-extras-venv"/lib/python*/site-packages)' in sb
    assert '--env PYTHONPATH="${TVBO_EXTRAS}${PYTHONPATH:+:$PYTHONPATH}"' in sb
    assert "singularity exec" in sb and "tvbo run" in sb


def test_snakemake_rule_prepends_the_container_layer_to_pythonpath():
    """The Snakemake fan-out runs each cell's `tvbo run` INSIDE the container, so the layered deps (setup.sh's venv) must reach it via PYTHONPATH on every rule — this is the per-cell path a host (igl) observation needs, where slurm's --shard vmaps a chunk.

    Double braces survive Snakemake's `.format()` (single braces are wildcards).
    """
    from tvbo.run.workflow.kit.written import render_kit_template

    ep = {
        "key": "fig6",
        "rule_name": "exp_fig6",
        "spec_relpath": "spec/fig6/experiment.yaml",
        "select": None,
        "backend": "tvboptim",
        "out_dir": "results",
        "reference_root": "results",
        "result_stem": "result",
        "container": "/w/tvbo-dev.sif",
        "needs_env_layer": True,
        "extras_venv": ".tvbo-extras-venv",
        "block": {},
        "axes": [],
        "depends_on": [],
    }
    smk = render_kit_template("study.smk.mako", study_spec="spec/study.yaml", exp_plans=[ep], block={}, bundled_code=False)
    assert ('"export PYTHONPATH=$(echo .tvbo-extras-venv/lib/python*/site-packages):${{PYTHONPATH:-}} && "') in smk
    # the layer precedes the run and the rule execs in the image
    assert smk.index("PYTHONPATH=$(echo .tvbo-extras") < smk.index("tvbo run spec/fig6")
    assert "container:" in smk and "/w/tvbo-dev.sif" in smk


def test_a_venv_rule_opts_out_of_the_study_global_container():
    """Mixed study — most experiments containerized, one declaring a venv. The venv rule must emit `container: None` to opt out of the study-wide `container:`, else apptainer deployment wraps its venv activation in the image and the image's interpreter shadows the venv."""
    from tvbo.run.workflow.kit.written import render_kit_template

    img = {
        "key": "30",
        "rule_name": "exp_30",
        "spec_relpath": "spec/30/experiment.yaml",
        "select": None,
        "backend": "tvboptim",
        "out_dir": "results",
        "reference_root": "results",
        "result_stem": "result",
        "container": "docker://img:dev",
        "needs_env_layer": False,
        "extras_venv": None,
        "block": {},
        "axes": [],
        "depends_on": [],
    }
    venv = {**img, "key": "34", "rule_name": "exp_34", "spec_relpath": "spec/34/experiment.yaml", "container": None}
    smk = render_kit_template(
        "study.smk.mako", study_spec="spec/study.yaml", exp_plans=[img, venv], block={}, bundled_code=False
    )
    assert 'container: "docker://img:dev"' in smk  # study-wide global (keyed on the first experiment)
    assert "    container:\n        None" in smk  # the venv rule opts out
    assert smk.count("    container:\n") == 1  # the containerized rule inherits the global, no directive of its own


def test_snakemake_fans_a_model_param_axis_via_pin_not_set():
    """A fanned exploration axis must emit `--pin`, not `--set`: `--pin` sets the base parameter AND drops the axis so the cell is a single point (its host observation lands there), whereas `--set` on a swept model param neither resolves nor collapses the sweep.

    The dataset subject axis keeps `--subject`.
    """
    from tvbo.run.workflow.kit.written import render_kit_template

    ep = {
        "key": "fig6",
        "rule_name": "exp_fig6",
        "spec_relpath": "spec/fig6/experiment.yaml",
        "select": None,
        "backend": "tvboptim",
        "out_dir": "results",
        "reference_root": "results",
        "result_stem": "result",
        "container": None,
        "block": {},
        "depends_on": [],
        "axes": [
            {"name": "omega_mean_hz", "parameter": "Kuramoto.omega_mean_hz", "values": [10, 20]},
            {"name": "conduction_speed", "parameter": "network.conduction_speed", "values": [3, 6]},
        ],
    }
    smk = render_kit_template("study.smk.mako", study_spec="spec/study.yaml", exp_plans=[ep], block={}, bundled_code=False)
    assert "--pin=Kuramoto.omega_mean_hz={wildcards.omega_mean_hz}" in smk
    assert "--pin=network.conduction_speed={wildcards.conduction_speed}" in smk
    assert "--set=" not in smk


def test_snakemake_fanned_parameter_experiment_is_spec_only(tmp_path: Path):
    """A workflow-fanned `parameters` sweep (one `--pin` per cell — e.g. a per-cell host observation) must NOT be frozen. A frozen script bakes the model/coupling params at one point and hardcodes the whole grid, so the per-cell `--pin` never reaches them: every cell re-runs the entire grid and a non-jittable host observation traces inside it (TracerArrayConversionError, the Koller exp-41 failure). Such an experiment emits spec-only — no frozen script and no `--rendered`, so it re-renders per cell (where the pin collapses the exploration to the pinned point) even if the kit was packed `--code-source frozen`."""
    out = tmp_path / "kit"
    spec = _sweep_recipe(tmp_path)
    r = runner.invoke(app, ["workflow", "snakemake", str(spec), "--backend", "tvb", "-o", str(out), "--code-source", "frozen"])
    assert r.exit_code == 0, r.stdout
    assert not (out / "scripts").exists(), "a fanned-parameter experiment must not freeze a script"
    smk = (out / "Snakefile").read_text()
    assert "--rendered" not in smk, "the fanned rule must re-render per cell, never run a frozen script"
    assert "tvbo run spec/" in smk and "--pin=" in smk


_FANNED_WORKFLOW_RECIPE = """
id: 200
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
  nodes: [{id: 0, label: r0}, {id: 1, label: r1}]
  edges: [{source: 0, target: 1, weight: 0.5}, {source: 1, target: 0, weight: 0.5}]
integration: {method: RungeKutta4thOrder, duration: 10.0, step_size: 1.0, transient_time: 0.0}
explorations:
  sweep:
    name: sweep
    mode: product
    space:
      - {parameter: Kuramoto.omega, explored_values: [0.05, 0.06, 0.07]}
workflow:
  distribute:
    workflow: [Kuramoto.omega]
"""


def _sweep_recipe(tmp_path: Path, *axes: str) -> Path:
    """`_FANNED_WORKFLOW_RECIPE` written without its placement, its sweep over *axes* as well."""
    omega = "      - {parameter: Kuramoto.omega, explored_values: [0.05, 0.06, 0.07]}\n"
    recipe = tmp_path / "sweep.yaml"
    recipe.write_text(
        _FANNED_WORKFLOW_RECIPE.partition("workflow:")[0].replace(omega, omega + "".join(f"      - {axis}\n" for axis in axes))
    )
    return recipe


def test_slurm_rejects_explicit_per_cell_workflow_fanout(tmp_path: Path):
    """The slurm array shards + vectorizes a sweep — it has no per-cell `--pin` fan-out.

    An experiment that EXPLICITLY declares `distribute.workflow` over model params asked for per-cell fan-out (e.g. a non-jittable host observation per cell); slurm would silently vectorize it, tracing the host obs inside the vmap (the exp-41 crash). The slurm emitter fails fast and points at snakemake — and the SAME recipe emits cleanly via snakemake (spec-only, one --pin per cell).
    """
    recipe = tmp_path / "fanned.yaml"
    recipe.write_text(_FANNED_WORKFLOW_RECIPE)

    r = runner.invoke(app, ["workflow", "slurm", str(recipe), "--backend", "tvb", "-o", str(tmp_path / "slurm")])
    assert r.exit_code != 0
    combined = (r.stdout or "") + (r.stderr or "")
    assert "snakemake" in combined and "distribute.workflow" in combined
    assert not (tmp_path / "slurm" / "run.sbatch").exists()

    r2 = runner.invoke(app, ["workflow", "snakemake", str(recipe), "--backend", "tvb", "-o", str(tmp_path / "smk")])
    assert r2.exit_code == 0, r2.stdout
    assert not (tmp_path / "smk" / "scripts").exists()
    assert "--pin=" in (tmp_path / "smk" / "Snakefile").read_text()


def test_submit_provisions_the_container_layer_before_submitting(tmp_path, monkeypatch):
    """`tvbo workflow submit <archive>` must run setup.sh itself, so the whole cluster step is one command (no manual `bash setup.sh`). A layer failure aborts the submit."""
    from tvbo.run.workflow.kit.launch import provision_env_layer

    kit = tmp_path / "kit"
    kit.mkdir()
    (kit / "setup.sh").write_text("#!/bin/bash\necho layered\n")
    calls = []
    monkeypatch.setattr(
        "tvbo.run.workflow.kit.launch.subprocess.run",
        lambda *a, **k: calls.append((a, k)) or type("R", (), {"returncode": 0})(),
    )
    provision_env_layer(kit, dry_run=False)
    assert calls and calls[0][0][0] == ["bash", "setup.sh"] and calls[0][1]["cwd"] == str(kit)


def test_submit_without_a_layer_provisions_nothing(tmp_path, monkeypatch):
    """No setup.sh (kit declares no layer) → submit runs nothing extra."""
    from tvbo.run.workflow.kit.launch import provision_env_layer

    ran = []
    monkeypatch.setattr("tvbo.run.workflow.kit.launch.subprocess.run", lambda *a, **k: ran.append(a))
    provision_env_layer(tmp_path, dry_run=False)  # empty dir, no setup.sh
    assert not ran


def test_snakemake_rule_without_layer_has_no_pythonpath_injection():
    """The layer is strictly opt-in: an experiment that declares no layer emits a bare rule."""
    from tvbo.run.workflow.kit.written import render_kit_template

    ep = {
        "key": "e",
        "rule_name": "exp_e",
        "spec_relpath": "spec/e/experiment.yaml",
        "select": None,
        "backend": "tvboptim",
        "out_dir": "results",
        "reference_root": "results",
        "result_stem": "result",
        "container": None,
        "block": {},
        "axes": [],
        "depends_on": [],
    }
    smk = render_kit_template("study.smk.mako", study_spec="spec/study.yaml", exp_plans=[ep], block={}, bundled_code=False)
    assert ".tvbo-extras-venv" not in smk


def test_no_container_layer_means_no_pythonpath_injection():
    """Without a container the run line stays bare — the layer is strictly opt-in."""
    from tvbo.run.workflow.kit.written import render_kit_template

    plan = _layer_plan(container=None)
    sb = render_kit_template("run.sbatch.mako", plan=plan, block=plan.engine_block, spec_relpath=None, bundled_code=False)
    assert "TVBO_EXTRAS" not in sb and "--env PYTHONPATH" not in sb
    assert "singularity exec" not in sb


def test_profile_carries_container_binds(tmp_path: Path):
    """``container_binds`` is what makes the container usable at a site.

    A container sees only ``$HOME`` and ``$PWD`` by default, so a home directory that symlinks into another filesystem dangles inside it — and a library that touches such a path at import time fails before the task starts. The binds reach the run as ``apptainer-args``.
    """
    from tvbo.run.workflow.kit.snakemake import write_profile

    write_profile(tmp_path, {"partition": "medium"}, plan=_container_plan())
    cfg = (tmp_path / "profile" / "config.yaml").read_text()
    assert 'apptainer-args: "--bind /data/cephfs-1"' in cfg
    assert "slurm_partition: medium" in cfg


@pytest.mark.parametrize(
    "mem,mib",
    [
        ("8G", 8192),  # binary, not 8000 — Slurm's --mem=8G is 8 GiB
        ("8GB", 8192),
        ("128G", 131072),
        ("512M", 512),
        ("1T", 1048576),  # every sbatch suffix parses; an unknown one used to vanish
        ("2000", 2000),  # bare number is already MiB
        ("512K", 1),  # sub-mebibyte rounds up; 0 would reserve nothing
        (None, None),
        ("garbage", None),
        ("8X", None),  # unrecognised suffix -> None, never a wrong number
    ],
)
def test_mem_mb_uses_binary_units_and_every_sbatch_suffix(mem, mib):
    """A declared memory size must reach Slurm as the size that was declared.

    Two failure modes this pins: a decimal conversion under-reserves against a binary ``--mem`` and OOM-kills a task sized to its own limit, and an unrecognised suffix returning None drops the resource entirely so the job silently inherits the partition default.
    """
    from tvbo.run.workflow.resources import mem_mb

    assert mem_mb(mem) == mib


def test_bind_paths_survive_spaces_and_commas():
    """Binds reach the runtime as distinct, shell-safe arguments.

    A comma cannot be escaped inside one ``--bind``, and the Slurm emitters splice these flags straight into a command line — so comma-joining or leaving a space unquoted turns one bind into two bogus arguments.
    """
    from tvbo.run.workflow.planner import WorkflowPlan

    flags = WorkflowPlan.container_exec_flags.fget(
        SimpleNamespace(container_binds=["/data/cephfs-1", "/my scratch"], container_args=None, gpu=False)
    )
    assert flags == "--bind /data/cephfs-1 --bind '/my scratch'"


def test_profile_quotes_container_args_containing_a_quote():
    """`container_args` is the verbatim escape hatch, so it may contain a quote.

    Interpolated raw into a double-quoted YAML scalar it closes the scalar early and the whole profile fails to parse.
    """
    import tempfile

    import yaml

    from tvbo.run.workflow.kit.snakemake import write_profile

    with tempfile.TemporaryDirectory() as td:
        plan = _container_plan(binds=["/data"], args='--env FOO="bar"')
        write_profile(Path(td), {"partition": "medium"}, plan=plan)
        cfg = yaml.safe_load((Path(td) / "profile" / "config.yaml").read_text())
    assert cfg["apptainer-args"] == '--bind /data --env FOO="bar"'


def test_profile_omits_default_resources_when_nothing_to_put_in_it():
    """A `default-resources:` key whose only content is a comment parses as null."""
    import tempfile

    import yaml

    from tvbo.run.workflow.kit.snakemake import write_profile

    with tempfile.TemporaryDirectory() as td:
        write_profile(Path(td), {}, plan=_container_plan(image=None))
        cfg = yaml.safe_load((Path(td) / "profile" / "config.yaml").read_text())
    assert "default-resources" not in cfg


def test_per_experiment_partition_reaches_its_own_rule():
    """Partition is declarable per experiment, so it cannot live only in the profile.

    The profile carries one study-wide default; an experiment that overrides it (a long sweep needing a longer-walltime partition) must carry its own, or it is submitted to a sibling's partition and killed at that partition's cap.
    """
    from tvbo.run.workflow.kit.written import render_kit_template

    def ep(key, block):
        return {
            "key": key,
            "rule_name": f"exp_{key}",
            "spec_relpath": f"spec/{key}/experiment.yaml",
            "select": None,
            "backend": "tvboptim",
            "out_dir": "results",
            "reference_root": "results",
            "result_stem": "result",
            "container": None,
            "block": block,
            "axes": [],
            "depends_on": [],
        }

    smk = render_kit_template(
        "study.smk.mako",
        study_spec="spec/study.yaml",
        block={},
        bundled_code=False,
        exp_plans=[ep("1", {"partition": "short"}), ep("30", {"partition": "medium", "time": "24:00:00"})],
    )
    long_rule = smk[smk.index("rule exp_30:") :]
    assert 'slurm_partition="medium"' in long_rule
    assert 'slurm_partition="short"' not in long_rule


def test_snakemake_rule_activates_declared_venv_and_modules():
    """A rule's shell runs in a clean shell on the compute node.

    The kit is emitted by one interpreter and executed by another, so a declared `venv:`/`modules:` must be activated inside the rule or the job dies on `tvbo: command not found` seconds after it starts. The Slurm emitter has always done this; the Snakemake emitter silently ignored both.
    """
    from tvbo.run.workflow.kit.written import render_kit_template

    smk = render_kit_template(
        "study.smk.mako",
        study_spec="spec/study.yaml",
        block={},
        bundled_code=False,
        exp_plans=[
            {
                "key": "30",
                "rule_name": "exp_30",
                "spec_relpath": "spec/30/experiment.yaml",
                "select": None,
                "backend": "tvboptim",
                "out_dir": "results",
                "reference_root": "results",
                "result_stem": "result",
                "container": None,
                "axes": [],
                "depends_on": [],
                "block": {"venv": "/work/env", "modules": ["python/3.12"], "setup": ["export FOO=1"]},
            }
        ],
    )
    shell = smk[smk.index("    shell:") :]
    assert "module load python/3.12 && " in shell
    assert "source /work/env/bin/activate && " in shell
    # Order matters: modules, then venv, then setup.
    assert shell.index("module load") < shell.index("source /work/env") < shell.index("export FOO=1")


def test_venv_path_with_a_space_is_shell_quoted():
    """An unquoted path splits into two shell words and `source` reads the wrong file."""
    from tvbo.run.workflow.kit.written import render_kit_template

    smk = render_kit_template(
        "study.smk.mako",
        study_spec="spec/study.yaml",
        block={},
        bundled_code=False,
        exp_plans=[
            {
                "key": "30",
                "rule_name": "exp_30",
                "spec_relpath": "spec/30/experiment.yaml",
                "select": None,
                "backend": "tvboptim",
                "out_dir": "results",
                "reference_root": "results",
                "result_stem": "result",
                "container": None,
                "axes": [],
                "depends_on": [],
                "block": {"venv": "/work/my env"},
            }
        ],
    )
    assert "source '/work/my env'/bin/activate && " in smk


def test_experiment_override_does_not_clear_inherited_list():
    """An override replaces only the slots its author filled in.

    LinkML gives an unfilled multivalued slot an empty list, not None — so an experiment that overrides just its walltime still carries `container_binds: []`. Merged naively that wipes the study's binds, and only that experiment's tasks run unbound: they die at import time, far from the walltime override that caused it.
    """
    from types import SimpleNamespace as NS

    from tvbo.run.workflow.config import merge_workflow_spec

    study = NS(workflow=NS(container="img", container_binds=["/data/cephfs-1"], container_args=None, requirements=[]))
    exp = NS(workflow=NS(container=None, container_binds=[], container_args=None, requirements=[], slurm=NS(time="48:00:00")))

    merged = merge_workflow_spec(study, exp)
    assert merged["container_binds"] == ["/data/cephfs-1"]
    assert merged["container"] == "img"
    assert merged["slurm"]["time"] == "48:00:00"


def test_nextflow_enables_the_container_runtime(tmp_path: Path):
    """A process's image is inert unless a runtime is switched on, and both are configuration: Nextflow reads them from ``nextflow.config``, never from the pipeline script.

    Without `singularity.enabled` Nextflow runs the task on the bare host and the declared image — and every bind — is silently ignored. The kit's own directory is bound with the declared paths, because a task reads and writes the results tree there.
    """
    out = tmp_path / "kit"
    image = "docker://ghcr.io/virtual-twin/tvbo:dev"
    sets = ["--set", f"container={image}", "--set", "container_binds=/data/cephfs-1"]
    r = runner.invoke(app, ["workflow", "nextflow", EXP, "--backend", "tvboptim", "-o", str(out), *sets])
    assert r.exit_code == 0, r.stdout
    config = (out / "nextflow.config").read_text()
    assert f"        container = '{image}'\n" in config
    assert "singularity.enabled = true" in config
    assert 'singularity.runOptions = "--bind ${projectDir} --bind /data/cephfs-1"' in config
    nf = (out / "main.nf").read_text()
    assert "singularity" not in nf and "container" not in nf


def test_profile_accepts_prebuilt_image_path(tmp_path: Path):
    """A path to an image already built on the target is a valid ``container``.

    It pins the exact image and needs no pull, which is why the schema carries no staging-directory slot: where a registry reference gets materialised is a run-time concern (``--apptainer-prefix``), not part of the study.
    """
    from tvbo.run.workflow.kit.snakemake import write_profile

    plan = _container_plan(image="/data/containers/tvbo-dev.sif")
    write_profile(tmp_path, {}, plan=plan)
    cfg = (tmp_path / "profile" / "config.yaml").read_text()
    assert "software-deployment-method:\n  - apptainer" in cfg
    assert 'apptainer-args: "--bind /data/cephfs-1"' in cfg
    assert "apptainer-prefix" not in cfg


def test_profile_omits_apptainer_keys_when_no_container(tmp_path: Path):
    """No `container:` directive means no Apptainer section to configure."""
    from tvbo.run.workflow.kit.snakemake import write_profile

    write_profile(tmp_path, {}, plan=_container_plan(image=None))
    cfg = (tmp_path / "profile" / "config.yaml").read_text()
    assert "apptainer" not in cfg


def test_study_readme_covers_every_experiment():
    """A whole-study README must describe the whole study, not its last experiment.

    A kit freezes each experiment in a loop, and a README written from the loop variable would announce an 18-experiment kit as its final experiment with ``workflow cells: 1``.
    """
    from types import SimpleNamespace as NS

    from tvbo.run.workflow.kit.written import write_readme

    def plan(key, jobs, vec_cells):
        return NS(
            study_key="Koller2024",
            experiment_key=key,
            backend=Backend.of("tvboptim"),
            container=None,
            n_workflow_cells=jobs,
            n_vectorize_cells=vec_cells,
            chunk=1,
            n_array_tasks=1,
            vectorize_axes=[],
            workflow_axes=[NS(name="K")],
            overrides=[],
            subject_selection_text="",
        )

    # Exp 40/48 vectorize their whole 4x39x10 grid into one job; exp 52 is a single run.
    plans = [plan("40", 1, 1560), plan("48", 1, 1560), plan("52", 1, 1)]

    import tempfile

    with tempfile.TemporaryDirectory() as td:
        out = Path(td)
        write_readme(
            out, engine="snakemake", plans=plans, script_relpath=None, spec_layout="spec/<experiment>/experiment.yaml"
        )
        readme = (out / "README.md").read_text()

    # Titled by the study, never "study / <last experiment>".
    assert readme.startswith("# Koller2024\n")
    assert "# Koller2024 / 52" not in readme
    # Every experiment is named, and the cell count is the total, not the last one's.
    for key in ("40", "48", "52"):
        assert f"`{key}`" in readme
    assert "experiments   : 3" in readme
    # A vectorized grid must not be reported as a single cell: 3 jobs, 3121 sims.
    assert "3121 simulation cells" in readme
    assert "| `40` | 1 | 1560 |" in readme


def test_workflow_slurm_emits_kit(tmp_path: Path):
    out = tmp_path / "kit"
    r = runner.invoke(app, ["workflow", "slurm", EXP, "--backend", "tvboptim", "-o", str(out)])
    assert r.exit_code == 0, r.stdout
    assert (out / "run.sbatch").is_file()
    sbatch = (out / "run.sbatch").read_text()
    assert sbatch.startswith("#!/bin/bash")
    assert "#SBATCH --array=" in sbatch


def test_workflow_slurm_emits_env_exports(tmp_path: Path):
    out = tmp_path / "kit"
    r = runner.invoke(
        app,
        [
            "workflow",
            "slurm",
            EXP,
            "--backend",
            "tvboptim",
            "-o",
            str(out),
            "--set",
            "slurm.env.XLA_PYTHON_CLIENT_PREALLOCATE=false",
            "--set",
            "slurm.env.OMP_NUM_THREADS=1",
        ],
    )
    assert r.exit_code == 0, r.stdout
    sbatch = (out / "run.sbatch").read_text()
    # Values are shell-quoted (shlex.quote): safe tokens need no quotes.
    assert "export XLA_PYTHON_CLIENT_PREALLOCATE=false" in sbatch
    assert "export OMP_NUM_THREADS=1" in sbatch


def test_env_set_merges_by_name_not_replace():
    """--set slurm.env.X overrides one var in a YAML env list, keeping the rest.

    Guards the GPU footgun: a YAML env: [{name,value}] list and a --set mapping must merge by name, else overriding one XLA flag silently drops the others (e.g. losing XLA_PYTHON_CLIENT_PREALLOCATE=false grabs all VRAM on GPU).
    """
    from tvbo.run.workflow.config import _normalize_env, canonicalize_engine_maps
    from tvbo.specify.records import deep_merge

    yaml_side = canonicalize_engine_maps(
        {
            "slurm": {
                "env": [
                    {"name": "XLA_PYTHON_CLIENT_PREALLOCATE", "value": "false"},
                    {"name": "XLA_FLAGS", "value": "--host_device_count=1"},
                ]
            }
        }
    )
    cli_side = {"slurm": {"env": {"XLA_FLAGS": ""}}}  # --set slurm.env.XLA_FLAGS=""
    merged = deep_merge(yaml_side, cli_side)["slurm"]["env"]
    names = {e["name"]: e["value"] for e in _normalize_env(merged)}
    assert names["XLA_PYTHON_CLIENT_PREALLOCATE"] == "false"  # preserved
    assert names["XLA_FLAGS"] == "''"  # overridden (empty, quoted)


def test_workflow_nextflow_emits_kit(tmp_path: Path):
    out = tmp_path / "kit"
    r = runner.invoke(app, ["workflow", "nextflow", EXP, "--backend", "tvboptim", "-o", str(out)])
    assert r.exit_code == 0, r.stdout
    nf = (out / "main.nf").read_text()
    assert "nextflow.enable.dsl = 2" in nf
    assert re.search(r"^process \w*exp_\w+ \{$", nf, re.M)
    assert (out / "plan_revision.txt").is_file()


@pytest.mark.parametrize(
    "engine,artefact,opt_needle,env_needle",
    [
        ("slurm", "run.sbatch", "#SBATCH --qos=normal", "export OMP_NUM_THREADS=2"),
        ("snakemake", "Snakefile", 'slurm_partition="gpu"', "export OMP_NUM_THREADS=2 &&"),
        ("nextflow", "main.nf+nextflow.config", "        clusterOptions = '--gres=gpu:1'\n", "export OMP_NUM_THREADS=2"),
    ],
)
def test_env_and_options_render_across_engines(tmp_path, engine, artefact, opt_needle, env_needle):
    """Env + options are name-keyed passthroughs rendered by every engine's emitter, each in its native form (Slurm #SBATCH / Snakemake resources / Nextflow process)."""
    opt = {"slurm": "qos=normal", "snakemake": "slurm_partition=gpu", "nextflow": "clusterOptions=--gres=gpu:1"}[engine]
    out = tmp_path / "kit"
    r = runner.invoke(
        app,
        [
            "workflow",
            engine,
            EXP,
            "--backend",
            "tvboptim",
            "-o",
            str(out),
            "--set",
            f"{engine}.env.OMP_NUM_THREADS=2",
            "--set",
            f"{engine}.options.{opt}",
        ],
    )
    assert r.exit_code == 0, r.stdout
    text = "".join((out / name).read_text() for name in artefact.split("+"))
    assert opt_needle in text
    assert env_needle in text


def test_frozen_spec_captures_merged_workflow_for_reproducibility(tmp_path: Path):
    """The emitted spec records the effective workflow config.

    Study < experiment < --set, so re-emitting from it reproduces the run with no flags — one-click provenance rather than the overrides living only in run.sbatch.
    """
    k1 = tmp_path / "k1"
    r = runner.invoke(
        app,
        [
            "workflow",
            "slurm",
            EXP,
            "--backend",
            "tvboptim",
            "-o",
            str(k1),
            "--set",
            "slurm.partition=gpu",
            "--set",
            "slurm.array_chunk=1",
            "--set",
            "slurm.env.FOO=bar",
        ],
    )
    assert r.exit_code == 0, r.stdout
    spec_yaml = next(p for p in (k1 / "spec").glob("*.yaml") if p.name != "network.yaml")
    frozen = spec_yaml.read_text()
    assert "partition: gpu" in frozen and "array_chunk: 1" in frozen and "FOO" in frozen

    # Re-emit from the frozen spec with NO --set → the GPU sbatch is reproduced.
    k2 = tmp_path / "k2"
    r2 = runner.invoke(app, ["workflow", "slurm", str(spec_yaml), "--backend", "tvboptim", "-o", str(k2)])
    assert r2.exit_code == 0, r2.stdout
    sbatch = (k2 / "run.sbatch").read_text()
    assert "#SBATCH --partition=gpu" in sbatch
    assert "#SBATCH --array=0-0" in sbatch  # array_chunk=1 → single shard
    assert "export FOO=bar" in sbatch


def test_workflow_stdout_only_does_not_create_kit(tmp_path: Path):
    out = tmp_path / "kit"
    r = runner.invoke(app, ["workflow", "snakemake", EXP, "--backend", "tvboptim", "-o", str(out), "--stdout"])
    assert r.exit_code == 0, r.stdout
    assert "rule" in r.stdout
    assert not out.exists()


@pytest.mark.parametrize(
    "engine,expected_cmd,expected_file",
    [
        # Slurm submits the array with --parsable (then chains a gather job).
        ("slurm", ["sbatch", "--parsable", "run.sbatch"], "run.sbatch"),
        ("snakemake", ["snakemake", "--profile", "profile"], "Snakefile"),
        ("nextflow", ["nextflow", "run", "main.nf"], "main.nf"),
    ],
)
def test_workflow_run_emits_and_executes_engine(tmp_path: Path, monkeypatch, engine, expected_cmd, expected_file):
    """`workflow run` emits the kit and hands it to the engine's own submission command.

    Snakemake ships a SLURM-executor profile, so with a scheduler present it submits through the login-node orchestrator that dispatches each rule (not a local `--cores` run); without one it auto-falls back to `--cores`. `shutil.which` is mocked to make a scheduler discoverable, pinning the HPC branch so the profile path is asserted deterministically.
    """
    calls = []

    def _fake_run(cmd, check=True, cwd=None, **kwargs):
        calls.append({"cmd": cmd, "cwd": cwd})
        return subprocess.CompletedProcess(cmd, 0, stdout="12345\n")

    monkeypatch.setattr("tvbo.run.workflow.kit.launch.subprocess.run", _fake_run)
    monkeypatch.setattr("shutil.which", lambda n: f"/usr/bin/{n}")

    out = tmp_path / "kit"
    r = runner.invoke(
        app,
        ["workflow", "run", engine, EXP, "--backend", "tvboptim", "-o", str(out)],
    )
    assert r.exit_code == 0, r.stdout
    assert (out / expected_file).is_file()
    # Filter to the engine's submission commands — a globally-patched subprocess.run also captures an incidental platform `uname -p` (jax init) on some hosts.
    submits = [c for c in calls if c["cmd"] and Path(c["cmd"][0]).name in {"sbatch", "snakemake", "nextflow"}]
    assert submits, "expected workflow run to execute engine command"
    # argv[0] is an absolute path when the launcher is installed beside this interpreter, so compare the program name plus the arguments.
    assert [Path(submits[0]["cmd"][0]).name, *submits[0]["cmd"][1:]] == expected_cmd
    assert Path(submits[0]["cwd"]) == out
    # EXP is a single array task (chunk=1): that one task IS the whole result, so slurm submits just the array — no gather job to reassemble a single shard.
    if engine == "slurm":
        assert not (out / "finalize.sbatch").exists()
        assert not any("--dependency=afterok" in a for c in submits for a in c["cmd"])


def test_workflow_run_slurm_chains_gather_when_sharded(tmp_path: Path, monkeypatch):
    """A multi-shard array (chunk>1) emits and chains a dependent gather job."""
    calls = []

    def _fake_run(cmd, check=True, cwd=None, **kwargs):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout="12345\n")

    monkeypatch.setattr("tvbo.run.workflow.kit.launch.subprocess.run", _fake_run)
    out = tmp_path / "kit"
    r = runner.invoke(
        app,
        ["workflow", "run", "slurm", EXP, "--backend", "tvboptim", "--set", "distribute.chunk=4", "-o", str(out)],
    )
    assert r.exit_code == 0, r.stdout
    assert (out / "finalize.sbatch").is_file()
    submits = [c for c in calls if c and c[0] == "sbatch"]
    assert any("--dependency=afterok" in a for c in submits for a in c)


def test_workflow_submit_accepts_packaged_archive(tmp_path: Path, monkeypatch):
    """`tvbo workflow submit` extracts a packaged .tar.gz kit and submits it.

    The archive ships on its own (no kit directory next to it), so the submit path must auto-extract before launching — the "no manual unzip" workflow.
    """
    import shutil
    import tarfile

    calls = []

    def _fake_run(cmd, check=True, cwd=None, **kwargs):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout="12345\n")

    monkeypatch.setattr("tvbo.run.workflow.kit.launch.subprocess.run", _fake_run)
    monkeypatch.setattr(shutil, "which", lambda _launcher: "/usr/bin/snakemake")

    # emit a kit, then package it into an archive that travels on its own
    emitted = tmp_path / "emit" / "kit"
    r = runner.invoke(app, ["workflow", "snakemake", EXP, "--backend", "tvboptim", "-o", str(emitted)])
    assert r.exit_code == 0, r.stdout
    ship = tmp_path / "ship"
    ship.mkdir()
    archive = ship / "kit.tar.gz"
    with tarfile.open(archive, "w:gz") as t:
        t.add(emitted, arcname="kit")

    # submit the archive directly: must extract beside it, then launch the engine
    r = runner.invoke(app, ["workflow", "submit", str(archive)])
    assert r.exit_code == 0, r.stdout
    assert (ship / "kit" / "Snakefile").is_file(), "archive must auto-extract beside itself"
    # The launcher is resolved to an absolute path when one is found, so match on the program name rather than the exact argv[0].
    submits = [c for c in calls if c and Path(c[0]).name == "snakemake"]
    assert submits, "expected the extracted kit to be submitted"


def test_slurm_pack_emits_only_tarball(tmp_path: Path):
    """`tvbo workflow slurm … --pack` writes ONLY <kit>.tar.gz and removes the loose kit directory (the tarball is the shippable artifact; submit/run re-extract it)."""
    kit = tmp_path / "mykit"
    r = runner.invoke(app, ["workflow", "slurm", EXP, "--backend", "tvboptim", "-o", str(kit), "--pack"])
    assert r.exit_code == 0, r.stdout
    assert (tmp_path / "mykit.tar.gz").is_file(), "expected the packed tarball"
    assert not kit.exists(), "--pack must remove the loose kit directory"


def test_pack_warns_on_machine_specific_bids_root(tmp_path: Path, monkeypatch):
    """A per-subject dataset fan-out kit bakes an absolute ``bids_root`` that will not resolve on another host — emitting/packing it must warn with the exact submit-time override, so a kit is never shipped silently wrong. (Capture ``_common.warn`` directly: caplog's root propagation is polluted by the shared tvbo logging setup.)."""
    from tvbo.run.workflow.kit.written import (
        _warn_machine_specific_bids_root,
    )

    warned: list[str] = []
    monkeypatch.setattr("tvbo.run.workflow.kit.written.logger.warning", lambda m: warned.append(m))

    kit = tmp_path / "kit"
    (kit / "spec").mkdir(parents=True)
    (kit / "spec" / "30.yaml").write_text(
        "dataset:\n  dataset_id: hcpya\n  bids_root: /Volumes/bronkodata/hcp/fc\n",
        encoding="utf-8",
    )
    _warn_machine_specific_bids_root(kit)
    joined = "\n".join(warned)
    assert warned, "expected a portability warning for the baked bids_root"
    assert "/Volumes/bronkodata/hcp/fc" in joined
    assert "--set dataset.bids_root=" in joined


def test_no_bids_root_warning_without_dataset(tmp_path: Path, monkeypatch):
    """A kit whose frozen spec has no ``dataset.bids_root`` (e.g. a group-average fit) emits no portability warning."""
    from tvbo.run.workflow.kit.written import (
        _warn_machine_specific_bids_root,
    )

    warned: list[str] = []
    monkeypatch.setattr("tvbo.run.workflow.kit.written.logger.warning", lambda m: warned.append(m))

    kit = tmp_path / "kit"
    (kit / "spec").mkdir(parents=True)
    (kit / "spec" / "34.yaml").write_text("model: ReducedWongWangEIB\n", encoding="utf-8")
    _warn_machine_specific_bids_root(kit)
    assert not warned


def test_pack_warns_when_figure_inputs_live_outside_the_kit(tmp_path: Path, monkeypatch):
    """A figure whose PROV `used` edges are the author's ANALYSIS containers puts absolute foreign paths in its rule's `input:`. The kit runs experiments, so nothing makes them, and the default target dies on another host with a path from this machine. Warn at emit time instead, naming the target that does work."""
    from tvbo.run.workflow.kit.written import (
        _warn_unsatisfiable_figure_inputs,
    )

    warned: list[str] = []
    monkeypatch.setattr("tvbo.run.workflow.kit.written.logger.warning", lambda m: warned.append(m))

    kit = tmp_path / "kit"
    (kit / "rules").mkdir(parents=True)
    (kit / "rules" / "figures.smk").write_text(
        "rule fig_a:\n"
        "    input:\n"
        "        '/elsewhere/study/output/results/fig1_curves/result.h5',\n"
        f"        '{kit.resolve()}/results/3/exp-3_result.h5'\n"
        "    output:\n"
        "        'figures/a.png'\n",
        encoding="utf-8",
    )
    _warn_unsatisfiable_figure_inputs(kit)
    joined = "\n".join(warned)
    assert warned, "expected a warning for the out-of-kit figure input"
    assert "result.h5" in joined
    assert "1 figure input" in joined, "the in-kit experiment container must not be counted"


def test_no_figure_warning_when_every_input_is_in_the_kit(tmp_path: Path, monkeypatch):
    """A self-contained figure kit warns about nothing."""
    from tvbo.run.workflow.kit.written import (
        _warn_unsatisfiable_figure_inputs,
    )

    warned: list[str] = []
    monkeypatch.setattr("tvbo.run.workflow.kit.written.logger.warning", lambda m: warned.append(m))

    kit = tmp_path / "kit"
    (kit / "rules").mkdir(parents=True)
    (kit / "rules" / "figures.smk").write_text(
        f"rule fig_a:\n    input:\n        '{kit.resolve()}/results/3/exp-3_result.h5'\n",
        encoding="utf-8",
    )
    _warn_unsatisfiable_figure_inputs(kit)
    assert not warned


def test_a_figure_whose_data_stayed_home_leaves_every_default_target(monkeypatch):
    """A figure reading the author's analysis container keeps its rule and loses its place in `all_figures`.

    Warning about it was not enough: `snakemake` and `snakemake all_figures` are the two targets the kit's own README advertises, and both died on a path from another machine, which reads as a broken kit rather than as one figure whose data did not travel. The rule stays so the figure can be rendered where its container lives.
    """
    from tvbo.run.workflow.kit import figures as fw

    monkeypatch.setattr(
        fw,
        "_figure_inputs",
        lambda figure, base, keys, made: (
            [{"value": "expand('results/3/{cell}.h5', cell=CELLS)", "raw": True}]
            if figure.name == "in_kit"
            else [{"value": "/elsewhere/output/results/curves/result.h5", "raw": False}]
        ),
    )

    class _Fig:
        def __init__(self, name):
            self.name, self.format, self.panels = name, "png", []
            self.workflow_overrides = None
            self.code_modules = []

    figures = [_Fig("in_kit"), _Fig("stranded")]
    contexts = fw.figure_contexts(figures, base_dir=".")
    assert [c["kit_satisfiable"] for c in contexts] == [True, False]

    text = fw.emit_figure_rules(figures, base_dir=".", include_all=True)
    aggregate = text.split("rule fig_")[0]
    assert "figures/in_kit.png" in aggregate
    assert "figures/stranded.png" not in aggregate, "unsatisfiable figure must leave all_figures"
    assert "rule fig_stranded:" in text, "its rule must still exist, to run where the data is"
    assert "/elsewhere/output/results/curves/result.h5" in aggregate, "say what it wants"


def test_a_hyphenated_figure_id_emits_a_valid_rule_name(monkeypatch):
    """A BIDS-style figure id such as `fig-02_desc-x` must not leak its hyphens into the rule name, which Snakemake parses as a Python identifier and rejects before any rule runs."""
    import re

    from tvbo.run.workflow.kit import figures as fw

    monkeypatch.setattr(fw, "_figure_inputs", lambda figure, base, keys, made: [{"value": "results/3/x.h5", "raw": False}])

    class _Fig:
        name, format, panels, workflow_overrides, code_modules = "fig-02_desc-frameworkSchematic", "png", [], None, []

    text = fw.emit_figure_rules([_Fig()], base_dir=".", include_all=True)
    names = re.findall(r"^rule (\S+):", text, flags=re.M)
    assert "fig_fig_02_desc_frameworkSchematic" in names
    assert all(n.isidentifier() for n in names), names
    assert "figures/fig-02_desc-frameworkSchematic.png" in text, "the output file keeps the figure id"


def test_a_frozen_figure_renders_with_tvbo_from_its_declaration(monkeypatch, tmp_path: Path):
    """A figure whose declaration the kit freezes renders with `tvbo figure render` on that file and reruns when it is edited, and the kit freezes no plot.py for it; one without a frozen declaration keeps running its frozen plot.py."""
    from tvbo.run.workflow.kit import figures as fw

    monkeypatch.setattr(fw, "_figure_inputs", lambda figure, base, keys, made: [])

    class _Fig:
        def __init__(self, name):
            self.name, self.format, self.panels, self.workflow_overrides, self.code_modules = name, "png", [], None, []

    plans = [{"key": "1", "out_dir": "derivatives/tvbo"}]
    records = {"declared": {"name": "declared", "panels": {}}}
    text = fw.emit_figure_rules([_Fig("declared"), _Fig("bare")], base_dir=".", exp_plans=plans, records=records)
    declared, bare = text.split("rule fig_declared:")[1].split("rule fig_bare:")
    assert "tvbo figure render figures/specs/declared.yaml --base-dir . -o figures" in declared
    assert "'figures/specs/declared.yaml'" in declared.split("output:")[0], "the declaration is an input"
    assert "python figures/scripts/plot_bare.py" in bare

    monkeypatch.setattr("tvbo.report.figures.script.render_code", lambda figure, base_dir, outfile: f"# {figure.name}\n")
    fw.write_figure_kit([_Fig("declared"), _Fig("bare")], out_dir=tmp_path, exp_plans=plans, records=records)
    assert (tmp_path / "figures" / "specs" / "declared.yaml").read_text().startswith("name: declared")
    assert (tmp_path / "figures" / "scripts" / "plot_bare.py").read_text() == "# bare\n"
    assert not (tmp_path / "figures" / "scripts" / "plot_declared.py").exists()


def test_a_frozen_figure_keeps_the_look_of_its_study(tmp_path: Path):
    """A kit draws every figure in the look a render of the study gives it: one that states a theme of its own adds to the study's, and one that states none takes the study's whole."""
    import yaml

    from tvbo.cli.figures import _load_figures
    from tvbo.report.figures.theme import theme_spec
    from tvbo.run.workflow.kit import figures as figure_workflow

    maps = {"branches": ["#1e2345", "#ffffff", "#581013"], "sequential": "viridis"}
    own = {"iri": "tvbo:themes/bsplot", "colormaps": {"regime": ["#7b1f4b", "#ffffff"], "sequential": "magma"}}
    study = tmp_path / "Study.yaml"
    study.write_text(
        yaml.safe_dump(
            {
                "theme": {"panel_number_case": "upper", "colormaps": maps},
                "figures": [
                    {"name": "plain", "panels": {"a": {"kind": "cartesian"}}},
                    {"name": "own", "panels": {"a": {"kind": "cartesian"}}, "theme": own},
                ],
            }
        )
    )
    records = figure_workflow.figure_records(study)
    figure_workflow.freeze_figures([], tmp_path, tmp_path / "kit", [], records)

    declared, _ = _load_figures(study)
    looks = {figure.name: theme_spec(figure) for figure in declared}
    assert looks["own"]["colormaps"].items() >= {"branches": maps["branches"], "sequential": "magma"}.items()
    for name, look in looks.items():
        (frozen,), _ = _load_figures(tmp_path / "kit" / "figures" / "specs" / f"{name}.yaml")
        assert theme_spec(frozen) == look


def test_the_kit_lists_the_input_files_it_names_but_does_not_carry(tmp_path: Path):
    """Producer-sourced inputs — a surface mesh, a parcellation — are read at run time and were never staged or even listed, so a kit landed on the cluster looking complete and failed on the first rule that opened one. The manifest turns that into an rsync list."""
    from tvbo.run.workflow.kit.written import (
        _write_external_inputs_manifest,
    )

    study = tmp_path / "study"
    (study / "input").mkdir(parents=True)
    mesh = study / "input" / "surface-lh.vtk"
    mesh.write_text("# vtk\n", encoding="utf-8")
    absent = study / "input" / "not-there.vtk"

    kit = tmp_path / "kit"
    (kit / "spec").mkdir(parents=True)
    (kit / "spec" / "experiment.yaml").write_text(
        "network:\n"
        "  edges:\n"
        "    - producer:\n"
        "        arguments:\n"
        f"          surface: {{value: 'input/surface-lh.vtk'}}\n"
        f"          missing: {{value: '{absent}'}}\n",
        encoding="utf-8",
    )
    (kit / "results").mkdir()
    (kit / "results" / "own.h5").write_text("x", encoding="utf-8")

    assert _write_external_inputs_manifest(kit, study) == 1
    rows = (kit / "external_inputs.tsv").read_text(encoding="utf-8").splitlines()
    assert rows[0].split("\t") == ["path", "as_written", "bytes", "referenced_by"]
    assert len(rows) == 2, "only the file that exists outside the kit is listed"
    path, as_written, size, referenced = rows[1].split("\t")
    assert Path(path) == mesh.resolve(), "a relative spec path resolves against the STUDY dir"
    assert as_written == "input/surface-lh.vtk", "and keeps the spelling the spec used"
    assert int(size) == mesh.stat().st_size
    assert referenced == "spec/experiment.yaml"


def test_the_kit_lists_no_path_a_staged_result_records(tmp_path: Path):
    """A result's sidecar records the run that wrote it, such as the command that built the kit and the workbook a conversion read, and no rule opens a path it names, so none is listed."""
    from tvbo.run.workflow.kit.written import (
        _write_external_inputs_manifest,
    )

    study = tmp_path / "study"
    (study / "sourcedata").mkdir(parents=True)
    recipe, workbook = study / "Study.yaml", study / "sourcedata" / "x.xlsx"
    recipe.write_text("key: Study\n", encoding="utf-8")
    workbook.write_bytes(b"xlsx")
    results = tmp_path / "kit" / "derivatives" / "tvbo"
    results.mkdir(parents=True)
    (results / "ana-x_result.h5").write_bytes(b"h5")
    (results / "ana-x_result.yaml").write_text(
        f"table: {{source: sourcedata/x.xlsx}}\nprovenance: {{command: tvbo workflow snakemake {recipe}}}\n", encoding="utf-8"
    )

    assert _write_external_inputs_manifest(tmp_path / "kit", study) == 0


def test_the_kit_reads_no_path_in_the_mosaic_of_a_figure(tmp_path: Path):
    """The rows of a figure's mosaic look like a path whose name no file system holds, which is no file to list."""
    from tvbo.run.workflow.kit.written import _write_external_inputs_manifest

    (tmp_path / "kit").mkdir()
    mosaic = "/".join(["a" * 90 + ".." + "b" * 90] * 20)
    (tmp_path / "kit" / "study.yaml").write_text(f"layout: {mosaic}\n", encoding="utf-8")

    assert _write_external_inputs_manifest(tmp_path / "kit", tmp_path) == 0


def test_a_delimited_file_an_experiment_reads_is_listed_and_one_the_frozen_study_names_is_not(tmp_path: Path):
    """A CSV or TSV is read by tvbo itself too, such as a network's delimited matrix or a cohort's members, so one an experiment's spec names outside the kit is listed. The foreign files the frozen study's analyses name are not: no rule opens a table the kit converted when it was built, nor the file of an analysis it leaves out."""
    from tvbo.run.workflow.kit.names import STUDY_SPEC
    from tvbo.run.workflow.kit.written import (
        _write_external_inputs_manifest,
    )

    shared, study, kit = tmp_path / "shared", tmp_path / "study", tmp_path / "kit"
    weights, members = shared / "weights.csv", shared / "members.tsv"
    for path, text in (
        (weights, "0,1\n1,0\n"),
        (members, "participant_id\nsub-01\n"),
        (study / "sourcedata" / "grid.csv", "G,loss\n1,10\n"),
        (study / "sourcedata" / "x.xlsx", "xlsx"),
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    (kit / "spec" / "1").mkdir(parents=True)
    (kit / "spec" / "1" / "experiment.yaml").write_text(
        f"network: {{data_file: {weights}}}\ndataset: {{cohorts: {{c: {{members_file: {members}}}}}}}\n", encoding="utf-8"
    )
    (kit / STUDY_SPEC).write_text(
        """tvbo_class: tvbo:SimulationStudy
key: Study
title: Study
analyses:
  - name: grid
    table: {source: sourcedata/grid.csv, variables: [{name: loss, column: loss, dims: [G]}]}
  - name: direct
    callable: {module: stats, name: cells}
    arguments:
      workbook: {value: sourcedata/x.xlsx}
""",
        encoding="utf-8",
    )

    assert _write_external_inputs_manifest(kit, study) == 2
    rows = (kit / "external_inputs.tsv").read_text(encoding="utf-8").splitlines()[1:]
    assert sorted(Path(row.split("\t")[0]) for row in rows) == [members.resolve(), weights.resolve()]


def test_a_path_beside_a_spec_that_leads_out_of_the_kit_is_listed(tmp_path: Path):
    """A relative path a spec names counts as carried beside it only while it stays inside the kit; one that leads out is a file the kit does not hold, so it is listed."""
    from tvbo.run.workflow.kit.written import (
        _write_external_inputs_manifest,
    )

    shared = tmp_path / "shared" / "surface-lh.vtk"
    shared.parent.mkdir()
    shared.write_text("# vtk\n", encoding="utf-8")
    study, kit = tmp_path / "x" / "study", tmp_path / "kit"
    study.mkdir(parents=True)
    (kit / "spec").mkdir(parents=True)
    (kit / "spec" / "experiment.yaml").write_text("surface: {value: '../../shared/surface-lh.vtk'}\n", encoding="utf-8")

    assert _write_external_inputs_manifest(kit, study) == 1
    path, as_written, _, _ = (kit / "external_inputs.tsv").read_text(encoding="utf-8").splitlines()[1].split("\t")
    assert (Path(path), as_written) == (shared.resolve(), "../../shared/surface-lh.vtk")


def test_figure_kit_binds_each_container_to_the_kit_path(monkeypatch):
    """The kit's frozen ``plot.py`` reads the result where the KIT stores it (``results/<key>/<stem>``, the path the render rule's ``input:`` uses), including when the study has never run where the kit is emitted, so no author-time container exists."""
    from tvbo.run.workflow.kit import figures as fw

    figure = SimpleNamespace(panels=[SimpleNamespace(layers=[SimpleNamespace(used={"experiment": "3"})], annotations=[])])
    keys = {"3": {"key": "3", "axes": [], "out_dir": "results", "result_stem": "exp-3_result"}}
    from tvbo.report.figures.containers import layer_container, reading_containers

    monkeypatch.setattr("tvbo.report.figures.containers.used_ref", lambda used: "3")
    monkeypatch.setattr(fw, "_exp_key_of", lambda iri, ks: "3" if iri in ks else None)

    paths = fw._kit_containers(figure, keys, "results", {})
    assert paths == {"3": "results/3/exp-3_result.h5"}
    with reading_containers(paths):
        assert layer_container("3", Path("/nonexistent/study")) == "results/3/exp-3_result.h5"
    assert layer_container("3", Path("/nonexistent/study")) == "", "the binding ends with the block"


def test_workflow_run_rejects_unknown_engine():
    r = runner.invoke(app, ["workflow", "run", "local", EXP, "--backend", "tvboptim"])
    assert r.exit_code != 0
    combined = (r.stdout or "") + (r.stderr or "")
    assert "no engine named 'local'. Known: slurm, snakemake, nextflow" in " ".join(combined.split())


def test_workflow_run_slurm_array_smoke(tmp_path: Path, monkeypatch):
    """--array 0 passed to workflow run must appear in the sbatch call."""
    sbatch_calls = []
    emitted = {}

    def _fake_sbatch(cmd, check=True, cwd=None, **kwargs):
        if cmd[0] == "sbatch":
            sbatch_calls.append({"cmd": cmd, "cwd": cwd})
        return subprocess.CompletedProcess(cmd, 0, stdout="12345\n")

    monkeypatch.setattr("tvbo.run.workflow.kit.launch.subprocess.run", _fake_sbatch)

    out = tmp_path / "kit"
    from tvbo.cli import workflow as workflow_cli

    original_emit = workflow_cli._emit

    def _capture_emit(engine, *, spec, backend, experiment, output, override, stdout, **kwargs):
        emitted["overrides"] = list(override)
        return original_emit(
            engine,
            spec=spec,
            backend=backend,
            experiment=experiment,
            output=output,
            override=override,
            stdout=stdout,
            **kwargs,
        )

    monkeypatch.setattr("tvbo.cli.workflow._emit", _capture_emit)

    r = runner.invoke(
        app,
        ["workflow", "run", "slurm", EXP, "--backend", "tvboptim", "-o", str(out), "--array", "0"],
    )
    assert r.exit_code == 0, r.stdout
    assert (out / "run.sbatch").is_file(), "kit was not emitted"
    assert sbatch_calls, "sbatch was never called"
    sbatch_cmd = sbatch_calls[0]["cmd"]
    assert "--array=0" in sbatch_cmd
    assert sbatch_cmd[-1] == "run.sbatch"
    assert "slurm.array_chunk=1024" in emitted["overrides"]

    sbatch_text = (out / "run.sbatch").read_text()
    assert "#SBATCH --array=0-1023" in sbatch_text


def test_workflow_run_slurm_array_throttle(tmp_path: Path, monkeypatch):
    sbatch_calls = []

    def _fake_sbatch(cmd, check=True, cwd=None, **kwargs):
        if cmd[0] == "sbatch":
            sbatch_calls.append({"cmd": cmd, "cwd": cwd})
        return subprocess.CompletedProcess(cmd, 0, stdout="12345\n")

    monkeypatch.setattr("tvbo.run.workflow.kit.launch.subprocess.run", _fake_sbatch)

    out = tmp_path / "kit"
    r = runner.invoke(
        app,
        [
            "workflow",
            "run",
            "slurm",
            EXP,
            "--backend",
            "tvboptim",
            "-o",
            str(out),
            "--array",
            "0-39",
            "--array-throttle",
            "1",
        ],
    )
    assert r.exit_code == 0, r.stdout
    assert sbatch_calls, "sbatch was never called"
    assert "--array=0-39%1" in sbatch_calls[0]["cmd"]


# CLI: validate stubs (C5)


def test_validate_sedml_stub_rejects_non_xml(tmp_path: Path):
    fp = tmp_path / "fake.sedml"
    fp.write_text("not sedml")
    r = runner.invoke(app, ["validate", "sedml", str(fp)])
    assert r.exit_code != 0


def test_validate_sedml_stub_accepts_minimal(tmp_path: Path):
    fp = tmp_path / "fake.sedml"
    fp.write_text("<sedML xmlns='http://sed-ml.org/sed-ml/level1/version4'/>")
    r = runner.invoke(app, ["validate", "sedml", str(fp)])
    assert r.exit_code == 0


def test_validate_omex_stub_rejects_non_zip(tmp_path: Path):
    fp = tmp_path / "fake.omex"
    fp.write_bytes(b"not a zip")
    r = runner.invoke(app, ["validate", "omex", str(fp)])
    assert r.exit_code != 0


def test_validate_omex_stub_accepts_zip_with_manifest(tmp_path: Path):
    import zipfile

    fp = tmp_path / "fake.omex"
    with zipfile.ZipFile(fp, "w") as zf:
        zf.writestr("manifest.xml", "<omexManifest/>")
    r = runner.invoke(app, ["validate", "omex", str(fp)])
    assert r.exit_code == 0


# Backend templates expose a runnable __main__ entry point


MAIN_BLOCK_EXPERIMENT = {"jax": "ThreeNode_JansenRit1995_Parity", "tvb": "ThreeNode_JansenRit1995_Parity"}
"""The curated experiment each backend's script is rendered from where it is not JR_MEG."""


@pytest.mark.parametrize("fmt", ["jax", "tvb", "tvboptim"])
def test_python_experiment_script_has_main_block(fmt):
    """All Python backends that emit a full experiment script must be runnable.

    The workflow kit (`tvbo workflow ...`) freezes the rendered script and invokes it via `python scripts/<exp>.py`, so the script itself must define an `if __name__ == "__main__":` block. jax and tvb render an experiment whose every observation they can compute: JR_MEG's target spectrum calls `cauchy_pdf` with its two series arguments given at the call, which jax binds both to the incoming samples, and its observations include several no tvb monitor computes, which each backend refuses by name, tvb all of them in one refusal.
    """
    from tvbo import SimulationExperiment

    exp = SimulationExperiment.from_db(MAIN_BLOCK_EXPERIMENT.get(fmt, "JR_MEG_FrequencyGradient_Optimization"))
    code = exp.render(fmt)
    assert 'if __name__ == "__main__":' in code, f"backend {fmt!r} renders a script without a __main__ entry point"
    if fmt == "jax":
        with pytest.raises(
            ValueError,
            match=r"jax: the pipeline step 'cauchy_pdf': \['x', 'x0'\] would all be bound to the incoming samples",
        ):
            SimulationExperiment.from_db("JR_MEG_FrequencyGradient_Optimization").render("jax")
    if fmt == "tvb":
        with pytest.raises(
            NotImplementedError,
            match=r"the tvb backend has no monitor for the observation '\w+', which declares .+; for the observation '\w+', which declares",
        ):
            SimulationExperiment.from_db("JR_MEG_FrequencyGradient_Optimization").render("tvb")


def test_pde_experiment_template_has_main_block():
    """PDE template requires field_dynamics experiments; verify __main__ in source."""
    from pathlib import Path

    from tvbo.common.templates import lookup

    src = Path(lookup.get_template("tvbo-pde-fem.py.mako").filename).read_text()
    assert 'if __name__ == "__main__":' in src


def test_bundler_carries_a_callables_local_helper_but_not_stdlib_or_installed(tmp_path, monkeypatch):
    """A recipe callable often imports a LOCAL helper of its own (e.g. Koller's wave_detection_methods, pulled in via a runtime sys.path insert). The kit must carry it — else `import <helper>` fails on the node and the kit is not self-contained. But stdlib and installed packages must NOT be swept in (they ship via requirements)."""
    import sys

    from tvbo.run.workflow.kit.code import _local_module_deps

    (tmp_path / "helper_b.py").write_text("VALUE = 1\n")
    (tmp_path / "helper_a.py").write_text("import os\nimport json\nimport helper_b\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    import importlib

    a = importlib.import_module("helper_a")
    try:
        deps = dict(_local_module_deps(a.__file__, set()))
        assert "helper_b" in deps and deps["helper_b"].endswith("helper_b.py")  # the local helper
        assert "os" not in deps and "json" not in deps  # stdlib excluded
    finally:
        for m in ("helper_a", "helper_b"):
            sys.modules.pop(m, None)


def test_a_pipeline_callable_whose_import_fails_at_emit_time_still_travels_with_the_kit(tmp_path, monkeypatch):
    """A module an observation's pipeline names (`callable: {module: ...}`) is carried with its local helper even when importing it fails where the kit is emitted, as Koller2024's wave detection did, which left the kit's Exp 1 to die on `ModuleNotFoundError` on the node (G302)."""
    import sys

    from tvbo.run.workflow.kit.code import bundle_callable_modules

    warned = []
    monkeypatch.setattr("tvbo.run.workflow.kit.code.logger.warning", warned.append)
    code = tmp_path / "code"
    code.mkdir()
    (code / "wave_helper.py").write_text("SCALE = 2\n")
    (code / "study_waves.py").write_text("import wave_helper\nimport a_package_only_the_node_has\n")
    monkeypatch.syspath_prepend(str(code))
    spec = "observations:\n  waves:\n    pipeline:\n      - callable: {name: detect, module: study_waves}\n"
    kit = tmp_path / "kit"
    kit.mkdir()
    try:
        assert bundle_callable_modules(spec, kit)
        assert sorted(p.name for p in (kit / "code").iterdir()) == ["study_waves.py", "wave_helper.py"]
        assert any("'study_waves'" in w and "does not import here: ModuleNotFoundError" in w for w in warned)
    finally:
        for m in ("study_waves", "wave_helper"):
            sys.modules.pop(m, None)


def test_a_helper_reached_through_a_runtime_sys_path_insert_travels_with_the_kit(tmp_path, monkeypatch):
    """A recipe module that puts its helper's folder on `sys.path` when imported, as Koller2024's wave detection reaches `wave_detection_methods`, gets that helper into `code/` beside it."""
    import sys

    from tvbo.run.workflow.kit.code import bundle_modules

    code, elsewhere = tmp_path / "code", tmp_path / "original_study"
    code.mkdir()
    elsewhere.mkdir()
    (elsewhere / "far_helper.py").write_text("SCALE = 3\n")
    (code / "study_far.py").write_text(f"import sys\nsys.path.insert(0, {str(elsewhere)!r})\nimport far_helper\n")
    monkeypatch.syspath_prepend(str(code))
    monkeypatch.setattr(sys, "path", list(sys.path))
    try:
        kit = tmp_path / "kit"
        kit.mkdir()
        assert sorted(bundle_modules({"study_far"}, kit)) == ["far_helper.py", "study_far.py"]
    finally:
        for m in ("study_far", "far_helper"):
            sys.modules.pop(m, None)


def test_a_stdlib_name_in_a_module_slot_is_not_bundled(tmp_path):
    """`module: json` names the stdlib, which every node has, so nothing of it is copied into `code/`."""
    from tvbo.run.workflow.kit.code import bundle_modules

    assert bundle_modules({"json", "os"}, tmp_path) == []
    assert not (tmp_path / "code").exists()


def test_a_module_no_file_answers_to_is_reported(tmp_path, monkeypatch):
    """A `module:` the recipe names that is neither on its code path nor installed is reported by name, since the kit's run would fail on it."""
    from tvbo.run.workflow.kit.code import bundle_modules

    warned = []
    monkeypatch.setattr("tvbo.run.workflow.kit.code.logger.warning", warned.append)
    assert bundle_modules({"no_such_study_module"}, tmp_path) == []
    assert any("'no_such_study_module'" in w for w in warned)


def test_benchmark_and_smoke_reach_the_snakemake_rule():
    """`--benchmark` attaches Snakemake's native `benchmark:` directive (per-cell TSV next to the output), and `--max-iterations`/`--smoke` threads `tvbo run --max-iterations`.

    Both are run modifiers carried on the exp_plan, never in the frozen workflow block.
    """
    from tvbo.run.workflow.kit.written import render_kit_template

    ep = {
        "key": "34",
        "rule_name": "exp_34",
        "spec_relpath": "spec/34/experiment.yaml",
        "select": None,
        "backend": "tvboptim",
        "out_dir": "results",
        "reference_root": "results",
        "result_stem": "result",
        "container": None,
        "axes": [],
        "depends_on": [],
        "block": {"cpus_per_task": 2, "mem": "120G"},
        "benchmark": True,
        "max_iterations": 1,
    }
    smk = render_kit_template("study.smk.mako", study_spec="spec/study.yaml", block={}, bundled_code=False, exp_plans=[ep])
    assert "benchmark:" in smk
    assert "result.benchmark.tsv" in smk
    assert "--max-iterations 1" in smk

    # Off by default: no benchmark directive, no cap flag.
    ep_off = {**ep, "benchmark": False, "max_iterations": None}
    smk_off = render_kit_template(
        "study.smk.mako", study_spec="spec/study.yaml", block={}, bundled_code=False, exp_plans=[ep_off]
    )
    assert "benchmark:" not in smk_off
    assert "--max-iterations" not in smk_off


# ------------------------------------------- selectors and constants a kit cannot fake


def test_experiment_targets_returns_the_validated_rules(tmp_path):
    """The mapped targets, not a recomputation of them.

    The list was built, checked, then thrown away and derived a second time in the ``return`` — so the validation and the value could drift apart silently.
    """
    from tvbo.run.workflow.kit.launch import experiment_targets

    (tmp_path / "Snakefile").write_text("rule exp_41:\n    shell: 'true'\nrule exp_50:\n    shell: 'true'\n")
    assert experiment_targets(tmp_path, "41,50") == ["exp_41", "exp_50"]


def test_experiment_targets_matches_study_prefixed_rule_names(tmp_path):
    """A study pack emits ``<study>_exp_<key>`` rules; a selector matches by the ``exp_<key>`` suffix, else ``--experiment <subset>`` on a multi-experiment pack finds no rules and aborts."""
    from tvbo.run.workflow.kit.launch import experiment_targets

    (tmp_path / "Snakefile").write_text(
        "rule all:\n    input: []\n"
        "rule Schirner2023_exp_34:\n    shell: 'true'\n"
        "rule Schirner2023_exp_30:\n    shell: 'true'\n"
    )
    assert experiment_targets(tmp_path, "34") == ["Schirner2023_exp_34"]
    assert experiment_targets(tmp_path, ()) == []
    assert sorted(experiment_targets(tmp_path, "30,34")) == ["Schirner2023_exp_30", "Schirner2023_exp_34"]


def test_experiment_targets_reads_a_study_named_exp(tmp_path):
    (tmp_path / "Snakefile").write_text("rule exp_exp_3:\n    shell: 'true'\nrule My_exp_exp_1:\n    shell: 'true'\n")
    from tvbo.run.workflow.kit.launch import experiment_targets

    assert experiment_targets(tmp_path, "3,1") == ["exp_exp_3", "My_exp_exp_1"]


def test_experiment_targets_names_the_gather_rule_of_a_fanned_experiment(tmp_path):
    """A fanned experiment's own rule carries the fan's wildcards, which Snakemake refuses as a target; its gather rule is the one that stands for the experiment."""
    from tvbo.run.workflow.kit.launch import experiment_targets

    (tmp_path / "Snakefile").write_text(
        "rule all:\n    input: []\n"
        "rule Study_exp_4:\n    output: 'out/4/seed={seed}/result.h5'\n    shell: 'true'\n"
        "rule Study_exp_4_gather:\n    output: 'out/4/result.h5'\n    shell: 'true'\n"
        "rule Study_exp_11:\n    shell: 'true'\n"
    )
    assert experiment_targets(tmp_path, "4,11") == ["Study_exp_4_gather", "Study_exp_11"]


def test_experiment_selector_without_a_snakefile_is_an_error(tmp_path):
    """With no rules to check against, every token reads as missing.

    Reporting "its experiments are []" blames the selector for the kit's shape.
    """
    from tvbo.run.workflow.kit.launch import experiment_targets

    with pytest.raises(StudyRunError):
        experiment_targets(tmp_path, "41")


def test_experiment_on_a_slurm_kit_is_refused_before_submission(tmp_path, monkeypatch):
    """The slurm chain submits the WHOLE array and takes no per-experiment target.

    The guard lived in the branch a non-dry-run slurm kit never reaches, so the selector was dropped and the study's full allocation went to the scheduler.
    """
    from tvbo.run.workflow.kit.launch import Submission, execute_emitted

    submitted: list = []
    monkeypatch.setattr("tvbo.run.workflow.kit.launch._submit_slurm_chain", lambda *a, **k: submitted.append(a))
    with pytest.raises(StudyRunError):
        execute_emitted(tmp_path, Submission("slurm", experiment="41"))
    assert not submitted, "the array was submitted despite an unhonourable selector"


def test_two_constants_sharing_a_basename_is_an_error(tmp_path):
    """The kit resolves a constant by basename, so a collision fits the wrong operator.

    Silently copying the second over the first produces a run that completes and reports numbers derived from the wrong empirical target.
    """
    from tvbo.run.workflow.kit.files import bundle_script_artifacts

    for sub in ("fc", "other"):
        (tmp_path / sub).mkdir()
        (tmp_path / sub / "target.h5").write_text(sub)
    code = f'_load_constant("{tmp_path / "fc" / "target.h5"}")\n_load_constant("{tmp_path / "other" / "target.h5"}")\n'
    with pytest.raises(StudyRunError):
        bundle_script_artifacts(code, tmp_path / "kit")


def test_the_same_constant_referenced_twice_is_staged_once(tmp_path):
    from tvbo.run.workflow.kit.files import bundle_script_artifacts

    (tmp_path / "target.h5").write_text("x")
    code = f'_load_constant("{tmp_path / "target.h5"}")\n_load_constant("{tmp_path / "target.h5"}")\n'
    assert bundle_script_artifacts(code, tmp_path / "kit") == 1


def test_a_constant_missing_on_this_machine_is_reported_not_dropped(tmp_path, caplog):
    """It cannot be staged, so the kit ships without it — that must be said out loud."""
    from tvbo.run.workflow.kit.files import bundle_script_artifacts

    with caplog.at_level("WARNING", logger="tvbo.cli"):
        n = bundle_script_artifacts('_load_constant("/nowhere/target.h5")\n', tmp_path / "kit")
    assert n == 0
    assert "target.h5" in caplog.text


def test_a_figure_render_holds_no_gpu_it_does_not_ask_for():
    """A figure render computes on the host: under a GPU study block it keeps the run identity (venv, account) but neither the ``gres``, the GPU partition nor the options declared with them, and takes its own partition or the cluster's default. A ``gres`` the figure declares itself is emitted as the executor's native ``gres`` resource, never ``slurm_extra``."""
    from tvbo.run.workflow.kit.figures import _figure_block
    from tvbo.run.workflow.resources import rule_resources

    study_wf = {
        "slurm": {
            "partition": "gpu",
            "gres": "gpu:h200:1",
            "venv": "/w/tvbo-cuda",
            "account": "acct",
            "cpus_per_task": 2,
            "mem": "128G",
            "time": "12:00:00",
        },
        "snakemake": {"options": [{"name": "constraint", "value": "h200"}]},
    }
    _, block = _figure_block(study_wf, {"snakemake": {"partition": "medium", "cpus_per_task": 4}})
    assert "gres" not in block and "options" not in block
    assert block["venv"] == "/w/tvbo-cuda" and block["account"] == "acct"
    assert block["partition"] == "medium"
    assert "gres" not in rule_resources(block) and "slurm_extra" not in rule_resources(block)
    assert _figure_block(study_wf, None)[1]["partition"] == ""

    _, gblock = _figure_block(study_wf, {"snakemake": {"partition": "gpu", "gres": "gpu:1"}})
    resources = rule_resources(gblock)
    assert resources["gres"] == '"gpu:1"' and resources["slurm_partition"] == '"gpu"'
    assert "slurm_extra" not in resources


def test_a_figure_render_stays_off_the_gpu_partition_the_kit_profile_defaults_to():
    """Where only an experiment asks for a GPU, the kit profile's default partition is its GPU one; a render that names no partition takes the cluster's default instead."""
    from tvbo.run.workflow.kit.figures import _figure_block

    profile = {"partition": "gpu", "gres": "gpu:1"}
    assert _figure_block({"slurm": {"mem": "4G"}}, None, profile)[1]["partition"] == ""
    assert _figure_block({"slurm": {"mem": "4G"}}, {"slurm": {"partition": "medium"}}, profile)[1]["partition"] == "medium"


# --- shipped SLURM profile: the concurrent-jobs cap ---------------------------
def _profile_jobs(tmp_path, block):
    """The `jobs:` line of a profile emitted for *block*."""
    from tvbo.run.workflow.kit.snakemake import write_profile

    write_profile(tmp_path, block, plan=_container_plan(image=None))
    text = (tmp_path / "profile" / "config.yaml").read_text(encoding="utf-8")
    return next(line for line in text.splitlines() if line.startswith("jobs:"))


def test_profile_jobs_cap_comes_from_the_workflow_block(tmp_path):
    """A site's queue limit is declarable beside its partition and account.

    Baked in, a large fan-out is throttled to 100 concurrent jobs with nothing in the recipe able to change it — a silent slowdown rather than a stated one.
    """
    assert "250" in _profile_jobs(tmp_path, {"jobs": 250})


@pytest.mark.parametrize("block", [{}, {"jobs": None}, {"partition": "gpu"}])
def test_profile_jobs_cap_defaults_to_100(tmp_path, block):
    """Undeclared (or explicitly null) keeps the previous default, so kits are unchanged."""
    assert "100" in _profile_jobs(tmp_path, block)


def test_the_jobs_cap_is_declarable_and_survives_the_frozen_spec():
    """`jobs` needs a schema slot, or the only way to set it is a flag the kit forgets.

    Without one a recipe cannot spell `workflow: {snakemake: {jobs: 250}}` at all, and the `--set` route reaches the emitter through the raw merged dict but is dropped when the frozen spec is rebuilt — so the kit re-emits at 100 and the spec no longer re-emits identically without the flags, which is the whole promise of freezing it.
    """
    from tvbo.run.workflow.config import _engine_config_from_dict
    from tvbo.specify import datamodel as dm

    assert dm.WorkflowEngineConfig(jobs=250).jobs == 250
    assert _engine_config_from_dict({"jobs": 250, "partition": "gpu"}).jobs == 250


def test_a_spec_without_a_key_is_keyed_by_its_file_name(tmp_path: Path):
    """A study scaffolded as ``MyStudy.yaml`` states no ``key``; its kit lands in ``.tvbo/kits/MyStudy/`` and its rules read ``MyStudy_exp_1``, named by the file the author chose, not a generic ``study``."""
    from tvbo.cli.workflow import _load_spec

    spec = tmp_path / "MyRun.yaml"
    spec.write_text(_USED_DEP_RECIPE.format(iri="tvbo:dataset/HCP1200"))
    assert _load_spec(str(spec))[2] == "MyRun"
