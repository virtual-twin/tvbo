"""``tvbo run`` — execute a Study or Experiment.

Implements the cardinal HPC contract:

* ``--engine slurm`` re-emits via :mod:`tvbo.cli.workflow` and submits through ``sbatch`` rather than running locally.
* ``--container IMAGE`` re-execs the run inside the named OCI image (Singularity if ``SINGULARITY_BIND`` is set in the environment, else Docker).
* ``--shard i/N`` runs one shard of the sweep in-process (no scheduler): cell index ``j`` runs iff ``j %% N == i``. This is what the generated sbatch script invokes for every array index.
"""

from __future__ import annotations

import inspect
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import typer
from typer.models import OptionInfo

from tvbo.cli import _common
from tvbo.common.template_home import use_writable_template_home
from tvbo.run.study.analyses import run_named_analyses, write_targets
from tvbo.run.study.experiment import run_experiment
from tvbo.run.study.options import RunOptions
from tvbo.run.study.options import results_root as options_results_root
from tvbo.run.study.run import has_nested, run_study, run_tree
from tvbo.run.study.selection import import_code_modules
from tvbo.specify.records import coerce_value
from tvbo.specify.sources.study_layout import spec_base


def _reexec_in_datalad(spec: str, out_dir: Path | None, argv: list[str], address: str | None = None) -> None:
    """Re-run the ``tvbo`` command line *argv* (``run SPEC …``), less ``--datalad``, under ``datalad run`` in the dataset holding *spec*: one commit records the command and the results under *out_dir*, else the study's ``derivatives/tvbo``, and ``datalad rerun`` repeats it. ``datalad run -d`` runs the command in the dataset root, so a spec file is named relative to that root, and so is the output, which DataLad would leave locked under the resolved path of a linked directory. A spec fetched from the web *address* is saved first, by itself and into git, since ``datalad run`` starts only in a dataset without unsaved files. Exits with the run's code."""
    from tvbo.common.addresses import without_credentials
    from tvbo.run.workflow.kit.launch import datalad_launcher

    datalad = datalad_launcher()
    root = spec_base(spec)
    outputs = os.path.relpath(options_results_root(spec, out_dir), root)
    in_root = os.path.relpath(Path(spec).resolve(), root) if Path(spec).is_file() else spec
    if address:
        fetch = f"Fetch {in_root} from {without_credentials(address)}"
        saved = subprocess.run([datalad, "save", "-d", str(root), "--to-git", "-m", fetch, "--", in_root], cwd=root)
        if saved.returncode:
            raise typer.Exit(saved.returncode)
    command = ["tvbo", *(in_root if a == spec else a for a in argv if a != "--datalad")]
    message = shlex.join(["tvbo", "run", in_root])
    recorded = subprocess.run([datalad, "run", "-d", str(root), "-m", message, "-o", outputs, "--", *command], cwd=root)
    raise typer.Exit(recorded.returncode)


@_common.fatal()
def run(
    spec: _common.SpecArg,
    backend: str = typer.Option(
        None,
        "--backend",
        "-b",
        help="Execution backend (tvboptim, tvb, jax, brian2, pyrates, networkdynamics, ...). "
        "Default: each experiment's declared execution.backend, else tvboptim.",
    ),
    out_dir: Path = typer.Option(
        None,
        "--output",
        "--out-dir",
        "-o",
        help="Directory to write results into. With a non-local --engine it is also where the workflow kit is written.",
    ),
    results_root: Path = typer.Option(
        None,
        "--results-root",
        help="Directory searched for a sibling run's saved result when this experiment's initial_state.method=from_experiment (state / parameter warm-start), or, with --analysis, for the containers the named analyses read, which must already be there. Defaults to the output dir's parent; set it to point at another run's output — e.g. the group fit's results dir for a per-subject warm-start (Run A → Run B), or the results a workflow rule's upstream rules wrote.",
    ),
    experiment: list[str] = typer.Option(
        [], "--experiment", help=f"When SPEC is a Study, run only this experiment. {_common.SEVERAL}"
    ),
    analysis: list[str] = typer.Option(
        [],
        "--analysis",
        help=f"When SPEC is a Study, run only this one of its `analyses:` and no experiments — for re-deriving a container after editing its callable, which no cache invalidates on its own, and the command a workflow rule runs per analysis. An input analysis is re-run only when it has no container yet; existing ones are read as they are. --pin holds an axis of the one analysis named (`--pin arguments.<name>=<value>`), --parts-from gathers the cells its pins wrote into its sweep, and --results-root is where its inputs are read. Figures are not redrawn — follow with `tvbo figure render`. Local engine only, and not combinable with any other flag that selects or reshapes simulation work. {_common.SEVERAL}",
    ),
    parts_from: Path = typer.Option(
        None,
        "--parts-from",
        exists=True,
        dir_okay=False,
        help="With --analysis naming one analysis, a file naming one container per line, each written by one cell of its sweep (`--pin`): the cells are laid out into the container a run of the whole sweep writes, placed by the pins each holds, and nothing is computed. The gather rule of a workflow kit that fans the analysis runs this.",
    ),
    targets: bool = typer.Option(
        False,
        "--targets",
        help="When SPEC is a Study, score its `targets:` from the containers already on disk and write the replication pairs and the verdicts; runs no experiment or analysis. A whole-study run and an --analysis run without --results-root score them on their own.",
    ),
    duration: float = typer.Option(None, "--duration", help="Override integration.duration (ms)."),
    engine: str = typer.Option(
        "local",
        "--engine",
        "-e",
        help="local | slurm | snakemake | nextflow. Non-local engines re-emit via `tvbo workflow ENGINE` and submit.",
    ),
    container: str = typer.Option(
        None,
        "--container",
        help="OCI image (e.g. ghcr.io/the-virtual-brain/tvbo:0.7.0); re-execs the same `tvbo run` inside it.",
    ),
    datalad: bool = typer.Option(
        False,
        "--datalad",
        help="Run under `datalad run` in the study's dataset, so one commit records the command and the results it wrote and `datalad rerun` repeats it; the recorded command is this run without --datalad. Needs the `datalad` command.",
    ),
    shard: str = typer.Option(
        None,
        "--shard",
        "--slurm-chunk",
        help="Run one shard of the sweep in-process: ``i/N`` runs cells where j%N==i "
        "(no scheduler needed). ``--slurm-chunk`` is a deprecated alias.",
    ),
    limit: int = typer.Option(
        None,
        "--limit",
        min=1,
        help="Run at most N cells of the sweep (a spread sample) — a quick look without needing to know the grid size. The sample, its analyses and its figures land in a directory of their own beside the results directory (<results>-limit-N). Ignored when --shard is given.",
    ),
    subject: str = typer.Option(
        None,
        "--subject",
        help="Active subject ID for a per-subject dataset experiment: resolves and "
        "injects that subject's empirical target (e.g. their FC). Set per shard "
        "by the workflow fan-out.",
    ),
    session: str = typer.Option(
        None,
        "--session",
        help="Active session of --subject, for a subject whose data has several: the run reads that session's files and writes `sub-<subject>_ses-<session>_…`.",
    ),
    rendered: Path = typer.Option(
        None,
        "--rendered",
        help="Run a PRE-RENDERED backend script instead of generating code at run time. "
        "The spec is still loaded for orchestration (subject/dataset resolution, "
        "seeds, network observations, output layout) — only the backend code source "
        "changes: the frozen script is executed as-is. Lets a workflow kit run on a "
        "stock tvbo runtime with no codegen step. The script must match the run's "
        "backend and the (single) experiment being run.",
    ),
    set_: list[str] = typer.Option(
        [],
        "--set",
        help="Override an experiment metadata field for THIS run only (the recipe file is "
        "not modified), e.g. --set integration.duration=8 --set integration.step_size=0.05. "
        "Repeatable; dotted keys traverse attributes and keyed collections. Lets one "
        "recipe stay the single source of truth while the CLI runs it with test settings.",
    ),
    pin: list[str] = typer.Option(
        [],
        "--pin",
        help="Pin an exploration axis to a single value for THIS run, e.g. --pin Kuramoto.omega_mean_hz=20 --pin network.conduction_speed=6. The workflow fan-out emits one --pin per fanned axis per cell: it sets the axis's parameter AND drops the axis from the sweep, so the cell is a single run at that point (its base run — and every declared observation — computed there). One element of a per-node parameter: --pin 'Model.k[0]=0.9' (its declared index) or --pin 'Model.k[V1]=0.9' (a node label); the other elements keep sweeping. On an analysis (with --analysis) an axis holds one of its arguments: --pin arguments.scale=0.5. The model-scope sibling of --subject. Repeatable.",
    ),
    code_module: list[str] = typer.Option(
        [],
        "--code-module",
        help="Import this module after SPEC loads and before anything runs, so the transforms and panels it registers resolve wherever the run names them (a `used:` transform included); one that does not import is warned about and skipped. A study run imports its figures' code_modules itself; a Snakemake kit passes them to each experiment and analysis rule that reads a `used:` transform, and to the gather of such an experiment through `tvbo workflow finalize --code-module`, whose frozen specs carry no figures, so the kit needs a tvbo that has this flag. Local engine only. Repeatable.",
    ),
    compress: bool = typer.Option(
        True,
        "--compress/--no-compress",
        help="gzip-deflate the result HDF5 (default on; grids compress well). "
        "--no-compress writes uncompressed for maximum write speed.",
    ),
    save_all: bool = typer.Option(
        False,
        "--save-all",
        help="Persist every observation, including intermediates. By default only "
        "recorded outputs are saved (leaves + `record: true`); this keeps the "
        "scaffolding (e.g. a raw BOLD feeding an FC) for debugging.",
    ),
    subject_details: bool = typer.Option(
        False,
        "--subject-details",
        help="Keep the sex, age, diagnosis and other details of subjects in the experiment saved beside each result, which leaves them out by default. Local engine only.",
    ),
    max_iterations: int = typer.Option(
        None,
        "--max-iterations",
        min=1,
        help="Smoke cap: run at most N tuning iterations per algorithm AND per stage for "
        "THIS run (the recipe is untouched). A fit's post-tuning evaluation — the "
        "memory- and time-critical part of a long-horizon fit — is independent of how "
        "many tuning iterations preceded it, so `--max-iterations 1` reaches it in "
        "minutes to verify it runs/streams within memory.",
    ),
    smoke: bool = typer.Option(
        False,
        "--smoke",
        help="Shorthand for --max-iterations 1: the quickest run that still reaches the "
        "post-tuning evaluation (verify a fit executes / streams end to end).",
    ),
    figures: bool = typer.Option(
        True,
        "--figures/--no-figures",
        help="After a Study's experiments finish, render its declarative `figures:` "
        "(emit each render script and run it), so one command produces results AND "
        "figures. On by default; --no-figures skips rendering (e.g. a partial/smoke "
        "run whose panels would be placeholders). No effect on an experiment spec or "
        "a study without figures.",
    ),
    analyses: bool = typer.Option(
        True,
        "--analyses/--no-analyses",
        help="Run a Study's `analyses:` around its experiments. On by default; --no-analyses runs only the analyses its experiments read, skips the others and the figures that read them (e.g. a --limit probe of the simulations alone), and names the analysis containers it left stale. No effect on an experiment spec.",
    ),
    skip: list[str] = typer.Option(
        [],
        "--skip",
        help="When SPEC nests studies, skip these sub-studies by label, at any depth, "
        "their committed figures/results are reused as-is. "
        f"Skipping a study skips the studies it holds. {_common.SEVERAL}",
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        "-n",
        help="When SPEC nests studies, list the studies, analyses and result keys that "
        "WOULD run (honouring --skip) and emit nothing.",
    ),
    manifest_only: bool = typer.Option(
        False,
        "--manifest-only",
        help="When SPEC nests studies, emit the results manifest from existing containers "
        "and authored values only — run no study or experiment. The fast refresh for the "
        "two-tier build (the heavy `tvbo run` produces the containers; this restamps the "
        "manifest the manuscript reads).",
    ),
) -> None:
    """Run a SPEC (experiment or study) in the selected backend.

    Resolves *spec* to a `SimulationExperiment` or `SimulationStudy`, executes via *backend* on *engine*, and optionally writes results to `--output`.
    Non-local engines re-emit the run through `tvbo workflow ENGINE` and submit. The run itself is :mod:`tvbo.run.study`; this command turns the flags into its options and its refusals into exit codes.
    """
    given = _given(locals())
    if engine != "local":
        if dropped := [name for name in given if name not in _KIT_OPTIONS]:
            hints = "".join(f" {_LOCAL_ONLY[name]}" for name in dropped if name in _LOCAL_ONLY)
            _common.die(
                f"--engine {engine} emits a kit and starts it, which does not act on {', '.join(given[name] for name in dropped)}.{hints} State what shapes an experiment in its recipe, or run without --engine."
            )
        _dispatch_to_engine(engine, spec=spec, backend=backend, experiment=experiment, container=container, out_dir=out_dir)
        return

    # The command run anew reads the file fetched here, not the address again; an image can have a web address too, and keeps it.
    address = next((arg for arg in sys.argv[1:] if _common.is_web_address(arg) and arg != container), None)
    argv = [spec if arg == address else arg for arg in sys.argv[1:]]
    if datalad:
        _reexec_in_datalad(spec, out_dir, argv, address)
        return

    if container and os.environ.get("TVBO_IN_CONTAINER") != "1":
        _reexec_in_container(container, argv)
        return

    use_writable_template_home()

    kind, obj = _common.resolve_spec(spec)
    spec = _common.followed_document(spec, obj)

    simulation = [given[name] for name in _SIMULATION_OPTIONS if name in given]

    if parts_from is not None and not analysis:
        _common.die("--parts-from gathers the cells of an analysis's sweep; name the analysis with --analysis.")
    runs_tree = not targets and not analysis and has_nested(obj)
    tree_only = [given[name] for name in ("skip", "dry_run", "manifest_only") if name in given]
    if tree_only and not runs_tree:
        # Ignoring --dry-run would run and write everything it was asked only to list.
        what = "--targets" if targets else "--analysis" if analysis else f"a run of the {kind} {spec}"
        _common.die(f"{', '.join(tree_only)} only act on a run of a SPEC that nests studies; {what} would ignore them.")

    if targets:
        if kind != "study" or analysis or simulation:
            _common.die(
                "--targets scores a study's targets from the containers on disk and runs nothing else; pass it alone with a study SPEC."
            )
        if not getattr(obj, "targets", None):
            _common.die(f"{spec} declares no `targets:`.")
        write_targets(obj, spec, out_dir)
        return

    if runs_tree:
        # A study-of-studies runs every nested study end to end with the recipe's own settings, so any of these would be silently dropped — turning a one-container request into the whole tree, or reporting success for a --save-all that saved record-only.
        rejected = simulation + [given[name] for name in _RUN_OPTIONS if name in given]
        if rejected:
            _common.die(
                f"{spec} nests studies, so it runs every one of them end to end; "
                f"{', '.join(rejected)} would be ignored. Point the flag at the "
                "study that declares the work."
            )
        run_tree(
            obj,
            spec,
            out_dir,
            backend=backend,
            figures=figures,
            skip=skip,
            dry_run=dry_run,
            manifest_only=manifest_only,
        )
        return

    if analysis:
        # Ignoring one would exit 0 having simulated nothing, which a cluster reads as success.
        if simulation:
            _common.die(
                f"--analysis runs no experiments, so {', '.join(simulation)} would be ignored. Run them as a separate command."
            )
        if not analyses:
            _common.die("--analysis runs only the named analyses, which --no-analyses would skip; drop one of the two.")
        if kind != "study":
            _common.die(
                f"--analysis needs a study: {spec} resolves to a {kind}, which "
                f"declares no `analyses:`. Point it at the study that does."
            )
        pins = _assignments(pin, "--pin", "parameter=value")
        parts = _common.listed_parts(parts_from)
        import_code_modules(code_module)
        run_named_analyses(obj, spec, analysis, out_dir, reads=results_root, pins=pins, parts=parts)
        return

    if experiment and kind != "study":
        _common.die(f"--experiment selects an experiment of a study; {spec} resolves to a {kind}, so drop --experiment.")
    options = _run_options(
        backend=backend,
        set_=set_,
        pin=pin,
        max_iterations=max_iterations,
        smoke=smoke,
        duration=duration,
        subject=subject,
        session=session,
        results_root=results_root,
        rendered=rendered,
        limit=limit,
        shard=shard,
        compress=compress,
        save_all=save_all,
        subject_details=subject_details,
    )
    import_code_modules(code_module)
    if kind == "study":
        run_study(obj, spec, out_dir, options=options, experiment=experiment or None, figures=figures, analyses=analyses)
        return
    if kind == "experiment":
        run_experiment(obj, spec, out_dir, options=options)
        return

    _common.die(f"`tvbo run` does not yet support kind={kind!r}.")


# Helpers


_KIT_OPTIONS = frozenset({"engine", "backend", "experiment", "container", "out_dir"})
"""The options a run on another engine than ``local`` hands to the kit it emits."""

_SIMULATION_OPTIONS = ("experiment", "shard", "rendered", "limit", "subject", "session", "duration", "max_iterations", "smoke", "set_")  # fmt: skip
"""The options that select or reshape simulations."""

_RUN_OPTIONS = ("pin", "save_all", "compress", "subject_details", "results_root", "analyses", "code_module")
"""The options besides those that shape the run of one study or experiment, and none of a study that nests others."""

_LOCAL_ONLY = {
    "analysis": "A kit runs the whole study, so run the named analyses here.",
    "code_module": "The kit decides what its rules import, and a Snakemake kit passes them the modules a figure declares under `code_modules:`.",
    "dry_run": "`tvbo workflow <engine>` emits the kit, and `tvbo workflow submit <kit> --dry-run` shows what it would run.",
    "session": "A kit fans out one task per subject and none per session.",
    "subject_details": "`tvbo workflow <engine> --subject-details` lets the kit itself carry them.",
}
"""What to do instead, for the options a kit does not act on that have a counterpart."""


def _given(values: dict[str, Any]) -> dict[str, str]:
    """The options of :func:`run` that *values*, its arguments, set to something else than their default, each by its parameter's name and spelled as on the command line."""
    given = {}
    for name, parameter in inspect.signature(run).parameters.items():
        option, value = parameter.default, values[name]
        if isinstance(option, OptionInfo) and value not in (None, [], option.default):
            spelled = option.param_decls[0].split("/")
            given[name] = spelled[-1] if value is False else spelled[0]
    return given


def _run_options(
    *,
    backend: str | None,
    set_: list[str],
    pin: list[str],
    max_iterations: int | None,
    smoke: bool,
    duration: float | None,
    subject: str | None,
    session: str | None,
    results_root: Path | None,
    rendered: Path | None,
    limit: int | None,
    shard: str | None,
    compress: bool,
    save_all: bool,
    subject_details: bool,
) -> RunOptions:
    """The flags that shape each experiment's run, as the library's :class:`~tvbo.run.study.options.RunOptions`.

    A malformed flag is a usage error here, before any experiment starts. ``--smoke`` is shorthand for ``--max-iterations 1``, and an explicit ``--max-iterations`` wins. The ``--rendered`` script is read once, here, and handed to every experiment run as the code it executes in place of generated code.
    """
    rendered_code = None
    if rendered is not None:
        try:
            rendered_code = Path(rendered).read_text(encoding="utf-8")
        except OSError as e:
            _common.die(f"--rendered: cannot read {rendered}: {e}")
    chunk = None
    if shard:
        chunk = _parse_chunk(shard)
        _common.info(f"sharding: cell j runs iff j%{chunk[1]}=={chunk[0]}")
    return RunOptions(
        backend=backend,
        overrides=_assignments(set_, "--set", "path=value"),
        pins=_assignments(pin, "--pin", "parameter=value"),
        max_iterations=max_iterations if max_iterations is not None else (1 if smoke else None),
        duration=duration,
        subject=subject,
        session=session,
        results_root=results_root,
        rendered_code=rendered_code,
        limit=limit,
        shard=chunk,
        compress=compress,
        record_only=not save_all,
        subject_details=subject_details,
    )


def _assignments(items: list[str], flag: str, form: str) -> tuple[tuple[str, Any], ...]:
    """Each ``KEY=VALUE`` of a repeatable *flag* as a ``(key, value)`` pair, the value coerced to the type it spells."""
    pairs = (_common.parse_assignment(raw, flag, form) for raw in items)
    return tuple((key, coerce_value(value)) for key, value in pairs)


def _parse_chunk(s: str) -> tuple[int, int]:
    if "/" not in s:
        raise typer.BadParameter("--shard must be of the form i/N")
    i_s, n_s = s.split("/", 1)
    i, n = int(i_s), int(n_s)
    if not (0 <= i < n):
        raise typer.BadParameter(f"--shard i={i} out of range [0,{n})")
    return i, n


def _dispatch_to_engine(
    engine: str, *, spec: str, backend: str, experiment: list[str], container: str | None, out_dir: Path | None
) -> None:
    """Emit a workflow kit for *engine* and submit/execute it, all in-process.

    Shares the emit + execute path with ``tvbo workflow <engine>`` rather than re-shelling ``tvbo`` (which needs it on ``$PATH`` — fragile under venv / module / container setups on HPC) and rather than building the plan twice.

    The flags reach the plan as the ``--set`` assignments ``tvbo workflow`` takes: *container* is the image every task runs in, and *out_dir* is the results root, resolved against the directory the command runs in exactly as ``-o`` is for a local run. *out_dir* is also where the kit itself is written.
    """
    from tvbo.cli import workflow as _workflow_cmd
    from tvbo.run.workflow.kit.launch import Submission, execute_emitted

    submission = Submission(engine)

    overrides: list[str] = []
    if container:
        overrides.append(f"container={container}")
    if out_dir:
        # Absolute, because the tasks run from the kit directory rather than from here.
        overrides.append(f"out_dir={Path(out_dir).resolve()}")

    kit_dir = _workflow_cmd._emit(
        engine, spec=spec, backend=backend, experiment=experiment, output=out_dir, override=overrides, stdout=False
    )
    if kit_dir is None:
        _common.die("failed to emit workflow kit")
    execute_emitted(kit_dir, submission)


def _reexec_in_container(image: str, argv: list[str]) -> None:
    """Re-exec ``tvbo`` inside *image* via Singularity (preferred) or Docker.

    *image* is resolved the way a workflow kit resolves its ``container`` (:func:`tvbo.run.workflow.containers.resolve_container_ref`), so ``tvbo`` and a bare ``ghcr.io/…:tag`` name the same image on both paths. Docker takes the reference without its ``docker://`` transport and cannot run a local ``.sif`` or a non-Docker transport at all, which is refused by name. Both paths set ``TVBO_IN_CONTAINER=1`` so the inner run does not re-exec again.
    """
    from tvbo.run.workflow.containers import resolve_container_ref

    ref = resolve_container_ref(image)
    use_singularity = bool(os.environ.get("SINGULARITY_BIND")) or shutil.which("singularity")
    cwd = os.getcwd()
    if use_singularity:
        cmd = ["singularity", "exec", "--env", "TVBO_IN_CONTAINER=1", "--bind", f"{cwd}:{cwd}", ref, "tvbo", *argv]
    elif ref.startswith("docker://"):
        ref = ref.removeprefix("docker://")
        cmd = ["docker", "run", "--rm", "-e", "TVBO_IN_CONTAINER=1", "-v", f"{cwd}:{cwd}", "-w", cwd, ref, "tvbo", *argv]
    else:
        _common.die(f"--container {image}: Docker runs registry images only, and singularity is not on PATH to run {ref}.")
    _common.info("$ " + " ".join(shlex.quote(c) for c in cmd))
    raise SystemExit(subprocess.run(cmd).returncode)
