"""Starts a kit with its engine."""

from __future__ import annotations

import logging
import os
import re
import shlex
import subprocess
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from tvbo.common.names import known_names, listed_names
from tvbo.run.study.errors import StudyRunError
from tvbo.run.workflow.engines import ENGINES
from tvbo.run.workflow.kit.files import file_stamps, keep_unchanged_times
from tvbo.run.workflow.kit.names import rule_key

logger = logging.getLogger(__name__)


def resolve_launcher(name: str) -> str | None:
    """Find an engine launcher, preferring the environment tvbo itself runs in.

    ``snakemake`` is normally installed alongside ``tvbo`` in the same venv, and a cluster user runs the CLI by absolute path (``.venv/bin/tvbo …``) rather than activating it — which leaves that venv's ``bin`` off ``PATH``, so a bare :func:`shutil.which` misses a launcher sitting right next to the running interpreter. Look there first, then fall back to ``PATH``. Returns the resolved path, or ``None`` when the launcher genuinely is not installed.
    """
    import shutil
    import sys

    sibling = Path(sys.executable).parent / name
    if sibling.is_file() and os.access(sibling, os.X_OK):
        return str(sibling)
    return shutil.which(name)


def datalad_launcher() -> str:
    """The ``datalad`` launcher :func:`resolve_launcher` finds, which ``--datalad`` runs; aborts the CLI when DataLad is not installed."""
    found = resolve_launcher("datalad")
    if found is None:
        raise StudyRunError(
            "--datalad needs the `datalad` command, which is not on PATH; install DataLad or leave out --datalad."
        )
    return found


@dataclass(frozen=True)
class Submission:
    """How a kit is started: with which *engine*, and what of it.

    ``array`` restricts a Slurm submission to an index or range (``'0'`` for a single smoke task, ``'0-3'`` for four) and ``array_throttle`` caps how many of those tasks run at once. ``profile`` replaces a Snakemake kit's shipped ``profile/`` by a named or path profile, such as a site's own that carries the cluster's executor; the rules' ``resources:`` apply on top of either. ``cores`` runs a Snakemake kit on this machine. ``experiment`` names the experiments of a Snakemake study kit to run. ``code_source`` picks the pre-rendered or the newly rendered code (``frozen`` or ``spec``) over the kit's default. ``dry_run`` asks the engine to report the work and queue nothing.

    Raises:
        StudyRunError: The engine is unknown, does not act on an option that is given (:attr:`tvbo.run.workflow.engines.Engine.options`), or is given an ``array_throttle`` and no ``array`` to cap.
    """

    engine: str
    array: str | None = None
    array_throttle: int | None = None
    profile: str | None = None
    cores: str | None = None
    code_source: str | None = None
    experiment: str | Sequence[str] = ()
    dry_run: bool = False

    def __post_init__(self) -> None:
        if self.engine not in ENGINES:
            raise StudyRunError(f"There is no engine named {self.engine!r}. Known: {', '.join(ENGINES)}.")
        shaping = {name for engine in ENGINES.values() for name in engine.options}
        given = sorted(name for name in shaping if getattr(self, name) not in (None, (), []))
        if ignored := [f"--{name.replace('_', '-')}" for name in given if name not in ENGINES[self.engine].options]:
            raise StudyRunError(f"A {self.engine} kit does not act on {', '.join(ignored)}; leave it out.")
        if self.array_throttle is not None and self.array is None:
            raise StudyRunError("--array-throttle caps the tasks --array names; give both.")

    @property
    def array_spec(self) -> str | None:
        """The ``--array`` Slurm is handed: the indices, capped at the throttle where one is given."""
        return self.array if self.array_throttle is None else f"{self.array}%{self.array_throttle}"


def experiment_targets(kit_dir: Path, experiments: Iterable[str]) -> list:
    """Map the experiments a submission names (``--experiment 41,50``) to a study kit's Snakemake rule targets (``exp_41 exp_50``), so ONE full-study pack runs any subset of its experiments at submit time. Validated against the kit's Snakefile — a typo or an experiment not in the pack fails here, not with an opaque Snakemake ``MissingRuleException`` mid-run."""
    snakefile = kit_dir / ENGINES["snakemake"].artefact
    if not snakefile.is_file():
        raise StudyRunError(f"--experiment needs the kit's {snakefile.name} to validate against, and {kit_dir} has none.")
    # Rules emit as `exp_<key>` (standalone kit) or `<study>_exp_<key>` (study pack); a fanned experiment's rule carries the fan's wildcards, so its `_gather` rule is the target.
    rules = set(re.findall(r"^rule\s+([A-Za-z0-9_]+)\s*:", snakefile.read_text(), re.M))
    rules.discard("all")
    targets = {
        rule[prefix.end() :]: f"{rule}_gather" if f"{rule}_gather" in rules else rule
        for rule in sorted(rules)
        if not (rule.endswith("_gather") and rule.removesuffix("_gather") in rules)
        for prefix in re.finditer(r"(?:^|(?<=_))exp_", rule)
    }
    asked = [rule_key(name) for name in listed_names(experiments)] or experiments
    return [targets[key] for key in known_names(asked, targets.keys(), "experiment in the kit", StudyRunError)]


def _execute_engine_artefact(artefact: Path, submission: Submission) -> None:
    """Start the rendered workflow *artefact* as *submission* says, from the artefact's own directory, so the generated script can use the relative ``spec/`` and ``scripts/`` paths of an emitted kit.

    A Snakemake kit goes to the scheduler where one is on this machine. ``cores``, or a machine without ``sbatch``, runs it here instead, which replaces only the profile's executor: the rules still run in the container the profile declares.
    """
    engine = submission.engine
    # Resolve to an absolute launcher so a venv-installed console script is found even when that venv's bin/ is not on PATH (see :func:`resolve_launcher`).
    exe = resolve_launcher(ENGINES[engine].launcher) or ENGINES[engine].launcher
    if engine == "slurm":
        cmd = [exe]
        if submission.dry_run:
            cmd.append("--test-only")
        if submission.array_spec is not None:
            cmd.append(f"--array={submission.array_spec}")
        cmd.append(artefact.name)
    elif engine == "snakemake":
        has_scheduler = bool(resolve_launcher("sbatch"))  # checks the venv sibling AND $PATH
        use_profile = submission.profile or ("profile" if (artefact.parent / "profile" / "config.yaml").exists() else None)
        run_local = submission.cores is not None or not has_scheduler
        if run_local and submission.cores is None:
            logger.info("no SLURM scheduler found (no `sbatch`); running locally")
        cmd = [exe]
        if use_profile:
            cmd += ["--profile", use_profile]
        if run_local:
            cmd += ["--executor", "local"]
        if run_local or not use_profile:
            cmd += ["--cores", submission.cores or "all"]
        if submission.dry_run:
            cmd.append("--dry-run")
        cmd += experiment_targets(artefact.parent, submission.experiment)
    elif engine == "nextflow":
        cmd = [exe, "run", artefact.name]
        if submission.dry_run:
            cmd.append("-preview")
    # Select the frozen-vs-spec code source for this run by exporting TVBO_CODE_SOURCE into the engine's environment; each rule's shell reads it (default = the kit's emit-time default). Inherited by a local run and by any executor that forwards the environment.
    env = None
    if submission.code_source is not None:
        env = {**os.environ, "TVBO_CODE_SOURCE": submission.code_source}
        logger.info(f"code source: TVBO_CODE_SOURCE={submission.code_source}")
    logger.info("$ " + " ".join(shlex.quote(c) for c in cmd))
    subprocess.run(cmd, check=True, cwd=artefact.parent, env=env)


def execute_emitted(kit: Path, submission: Submission) -> None:
    """Start the kit in the directory *kit* as *submission* says.

    For Slurm this submits the array job and then chains the gather job (``finalize.sbatch``) with an ``afterok`` dependency, so the run converges to one reassembled result with no manual step. A dry run queues nothing, so it skips that chain and the engine only reports the work it would do.
    """
    if submission.engine == "slurm" and not submission.dry_run:
        _submit_slurm_chain(kit, submission.array_spec)
    else:
        _execute_engine_artefact(kit / ENGINES[submission.engine].artefact, submission)


def _submit_slurm_chain(out_dir: Path, slurm_array: str | None = None) -> None:
    """Submit ``run.sbatch`` (array), then ``finalize.sbatch`` with a dependency.

    ``sbatch --parsable`` returns the array job id; the gather job is submitted ``--dependency=afterok`` on it and told where the shards landed via ``TVBO_SHARD_DIR``, so it reassembles them into one result once every task succeeds. Each task's slice is named by its own ``split-`` entity, so they share one flat ``shards/`` directory.
    """
    cmd = ["sbatch", "--parsable"]
    if slurm_array is not None:
        cmd.append(f"--array={slurm_array}")
    cmd.append(ENGINES["slurm"].artefact)
    logger.info("$ " + " ".join(shlex.quote(c) for c in cmd))
    res = subprocess.run(cmd, check=True, cwd=out_dir, capture_output=True, text=True)
    job_id = (res.stdout or "").strip().split(";")[0]
    logger.info(f"submitted array job {job_id}")

    finalize = out_dir / "finalize.sbatch"
    if finalize.exists() and job_id:
        base = job_id.split("_")[0]
        fcmd = ["sbatch", f"--dependency=afterok:{base}", "--export=ALL,TVBO_SHARD_DIR=shards", finalize.name]
        logger.info("$ " + " ".join(shlex.quote(c) for c in fcmd))
        subprocess.run(fcmd, check=True, cwd=out_dir)
        logger.info(f"submitted gather job (afterok:{base}) — one result when the array finishes")


def detect_engine_from_kit(kit_dir: Path) -> str | None:
    """Infer an already-emitted kit's engine from its artefact file.

    A kit carries exactly one engine artefact (``run.sbatch`` / ``Snakefile`` / ``main.nf``); its presence names the engine to submit with.
    """
    for name, engine in ENGINES.items():
        if (kit_dir / engine.artefact).exists():
            return name
    return None


def kit_specs(spec_dir: Path) -> list[Path]:
    """The experiment and study specs in a kit's *spec_dir*, a Slurm kit's ``<key>.yaml`` or a Snakemake kit's ``<key>/experiment.yaml``: those whose top level declares ``dynamics``, ``network`` or ``experiments`` and which are not a frozen network (``tvbo_class: tvbo:Network``, whose per-node ``dynamics`` an experiment's can look like); a subject listing declares none of them. Each is read with tvbo's loader, so a spec that includes a fragment with ``!include`` is read as a run reads it, and a file that loader cannot read is passed over."""
    import yaml

    from tvbo.specify.sources.yaml_loader import declared_class, load_as_dict

    def _read(path: Path):
        try:
            return load_as_dict(path)
        except (OSError, RuntimeError, ValueError, yaml.YAMLError):
            return None

    candidates = sorted([*spec_dir.glob("*.yaml"), *spec_dir.glob("*/experiment.yaml")]) if spec_dir.is_dir() else []
    declared = [(p, _read(p)) for p in candidates]
    return [
        p
        for p, top in declared
        if isinstance(top, dict) and declared_class(top) != "Network" and {"dynamics", "network", "experiments"} & set(top)
    ]


def _tar_extractall_safe(tar, dest: Path) -> None:
    """Extract *tar* into *dest*, using the ``data`` filter where available.

    The ``filter='data'`` guard (Python >= 3.12) rejects members with absolute or ``..`` paths; older interpreters fall back to a plain extract. Kits are emitted by tvbo, so this is defensive rather than a trust boundary.
    """
    try:
        tar.extractall(dest, filter="data")
    except TypeError:
        tar.extractall(dest)


def resolve_kit_dir(kit: Path, force: bool = False, dest_override: Path | None = None) -> Path:
    """Resolve a kit path that may be a directory or a packaged archive.

    A directory is returned as-is. A ``.tar.gz`` / ``.tgz`` / ``.tar`` / ``.zip`` archive is extracted into *dest_override* (default: next to itself) and the kit root inside it (the directory holding the engine artefact) is returned, so a shipped kit runs without a manual unzip. Point *dest_override* at a fresh directory to run a second copy in parallel without touching an in-progress kit's ``results/`` + ``logs/``. An already-extracted kit at the destination is reused rather than re-extracted, so a re-submit never clobbers an in-progress ``results/`` — unless *force*, which re-extracts a freshly re-uploaded archive over the stale kit files (Snakefile/spec/code/profile) while leaving ``results/`` and ``.snakemake/`` (not in the archive) untouched, so the run resumes anew; a file the archive holds unchanged keeps its modification time (:func:`keep_unchanged_times`), so Snakemake keeps the results made from it.
    """
    if kit.is_dir():
        return kit
    if not kit.is_file():
        raise StudyRunError(f"not a kit directory or archive: {kit}")
    name = kit.name.lower()
    is_tar = name.endswith((".tar.gz", ".tgz", ".tar"))
    is_zip = name.endswith(".zip")
    if not (is_tar or is_zip):
        raise StudyRunError(f"{kit} is neither a kit directory nor a .tar.gz/.tgz/.tar/.zip archive.")
    import tarfile
    import zipfile

    dest = dest_override or kit.parent
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(kit) if is_zip else tarfile.open(kit) as arc:
        names = arc.namelist() if is_zip else arc.getnames()
        tops = sorted({n.split("/", 1)[0] for n in names if n and not n.startswith("/")})
        if not force:
            for t in tops:  # reuse an already-extracted kit; keep its results
                d = dest / t
                if d.is_dir() and detect_engine_from_kit(d):
                    logger.info(f"kit already extracted → {d} (reusing; pass --force to re-extract)")
                    return d
        stamps = file_stamps(dest / n for n in names)
        # results/ and .snakemake/ are not in the archive, so they survive and the run resumes.
        arc.extractall(dest) if is_zip else _tar_extractall_safe(arc, dest)
        keep_unchanged_times(stamps)
    for t in tops:
        d = dest / t
        if d.is_dir() and detect_engine_from_kit(d):
            logger.info(f"extracted kit → {d}")
            return d
    if detect_engine_from_kit(dest):  # artefact sat at the archive root
        return dest
    raise StudyRunError(
        f"{kit} did not contain an engine artefact ({', '.join(engine.artefact for engine in ENGINES.values())})."
    )


def provision_env_layer(kit: Path, *, dry_run: bool) -> None:
    """Run the kit's one-time setup.sh (provisions declared requirements into a venv).

    No-op when the kit declares no layer (no setup.sh). On a dry run it only reports the step. A failure is fatal: without the layer, every task crashes on the first import of a declared dependency, far from here — better to stop at submit with a clear message.
    """
    setup = kit / "setup.sh"
    if not setup.exists():
        return
    if dry_run:
        logger.info(f"[dry-run] would run {setup.name} (provision declared requirements into a venv)")
        return
    logger.info("provisioning the declared-requirements venv (setup.sh)…")
    result = subprocess.run(["bash", setup.name], cwd=str(kit))
    if result.returncode != 0:
        raise StudyRunError(
            f"setup.sh failed (exit {result.returncode}). The requirements venv is not in "
            f"place, so every task would crash on its first import — refusing to submit. "
            f"For a containerized kit, check the image and `apptainer`/`singularity` are available here."
        )
