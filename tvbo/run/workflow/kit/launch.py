"""Starts a kit with its engine."""

from __future__ import annotations

import logging
import os
import re
import shlex
import subprocess
from pathlib import Path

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


def _experiment_targets(kit_dir: Path, experiment: str) -> list:
    """Map a ``--experiment`` selector (``'41,50'``) to a study kit's Snakemake rule targets (``exp_41 exp_50``), so ONE full-study pack runs any subset of its experiments at submit time. Validated against the kit's Snakefile — a typo or an experiment not in the pack fails here, not with an opaque Snakemake ``MissingRuleException`` mid-run."""
    snakefile = kit_dir / ENGINES["snakemake"].artefact
    if not snakefile.is_file():
        raise StudyRunError(f"--experiment needs the kit's {snakefile.name} to validate against, and {kit_dir} has none.")
    # Rules emit as `exp_<key>` (standalone kit) or `<study>_exp_<key>` (study pack); a fanned experiment's rule carries the fan's wildcards, so its `_gather` rule is the target.
    rules = set(re.findall(r"^rule\s+([A-Za-z0-9_]+)\s*:", snakefile.read_text(), re.M))
    rules.discard("all")
    targets, missing = [], []
    for tok in (t.strip() for t in str(experiment).split(",") if t.strip()):
        key = rule_key(tok)
        match = [r for r in rules if r == "exp_" + key or r.endswith("_exp_" + key)]
        if match:
            gather = match[0] + "_gather"
            targets.append(gather if gather in rules else match[0])
        else:
            missing.append(key)
    if missing:
        raise StudyRunError(
            f"--experiment: the kit has no rule for {missing}; its experiments are "
            f"{sorted(re.sub(r'^.*exp_', '', r) for r in rules)}."
        )
    return targets


def _execute_engine_artefact(
    engine: str,
    artefact: Path,
    *,
    slurm_array: str | None = None,
    dry_run: bool = False,
    profile: str | None = None,
    cores: str | None = None,
    code_source: str | None = None,
    experiment: str | None = None,
) -> None:
    """Submit/execute a rendered workflow artefact for *engine*.

    Runs from the artefact's own directory so the generated script can use the relative ``spec/`` and ``scripts/`` paths of an emitted kit. *slurm_array* restricts a Slurm submission to an index or range (``'0'`` for a single smoke task, ``'0-3'`` for four); ignored for non-Slurm engines. *dry_run* asks the engine to resolve and report the work without running or queueing it — each engine spells that differently, so it maps to the engine's own flag.
    *profile* (Snakemake only) overrides the kit's shipped ``profile/`` with a named or path profile — e.g. a site profile like ``cubi-v1`` that carries the cluster's canonical executor config; the Snakefile's per-rule ``resources:`` apply on top of whichever profile is used. *cores* (Snakemake only) forces a LOCAL run on that many cores (``'all'`` for every core), overriding only the profile's executor — its container/bind/retry settings still apply — the native local-testing path; the SAME kit submits to the scheduler on HPC when *cores* is unset.
    """
    if engine not in ENGINES:
        raise StudyRunError(f"unsupported engine {engine!r}; expected {'|'.join(ENGINES)}")
    # Resolve to an absolute launcher so a venv-installed console script is found even when that venv's bin/ is not on PATH (see :func:`resolve_launcher`).
    exe = resolve_launcher(ENGINES[engine].launcher) or ENGINES[engine].launcher
    if experiment and engine != "snakemake":
        raise StudyRunError(f"--experiment selects experiments from a snakemake study kit; this is a {engine!r} kit.")
    if engine == "slurm":
        cmd = [exe]
        if dry_run:
            cmd.append("--test-only")
        if slurm_array is not None:
            cmd.append(f"--array={slurm_array}")
        cmd.append(artefact.name)
    elif engine == "snakemake":
        has_scheduler = bool(resolve_launcher("sbatch"))  # checks the venv sibling AND $PATH
        use_profile = profile or ("profile" if (artefact.parent / "profile" / "config.yaml").exists() else None)
        run_local = cores is not None or not has_scheduler
        if run_local and cores is None:
            logger.info("no SLURM scheduler found (no `sbatch`); running locally")
        cmd = [exe]
        if use_profile:
            cmd += ["--profile", use_profile]
        if run_local:
            cmd += ["--executor", "local"]
        if run_local or not use_profile:
            cmd += ["--cores", cores or "all"]
        if dry_run:
            cmd.append("--dry-run")
        if experiment:
            cmd += _experiment_targets(artefact.parent, experiment)
    elif engine == "nextflow":
        cmd = [exe, "run", artefact.name]
        if dry_run:
            cmd.append("-preview")
    # Select the frozen-vs-spec code source for this run by exporting TVBO_CODE_SOURCE into the engine's environment; each rule's shell reads it (default = the kit's emit-time default). Inherited by a local run and by any executor that forwards the environment.
    env = None
    if code_source is not None:
        env = {**os.environ, "TVBO_CODE_SOURCE": code_source}
        logger.info(f"code source: TVBO_CODE_SOURCE={code_source}")
    logger.info("$ " + " ".join(shlex.quote(c) for c in cmd))
    subprocess.run(cmd, check=True, cwd=artefact.parent, env=env)


def execute_emitted(
    engine: str,
    out_dir: Path,
    *,
    slurm_array: str | None = None,
    dry_run: bool = False,
    profile: str | None = None,
    cores: str | None = None,
    code_source: str | None = None,
    experiment: str | None = None,
) -> None:
    """Execute a generated workflow artefact inside *out_dir*.

    For Slurm this submits the array job and then chains the gather job (``finalize.sbatch``) with an ``afterok`` dependency, so the run converges to one reassembled result with no manual step. With *dry_run* nothing is queued: the engine only reports the work it would do, so the Slurm chain is skipped (there is no array job id to depend on). *profile* overrides the Snakemake profile and *cores* forces a local Snakemake run (see :func:`_execute_engine_artefact`).
    """
    if engine == "slurm" and not dry_run:
        # The chain submits the whole array; it has no per-experiment target, so an ignored selector would burn the study's allocation on work nobody asked for.
        if experiment:
            raise StudyRunError(f"--experiment selects experiments from a snakemake study kit; this is a {engine!r} kit.")
        _submit_slurm_chain(out_dir, slurm_array=slurm_array, code_source=code_source)
    else:
        _execute_engine_artefact(
            engine,
            out_dir / ENGINES[engine].artefact,
            slurm_array=slurm_array,
            dry_run=dry_run,
            profile=profile,
            cores=cores,
            code_source=code_source,
            experiment=experiment,
        )


def _submit_slurm_chain(out_dir: Path, *, slurm_array: str | None = None, code_source: str | None = None) -> None:
    """Submit ``run.sbatch`` (array), then ``finalize.sbatch`` with a dependency.

    ``sbatch --parsable`` returns the array job id; the gather job is submitted ``--dependency=afterok`` on it and told where the shards landed via ``TVBO_SHARD_DIR``, so it reassembles them into one result once every task succeeds. Each task's slice is named by its own ``split-`` entity, so they share one flat ``shards/`` directory. When *code_source* is set it is exported into the submit environment as ``TVBO_CODE_SOURCE`` (``sbatch`` forwards it to the job via its default ``--export=ALL``), selecting the frozen-vs-spec code source per submission.
    """
    env = None
    cmd = ["sbatch", "--parsable"]
    if slurm_array is not None:
        cmd.append(f"--array={slurm_array}")
    if code_source is not None:
        cmd.append(f"--export=ALL,TVBO_CODE_SOURCE={code_source}")
        env = {**os.environ, "TVBO_CODE_SOURCE": code_source}
        logger.info(f"code source: TVBO_CODE_SOURCE={code_source}")
    cmd.append(ENGINES["slurm"].artefact)
    logger.info("$ " + " ".join(shlex.quote(c) for c in cmd))
    res = subprocess.run(cmd, check=True, cwd=out_dir, capture_output=True, text=True, env=env)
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


def array_spec(array: str | None, throttle: int | None) -> str | None:
    """The ``--array`` spec Slurm is handed: *array*, capped at *throttle* concurrent tasks when both are given."""
    return f"{array}%{throttle}" if array is not None and throttle is not None else array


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
