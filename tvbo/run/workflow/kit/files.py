"""The dataset files, the constants and the result containers a kit carries."""

from __future__ import annotations

import logging
import os
import re
import time
from pathlib import Path

from tvbo.run.study.analyses import run_named_analyses
from tvbo.run.study.errors import StudyRunError
from tvbo.run.workflow.kit.names import file_safe, kit_dataset_id
from tvbo.specify.records import slot_of
from tvbo.specify.sources.study_layout import spec_base

logger = logging.getLogger(__name__)


def stage_sourced_parameters(experiment, out_dir: Path, written: set[Path]) -> None:
    """Copy the file each parameter of *experiment* reads through a relative ``source`` into the kit's ``constants/``, under its own name, and leave that ``source`` as declared.

    The file is the one the authoring run reads (:func:`tvbo.specify.sources.param_io.resolve_path`). In a kit the declared ``source`` resolves against the frozen spec's folder, which does not hold it, so the reader takes the file of that name under ``$TVBO_CONSTANTS_DIR`` or the run directory's ``constants/`` (:func:`tvbo.specify.sources.matrix_io.resolve_staged_path`), as a frozen script finds the arrays it loads, and a kit rule runs from the kit root. Two different files under one name are refused (:func:`copy_into_bundle`, with *written* the emission's record of the files it has placed). An absolute ``source`` is staged with the arrays a frozen script loads (:func:`bundle_script_artifacts`), and one that names no file is left to the run.
    """
    from tvbo.specify.pytree import traverse_metadata
    from tvbo.specify.sources.param_io import resolve_path

    source_dir = experiment.reference_context()["source_dir"]

    def stage(_name, param, _path):
        source = str(param.source or "")
        file = resolve_path(source, source_dir) if source and not Path(source).is_absolute() else None
        if file is not None and file.is_file():
            copy_into_bundle(file, out_dir / "constants" / file.name, written)

    traverse_metadata(experiment, callback=stage)


def write_listing(spec_dir: Path, kind: str, ident, entries: list, written: dict) -> str:
    """Write the list of subjects of the *kind* (``dataset`` or ``cohort``) named *ident* beside the frozen spec in *spec_dir* and return the file's name, which the frozen spec records.

    A dataset's subjects go to ``dataset-<id>_subjects.yaml`` and a cohort's members to ``cohort-<id>_members.txt``, the identifier made file-safe (:func:`file_safe`): one identifier per line for a list of identifiers, a YAML list for entries that state more. *written* maps each name this kit has written to the record it holds, so two records whose identifiers map to one name are refused rather than one list overwriting the other. The log line gives the count.
    """
    import yaml

    name = f"{kind}-{file_safe(ident)}_{'subjects.yaml' if kind == 'dataset' else 'members.txt'}"
    if name in written and written[name] != str(ident):
        raise ValueError(
            f"{kind}s {written[name]!r} and {str(ident)!r} would both be written to {name} in the kit; rename one of them."
        )
    written[name] = str(ident)
    path = spec_dir / name
    path.parent.mkdir(parents=True, exist_ok=True)
    if all(isinstance(entry, str) for entry in entries):
        path.write_text("".join(f"{entry}\n" for entry in entries), encoding="utf-8")
    else:
        path.write_text(yaml.safe_dump(entries, sort_keys=False), encoding="utf-8")
    logger.info(f"wrote {path.name} beside the frozen spec ({len(entries)} subjects)")
    return path.name


def fan_out_subjects(listed, fan_out: list[str]) -> dict:
    """The dataset's own entries for the subjects in *fan_out*, keyed by subject id in fan-out order; a subject the dataset does not list (one found by discovery) gets a bare ``Subject``."""
    from tvbo.specify.datamodel import Subject
    from tvbo.specify.sources.cohort import subject_entries

    entries = subject_entries(listed)
    return {sid: entries.get(sid) or Subject(subject_id=sid) for sid in fan_out}


def copy_into_bundle(src: Path, dst: Path, written: set[Path] | None = None) -> tuple[int, int, int]:
    """Copy *src* (a file or a directory) to *dst*, keeping what is already there when identical; return ``(files, bytes, refreshed)``, the files copied, their size, and how many of them replaced a stale file.

    *written* holds every file this emission has placed or found identical, and is added to. A file at *dst* whose content differs is told apart by it: one this emission wrote is a hard error, since two experiments of one kit would otherwise read different data under one name, and one an earlier emission left is stale and is overwritten; a call given none refuses nothing.

    The copy gets a current modification time rather than the source's, so Snakemake sees a changed file as newer than the results made from the one before, however old the source is, and a cluster's scratch cleaner, which deletes by age, does not treat a dataset frozen today as expired.
    """
    import filecmp
    import shutil

    pairs = [(f, dst / f.relative_to(src)) for f in sorted(src.rglob("*")) if f.is_file()] if src.is_dir() else [(src, dst)]
    written = set() if written is None else written
    n_files = n_bytes = n_refreshed = 0
    for source, target in pairs:
        claimed = target.resolve()
        if target.exists():
            if target.samefile(source) or filecmp.cmp(source, target, shallow=False):
                written.add(claimed)
                continue
            if claimed in written:
                raise StudyRunError(f"this emission already wrote {target}, with content that differs from {source}.")
            n_refreshed += 1
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(source, target)
        written.add(claimed)
        n_files += 1
        n_bytes += target.stat().st_size
    return n_files, n_bytes, n_refreshed


def file_stamps(paths) -> dict[Path, tuple[str, int]]:
    """Each of *paths* that is a file, with its content digest and modification time in nanoseconds."""
    from tvbo.run.provenance import digest_of

    return {f: (digest_of(f).value, f.stat().st_mtime_ns) for f in paths if f.is_file()}


def keep_unchanged_times(before: dict[Path, tuple[str, int]]) -> None:
    """Give every file of *before* (:func:`file_stamps`) that was written again with the same content its earlier modification time back, and one whose content changed the current time, so Snakemake reruns exactly the rules that read a changed file."""
    for f, (digest, _) in file_stamps(before).items():
        old_digest, old_time = before[f]
        when = old_time if digest == old_digest else time.time_ns()
        os.utime(f, ns=(when, when))


def _refreshed_note(n_refreshed: int) -> str:
    """How an emission reports the stale files it overwrote, empty when it overwrote none."""
    return f", {n_refreshed} of them refreshing a stale file from an earlier emission" if n_refreshed else ""


def bundle_dataset(
    experiment, kit_dir: Path, spec_dir: Path, select: dict | None = None, written: set[Path] | None = None
) -> str | None:
    """Copy the dataset files *experiment* reads into the kit; return the root its frozen spec records, relative to *spec_dir*.

    *written* is the emission's record of the files it has placed (:func:`copy_into_bundle`), shared by every experiment frozen into one kit; a call given none is an emission of its own.

    A kit carries its data: each fan-out subject's empirical targets and the file of every cohort member a reference of the experiment reads (:meth:`SimulationExperiment.dataset_bundle_files`, with *select* pinning the variant), so it runs on a host that has never seen the author's data tree. They land in ``<kit>/data/<dataset_id>/sub-<id>/`` (:func:`kit_dataset_id`), one tree per dataset that every experiment of the kit reading that dataset shares, and the frozen spec's ``dataset.bids_root`` points there. Returns None for an experiment that reads no dataset file.

    A file that cannot be resolved (a missing file, an over-tight ``--bundle-select``) is a hard error: keeping the machine-specific root would ship a kit that fails on every node.
    """
    try:
        manifest = experiment.dataset_bundle_files(select or {})
    except (FileNotFoundError, LookupError, ValueError) as exc:
        raise StudyRunError(f"bundling the dataset of experiment {getattr(experiment, 'id', None)!r}: {exc}") from exc
    if not manifest:
        return None
    dataset_id = kit_dataset_id(experiment)
    dest_dir = kit_dir / "data" / file_safe(dataset_id)
    written = set() if written is None else written
    n_files = n_bytes = n_held = n_refreshed = 0
    for subject, files in manifest.items():
        for f in files:
            copied, size, refreshed = copy_into_bundle(f, dest_dir / f"sub-{subject}" / f.name, written)
            n_files, n_bytes, n_held, n_refreshed = (
                n_files + copied,
                n_bytes + size,
                n_held + (copied == 0),
                n_refreshed + refreshed,
            )
    root = Path(os.path.relpath(dest_dir, spec_dir)).as_posix()
    shared = f", {n_held} already held" if n_held else ""
    logger.info(
        f"bundled dataset {dataset_id}: {len(manifest)} subject(s), {n_files} file(s) copied{_refreshed_note(n_refreshed)}, {n_bytes / 1e6:.1f} MB{shared} "
        f"→ {dest_dir.relative_to(kit_dir)}/ (dataset.bids_root frozen as '{root}')"
    )
    return root


def stage_table_conversions(study, spec: str, names, results_dir: Path, written: set[Path]) -> None:
    """Convert each ``table:`` analysis of *names* on this machine into the kit's *results_dir*, whose rules read its container and sidecar there under the name an analysis writes, so no rule converts it and no node opens its file.

    Each is converted as ``tvbo run <spec> --analysis <name> --results-root <results_dir> -o <results_dir>`` converts it (:func:`tvbo.run.study.analyses.run_named_analyses`), *names* being in dependency order and a table that labels another's axes read from *results_dir*; a transient one is then copied out of this process's own directory. One whose staged sidecar records the digest a conversion would record now (``declaration_digest``, over its declaration and the bytes of its file, :func:`tvbo.run.analysis.digests.source_digests`) is kept as it is where the tables it reads are, so an emission over an unchanged file reruns no rule and a changed file is converted again with every table it labels. A file neither on this machine nor fetched from its ``url`` is fatal, as an unresolvable dataset file is; :func:`tvbo.run.workflow.kit.analyses.kit_analyses` has refused a table whose axes the result of anything but a table labels. *written* is the emission's record of the files it has placed (:func:`copy_into_bundle`).
    """
    from tvbo.run.analysis.container import container_path
    from tvbo.run.analysis.digests import source_digests, table_path
    from tvbo.run.analysis.order import dependencies, used_cohorts
    from tvbo.run.study.manifest import analysis_fingerprint
    from tvbo.specify.elaboration.analyses import analysis_name, is_persisted, study_analyses
    from tvbo.specify.sources.containers import locate_analysis_container
    from tvbo.specify.sources.result_records import sidecar_path
    from tvbo.specify.sources.yaml_loader import read_recorded

    source_dir = spec_base(spec)
    by_name = {analysis_name(a): a for a in study_analyses(study)}
    containers = {name: container_path(name, results_dir) for name in names}
    staged = {name: (container, sidecar_path(container)) for name, container in containers.items()}

    def current(name) -> bool:
        container, sidecar = staged[name]
        if not (container.is_file() and sidecar.is_file()):
            return False
        analysis = by_name[name]
        cohorts = used_cohorts(analysis, getattr(study, "datasets", None), source_dir)
        recorded = (read_recorded(sidecar) or {}).get("declaration_digest")
        return recorded == analysis_fingerprint(analysis, cohorts, source_digests(analysis, source_dir, targets=study.targets))

    def relabelled(name) -> bool:
        """Whether a table that labels an axis of *name* was converted after it."""
        made = containers[name].stat().st_mtime_ns
        labellers = dependencies(by_name[name], source_dir, study.targets)["analyses"]
        return any(containers[labeller].stat().st_mtime_ns > made for labeller in labellers)

    converted = 0
    for name in names:
        try:
            if current(name) and not relabelled(name):
                continue
            source = table_path(slot_of(by_name[name], "table"), source_dir)
            if not source.is_file():
                raise FileNotFoundError(f"{source} is not on this machine.")
        except (OSError, ValueError) as error:
            raise StudyRunError(f"analysis {name!r} converts a table the kit cannot read: {error}") from error
        run_named_analyses(study, spec, name, results_dir, reads=results_dir)
        converted += 1
        if not is_persisted(by_name[name]):
            made = locate_analysis_container(results_dir, name, transient=True)
            for source, target in zip((made, sidecar_path(made)), staged[name], strict=True):
                copy_into_bundle(source, target, written)
    written.update(f.resolve() for files in staged.values() for f in files)
    logger.info(
        f"staged {len(names)} table conversion(s) into {results_dir}, {converted} converted now and the rest unchanged: {', '.join(names)}"
    )


def _undescribed_sidecar(sidecar: Path, folder: Path) -> Path:
    """The *sidecar* of an experiment's result as a kit carries it: itself, or, where the dataset of the experiment it records says more of its subjects than a run computes from (:func:`tvbo.specify.sources.cohort.undescribed`), a copy in *folder* without that and without the digest of the experiment, which may cover it."""
    import yaml

    from tvbo.specify.datamodel import Dataset
    from tvbo.specify.records import to_dict
    from tvbo.specify.sources.cohort import undescribed
    from tvbo.specify.sources.yaml_loader import read_recorded

    record = read_recorded(sidecar)
    declared = record.get("dataset") if isinstance(record, dict) else None
    if not isinstance(declared, dict):
        return sidecar
    recorded = Dataset(**declared)
    carried = to_dict(undescribed(recorded))
    if carried == to_dict(recorded):
        return sidecar
    record["dataset"] = carried
    (record.get("provenance") or {}).pop("experiment_yaml_hash", None)
    copy = folder / sidecar.name
    copy.write_text(yaml.safe_dump(record, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return copy


def stage_reference_containers(
    experiment,
    results_dir: Path,
    depends_on=(),
    in_kit=(),
    written: set[Path] | None = None,
    made=(),
    placed: list | None = None,
    subject_details: bool = False,
) -> list[str]:
    """Copy the results *experiment* reads that the kit does not produce into the kit's *results_dir*; return what was staged, and add the files it placed there to *placed*, which a rule takes as inputs so that a re-emission refreshing one reruns it.

    *written* is the emission's record of the files it has placed (:func:`copy_into_bundle`), shared by every experiment frozen into one kit; a call given none is an emission of its own. *made* names the analyses the kit runs as rules or stages as the container of a conversion it ran when it was built (:func:`tvbo.run.workflow.kit.analyses.kit_analyses`), which are not staged here.

    A kit runs its own experiments and holds the analyses *made* names, not the other analyses nor the experiments it leaves out, so a container read from either has no rule to make it on the target host: the analysis containers its references read (:meth:`SimulationExperiment.referenced_analyses`: a cohort aggregate a network transform takes, a parameter sourced from an analysis), and the result of every experiment in *depends_on* that is not in *in_kit* (the group fit a per-subject fit warm-starts from). They travel instead, from the authoring study's results: an analysis container with its sidecar, found as a run finds it (:func:`~tvbo.specify.sources.containers.locate_analysis_container`) and staged under the name an analysis writes, so the kit's run reads it whichever layout the study holds it in; a group run whole, a per-subject cohort as the shards of the subjects this experiment fans over, each result with its companions, its sidecar without what the study states about its subjects (:func:`_undescribed_sidecar`) unless *subject_details* asks for it. A missing one is fatal, as an unresolvable bundle is.
    """
    import tempfile

    from tvbo.specify.sources.containers import (
        AmbiguousContainerError,
        analysis_container_path,
        locate_analysis_container,
        locate_exp_container,
    )
    from tvbo.specify.sources.references import reference_results_root
    from tvbo.specify.sources.result_records import sidecar_path

    exp_id = getattr(experiment, "id", None)
    net = getattr(experiment, "network", None)
    names = [n for n in getattr(experiment, "referenced_analyses", list)() if n not in made]
    kit_ids = {str(k) for k in in_kit} | {str(exp_id)}
    sources = [str(s) for s in depends_on if str(s) not in kit_ids]
    if not names and not sources:
        return []
    source = getattr(experiment, "_source_file", None)
    source_dir = Path(source).parent if source else None
    bound = hasattr(net, "reference_results_root")
    source_root = net.reference_results_root(source_dir=source_dir) if bound else reference_results_root(source_dir=source_dir)
    if source_root is None:
        raise StudyRunError(
            f"experiment {exp_id!r} reads {', '.join([*names, *(f'experiment {s}' for s in sources)])}, and it was not loaded from a study, so their containers cannot be found."
        )
    files: list[tuple[Path, Path]] = []
    sidecars: set[Path] = set()
    for name in names:
        try:
            container = locate_analysis_container(source_root, name)
        except FileNotFoundError:
            container = analysis_container_path(source_root, name)
        missing = [f.name for f in (container, sidecar_path(container)) if not f.is_file()]
        if missing:
            raise StudyRunError(
                f"experiment {exp_id!r} reads analysis {name!r}, whose container is not under "
                f"{source_root} ({', '.join(missing)} missing). Run it (`tvbo run <study> --analysis {name}`) before freezing the kit; an analysis declared `persist: false` keeps no container and cannot be read by a kit's experiment."
            )
        staged = analysis_container_path(results_dir, name)
        files += [(container, staged), (sidecar_path(container), sidecar_path(staged))]
    subjects = experiment.dataset_subject_ids() if hasattr(experiment, "dataset_subject_ids") else []
    for source_id in sources:
        try:
            containers = dict.fromkeys(locate_exp_container(source_root, source_id, subject=s) for s in subjects or [None])
        except (FileNotFoundError, AmbiguousContainerError) as exc:
            raise StudyRunError(
                f"experiment {exp_id!r} reads experiment {source_id}, which this kit does not run: {exc} "
                "Run it before freezing the kit, or freeze both into one kit."
            ) from exc
        for container in containers:
            stem = container.name.rsplit("_result", 1)[0] if "_result" in container.name else container.stem
            files += [(f, results_dir / f.name) for f in sorted(container.parent.glob(f"{stem}_*"))]
            sidecars.add(sidecar_path(container))
    results_dir.mkdir(parents=True, exist_ok=True)
    written = set() if written is None else written
    with tempfile.TemporaryDirectory() as tmp:

        def carried(src: Path, dst: Path) -> Path:
            """*src* as the kit carries it; the study's own file where the kit writes into the study's results."""
            in_study = dst.exists() and dst.samefile(src)
            return src if subject_details or in_study or src not in sidecars else _undescribed_sidecar(src, Path(tmp))

        copied = [copy_into_bundle(carried(src, dst), dst, written) for src, dst in files]
    n_files, n_bytes, n_refreshed = (sum(c[i] for c in copied) for i in range(3))
    staged = [*names, *(f"exp-{s}" for s in sources)]
    logger.info(
        f"staged {', '.join(staged)} into {results_dir}: {n_files} of {len(files)} file(s) copied{_refreshed_note(n_refreshed)}, {n_bytes / 1e6:.1f} MB, the rest already held"
    )
    if placed is not None:
        placed.extend(dst for _, dst in files)
    return staged


def bundle_script_artifacts(code: str, out_dir: Path, written: set[Path] | None = None) -> int:
    """Copy every array a frozen backend script loads into the kit's ``constants/`` dir, so ``--rendered`` execution finds it on a node that lacks the author's files. Covers every emitted reader — ``_load_constant`` for a sourced/produced observer operator, ``_load_param`` for a sourced model or coupling parameter, ``_load_covariance`` for a sourced noise covariance and ``read_staged`` for an array bound with ``used:`` — because every baked path is an author-machine path that resolves nowhere else. All of them go through ``matrix_io.resolve_staged_path``, which looks a missing path up by basename under ``$TVBO_CONSTANTS_DIR`` or the run dir's ``constants/``, so two different arrays under one name are refused, within the script and among the files the emission has placed (*written*, :func:`copy_into_bundle`). Returns the number staged."""
    dest = out_dir / "constants"
    staged: dict[str, Path] = {}
    missing: list[str] = []
    for p in sorted(set(re.findall(r'(?:_load_(?:constant|param|covariance)|read_staged)\(\s*["\']([^"\']+)["\']', code))):
        src = Path(p)
        if not src.is_file():
            missing.append(p)
            continue
        # Resolution is BY BASENAME, so two artifacts sharing one would fit against whichever was copied last.
        prior = staged.get(src.name)
        if prior is not None and prior != src.resolve():
            raise StudyRunError(
                f"two artifacts are named {src.name!r} but come from different files:\n"
                f"  - {prior}\n  - {src.resolve()}\n"
                "The kit resolves them by basename, so one would silently stand in for "
                "the other. Rename one, or point both at the same file."
            )
        copy_into_bundle(src, dest / src.name, written)
        staged[src.name] = src.resolve()
    if missing:
        logger.warning(
            "these artifacts were not found on this machine and are NOT in the kit; the "
            "job will fail on the node unless they exist there:\n  - " + "\n  - ".join(missing)
        )
    return len(staged)
