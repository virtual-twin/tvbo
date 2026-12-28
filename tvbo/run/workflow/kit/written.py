"""The files every kit holds beside its code: environment, README, provenance, and the archive it is packed into."""

from __future__ import annotations

import datetime as _dt
import logging
import os
import re
from pathlib import Path

from tvbo.run.study.options import results_root
from tvbo.run.study.recording import followed_revision, provenance_root, study_id
from tvbo.run.workflow.engines import ENGINES
from tvbo.run.workflow.kit.names import FIGURE_RULES, STUDY_SPEC

logger = logging.getLogger(__name__)


def render_kit_template(name: str, **ctx) -> str:
    """The template *name* of the workflow engines, filled from *ctx* and the time it is written."""
    from tvbo.common.templates import render

    return render(name, now=_dt.datetime.now().isoformat(timespec="seconds"), **ctx)


def read_from_the_study(plan) -> None:
    """Point *plan*'s launched runs at the authoring study's results directory for what they read and do not write: an artefact printed to stdout has no kit whose results tree could hold it."""
    plan.reference_root = str(results_root(plan.source_spec, None))


def write_env_files(out_dir: Path, plan, *, setup: bool) -> None:
    """Write the kit's environment files from *plan*'s ``requirements``, the study's declared ones (:func:`tvbo.run.requirements.declared_requirements`) unless the workflow block replaces them.

    ``requirements.txt`` + ``environment.yml`` whenever requirements are declared, and — when *setup* — a one-time ``setup.sh`` that provisions them into a venv (on the container image when one is declared), which the Slurm ``run.sbatch`` and every Snakemake rule put on ``PYTHONPATH``.
    """
    if plan.pip_specs:
        (out_dir / "requirements.txt").write_text(render_kit_template("requirements.txt.mako", plan=plan), encoding="utf-8")
        (out_dir / "environment.yml").write_text(render_kit_template("environment.yml.mako", plan=plan), encoding="utf-8")
        logger.info("wrote requirements.txt + environment.yml")
    if setup:
        path = out_dir / "setup.sh"
        path.write_text(render_kit_template("setup.sh.mako", plan=plan), encoding="utf-8")
        path.chmod(0o755)
        logger.info("wrote setup.sh (provisions declared requirements into a venv)")


def write_readme(
    out_dir: Path, *, engine: str, plans, script_relpath: str | None, spec_layout: str, head=None, analyses=()
) -> None:
    """Write the kit's README covering every experiment frozen into it, or, for a study that declares none, the *analyses* it runs under *head*, the study's own plan.

    *plans* holds one plan per frozen experiment, and *spec_layout* is where the emitter actually put the frozen specs — ``spec/<key>.yaml`` for a one-file kit, ``spec/<experiment>/experiment.yaml`` for the per-experiment directories of a study kit (which it uses for a single experiment too, so the layout follows the emitter, not the plan count). Provenance is summed over the whole list, so a study kit reports its real totals rather than whichever experiment happened to be frozen last.
    """
    plans = list(plans)
    text = render_kit_template(
        "readme.md.mako",
        engine=engine,
        artefact=ENGINES[engine].artefact,
        plans=plans,
        head=head or plans[0],
        study=len(plans) != 1,
        analyses=list(analyses),
        script_relpath=script_relpath,
        spec_layout=spec_layout,
    )
    (out_dir / "README.md").write_text(text, encoding="utf-8")


def _pack_kit(out_dir: Path) -> Path:
    """Archive the kit into ``<out_dir>.tar.gz`` and remove the loose directory.

    The tarball IS the shippable artifact: ``tvbo workflow submit <archive>`` (and any run) re-extracts it, so keeping the uncompressed directory beside it is pure clutter. The archive holds the kit directory at top level, so submit extracts and runs it directly (see :func:`_resolve_kit_dir`). Emit without ``--pack`` when the loose directory is what you want (e.g. to ``sbatch`` it in place).
    """
    import shutil

    out_dir = Path(out_dir)
    archive = shutil.make_archive(str(out_dir), "gztar", root_dir=str(out_dir.parent), base_dir=out_dir.name)
    shutil.rmtree(out_dir)
    logger.info(f"packed {Path(archive).name} (removed loose {out_dir.name}/)")
    return Path(archive)


def _warn_machine_specific_bids_root(out_dir: Path) -> None:
    """Warn when a kit bakes an absolute ``dataset.bids_root`` into its frozen spec.

    A reproducibility kit is meant to travel. A per-subject dataset fan-out points ``dataset.bids_root`` at a data tree that is almost always machine-specific, so the baked absolute path will not resolve on the target host and every task fails to load its per-subject target. Surface it (engine-agnostic — read from the frozen ``spec/*.yaml``) with the exact override, so a packed kit is never shipped with a silently-wrong data root.
    """
    import re

    spec_dir = out_dir / "spec"
    if not spec_dir.is_dir():
        return
    seen: set[str] = set()
    for spec in sorted(spec_dir.glob("*.yaml")):
        try:
            text = spec.read_text(encoding="utf-8")
        except OSError:
            continue
        for m in re.finditer(r"^\s*bids_root:\s*(\S.*?)\s*$", text, re.MULTILINE):
            root = m.group(1).strip().strip("'\"")
            if root.startswith("/"):
                seen.add(root)
    for root in sorted(seen):
        logger.warning(
            f"kit bakes an absolute dataset.bids_root ({root}) — this data tree is "
            f"machine-specific; verify it exists on the target host (a per-subject "
            f"dataset fan-out fails to resolve each subject's target if it does not). "
            f"The slurm launcher reads it from $TVBO_BIDS_ROOT when set (just "
            f"`export TVBO_BIDS_ROOT=<cluster path>`); otherwise override at submit "
            f"time with `--set dataset.bids_root=<cluster path>`."
        )


def _warn_unsatisfiable_figure_inputs(out_dir: Path) -> None:
    """Name the containers a travelling kit will not find, and where they are needed.

    A figure's PROV ``used`` edges become its rule's ``input:``, and those resolve against the author's tree — right at author time, wrong the moment the kit travels. Analysis containers are the common case: the kit runs experiments, so ``derivatives/tvbo/ana-<name>_result.h5`` has no rule to make it and is an absolute path that does not exist on the target host.
    Such figures are kept out of ``rule all`` and ``all_figures`` (so no advertised target is unsatisfiable), which turns a confusing failure into a listable one — this is the list, and staging these paths is what makes those rules runnable.
    """
    smk = out_dir / FIGURE_RULES
    if not smk.is_file():
        return
    import re

    outside = sorted(
        {
            m.group(1)
            for m in re.finditer(r"^\s*'(/[^']+)',?\s*$", smk.read_text(encoding="utf-8"), re.MULTILINE)
            if not m.group(1).startswith(str(out_dir.resolve()))
        }
    )
    if not outside:
        return
    shown = ", ".join(Path(p).name for p in outside[:3])
    logger.warning(
        f"{len(outside)} figure input(s) resolve OUTSIDE the kit ({shown}"
        f"{', …' if len(outside) > 3 else ''}) — the author's analysis containers, which "
        f"this kit does not produce. The figures reading them are excluded from `rule all` "
        f"and `all_figures`, so the default target still runs; they are listed in "
        f"external_inputs.tsv and their rules work once those paths are staged."
    )


_PATH_HINT = re.compile(r"""["'\s:]((?:/|\./|\.\./|[A-Za-z0-9_.-]+/)[^"'\s,\]}]*\.[A-Za-z0-9]{1,8})""")
"""A path-shaped token in a spec or a rule — absolute, relative, with a file extension."""


def _write_external_inputs_manifest(out_dir: Path, source_dir: Path | None) -> int:
    """List every file outside the kit that the kit's own files name in ``external_inputs.tsv``; returns the count.

    Each row gives the file, the spelling a kit file used for it, its size and the kit files that name it, so staging what the kit reads at run time without carrying it, such as a surface mesh, a parcellation or a template volume, is one rsync of a named list. A file the kit carries is not listed: one under the kit, one staged in ``constants/`` under its own name, and one beside the kit file that names it. Nor is a foreign file (:func:`tvbo.generate.formats.is_foreign`) the kit's frozen study names, which no rule opens: each foreign file an analysis names is a table the kit converted when it was built or does not read (:func:`_stage_table_conversions`), or the file of an analysis it leaves out (:func:`tvbo.run.workflow.kit.analyses.kit_analyses`). A CSV or TSV any other kit file names, such as a network's delimited matrix or a cohort's members, is read on the node and listed. A result's sidecar is not read for paths at all: it records the run that wrote the result, such as the command that built the kit, and no rule opens a path it names.

    A relative path is read kit-relative first, since the emitted rules name ``results/…`` and ``figures/…`` targets the kit makes itself. One the kit carries beside the file that names it, where a frozen spec resolves it (a network :func:`_freeze_referenced_networks` freezes), is the kit's too, as long as it stays inside the kit. Any other relative path is resolved against the authoring study's directory, *source_dir*, which is what it meant when it was written.
    """
    from tvbo.generate.formats import is_foreign

    study_spec = out_dir / STUDY_SPEC
    kit_root = out_dir.resolve()
    seen: dict[Path, tuple[str, set[str]]] = {}
    for path in sorted(out_dir.rglob("*")):
        is_spec = path.suffix in (".yaml", ".yml", ".smk") or path.name == "Snakefile"
        if not is_spec or not path.is_file() or (path.stem.endswith("_result") and path.with_suffix(".h5").is_file()):
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        for match in _PATH_HINT.finditer(text):
            raw = match.group(1)
            candidate = Path(raw)
            if not candidate.is_absolute():
                inside = out_dir / candidate
                if os.path.exists(inside) or os.path.isdir(inside.parent):
                    continue  # the kit's own layout, produced or carried here
                beside = (path.parent / candidate).resolve()
                if beside.is_relative_to(kit_root) and os.path.exists(beside):
                    continue  # carried beside the file naming it
                if source_dir is None:
                    continue
                candidate = (source_dir / candidate).resolve()
            else:
                candidate = candidate.resolve()
            if candidate.is_relative_to(kit_root) or not os.path.exists(candidate):
                continue
            if (out_dir / "constants" / candidate.name).is_file():
                continue  # staged by basename, so the kit does carry it
            if path == study_spec and is_foreign(candidate):
                continue
            entry = seen.setdefault(candidate, (raw, set()))
            entry[1].add(str(path.relative_to(out_dir)))

    if not seen:
        return 0
    lines = ["path\tas_written\tbytes\treferenced_by"]
    for resolved, (raw, refs) in sorted(seen.items()):
        size = resolved.stat().st_size if resolved.is_file() else 0
        lines.append(f"{resolved}\t{raw}\t{size}\t{','.join(sorted(refs))}")
    (out_dir / "external_inputs.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(seen)


def _write_plan_revision(out_dir: Path, source: Path | None) -> None:
    """Write the revision of *source* into the kit at *out_dir* for its runs to record (:func:`tvbo.run.provenance.plan_revision`), empty where *source* has none, so that a kit inside a repository does not take that repository's."""
    from tvbo.run.provenance import REVISION_FILE

    revision = followed_revision(source, provenance_root(str(source), None)) if source else None
    (out_dir / REVISION_FILE).write_text(f"{revision or ''}\n", encoding="utf-8")


def write_study_name(out_dir: Path, owner, spec: str) -> None:
    """Write the name *owner*, the study or experiment at *spec* the kit at *out_dir* was written for, is recorded under into the kit, for its runs to be recorded under it too (:func:`tvbo.run.study.recording.study_id`)."""
    from tvbo.run.provenance import STUDY_FILE

    (out_dir / STUDY_FILE).write_text(f"{study_id(owner, spec)}\n", encoding="utf-8")


def finalize_kit(out_dir: Path, *, pack: bool, source: Path | None = None) -> Path:
    """State the revision of *source*, the document the kit was written from, warn on portability hazards, optionally pack, and return the artifact path.

    Returns the ``<kit>.tar.gz`` when *pack* (the loose dir is removed), else the kit directory — so the caller always gets a path that exists.
    """
    _warn_machine_specific_bids_root(out_dir)
    _warn_unsatisfiable_figure_inputs(out_dir)
    _write_plan_revision(out_dir, source)
    external = _write_external_inputs_manifest(out_dir, source.parent if source is not None else None)
    if external:
        logger.info(
            f"wrote external_inputs.tsv: {external} file(s) this kit names but does not "
            f"carry — stage them at those paths on the target host"
        )
    return _pack_kit(out_dir) if pack else out_dir
