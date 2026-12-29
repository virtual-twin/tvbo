"""Runs the analyses and the figure targets of a study, before and after its experiments."""

from __future__ import annotations

import logging
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from tvbo.run.analysis.digests import networks_read_once
from tvbo.run.requirements import declared_checked
from tvbo.run.study.errors import StudyRunError
from tvbo.run.study.options import results_root
from tvbo.run.study.pins import pin_analysis_cell
from tvbo.run.study.recording import analysis_inputs, analysis_iri, container_vars, emit_provenance, provenance_ctx
from tvbo.run.study.selection import import_figure_code_modules, select_experiments
from tvbo.specify.elaboration.references import experiment_ids
from tvbo.specify.sources.study_layout import spec_base

logger = logging.getLogger(__name__)


def run_scope(study, experiments: list, analyses: list):
    """*study* holding only what one run of it runs: *experiments*, *analyses*, and none of its sub-studies, each of which runs on its own."""
    return study.model_copy(update={"experiments": experiments, "analyses": analyses, "studies": None})


def study_analysis_stages(study, source_dir=None) -> tuple[list, list]:
    """A study's ``analyses:`` split into the stages that run before / after its experiments.

    Returns two empty lists when the study declares none, so callers need no guard. A malformed schedule (duplicate name, unknown or circular ``used:``) raises here, before any experiment runs, rather than half way through a long study.
    """
    from tvbo.run.analysis.order import schedule
    from tvbo.specify.elaboration.analyses import study_analyses

    analyses = study_analyses(study)
    return schedule(analyses, source_dir, getattr(study, "targets", None)) if analyses else ([], [])


def warn_stale_analyses(
    analyses, spec: str, out_dir: Path | None, *, experiments=(), recomputed=(), study=None, records=()
) -> None:
    """Name the containers a partial run just invalidated but did not recompute.

    Both partial modes need this and they need it identically. ``--experiment`` re-runs a simulation, ``--analysis`` re-derives a container, and in each case everything downstream keeps the PREVIOUS numbers while the thing it reads is fresh. Nothing raises, so a figure or report built next mixes the two.

    ``recomputed`` names what this run actually produced, which both seeds the walk and drops out of its result. A transient analysis (``persist: false``) among them is recomputed by every run that reads it and seeds nothing: its other consumers go stale only through a persisted change upstream of it, which the walk reaches on its own. It is the CLOSURE, not what was asked for on the command line: a named analysis pulls a never-produced upstream in with it, and seeding on the request would miss every dependent of that upstream. The replication pairs and the scorecard *study* writes from its ``targets:`` are named too when they read anything this run produced or left stale, and so are the experiments of *records* that did not run whose saved result read a result this run re-computed or one of those analyses through a ``used:`` they declare (:meth:`SimulationExperiment.declared_references`), a bound argument or a parameter's value alike.
    """
    from tvbo.run.analysis.container import container_path
    from tvbo.run.analysis.order import dependents_of
    from tvbo.run.analysis.targets import CONTAINERS, reads_any
    from tvbo.specify.elaboration.analyses import analysis_name, is_persisted

    root = results_root(spec, out_dir)
    produced = set(recomputed)
    changed = {analysis_name(a) for a in analyses if analysis_name(a) in produced and is_persisted(a)}
    stale = (
        [
            n
            for n in dependents_of(
                analyses,
                experiments=experiments,
                changed_analyses=changed,
                source_dir=spec_base(spec),
                targets=getattr(study, "targets", None),
            )
            if n not in produced and container_path(n, root).exists()
        ]
        if analyses
        else []
    )
    scored = [n for n in CONTAINERS if container_path(n, root).exists()]
    if study is not None and scored and reads_any(study, experiments=experiments, analyses=produced | set(stale)):
        logger.warning(
            f"{', '.join(scored)} read something this run re-computed or left stale and were NOT re-scored. "
            f"Re-score them with `tvbo run {spec} --targets` once the analyses are fresh."
        )
    _warn_stale_experiments(records, spec, root, set(experiments), set(stale) | produced)
    if not stale:
        return
    logger.warning(
        f"{len(stale)} analysis container(s) read something this run re-computed and were "
        f"NOT recomputed themselves: {', '.join(stale)}. Any figure or report built now "
        f"mixes fresh results with those stale reductions. Refresh them with "
        f"`tvbo run {spec} --analysis {','.join(stale)}`, or a whole-study "
        f"`tvbo run {spec}`, or delete them under {root / 'results'} first."
    )


def _warn_stale_experiments(records, spec: str, root: Path, ran: set[str], analyses: set[str]) -> None:
    """Name the experiments of *records* that did not run, whose saved result under *root* read the result of an experiment that ran (*ran*, in any spelling) or one of *analyses*."""
    from tvbo.specify.elaboration.references import result_dependencies
    from tvbo.specify.sources.containers import AmbiguousContainerError, locate_exp_container

    def has_result(record) -> bool:
        try:
            return locate_exp_container(root, record.id) is not None
        except (FileNotFoundError, AmbiguousContainerError):
            return False

    def reads_a_change(record) -> bool:
        refs = record.declared_references()
        return not ran.isdisjoint(result_dependencies(record, spec, refs)) or any(
            getattr(ref, "analysis", None) in analyses for ref in refs
        )

    stale = [str(r.id) for r in records if not experiment_ids(r) & ran and reads_a_change(r) and has_result(r)]
    if stale:
        logger.warning(
            f"{len(stale)} experiment(s) read a result this run re-computed and were NOT re-run: {', '.join(stale)}. "
            f"Their saved results took a value from the earlier one. Re-run them with `tvbo run {spec} --experiment {','.join(stale)}`."
        )


def run_study_analyses(
    study,
    analyses,
    spec: str,
    root: Path,
    *,
    stage: str,
    out_dir: Path | None = None,
    base: Path | None = None,
    write_root: Path | None = None,
    parts: dict[str, list[Path]] | None = None,
) -> bool:
    """Execute one stage of *study*'s declarative ``analyses:``, reading the results directory *root* and writing into *write_root* (default *root*); True when the stage held. An analysis named in *parts* gathers the containers listed for it (:func:`tvbo.run.analysis.execute.run_analyses`).

    Each writes ``<write_root>/ana-<name>_result.h5`` — the container a figure layer or a later analysis binds with ``used: {analysis: <name>}``. Each container's provenance record names *study* as the one it belongs to, rooted by `provenance_root` from *out_dir* (``-o`` as the caller gave it) exactly as the experiments' records are. *base* is the study root the run writes into, which the progress lines name each container relative to.

    A failure is only ever SWALLOWED when there are completed experiments to protect. The ``before`` stage raises — nothing has run yet, and an experiment may source the missing analysis. A ``named`` stage (``--analysis``) raises too: it ran no experiments, the analysis is the whole of what was asked for, and a warning there would exit zero on a job that produced nothing. Only the ``after`` stage reports and returns False, because the experiments already succeeded and must not be lost to a reduction; the figures that would read the missing container are then skipped rather than drawn from absent data.
    """
    from tvbo.run.analysis.execute import run_analyses
    from tvbo.specify.elaboration.analyses import is_persisted

    if not analyses:
        return True
    shown_from = Path(base).resolve() if base is not None else spec_base(spec)
    ctx = provenance_ctx(spec, study, out_dir, base=base)
    targets = getattr(study, "targets", None)

    by_name = {str(getattr(a, "name", "")): a for a in analyses}

    def _done(name, path):
        if not is_persisted(by_name.get(name)):
            logger.info(f"  computed {name} (transient: read by this run's analyses, not kept)")
            return
        logger.info(f"  wrote {path.relative_to(shown_from) if path.is_relative_to(shown_from) else path}")
        emit_provenance(
            ctx,
            path,
            analysis_iri(ctx["study"], name),
            container_vars(path),
            analysis_inputs(by_name.get(name), root, ctx, targets),
        )

    try:
        run_analyses(
            analyses,
            root,
            write_root=write_root,
            on_start=lambda n: logger.info(f"running analysis: {n}"),
            on_done=_done,
            datasets=getattr(study, "datasets", None),
            source_dir=spec_base(spec),
            targets=targets,
            parts=parts,
        )
    except Exception as e:
        if stage in ("before", "named"):
            raise
        logger.warning(
            f"analysis stage failed after the experiments completed ({type(e).__name__}: {e}). "
            f"The runs are saved under {root}; skipping figures, which would read a "
            f"container that was not written. Re-run to retry the analyses and figures."
        )
        return False
    return True


@networks_read_once()
def run_named_analyses(
    study,
    spec: str,
    wanted: str,
    out_dir: Path | None = None,
    *,
    reads: Path | None = None,
    pins: Iterable[tuple[str, Any]] = (),
    parts: Iterable[Path] = (),
) -> None:
    """Run only the named ``analyses:`` (comma-separated *wanted*), plus whatever they read, in dependency order.

    The counterpart to ``--experiment`` on the derivation side. It exists because an analysis container is content-addressed on its INPUTS: editing the callable that produces it changes nothing a cache can see, so the only way to refresh one is to ask for it by name.
    Its own upstream analyses are pulled in — a container that has never been produced cannot be read — while the experiments are left alone, which is the point. The study's ``targets:`` are scored again afterwards, since they read what was refreshed, except by a run given *reads* or *pins*, a step of a workflow, whose directory need not hold everything the targets read.

    *reads* (``--results-root``) is where the containers it reads are, when that is not where it writes: a workflow rule reads what the rules before it wrote. There a persisted upstream is never produced on the side, since it would land where nothing reads it; a transient one is recomputed in this process as always. *pins* (``--pin``) hold axes of the one analysis named (:func:`pin_analysis_cell`), so a rule runs one cell of its sweep; *parts* (``--parts-from``) are the containers its fanned cells wrote, which the one analysis named lays out into its sweep instead of computing it (:func:`tvbo.run.analysis.execute.run_analysis`), as the gather rule of a kit does; it reads none of its inputs, so no upstream analysis is produced or recomputed for it.

    Raises:
        StudyRunError: *wanted* names nothing, names an analysis the study does not declare, is pinned or given parts while naming more than one, is both pinned and given parts, reads a persisted upstream *reads* does not hold, with *reads* apart from where it writes names an analysis together with one it reads, or an analysis it runs declares a package this environment lacks (:func:`require_declared`).
    """
    from tvbo.run.analysis.container import container_path
    from tvbo.run.analysis.order import analysis_closure
    from tvbo.specify.elaboration.analyses import analysis_name, is_persisted

    import_figure_code_modules(study)
    before, after = study_analysis_stages(study, spec_base(spec))
    analyses = before + after
    names = [s.strip() for s in str(wanted).split(",") if s.strip()]
    if not names:
        raise StudyRunError("--analysis was given no names. Pass one or more declared analysis names, comma-separated.")
    # Through `analysis_name`, not `getattr`: the loader may hand these over as Mappings.
    by_name = {analysis_name(a): a for a in analyses}
    missing = [n for n in names if n not in by_name]
    if missing:
        raise StudyRunError(
            f"No analysis named {', '.join(missing)} in {spec}. Declared: {', '.join(sorted(by_name)) or '(none)'}"
        )

    pins, parts = list(pins), list(parts)
    if pins and parts:
        raise StudyRunError(
            f"--pin runs one cell of {names[0]!r} and --parts-from gathers its cells into the sweep; a run does one of the two."
        )
    if (pins or parts) and len(names) != 1:
        raise StudyRunError(
            f"{'--pin' if pins else '--parts-from'} acts on one analysis, and --analysis names {len(names)}; run each by its own name."
        )
    if pins:
        if out_dir is None:
            raise StudyRunError(
                f"--pin runs one cell of {names[0]!r}, whose container takes the name the whole sweep's does; give the cell its own -o, so the sweep's container is not replaced by one cell."
            )
        pin_analysis_cell(by_name[names[0]], pins)

    write = results_root(spec, out_dir)
    read = Path(reads).resolve() if reads is not None else write
    if read != write:
        chained = sorted(
            n
            for n in names
            if (
                analysis_closure(analyses, [n], exists=lambda _: False, source_dir=spec_base(spec), targets=study.targets)
                - {n}
            )
            & set(names)
        )
        if chained:
            raise StudyRunError(
                f"--analysis {', '.join(chained)} reads another analysis this run names, which it writes under -o {write} while reading from --results-root {read}, so it would read an older container or none. Run the upstream first, in a command of its own, or point both at one directory."
            )
    needed = (
        set(names)
        if parts
        else analysis_closure(
            analyses,
            names,
            exists=lambda n: container_path(n, read).exists(),
            source_dir=spec_base(spec),
            targets=study.targets,
        )
    )
    absent = sorted(n for n in needed if n not in names and is_persisted(by_name[n]))
    if reads is not None and absent:
        raise StudyRunError(
            f"--analysis {','.join(names)} reads {', '.join(absent)}, whose container is not under --results-root {read}. Produce it there first (`tvbo run {spec} --analysis {','.join(absent)} -o {read}`)."
        )
    ordered = [a for a in analyses if analysis_name(a) in needed]
    with declared_checked(run_scope(study, [], ordered)):
        if len(ordered) > len(names):
            logger.info(f"also producing {len(ordered) - len(names)} upstream analysis container(s) that do not exist yet")
        run_study_analyses(
            study,
            ordered,
            spec,
            read,
            stage="named",
            out_dir=out_dir,
            write_root=write,
            parts={names[0]: parts} if parts else None,
        )
    if reads is None and not pins:
        rescore(study, spec, out_dir)
    warn_stale_analyses(analyses, spec, write, recomputed=needed, records=select_experiments(study))
    logger.info(
        f"figures were NOT re-rendered; run `tvbo figure render {spec}` to redraw them from the refreshed container(s)."
    )


def write_targets(study, spec: str, out_dir: Path | None = None, *, base: Path | None = None) -> list[Path]:
    """Score *study*'s ``targets:`` from the containers under its results directory and write the replication pairs and the scorecard there (:func:`tvbo.run.analysis.targets.write`), each recording its run and the containers it read as an analysis container does; nothing for a study that declares none."""
    from tvbo.run.analysis import targets
    from tvbo.run.provenance import input_containers
    from tvbo.specify.records import as_list

    if not as_list(getattr(study, "targets", None)):
        return []
    base = Path(base).resolve() if base is not None else spec_base(spec)
    root = results_root(spec, out_dir, base=base)
    ctx = provenance_ctx(spec, study, out_dir, base=base)
    written = targets.write(study, root, source_dir=base)
    inputs = input_containers(targets.references(study), results_root=root, study_root=ctx["study_root"])
    for path, name in zip(written, targets.CONTAINERS, strict=True):
        emit_provenance(ctx, path, analysis_iri(ctx["study"], name), container_vars(path), inputs)
        logger.info(f"  wrote {path.relative_to(base) if path.is_relative_to(base) else path}")
    return written


def rescore(study, spec: str, out_dir: Path | None = None, *, base: Path | None = None) -> bool:
    """:func:`write_targets` within a run, returning whether the targets were scored and reporting rather than raising when they were not: the run's containers stand, the target containers are gone (:func:`tvbo.run.analysis.targets.write`), and ``tvbo run <spec> --targets`` scores them again."""
    try:
        write_targets(study, spec, out_dir, base=base)
    except Exception as e:  # noqa: BLE001 — a run's results stand whatever keeps its targets from being scored
        logger.warning(
            f"scoring the targets failed ({type(e).__name__}: {e}); the run's containers are saved and the target containers removed. "
            f"Re-score them with `tvbo run {spec} --targets`."
        )
        return False
    return True
