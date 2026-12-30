"""Runs a study whole: its experiments, its analyses, its figures, and the studies nested in it."""

from __future__ import annotations

import logging
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from tvbo.common.names import known_names
from tvbo.run.analysis.digests import networks_read_once
from tvbo.run.requirements import declared_checked, require_declared
from tvbo.run.study.analyses import rescore, run_scope, run_study_analyses, study_analysis_stages, warn_stale_analyses
from tvbo.run.study.errors import StudyRunError
from tvbo.run.study.experiment import reading_whole_run, run_experiment
from tvbo.run.study.options import RunOptions, results_root
from tvbo.run.study.recording import one_revision
from tvbo.run.study.selection import (
    analyses_to_run,
    import_figure_code_modules,
    in_dependency_order,
    refuse_reads_of_later_analyses,
    runtime_experiment,
    select_experiments,
)
from tvbo.specify.elaboration.references import experiment_ids
from tvbo.specify.sources.study_layout import spec_base

logger = logging.getLogger(__name__)


def has_nested(obj: Any) -> bool:
    """Whether *obj* is a study that aggregates others, which is the only thing that changes how a run proceeds."""
    from tvbo.specify.records import as_list

    return bool(as_list(getattr(obj, "studies", None)))


@networks_read_once()
def run_study(
    study,
    spec: str,
    out_dir: Path | None = None,
    *,
    base: Path | None = None,
    options: RunOptions | None = None,
    experiment: str | Iterable[str] | None = None,
    figures: bool = True,
    analyses: bool = True,
) -> bool:
    """Run *study*: its before-analyses, its experiments, each after those whose result it reads, its after-analyses, its targets and its figures, each container recording the run that wrote it.

    The one path every study run takes — `tvbo run <recipe>`, each study of a tree, and `SimulationStudy.run()` — so the flags a run honours and the provenance it records cannot depend on how it was launched.

    A run narrowed by *experiment* or by ``options.shard``, or one told to skip its analyses, runs its experiments after only those of the analyses they read whose container is missing: no analysis stage and no figures, since both would read a half-refreshed set of containers. An unsharded narrowed run then names the analysis containers it left stale.

    Args:
        study: The loaded study.
        spec: The recipe it was loaded from, which roots its relative paths and its provenance.
        out_dir: Results directory, in place of *base*'s.
        base: The study root this run writes into — containers land in its results directory, figures in its figures directory; defaults to the recipe's own directory.
        options: How each experiment executes and saves; the defaults run the recipe as written.
        experiment: The experiments to run instead of all of them (:func:`tvbo.common.names.listed_names`).
        figures: Render the declared ``figures:`` once a whole-study run's analyses hold.
        analyses: Run the study's analysis stages; false runs only the analyses its experiments read, and no figures.

    Returns:
        Whether the after-experiment analysis stage held and the targets were scored; figures are skipped when the stage did not hold, and drawn when only the scoring failed.

    Raises:
        StudyRunError: *experiment* names one the study does not declare, a pre-rendered script is given for several experiments, an experiment of a whole run reads an after-analysis, what the run runs declares a package this environment lacks (:func:`require_declared`), or an experiment cannot be materialised, overridden or sharded as asked.
    """
    from tvbo.specify.elaboration.analyses import analysis_name
    from tvbo.specify.records import as_list
    from tvbo.specify.sources.containers import locate_analysis_container

    options = options or RunOptions()
    base = Path(base).resolve() if base is not None else spec_base(spec)
    root = results_root(spec, out_dir, base=base, sample=options.sample)
    import_figure_code_modules(study)
    before, after = study_analysis_stages(study, base)
    whole = experiment is None and options.shard is None and analyses
    if whole and as_list(getattr(study, "targets", None)):
        from tvbo.run.analysis.targets import check

        check(study)
    records = select_experiments(study, experiment)
    # A single frozen script belongs to a single experiment; each experiment renders its own code.
    if options.rendered_code is not None and len(records) > 1:
        raise StudyRunError(
            f"--rendered is a single pre-rendered experiment script but {len(records)} "
            f"experiments matched; pass --experiment to select exactly one."
        )
    records = in_dependency_order(records, spec)
    if whole:
        refuse_reads_of_later_analyses(records, after)

    whole_root = results_root(spec, out_dir, base=base)

    def held(name: str) -> bool:
        """Whether this run leaves the analysis alone: its container can be read, or it is read from a directory this run does not write into (``--results-root``). A sampled run reads what it does not make from the whole run's directory (:func:`reading_whole_run`)."""
        if options.results_root is not None and Path(options.results_root).resolve() != root:
            return True
        try:
            return locate_analysis_container(whole_root, name).is_file()
        except FileNotFoundError:
            return False

    staged = before if whole else analyses_to_run(study, before, records, base, held)
    running = staged + (after if whole else [])
    produced = [analysis_name(a) for a in running]
    ran = [i for r in records for i in experiment_ids(r)]
    with (
        one_revision(),
        declared_checked(run_scope(study, records, running)),
        reading_whole_run(spec, out_dir, base, options, experiments=ran, analyses=produced),
    ):
        run_study_analyses(study, staged, spec, root, stage="before", out_dir=out_dir, base=base)
        for record in records:
            logger.info(f"running experiment: {getattr(record, 'key', None) or getattr(record, 'label', None)}")
            run_experiment(runtime_experiment(study, record), spec, out_dir, options=options, owner=study, base=base)
        if not whole:
            if options.shard is None:
                # Not per shard: an array task holds one slice of one sweep, so every task would repeat the warning and its "refresh now" remedy would run on a half-done grid.
                warn_stale_analyses(
                    before + after,
                    spec,
                    root,
                    experiments=set(ran),
                    recomputed=produced,
                    study=study,
                    records=select_experiments(study),
                )
            return True
        ok = run_study_analyses(study, after, spec, root, stage="after", out_dir=out_dir, base=base)
        scored = rescore(study, spec, out_dir, base=base) if ok and options.sample is None else True
        if figures and ok:
            from tvbo.report.figures.render import render_study_figures

            render_study_figures(study, spec, base=base, sample=root if options.sample is not None else None)
    return ok and scored


def nested_root(base: Path, recipe_dir: Path, label: str) -> Path | None:
    """Where the study the tree knows as *label* writes, for a tree writing into *base*.

    ``None`` — the study's own directory — whenever the run has not been redirected, which is the CLI's behaviour and keeps a nested study's results in its own layout. A redirected run gives each study a subdirectory named for its label, so a run that must not write into the source tree does not write into a nested study's either. The label rather than the recipe stem, because a sub-study written inline has no recipe of its own and inherits the holding study's: naming the directory after that would land every inline sub-study of one recipe in a single directory, each overwriting the last.
    """
    return None if Path(base) == Path(recipe_dir) else Path(base) / label


def nested_places(inv, spec: str, base: Path | None = None, studies=None) -> list[tuple[str, Any, str, Path | None]]:
    """``(label, study, recipe, root)`` for each nested study a tree run of *inv*, the study at *spec*, runs: *studies* as :func:`_tree_to_run` keeps them, by default every one, depth first. A nested study runs from its own recipe, which a sub-study written inline shares with *inv*, and writes into the root :func:`nested_root` gives it under *base*, the root the tree writes into (by default the directory of the file *inv* was loaded from, which a *spec* naming a curated study is not); ``None`` is the nested study's own directory."""
    recipe_dir = Path(getattr(inv, "_source_file", None) or spec).resolve().parent
    base = Path(base).resolve() if base is not None else recipe_dir
    return [
        (label, nested, str(getattr(nested, "_source_file", None) or spec), nested_root(base, recipe_dir, label))
        for label, nested in (inv.walk_studies(include_self=False) if studies is None else studies)
    ]


def _tree_to_run(inv, skip: tuple) -> tuple[list, list[str]]:
    """The studies a run covers and the labels it drops.

    Walks the whole tree depth first, so a study's own analyses and figures run after everything they may read. A skipped label takes the studies it holds with it: dropping a group without dropping what it holds would run those studies while claiming the group was skipped.
    """
    studies = inv.walk_studies(include_self=False)
    skip_set = set(known_names(skip, dict(studies).keys(), "nested study", StudyRunError))
    if not skip_set:
        return list(studies), []
    kept, dropped = [], []

    def walk(study) -> None:
        for label, nested in study.nested_studies():
            if label in skip_set:
                dropped.append(label)
                continue
            walk(nested)
            kept.append((label, nested))

    walk(inv)
    return kept, dropped


def run_tree(
    inv,
    spec: str,
    out_dir: Path | None = None,
    *,
    backend: str | None = None,
    figures: bool = True,
    skip=(),
    dry_run: bool = False,
    manifest_only: bool = False,
    base: Path | None = None,
) -> None:
    """Run a study-of-studies: every nested study depth first, then this study's own content, then the results manifest the manuscript reads.

    Each study runs through :func:`run_study` with the recipe's own settings and *backend*, in its own directory, so its results land in its own layout rather than the aggregating study's. ``skip`` drops named studies at any depth (and everything they hold); ``dry_run`` lists what would run and emits nothing; ``manifest_only`` runs nothing and emits the manifest from the containers already on disk. The manifest lands at ``<study-dir>/manuscript_results.yml``, and only for a study that declares ``results:`` (one that declares none has an earlier manifest removed) — a committed derived artifact (the seam Quarto reads as ``{{< meta results.* >}}``), so the build never needs the generated run containers.

    ``base`` redirects everything this run WRITES, leaving what it READS alone: nested recipes still resolve against their own directories, while each one's results land in a subdirectory of ``base`` named for its label. Defaults to the recipe's directory, which is the CLI's behaviour. *out_dir* moves this study's own results only.

    Raises:
        StudyRunError: A study the tree runs declares a package this environment lacks (:func:`require_declared`), checked before the first study starts; a study's analysis stage failed, or a result key does not resolve, and the manifest is not written.
    """
    from tvbo.run.study.manifest import MANIFEST_NAME, emit_manifest
    from tvbo.specify.elaboration.analyses import analysis_name, study_analyses
    from tvbo.specify.records import as_list

    recipe_dir = Path(getattr(inv, "_source_file", spec)).resolve().parent
    base = Path(base).resolve() if base is not None else recipe_dir
    to_run, skipped = _tree_to_run(inv, tuple(skip))
    own_analyses = [analysis_name(a) for a in study_analyses(inv)]
    n_results = len(as_list(getattr(inv, "results", None)))

    if dry_run:
        logger.info(f"[dry-run] study of studies: {getattr(inv, 'title', None) or spec}")
        for label, nested in to_run:
            logger.info(f"  study: {label}  ({getattr(nested, '_source_file', '?')})")
        for label in skipped:
            logger.info(f"  study skipped: {label}")
        if own_analyses:
            logger.info(f"  own analyses: {', '.join(own_analyses)}")
        logger.info(f"  own figures: {len(as_list(getattr(inv, 'figures', None)))}")
        logger.info(f"  would emit {MANIFEST_NAME} with {n_results} result key(s)")
        return

    manifest_results = results_root(spec, out_dir, base=base)

    def _emit() -> None:
        if not n_results:
            if (base / MANIFEST_NAME).is_file():
                (base / MANIFEST_NAME).unlink()  # an earlier run's numbers, for keys the recipe no longer declares
                logger.info(f"removed {base / MANIFEST_NAME}: the study declares no results")
            return
        out_path, problems = emit_manifest(inv, manifest_results, base / MANIFEST_NAME)
        if problems:
            raise StudyRunError("results manifest has unresolved key(s):\n  - " + "\n  - ".join(problems))
        logger.info(f"wrote results manifest: {out_path} ({n_results} key(s))")

    if manifest_only:
        _emit()
        return

    require_declared(
        *(
            run_scope(study, select_experiments(study), study_analyses(study))
            for study in (inv, *(nested for _, nested in to_run))
        )
    )
    options = RunOptions(backend=backend)
    # A failed analysis stage means the containers the manifest reads are stale or absent, so emitting from them would report a number the run did not produce. Every study is attempted first — one broken study should not hide the state of the others.
    failed: list[str] = []
    places = nested_places(inv, spec, base, to_run)
    with one_revision([(spec, base), *((source, root) for _, _, source, root in places)]):
        for label, nested, source, root in places:
            logger.info(f"=== study: {label} ({source}) ===")
            if not run_study(nested, source, base=root, options=options, figures=figures):
                failed.append(label)

        if not run_study(inv, spec, out_dir, base=base, options=options, figures=figures):
            failed.append(getattr(inv, "title", None) or spec)
    if failed:
        raise StudyRunError(
            "analysis stage failed for: "
            + ", ".join(failed)
            + "\nThe results manifest was NOT written; it would have reported "
            "numbers from stale or missing containers."
        )
    _emit()
