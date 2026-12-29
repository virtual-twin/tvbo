"""Runs one experiment of a study, cell by cell where it sweeps whole runs, and writes its container."""

from __future__ import annotations

import logging
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from typing import Any

from tvbo.run.axes import extract_axes
from tvbo.run.requirements import declared_checked
from tvbo.run.study.errors import StudyRunError
from tvbo.run.study.options import RunOptions, results_root
from tvbo.run.study.overrides import apply_max_iterations, apply_overrides, rebuild_invalidated
from tvbo.run.study.pins import apply_axis_pins
from tvbo.run.study.recording import experiment_inputs, provenance_ctx, record_run
from tvbo.specify.datamodel import Backend
from tvbo.specify.elaboration.features import effective_backend
from tvbo.specify.elaboration.references import experiment_ids

logger = logging.getLogger(__name__)


def run_experiment(
    experiment,
    spec: str,
    out_dir: Path | None = None,
    *,
    options: RunOptions | None = None,
    owner: Any = None,
    base: Path | None = None,
) -> None:
    """Run one experiment under *options*, persist its container, and record the run in the container's sidecar.

    Args:
        experiment: A runnable experiment; the overrides, pins, iteration cap and duration in *options* are applied to it in place, and what an override invalidates is rebuilt before it runs.
        spec: The recipe the run was asked for, which roots its paths and its provenance.
        out_dir: Results directory, in place of *base*'s.
        options: How the experiment executes and saves; the defaults run it as written.
        owner: The study the experiment belongs to, which its provenance record names; the experiment itself when omitted.
        base: The study root the run writes into; defaults to the recipe's own directory.

    Raises:
        StudyRunError: An override or pin names nothing on the experiment, an element pin names no per-node parameter, a shard or limit asks a backend to slice a sweep it does not vectorise, or, run on its own, the experiment declares a package this environment lacks (:func:`require_declared`).
    """
    options = options or RunOptions()
    duration = [("integration.duration", options.duration)] if options.duration is not None else []
    rebuild_invalidated(apply_overrides(experiment, [*options.overrides, *duration]), experiment)
    # A study's run checks its packages and declares what its sample produces once, for every experiment it runs.
    checked = reading = nullcontext()
    if owner is None:
        checked = declared_checked(experiment)
        reading = reading_whole_run(spec, out_dir, base, options, experiments=experiment_ids(experiment), analyses=())
    ctx = provenance_ctx(
        spec,
        experiment if owner is None else owner,
        out_dir,
        base=base,
        experiment=experiment if options.as_declared else None,
    )
    root = results_root(spec, out_dir, base=base, sample=options.sample)
    with checked, reading:
        ctx["used"] = experiment_inputs(experiment, spec, _source_root(options, root), ctx, options)
        _run_one(experiment, root, options, ctx)


def pin_run(experiment, pins, results_root) -> list[tuple[str, Any]]:
    """Pin *experiment* at *pins*, each spelled as the axis whose slots it writes (:func:`tvbo.run.cells.axis_spelling`), and at the point each whole-run axis no pin names reads from a reference (:func:`tvbo.run.cells.referenced_pins`), read against *results_root*, where they pin every whole-run axis it lists (:func:`apply_axis_pins`); where they leave one unpinned, return them instead, the pins every whole-run cell takes besides its own (:func:`tvbo.run.cells.built_cells`), since a name is read only in the cell it is set in. A cell's pins, listed and referenced, are thus set in one call and one order, in ``tvbo run`` and in a kit's job alike."""
    from tvbo.run.cells import axis_spelling, referenced_pins, run_cell_axes

    pins = [(str(parameter), label) for parameter, label in pins]
    listed = [axis.parameter for axis in run_cell_axes(experiment)]
    beside = [parameter for parameter, _ in pins] + listed
    pins = [(axis_spelling(experiment, parameter, beside), label) for parameter, label in pins]
    pinned = {parameter for parameter, _ in pins}
    pins += referenced_pins(experiment, results_root, pinned)
    if any(parameter not in pinned for parameter in listed):
        return pins
    apply_axis_pins(experiment, pins)
    return []


def _run_one(experiment, out_dir: Path, options: RunOptions, prov_ctx: dict | None) -> None:
    """Run *experiment* pinned at ``options.pins`` (:func:`pin_run`), whole, or the slice of its sweep that ``options.shard`` or ``options.limit`` selects, on the backend it resolves once pinned (:func:`tvbo.specify.elaboration.features.effective_backend`), each run capped at ``options.max_iterations`` iterations once pinned (:func:`_exec_one`).

    The backend that builds the sweep slices it (:func:`tvbo.generate.backends.tvboptim.callbacks.sweep_slice`) and counts its cells, so an axis expanded per element or sized by a builder at run time is counted as what it runs; the counts are logged from the result. A shard past the last cell of a sweep sized at run time runs none of it and writes no container, so every array task of a kit succeeds whatever the sweep's size and the gather job reassembles the shards that hold cells. A backend that does not vectorise a swept axis refuses the slice by name: it runs a sweep only through a workflow kit, whose tasks run one cell each. An experiment with an exploration whose every cell is a whole run, still once pinned, runs its cells through :func:`_run_cells`.

    Raises:
        StudyRunError: ``--duration`` is given beside a pin or a whole-run axis that sets ``integration.duration``, the whole ``integration`` record included (:func:`tvbo.run.cells.axis_setting`), which would replace it.
        ValueError: An exploration whose every cell is a whole run declares what only a sweep evaluated in one program reads (:func:`tvbo.run.cells.refuse_run_cell_slots`), whether its axes are static or read a reference.
    """
    from tvbo.run.cells import axis_setting, refuse_run_cell_slots, run_cell_axes
    from tvbo.specify.elaboration.exploration import run_explorations

    refuse_run_cell_slots(experiment)
    if options.duration is not None:
        set_by_cell = [*dict(options.pins), *(axis.parameter for axis in run_cell_axes(experiment))]
        if setting := axis_setting(set_by_cell, ("integration", "duration")):
            raise StudyRunError(
                f"--duration does not apply to experiment {getattr(experiment, 'id', None)!r}, whose pin or whole-run axis {setting!r} sets the duration of each cell; state the duration in the values of {setting!r} instead."
            )
    shared = pin_run(experiment, options.pins, _source_root(options, out_dir))
    if run_explorations(experiment):
        _run_cells(experiment, out_dir, options, prov_ctx, shared)
        return
    backend = effective_backend(experiment, options.backend)
    shard, limit = options.shard, options.limit
    if shard is None and limit is None:
        _exec_one(experiment, backend, out_dir, options, prov_ctx)
        return
    axes = extract_axes(experiment)
    if not axes:
        logger.info("no sweep axes on experiment; running once")
        _exec_one(experiment, backend, out_dir, options, prov_ctx)
        return
    option = "--shard" if shard is not None else "--limit"
    # Sliceable in-process only where the backend vectorises every swept axis (Backend.can_vectorize).
    capabilities = Backend.find(backend)
    fanned = [ax for ax in axes if capabilities is None or not capabilities.can_vectorize(ax.kind)]
    if fanned:
        names = ", ".join(f"{ax.parameter} ({ax.kind})" for ax in fanned)
        why = "does not vectorise" if capabilities is not None else "is declared by no tool record, so it vectorises none of"
        raise StudyRunError(
            f"{option} slices a sweep in the backend's vectorised batch, but backend {backend!r} {why}: {names}. Emit the kit with snakemake/nextflow (which fan these axes into per-cell tasks), or use a backend that vectorises them (e.g. tvboptim)."
        )
    if shard is not None:
        # Names this task's slice `split-<i>`, so N tasks writing one directory cannot overwrite each other.
        experiment._active_split = shard[0]
    _exec_one(experiment, backend, out_dir, options, prov_ctx, shard=shard, limit=None if shard is not None else limit)


def _run_cells(experiment, out_dir: Path, options: RunOptions, prov_ctx: dict | None, shared) -> None:
    """Run each cell of *experiment*'s explorations whose every cell is a whole run as its own run of the experiment pinned at the cell and at the *shared* pins every cell takes (:func:`tvbo.run.cells.built_cells`, :func:`pin_run`), one after another, every cell built once before the first runs and again as it runs, so no two are held at once, and gather the cells' containers into the experiment's one container in *out_dir* by the gather a kit runs (:func:`tvbo.run.results.shards.reassemble_experiment_results`), beside the recipe of the whole experiment and the ``dataset_description.json`` a run writes.

    The cells' own containers are written to a temporary directory and removed once gathered, so the results directory holds the one container a reference to the experiment reads. What a cell reads of other experiments it reads from the results directory of the study.

    Each cell runs on the backend it resolves once pinned (:func:`tvbo.specify.elaboration.features.effective_backend`), so an ``execution.backend`` axis runs each of its cells on its own backend.

    Raises:
        StudyRunError: ``--shard`` or ``--limit`` asks for a slice of a sweep a backend vectorises, ``--rendered`` for one script, which every cell would run in place of its own, ``--backend`` for every cell of an axis that sets ``execution.backend``, or an axis sets ``execution.accelerator``, which one process does not change between cells, each whole ``execution`` record included (:func:`tvbo.run.cells.axis_setting`).
        ValueError: A cell cannot be built, naming it, before any cell runs.
    """
    import tempfile

    from tvbo.run.axes import gathered_axes
    from tvbo.run.cells import axis_names, axis_setting, built_cells, cell_name, pinned_cell
    from tvbo.run.results.io import write_dataset_description
    from tvbo.run.results.shards import reassemble_experiment_results

    pinned = {str(parameter) for parameter, _ in shared}
    declared, whole_run = gathered_axes(experiment)
    axes, whole_run = {k: v for k, v in declared.items() if k not in pinned}, whole_run - pinned
    asked = {
        "--shard": options.shard,
        "--limit": options.limit,
        "--rendered": options.rendered_code,
        "--backend": options.backend if axis_setting(whole_run, ("execution", "backend")) else None,
    }
    refused = [flag for flag, value in asked.items() if value is not None]
    if refused:
        raise StudyRunError(
            f"{refused[0]} does not apply to experiment {getattr(experiment, 'id', None)!r}, which runs every cell of its exploration as a whole run (`each_cell: run`), each rendering its own code on the backend it sets: run one cell with --pin, or fan the cells out with `tvbo workflow snakemake`."
        )
    if accelerator := axis_setting(whole_run, ("execution", "accelerator")):
        raise StudyRunError(
            f"experiment {getattr(experiment, 'id', None)!r} sweeps `execution.accelerator` over whole runs on its axis {accelerator!r}, and `tvbo run` runs every cell in one process on the accelerator it started with; fan the cells out with `tvbo workflow snakemake`, whose jobs each start on their own."
        )
    points = [pins for pins, _ in built_cells(experiment, lambda run: None, shared)]
    options = replace(options, results_root=_source_root(options, out_dir))
    stem = experiment.get_result_stem()
    with tempfile.TemporaryDirectory(prefix="tvbo-cells-") as tmp:
        parts = []
        for i, pins in enumerate(points):
            run = pinned_cell(experiment, pins)
            logger.info(f"cell {i + 1}: {cell_name(pins)}")
            _exec_one(run, effective_backend(run, options.backend), Path(tmp) / str(i), options, None)
            parts.append(str(Path(tmp) / str(i) / f"{run.get_result_stem()}.h5"))
        written = reassemble_experiment_results(
            parts,
            str(out_dir),
            stem=stem,
            recipe=lambda where: experiment.freeze_yaml(
                where, network_stem=experiment.get_network_stem(), subject_details=options.subject_details
            ),
            compress=options.compress,
            axes=lambda: axes,
            whole_run=whole_run,
            names=axis_names(experiment),
        )
    written += write_dataset_description(str(out_dir), experiment)
    logger.info(f"gathered {len(parts)} cells into {written[0]}")
    record_run(prov_ctx, experiment, written[:1])


def _source_root(options: RunOptions, out_dir: Path):
    """Where a run reads the results of other experiments from: ``options.results_root``, else *out_dir*, the directory it writes to."""
    return str(options.results_root) if options.results_root is not None else out_dir


def _empty_share(result, shard) -> bool:
    """Whether the shard task that produced *result* holds none of its sweep, its share lying past the last cell of a sweep sized at run time: the backend names each exploration with no cell in the share (``outside_share``) and leaves it out of the result."""
    return shard is not None and bool(getattr(result, "outside_share", None)) and not result.explorations


def _cell_counts(result) -> tuple[int | None, int | None]:
    """How many sweep cells *result* holds and how many its sweeps have, summed over its explorations, from the counts the producer recorded (``ExplorationResult.cell_count``); ``(None, None)`` where none did."""
    counts = [c for e in (getattr(result, "explorations", None) or {}).values() if (c := getattr(e, "cell_count", None))]
    if not counts:
        return None, None
    return sum(r for r, _ in counts), sum(n for _, n in counts)


def _exec_one(
    experiment, backend: str, out_dir: Path, options: RunOptions, prov_ctx: dict | None, shard=None, limit=None
) -> None:
    """Run one experiment, pinned already, with its iterations capped at ``options.max_iterations`` (:func:`apply_max_iterations`), and persist its container into ``out_dir``, *shard* and *limit* handed to the backend that slices its sweep and the cells it ran logged from the counts it recorded; a shard task whose share holds no cell of the sweep persists nothing. Every run of ``tvbo run`` and of a kit's job, a whole-run cell's included, runs through here, so the cap applies after every pin, an axis on an iteration count included.

    ``out_dir`` is the study's results directory, already resolved by :func:`results_root`: a run always persists, so nothing here has to warn that the figures a caller is about to draw came from a previous run. ``options.results_root`` still wins as the place a warm start reads from, for a run whose cross-experiment sources live elsewhere.
    """
    apply_max_iterations(experiment, options.max_iterations)
    kwargs = options.backend_kwargs()
    if shard is not None:
        kwargs["shard"] = shard
    if limit is not None:
        kwargs["limit"] = limit
    result = experiment.run(format=backend, results_root=_source_root(options, out_dir), **kwargs)
    logger.info(f"done: {type(result).__name__}")
    if shard is not None or limit is not None:
        if _empty_share(result, shard):
            logger.info(
                f"--shard {shard[0]}/{shard[1]}: no cell of the sweep falls in this task's share, so it writes no container"
            )
            return
        ran, total = _cell_counts(result)
        if total is None:
            logger.warning(
                f"{'--shard' if shard is not None else '--limit'}: backend {backend!r} reported no sweep cell count, so this run may hold the whole sweep rather than the slice asked for."
            )
        elif shard is not None:
            result.share = (*shard, total)
            logger.info(
                f"sharding: task {shard[0]}/{shard[1]} ran {ran} of {total} sweep cells (backend-vectorised, Space[{shard[0]}::{shard[1]}])"
            )
        else:
            logger.info(f"--limit {limit}: ran {ran} of {total} sweep cells, an evenly strided sample")
            if ran < total:
                result.source._active_split = 0  # the saved record names a sample slice 0 of its sweep, not the whole
    out_dir.mkdir(parents=True, exist_ok=True)
    if hasattr(result, "save"):
        saved = result.save(
            str(out_dir),
            compress=options.compress,
            record_only=options.record_only,
            subject_details=options.subject_details,
        )
        logger.info(f"wrote {saved}")
        record_run(prov_ctx, experiment, saved)
    else:
        logger.info(f"(result has no .save(); skipping write to {out_dir})")


def reading_whole_run(spec: str, out_dir: Path | None, base: Path | None, options: RunOptions, *, experiments, analyses):
    """:func:`tvbo.specify.sources.containers.reading_sample` for a ``--limit`` run of *experiments* and *analyses* into its own directory, so what it does not produce is read from the whole run; a run that takes no sample, or is told where to read its sources (``--results-root``), reads as it writes."""
    from tvbo.specify.sources.containers import reading_sample

    if options.sample is None or options.results_root is not None:
        return nullcontext()
    return reading_sample(
        results_root(spec, out_dir, base=base, sample=options.sample),
        results_root(spec, out_dir, base=base),
        experiments=experiments,
        analyses=analyses,
    )
