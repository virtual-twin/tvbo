"""``tvbo workflow`` — emit Slurm / Snakemake / Nextflow artefacts from a Study."""

from __future__ import annotations

import functools
import logging
from collections.abc import Iterable
from pathlib import Path
from typing import Annotated, Any

import typer

from tvbo.cli import _common
from tvbo.run.axes import gathered_axes, pairs_axes
from tvbo.run.study.recording import (
    provenance_ctx,
    record_gathered,
)
from tvbo.run.study.selection import import_code_modules, runtime_experiment, select_experiments
from tvbo.run.workflow.config import Overrides
from tvbo.run.workflow.engines import ENGINES
from tvbo.run.workflow.kit.launch import (
    Submission,
    detect_engine_from_kit,
    execute_emitted,
    experiment_targets,
    kit_specs,
    provision_env_layer,
    resolve_kit_dir,
    resolve_launcher,
)
from tvbo.run.workflow.kit.names import (
    kits_root,
)
from tvbo.run.workflow.kit.nextflow import NextflowKit
from tvbo.run.workflow.kit.slurm import slurm_script, write_slurm_kit
from tvbo.run.workflow.kit.snakemake import SnakemakeKit
from tvbo.run.workflow.kit.written import (
    finalize_kit,
)
from tvbo.run.workflow.planner import plan_under
from tvbo.specify.datamodel import Backend
from tvbo.specify.elaboration.references import experiment_key
from tvbo.specify.records import coerce_value
from tvbo.specify.sources.study_layout import spec_file

logger = logging.getLogger(__name__)

app = typer.Typer(name="workflow", no_args_is_help=True)

STUDY_KITS = {kit.engine: kit for kit in (SnakemakeKit, NextflowKit)}
"""The engines whose kit holds a whole study, each with the class that writes it. A Slurm kit holds one experiment."""

BackendOpt = Annotated[
    str | None,
    typer.Option(
        "--backend", "-b", help="Execution backend; default: the experiment's declared execution.backend, else tvboptim."
    ),
]
ExperimentOpt = Annotated[
    list[str], typer.Option("--experiment", help=f"Only this experiment of the study SPEC names. {_common.SEVERAL}")
]
OutputOpt = Annotated[Path | None, typer.Option("-o", "--output", help="Output directory.")]
SetOpt = Annotated[list[str], typer.Option("--set")]
StdoutOpt = Annotated[bool, typer.Option("--stdout", help="Print artefact only; do not write a kit.")]
PackOpt = Annotated[
    bool,
    typer.Option("--pack", help="Emit ONLY <kit>.tar.gz (remove the loose kit dir), ready to scp + `tvbo workflow submit`."),
]
BundleSelectOpt = Annotated[
    list[str],
    typer.Option(
        "--bundle-select",
        help="Add a BIDS entity to pick the file the kit carries when a subject directory holds several matching the observation's query (not needed when the query already names one file). Repeatable.",
    ),
]
SubjectDetailsOpt = Annotated[
    bool,
    typer.Option(
        "--subject-details",
        help="Let the kit carry all that is stated of the subjects in an experiment's own `dataset` and of the cohorts it reads, such as sex, age and diagnosis. By default it carries only what its runs compute from.",
    ),
]


def _parse_overrides(items: list[str]) -> Overrides:
    """The ``--set key=value`` assignments *items*, a dotted key nested and each value read as :func:`tvbo.specify.records.coerce_value` reads it: a JSON list or object such as a ``setup`` command list, a bool, a number, else the text."""
    values: dict[str, Any] = {}
    records: list[dict[str, Any]] = []
    for raw in items:
        key, value = _common.parse_assignment(raw, "--set")
        records.append({"key": key, "value": value, "source": "flag"})
        *parents, last = key.split(".")
        target = values
        for parent in parents:
            target = target.setdefault(parent, {})
        target[last] = coerce_value(value)
    return Overrides(values, records)


def _load_spec(spec: str):
    """Load a Study or Experiment *spec* as ``(study_or_none, obj, study_key)``; a spec without a ``key`` is keyed by its file's name (``MyStudy.yaml`` is ``MyStudy``), so its kit lands in ``.tvbo/kits/MyStudy/`` and its rules read ``MyStudy_exp_1``, and a spec that is no file by its kind."""
    kind, obj = _common.resolve_spec(spec)
    if kind not in ("study", "experiment"):
        _common.die(f"`tvbo workflow` requires a Study or Experiment SPEC; got kind={kind!r}.")
    named = Path(_common.followed_document(spec, obj))
    return (obj if kind == "study" else None), obj, getattr(obj, "key", None) or (named.stem if named.is_file() else kind)


def _resolve_study_and_experiment(spec: str, experiment_arg: Iterable[str]):
    """Load *spec* and pick the ONE experiment a single-kit engine plans against.

    Returns ``(study_obj_or_none, experiment_obj, study_key)``. A study with several experiments must be narrowed to exactly one with ``--experiment``: the engine never silently picks the first.
    """
    study, experiments, study_key = _study_experiments(spec, experiment_arg)
    if not experiments:
        _common.die(f"Study {spec!r} has no experiments.")
    if len(experiments) > 1:
        ids = ", ".join(sorted(experiment_key(e) for e in experiments))
        _common.die(
            f"Study {spec!r} has {len(experiments)} experiments ({ids}); a single-kit engine will not silently pick the first.\nEmit the WHOLE study as one pipeline with `tvbo workflow snakemake <spec>` or `tvbo workflow nextflow <spec>` (no --experiment), or pass `--experiment <id>` to emit exactly one."
        )
    return study, experiments[0], study_key


def _selected(spec: str, experiment: Iterable[str]):
    """``(study_or_none, [experiment records], study_key)`` of a SPEC: all experiments of a study or those ``--experiment`` names, or the one experiment a SPEC of its own is, which ``--experiment`` has nothing to pick from."""
    study, obj, study_key = _load_spec(spec)
    if study is None and experiment:
        _common.die(f"--experiment selects an experiment of a study; {spec} is a single experiment, so drop --experiment.")
    return study, [obj] if study is None else select_experiments(study, experiment), study_key


def _study_experiments(spec: str, experiment: Iterable[str]):
    """:func:`_selected` with each experiment as one that can run and render (:func:`tvbo.run.study.selection.runtime_experiment`)."""
    study, records, study_key = _selected(spec, experiment)
    return study, [runtime_experiment(study, record) for record in records], study_key


def _build_plan(spec: str, *, engine: str, backend: str, experiment: Iterable[str], overrides: list[str]):
    """Return ``(plan, experiment_obj)`` for the one experiment a single-kit engine emits."""
    study, exp, study_key = _resolve_study_and_experiment(spec, experiment)
    spec = _common.followed_document(spec, study or exp)
    planned = plan_under(
        study,
        exp,
        _parse_overrides(overrides),
        source_spec=spec,
        study_key=str(study_key),
        backend=backend,
        engine=engine,
        experiment_selector=str(exp.id) if experiment else None,
    )
    return planned, exp


def _build_plans(spec: str, *, engine: str, backend: str, experiment: Iterable[str], overrides: list[str]):
    """Return ``(study_or_none, [(plan, experiment_obj), ...])``.

    A study SPEC with no ``--experiment`` plans EVERY experiment (the whole study) — mirroring how the snakemake kit emits one rule per experiment, never silently collapsing to the first. ``--experiment`` subsets; a bare experiment SPEC yields a single plan.
    """
    study, experiments, study_key = _study_experiments(spec, experiment)
    if not experiments:
        _common.die(f"Study {spec!r} has no experiments.")
    spec = _common.followed_document(spec, study or experiments[0])
    asked = _parse_overrides(overrides)
    slots = {
        "source_spec": spec,
        "study_key": str(study_key),
        "backend": backend,
        "engine": engine,
    }
    return study, [
        (plan_under(study, exp, asked, experiment_selector=str(exp.id) if experiment else None, **slots), exp)
        for exp in experiments
    ]


def _plan_payload(plan) -> dict:
    """The JSON-serialisable view of one resolved plan (shared by ``plan --json``)."""
    return {
        "study": plan.study_key,
        "experiment": plan.experiment_key,
        "backend": plan.backend.key,
        "engine": plan.engine,
        "container": plan.container,
        "out_dir": plan.out_dir,
        "vectorize_axes": [
            {"name": ax.name, "parameter": ax.parameter, "kind": ax.kind, "n": ax.n} for ax in plan.vectorize_axes
        ],
        "workflow_axes": [
            {"name": ax.name, "parameter": ax.parameter, "kind": ax.kind, "n": ax.n} for ax in plan.workflow_axes
        ],
        "subject_selection": plan.subject_selection,
        "n_workflow_cells": plan.n_workflow_cells,
        "n_array_tasks": plan.n_array_tasks,
        "chunk": plan.chunk,
        "engine_block": plan.engine_block,
        "overrides": plan.overrides,
    }


def _print_plan_block(plan, *, show_study: bool = True) -> None:
    """Print one plan's human-readable block. ``show_study`` prints the study line (suppressed in whole-study mode where it heads the whole listing once)."""
    if show_study:
        typer.echo(f"study      : {plan.study_key}")
    typer.echo(f"experiment : {plan.experiment_key}")
    typer.echo(f"backend    : {plan.backend.key} ({plan.backend.label})")
    typer.echo(f"engine     : {plan.engine}")
    typer.echo(f"container  : {plan.container or '(none)'}")
    typer.echo(f"out_dir    : {plan.out_dir}")
    typer.echo("")
    typer.echo("vectorized inside backend (1 job covers all):")
    for ax in plan.vectorize_axes:
        typer.echo(f"  - {ax.name:<12} {ax.parameter}  kind={ax.kind}  n={ax.n}")
    typer.echo("")
    typer.echo("workflow-fanned axes (engine spawns 1 task per cell):")
    for ax in plan.workflow_axes:
        typer.echo(f"  - {ax.name:<12} {ax.parameter}  kind={ax.kind}  n={ax.n}")
    if plan.subject_selection_text:
        typer.echo(f"  subjects: {plan.subject_selection_text}")
    typer.echo("")
    typer.echo(f"total workflow cells : {plan.n_workflow_cells}")
    typer.echo(f"chunk                : {plan.chunk}  →  {plan.n_array_tasks} array task(s)")
    if plan.overrides:
        typer.echo("\noverrides:")
        for o in plan.overrides:
            typer.echo(f"  - {o['key']}={o['value']!r}  ({o['source']})")


def _bundle_request(items: list[str]) -> dict[str, str]:
    """The ``--bundle-select`` pairs as the entity overrides the kit's dataset files are picked with (``{}`` for none).

    Each key is a BIDS entity as it appears in the target filename (``atlas``, ``desc``, ``cohort``, ``tpl`` …) or ``suffix``; the pairs pin exactly which per-subject file the kit carries when a subject directory holds several variants.
    """
    pairs = (_common.parse_assignment(raw, "--bundle-select", "KEY=VALUE (e.g. atlas=HCPMMP1)") for raw in items)
    return {k: v.strip() for k, v in pairs}


# Commands


@app.command("plan", help="Show the resolved workflow plan (no artefact emitted).")
@_common.fatal()
def plan_cmd(
    spec: _common.SpecArg,
    backend: BackendOpt = None,
    engine: str = typer.Option("local", "--engine", "-e"),
    experiment: ExperimentOpt = (),
    override: list[str] = typer.Option(
        [], "--set", help="Override a workflow spec key, e.g. ``--set slurm.account=foo`` (repeatable)."
    ),
    json: bool = typer.Option(False, "--json"),
) -> None:
    """Show the resolved workflow plan for *spec* without emitting any artefacts.

    Reports the chosen study/experiment, backend, engine, vectorized vs workflow-fanned axes, total cell count, chunking, and applied overrides.
    """
    study, built = _build_plans(spec, engine=engine, backend=backend, experiment=experiment, overrides=override)
    plans = [p for p, _ in built]

    if json:
        import json as _json

        payloads = [_plan_payload(p) for p in plans]
        typer.echo(_json.dumps(payloads[0] if len(payloads) == 1 else payloads, default=str, indent=2))
        return

    multi = len(plans) > 1
    scope = "whole study" if not experiment else "selected"
    if multi:
        typer.echo(f"study      : {plans[0].study_key}   ({len(plans)} experiments — {scope})\n")
    total_cells = total_tasks = 0
    for plan in plans:
        if multi:
            bar = "─" * max(3, 46 - len(str(plan.experiment_key)))
            typer.echo(f"── experiment {plan.experiment_key} {bar}")
        _print_plan_block(plan, show_study=not multi)
        total_cells += plan.n_workflow_cells or 0
        total_tasks += plan.n_array_tasks or 0
        if multi:
            typer.echo("")
    if multi:
        typer.echo(f"total ({scope}) : {len(plans)} experiments, {total_cells} workflow cells, {total_tasks} array task(s)")


def _emit(
    engine: str,
    *,
    spec: str,
    backend: str,
    experiment: Iterable[str],
    output: Path | None,
    override: list[str],
    stdout: bool,
    pack: bool = False,
    bundle_select: dict | None = None,
    code_source: str = "spec",
    subject_details: bool = False,
) -> Path | None:
    """Write the kit of *spec* for *engine* and return where it is, or print what its engine reads and return None. A kit of one experiment lies under the study's name and its own, one that is a file by itself under that name alone."""
    if engine in STUDY_KITS:
        study, experiments, study_key = _study_experiments(spec, experiment)
        spec = _common.followed_document(spec, study or experiments[0])
        overrides = _parse_overrides(override)
        kit = STUDY_KITS[engine](
            study,
            experiments,
            study_key,
            spec=spec,
            backend=backend,
            overrides=overrides,
            code_source=code_source,
            subject_details=subject_details,
        )
        if stdout:
            return typer.echo(kit.text())
        out_dir = kit.write(output or kits_root(spec) / str(study_key) / engine, bundle_select)
        return finalize_kit(out_dir, pack=pack, source=spec_file(spec))
    plan, exp = _build_plan(spec, engine=engine, backend=backend, experiment=experiment, overrides=override)
    if stdout:
        return typer.echo(slurm_script(plan))
    names = dict.fromkeys([plan.study_key, plan.experiment_key])
    out_dir = output or kits_root(plan.source_spec).joinpath(*names, engine)
    write_slurm_kit(plan, exp, out_dir, bundle_select, subject_details)
    return finalize_kit(out_dir, pack=pack, source=spec_file(plan.source_spec))


@app.command("slurm", help="Emit a self-contained sbatch kit (artefact + scripts + spec).")
@_common.fatal()
def slurm(
    spec: _common.SpecArg,
    backend: BackendOpt = None,
    experiment: ExperimentOpt = (),
    output: OutputOpt = None,
    override: SetOpt = (),
    stdout: StdoutOpt = False,
    pack: PackOpt = False,
    bundle_select: BundleSelectOpt = (),
    subject_details: SubjectDetailsOpt = False,
) -> None:
    """Emit a self-contained sbatch kit (`run.sbatch` + scripts + frozen spec)."""
    _emit(
        "slurm",
        spec=spec,
        backend=backend,
        experiment=experiment,
        output=output,
        override=override,
        stdout=stdout,
        pack=pack,
        bundle_select=_bundle_request(bundle_select),
        subject_details=subject_details,
    )


def _validate_code_source(value):
    """Reject a mistyped ``--code-source`` up front — a silently-unmatched value would fall through to the spec path with no error. ``None`` (submit's 'use the kit default') is allowed."""
    if value is not None and value not in ("spec", "frozen"):
        raise typer.BadParameter("must be 'spec' or 'frozen'")
    return value


CodeSourceOpt = Annotated[
    str,
    typer.Option(
        "--code-source",
        help="What each rule or process runs unless $TVBO_CODE_SOURCE says otherwise: 'spec' renders the backend code again from the frozen spec, 'frozen' runs the pre-rendered scripts/<key> as it is (no codegen, so the node needs only tvbo's runtime). The kit always holds both, so it runs either way (see `tvbo workflow submit --code-source`).",
        callback=_validate_code_source,
    ),
]


@app.command("snakemake", help="Emit a self-contained Snakemake kit (Snakefile + scripts + spec).")
@_common.fatal()
def snakemake(
    spec: _common.SpecArg,
    backend: BackendOpt = None,
    experiment: ExperimentOpt = (),
    output: OutputOpt = None,
    override: SetOpt = (),
    stdout: StdoutOpt = False,
    pack: PackOpt = False,
    benchmark: bool | None = typer.Option(
        None,
        "--benchmark/--no-benchmark",
        help="Attach Snakemake's native `benchmark:` directive to every rule: a per-cell TSV "
        "(wall time, max_rss/max_vms/max_uss/max_pss MB, CPU time, I/O) written next to "
        "each output — locally or as a SLURM job. ON by default (a 30 s psutil sampler, "
        "near-zero overhead); pass --no-benchmark to skip. Sugar for --set benchmark=<bool>.",
    ),
    smoke: bool = typer.Option(
        False,
        "--smoke",
        help="Cap every rule's `tvbo run` to one tuning iteration (reach the post-tuning "
        "evaluation fast, e.g. to verify a fit streams within memory). --set smoke=true.",
    ),
    max_iterations: int = typer.Option(
        None,
        "--max-iterations",
        min=1,
        help="Cap every rule's `tvbo run` to N tuning iterations. --set max_iterations=N.",
    ),
    code_source: CodeSourceOpt = "spec",
    bundle_select: BundleSelectOpt = (),
    subject_details: SubjectDetailsOpt = False,
) -> None:
    """Emit a self-contained Snakemake kit (`Snakefile` + scripts + frozen spec)."""
    # Run-modifier flags are sugar for the equivalent `--set` overrides (threaded into the rule at emit): keep the kit the single source of truth, no separate config.
    override = [
        *override,
        *([f"benchmark={'true' if benchmark else 'false'}"] if benchmark is not None else []),
        *(["smoke=true"] if smoke else []),
        *([f"max_iterations={max_iterations}"] if max_iterations is not None else []),
    ]
    _emit(
        "snakemake",
        spec=spec,
        backend=backend,
        experiment=experiment,
        output=output,
        override=override,
        stdout=stdout,
        pack=pack,
        bundle_select=_bundle_request(bundle_select),
        subject_details=subject_details,
        code_source=code_source,
    )


@app.command("nextflow", help="Emit a self-contained Nextflow kit (main.nf + scripts + spec).")
@_common.fatal()
def nextflow(
    spec: _common.SpecArg,
    backend: BackendOpt = None,
    experiment: ExperimentOpt = (),
    output: OutputOpt = None,
    override: SetOpt = (),
    stdout: StdoutOpt = False,
    pack: PackOpt = False,
    code_source: CodeSourceOpt = "spec",
    bundle_select: BundleSelectOpt = (),
    subject_details: SubjectDetailsOpt = False,
) -> None:
    """Emit a self-contained Nextflow kit (`main.nf` + scripts + frozen spec)."""
    _emit(
        "nextflow",
        spec=spec,
        backend=backend,
        experiment=experiment,
        output=output,
        override=override,
        stdout=stdout,
        pack=pack,
        bundle_select=_bundle_request(bundle_select),
        subject_details=subject_details,
        code_source=code_source,
    )


@app.command("finalize", help="Gather a fanned or sharded run's parts into one keyed result artifact.")
@_common.fatal()
def finalize(
    parts: list[str] = typer.Argument(
        None,
        help="The parts, or a directory holding them: the array tasks' shards, or a fan-out's pinned cells (default results/).",
    ),
    output: Path = typer.Option(Path("results"), "-o", "--output", help="Where to write the reassembled result."),
    spec: Path = typer.Option(
        None,
        "--spec",
        help="The spec the parts ran: it declares the axes pinned cells are placed on and is frozen as <stem>.yaml with its network (default: the one experiment or study spec in spec/).",
    ),
    experiment: ExperimentOpt = (),
    stem: str = typer.Option("result", "--stem", help="Basename of the result artifact (<stem>.h5 + <stem>.yaml)."),
    compress: bool = typer.Option(True, "--compress/--no-compress", help="gzip-deflate the reassembled HDF5 (default on)."),
    results_root: Path = typer.Option(
        None, "--results-root", help="Where the network's result references resolve, as the run's own --results-root."
    ),
    parts_from: Path = typer.Option(
        None,
        "--parts-from",
        exists=True,
        dir_okay=False,
        help="A file naming one part per line, for more parts than a command line holds.",
    ),
    code_module: list[str] = typer.Option(
        [],
        "--code-module",
        help="Import this module once the spec has loaded and before its recipe and network are written, as `tvbo run --code-module` does, so a `used:` transform the gathered experiment reads resolves; one that does not import is warned about and skipped. It resolves from the `code/` beside the spec or from `PYTHONPATH`: a Snakemake kit passes it to the gather of an experiment that reads such a transform, with the kit's `code/` on `PYTHONPATH`. Needs a spec. Repeatable.",
    ),
) -> None:
    """Gather a sharded or fanned run's outputs into one self-describing ``ExperimentResult``.

    Shards (``tvbo run --shard``) are concatenated by parameter value into the full grid a local run produces; pinned cells (``tvbo run --pin``) are stacked onto the axes they were pinned on, whose values the exploration of *spec* declares (the experiment *experiment* of it when it is a study). The result is written as ``<stem>.h5`` (keyed groups) plus the experiment's recipe as ``<stem>.yaml`` and its frozen network as ``<stem>`` with ``_network`` for ``_result``, written as a run of the whole sweep writes them. No manual post-processing is needed; emitted kits run this as the gather job that follows the parts.
    """
    from tvbo.run.cells import axis_names
    from tvbo.run.results.io import write_dataset_description
    from tvbo.run.results.shards import part_files, reassemble_experiment_results

    sidecar = spec
    if sidecar is None:
        specs = kit_specs(Path("spec"))
        if len(specs) > 1:
            raise typer.BadParameter(
                f"spec/ holds {len(specs)} specs ({', '.join(p.name for p in specs)}); name the one the parts ran with --spec.",
                param_hint="--spec",
            )
        sidecar = specs[0] if specs else None
    if code_module and sidecar is None:
        raise typer.BadParameter("names no spec whose recipe the module would serve; give --spec.", param_hint="--code-module")

    @functools.cache
    def _loaded():
        study, experiments, _ = _study_experiments(str(sidecar), experiment)
        import_code_modules(code_module)  # after the load, which puts the spec's own code/ on the path
        if len(experiments) != 1:
            raise typer.BadParameter(
                f"{sidecar} holds {len(experiments)} experiments; name the one whose cells these are with --experiment."
            )
        ctx = provenance_ctx(str(sidecar), study or experiments[0], output, experiment=experiments[0])
        return experiments[0], ctx

    def _declared():
        return _loaded()[0]

    @functools.cache
    def _gathered() -> tuple[dict[str, tuple], frozenset[str]]:
        from tvbo.run.cells import refuse_run_cell_slots

        refuse_run_cell_slots(_declared())
        return gathered_axes(_declared())

    def _recipe(out_dir: str) -> str:
        declared = _declared()
        declared.bind_network_references(None if results_root is None else str(results_root))
        return declared.elaborate().freeze_yaml(out_dir, network_stem=f"{stem.rsplit('_', 1)[0]}_network")

    has_spec = sidecar is not None
    listed = _common.listed_parts(parts_from)
    try:
        paths = part_files([*(parts or []), *listed] if parts or parts_from else "results", output / f"{stem}.h5")
        written = reassemble_experiment_results(
            paths,
            str(output),
            stem=stem,
            recipe=_recipe if has_spec else None,
            compress=compress,
            axes=(lambda: _gathered()[0]) if has_spec else None,
            paired=has_spec and pairs_axes(_declared()),
            whole_run=_gathered()[1] if has_spec else frozenset(),
            names=axis_names(_declared()) if has_spec else None,
        )
        if has_spec:
            written += write_dataset_description(str(output), _declared())
            record_gathered(_loaded()[1], _declared(), paths, written[0])
    except (FileNotFoundError, ValueError) as exc:  # the gather's refusals, each naming the part it refuses
        _common.die(str(exc))
    for w in written:
        _common.info(f"wrote {w}")


@app.command("run", help="Emit a workflow kit and execute it with the selected engine.")
@_common.fatal()
def run_workflow(
    engine: Annotated[str, typer.Argument(help="Execution engine: slurm | snakemake | nextflow.")],
    spec: _common.SpecArg,
    backend: BackendOpt = None,
    experiment: ExperimentOpt = (),
    output: OutputOpt = None,
    override: SetOpt = (),
    array: str = typer.Option(
        None,
        "--array",
        help="Slurm array index or range to submit (e.g. '0' for smoke, '0-3' for four tasks). Slurm only.",
    ),
    array_throttle: int = typer.Option(
        None,
        "--array-throttle",
        min=1,
        help="Limit concurrent Slurm array tasks when using --array, e.g. 1 for one GPU at a time.",
    ),
    profile: str = typer.Option(
        None,
        "--profile",
        help="Snakemake only: run with this profile (name or path) instead of the kit's shipped "
        "'profile/' — e.g. a site profile carrying the cluster's executor config like BIH "
        "CUBI's 'cubi-v1'. Per-rule resources in the Snakefile apply on top of it.",
    ),
    cores: str = typer.Option(
        None,
        "--cores",
        help="Snakemake only: run LOCALLY on this many cores (an integer, or 'all'). Overrides "
        "only the profile's executor — the kit still runs in the container its profile "
        "declares. The SAME kit submits to the scheduler on HPC when --cores is omitted; "
        "on a machine with no `sbatch` a bare run falls back to local automatically.",
    ),
    code_source: str = typer.Option(
        "spec",
        "--code-source",
        help="Snakemake and Nextflow only: code source for the emitted-and-run kit — 'spec' re-renders "
        "backend code at run time (default), 'frozen' runs the pre-rendered scripts/<key> "
        "(no codegen). Baked in as the kit's default AND exported for this run; BOTH "
        "artefacts are emitted, so the kit stays submittable either way afterwards.",
        callback=_validate_code_source,
    ),
) -> None:
    """Emit a self-contained kit then execute it (or submit for Slurm).

    Use ``--array 0`` to submit only the first array task as a quick smoke test without changing the experiment spec. Use ``--array-throttle`` to cap how many Slurm array tasks run at once, for example ``--array 0-39 --array-throttle 1`` to keep one GPU busy at a time.
    """
    engine = engine.lower()
    # The kit defaults to code_source itself; another choice than `spec` is stated again for an executor that forwards only the environment.
    chosen_source = code_source if code_source != "spec" else None
    submission = Submission(engine, array, array_throttle, profile, cores, chosen_source)
    # Each id becomes its own kit, job and output subdir, so they run in parallel on the cluster.
    records = _selected(spec, experiment)[1] if experiment else []
    if len(records) > 1:
        for name in (str(record.id) for record in records):
            own = (output or kits_root(_common.followed_document(spec))) / f"exp{name}"
            _common.info(f"── experiment {name} → {own}")
            run_workflow(engine, spec, backend, [name], own, override, array, array_throttle, profile, cores, code_source)
        return
    effective_overrides = list(override)
    if engine == "slurm" and array is not None:
        override_keys = {_common.parse_assignment(s, "--set")[0] for s in effective_overrides}
        chunk_keys = {"distribute.chunk", "chunk", "slurm.array_chunk"}
        if not (override_keys & chunk_keys):
            plan_preview, _exp = _build_plan(
                spec,
                engine=engine,
                backend=backend,
                experiment=experiment,
                overrides=effective_overrides,
            )
            # Smoke submissions should not run the full vectorized sweep as task 0/1.
            if not plan_preview.workflow_axes and plan_preview.n_array_tasks == 1 and plan_preview.n_vectorize_cells > 1:
                effective_overrides.append(f"slurm.array_chunk={plan_preview.n_vectorize_cells}")
                _common.info(f"auto smoke chunking: set slurm.array_chunk={plan_preview.n_vectorize_cells} for --array run")
    out_dir = _emit(
        engine,
        spec=spec,
        backend=backend,
        experiment=experiment,
        output=output,
        override=effective_overrides,
        stdout=False,
        code_source=code_source,
    )
    if out_dir is None:
        _common.die("failed to emit workflow kit")
    execute_emitted(out_dir, submission)


@app.command("submit", help="Submit an already-emitted kit (directory or .tar.gz/.zip) to its engine.")
@_common.fatal()
def submit_kit(
    kit: Path = typer.Argument(
        ...,
        help="Path to an emitted kit directory OR a .tar.gz/.tgz/.tar/.zip archive of one (holds run.sbatch / Snakefile / main.nf).",
    ),
    engine: str = typer.Option(None, "--engine", "-e", help="Engine to submit with; auto-detected from the kit when omitted."),
    experiment: list[str] = typer.Option(
        [],
        "--experiment",
        help="Snakemake study kit only: run only this experiment from the full pack (41 -> the "
        "exp_41 rule). Validated against the kit's Snakefile; omit to run the whole study "
        f"(the `all` target). {_common.SEVERAL}",
    ),
    array: str = typer.Option(
        None,
        "--array",
        help="Slurm array index or range to submit (e.g. '0' for a smoke task, '0-3' for four). Slurm only.",
    ),
    array_throttle: int = typer.Option(
        None,
        "--array-throttle",
        min=1,
        help="Limit concurrent Slurm array tasks when using --array (e.g. 1 for one GPU at a time).",
    ),
    force: bool = typer.Option(
        False,
        "--force",
        "-f",
        help="Re-extract a re-uploaded archive over an already-extracted kit, refreshing "
        "the Snakefile/spec/code/profile. Leaves results/ and .snakemake/ intact so the "
        "run resumes with the new definition (no need to rm the kit dir first).",
    ),
    out: Path = typer.Option(
        None,
        "--output",
        "--out",
        "-o",
        help="Directory to extract the archive into (default: next to the archive). Point it "
        "at a fresh dir to run a second copy in parallel — its results/ + logs/ stay "
        "isolated from an in-progress kit. Ignored when the kit is already a directory.",
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        "-n",
        help="Resolve and report the work without running or queueing anything — the engine's "
        "own dry run. Validates the kit (DAG, wildcards, inputs) before a large submission.",
    ),
    profile: str = typer.Option(
        None,
        "--profile",
        help="Snakemake only: use this profile (a name resolved against the Snakemake config "
        "search path, or a path) instead of the kit's shipped 'profile/'. Use a site profile "
        "that carries the cluster's canonical executor config — e.g. BIH CUBI's 'cubi-v1' "
        "(`--profile cubi-v1`). The Snakefile's per-rule resources apply on top of it.",
    ),
    cores: str = typer.Option(
        None,
        "--cores",
        help="Snakemake only: run the kit LOCALLY on this many cores (an integer, or 'all'). "
        "Overrides only the profile's executor — the kit still runs in the container its "
        "profile declares. The SAME kit submits to the scheduler on HPC when --cores is "
        "omitted; on a machine with no `sbatch`, a bare submit falls back to local.",
    ),
    code_source: str = typer.Option(
        None,
        "--code-source",
        help="Override the kit's baked-in code source for THIS submission by exporting "
        "TVBO_CODE_SOURCE into the run environment: 'frozen' runs the pre-rendered "
        "scripts/<key> (no codegen); 'spec' re-renders from the frozen spec. Omit to use "
        "the kit's emit-time default (`tvbo workflow snakemake --code-source`). Lets ONE "
        "kit be submitted both ways for verification. Snakemake and Nextflow only; reaches the job in a local run "
        "and with any executor that exports its environment.",
        callback=_validate_code_source,
    ),
) -> None:
    """Submit a kit already emitted by ``tvbo workflow slurm|snakemake|nextflow``.

    Runs only the *execute* half of ``tvbo workflow run`` against an existing kit — no recipe, no re-emit. The kit may be a directory or a packaged ``.tar.gz`` / ``.zip`` archive of one; an archive is extracted next to itself first, so a shipped kit runs without a manual unzip. For Slurm this submits ``run.sbatch`` (the array job) and chains ``finalize.sbatch`` with an ``afterok`` dependency, so you get one reassembled result without touching ``sbatch`` yourself. The engine is inferred from the kit's artefact file unless ``--engine`` is given.
    Run it from a login node (Slurm) or wherever the engine's launcher is available.
    """
    kit = resolve_kit_dir(kit.expanduser().resolve(), force=force, dest_override=out.expanduser().resolve() if out else None)
    eng = (engine or "").lower() or detect_engine_from_kit(kit)
    if eng is None:
        _common.die(
            f"could not detect an engine in {kit} (expected one of: {', '.join(engine.artefact for engine in ENGINES.values())})."
        )
    submission = Submission(eng, array, array_throttle, profile, cores, code_source, experiment, dry_run)
    if not (kit / ENGINES[eng].artefact).exists():
        _common.die(f"{kit} has no {ENGINES[eng].artefact} (needed for engine {eng!r}).")
    launcher = ENGINES[eng].launcher
    if resolve_launcher(launcher) is None:
        _common.die(
            f"{launcher!r} was not found next to this interpreter or on PATH — "
            f"{eng} kits are launched with {launcher}. "
            f"Install it in the same environment as tvbo, or run this where "
            f"{launcher} is available" + (" (a Slurm login node)." if eng == "slurm" else ".")
        )
    if experiment:
        experiment_targets(kit, experiment)  # refuses an unknown name before the environment is set up
    # Before submitting, so a containerized kit needs no manual setup step; idempotent and cheap.
    provision_env_layer(kit, dry_run=dry_run)
    execute_emitted(kit, submission)


@app.command("backends", help="List backends and what each performs, supports and batches.")
@_common.fatal()
def backends(
    json: bool = typer.Option(False, "--json"),
) -> None:
    """List the backends the curated tool records declare, each with the tasks it performs, the capabilities it supports and the sweep axes it batches."""
    rows = [
        backend.model_dump(include={"key", "label", "aliases", "performs", "supports", "vectorizes"}, mode="json")
        for backend in Backend.every()
    ]
    if json:
        import json as _json

        typer.echo(_json.dumps(rows, indent=2))
        return
    for r in rows:
        typer.echo(f"{r['key']}  ({r['label']})")
        typer.echo(f"  performs  : {', '.join(r['performs'])}")
        typer.echo(f"  supports  : {', '.join(r['supports'])}")
        typer.echo(f"  vectorizes: {', '.join(r['vectorizes']) or '(none — workflow handles all)'}")
        typer.echo("")
