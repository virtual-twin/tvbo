"""``tvbo workflow`` — emit Slurm / Snakemake / Nextflow artefacts from a Study."""

from __future__ import annotations

import datetime as _dt
import functools
import json
import os
import re
import shlex
import subprocess
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Annotated, Any

import typer

from tvbo.run import study as _study_run
from tvbo.run import workflow as _wf
from tvbo.run.backends import list_backends
from tvbo.utils import as_list, coerce_value

from . import _common

app = typer.Typer(name="workflow", no_args_is_help=True)

BackendOpt = Annotated[
    str | None,
    typer.Option(
        "--backend", "-b", help="Execution backend; default: the experiment's declared execution.backend, else tvboptim."
    ),
]
ExperimentOpt = Annotated[str | None, typer.Option("--experiment")]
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


_TEMPLATES = Path(__file__).resolve().parent.parent / "templates" / "workflow"


def _parse_overrides(items: list[str]) -> dict[str, Any]:
    """Parse ``--set slurm.account=foo`` / ``--set container=img`` style strings.

    Accepts both ``key=value`` and the same with a leading ``--`` (for convenience when users pipe things in). Dotted keys are nested, and each value is coerced by :func:`tvbo.utils.coerce_value` (a JSON list or object such as a ``setup`` command list, a bool, an int, a float, else the raw string).
    """
    out: dict[str, Any] = {}
    records: list[dict[str, Any]] = []
    for raw in items:
        k, v = _common.parse_assignment(raw, "--set")
        records.append({"key": k, "value": v, "source": "flag"})
        target = out
        parts = k.split(".")
        for p in parts[:-1]:
            target = target.setdefault(p, {})
        target[parts[-1]] = coerce_value(v)
    return {"merged": out, "records": records}


def _load_spec(spec: str):
    """Load a Study or Experiment *spec* as ``(study_or_none, obj, study_key)``; a spec without a ``key`` is keyed by its file's name (``MyStudy.yaml`` is ``MyStudy``), so its kit lands in ``.tvbo/kits/MyStudy/`` and its rules read ``MyStudy_exp_1``, and a spec that is no file by its kind."""
    kind, obj = _common.resolve_spec(spec)
    if kind not in ("study", "experiment"):
        _common.die(f"`tvbo workflow` requires a Study or Experiment SPEC; got kind={kind!r}.")
    named = Path(_common.followed_document(spec, obj))
    return (obj if kind == "study" else None), obj, getattr(obj, "key", None) or (named.stem if named.is_file() else kind)


def _resolve_study_and_experiment(spec: str, experiment_arg: str | None):
    """Load *spec* and pick the ONE experiment a single-kit engine plans against.

    Returns ``(study_obj_or_none, experiment_obj, study_key)``. A study with several experiments must be narrowed to exactly one with ``--experiment``: the engine never silently picks the first.
    """
    study, obj, study_key = _load_spec(spec)
    if study is None:
        return None, obj, study_key
    with _common.fatal():
        records = _study_run.select_experiments(study, experiment_arg)
    if not records:
        _common.die(f"Study {spec!r} has no experiments.")
    if len(records) > 1:
        ids = ", ".join(sorted(_wf.experiment_key(e) for e in records))
        _common.die(
            f"Study {spec!r} has {len(records)} experiments ({ids}); a single-kit engine will not silently pick the first.\nEmit the WHOLE study as one pipeline with `tvbo workflow snakemake <spec>` or `tvbo workflow nextflow <spec>` (no --experiment), or pass `--experiment <id>` to emit exactly one."
        )
    with _common.fatal():
        return study, _study_run.runtime_experiment(study, records[0]), study_key


def _study_experiments(spec: str, experiment: str | None):
    """Resolve the runtime experiments a study/experiment SPEC fans out over.

    Returns ``(study_or_none, [runtime_experiments], study_key)``. A study yields all its experiments (or the ``--experiment`` id/label subset); a bare experiment SPEC yields a single-item list.
    """
    study, obj, study_key = _load_spec(spec)
    if study is None:
        return None, [obj], study_key
    with _common.fatal():
        return (
            study,
            [_study_run.runtime_experiment(study, r) for r in _study_run.select_experiments(study, experiment)],
            study_key,
        )


def _plan_for(study, exp, parsed: dict, *, spec: str, study_key, backend: str | None, engine: str, selector: str | None):
    """Plan *exp* under the study's workflow block, refined by the experiment's own block and then by the parsed ``--set`` overrides. An experiment an openMINDS graph names comes without its *study*, and is selected by its id from the study document the graph names."""
    from tvbo.utils import deep_merge

    if study is None and getattr(exp, "_study_id", None):
        selector = str(exp.id)

    return _wf.plan(
        study_key=str(study_key),
        experiment=exp,
        backend=backend,
        engine=engine,
        workflow_spec=deep_merge(_wf.merge_workflow_spec(study, exp), parsed["merged"]),
        overrides=parsed["records"],
        source_spec=spec,
        experiment_selector=selector,
        study=study,
    )


def _build_plan(spec: str, *, engine: str, backend: str, experiment: str | None, overrides: list[str]):
    """Return ``(plan, experiment_obj)`` for the one experiment a single-kit engine emits."""
    study, exp, study_key = _resolve_study_and_experiment(spec, experiment)
    spec = _common.followed_document(spec, study or exp)
    parsed = _parse_overrides(overrides)
    return _plan_for(
        study, exp, parsed, spec=spec, study_key=study_key, backend=backend, engine=engine, selector=experiment
    ), exp


def _build_plans(spec: str, *, engine: str, backend: str, experiment: str | None, overrides: list[str]):
    """Return ``(study_or_none, [(plan, experiment_obj), ...])``.

    A study SPEC with no ``--experiment`` plans EVERY experiment (the whole study) — mirroring how the snakemake kit emits one rule per experiment, never silently collapsing to the first. An explicit ``--experiment`` (comma list) subsets; a bare experiment SPEC yields a single plan.
    """
    study, experiments, study_key = _study_experiments(spec, experiment)
    spec = _common.followed_document(spec, study or experiments[0])
    parsed = _parse_overrides(overrides)
    return study, [
        (
            _plan_for(study, exp, parsed, spec=spec, study_key=study_key, backend=backend, engine=engine, selector=experiment),
            exp,
        )
        for exp in experiments
    ]


def _plan_payload(plan) -> dict:
    """The JSON-serialisable view of one resolved plan (shared by ``plan --json``)."""
    return {
        "study": plan.study_key,
        "experiment": plan.experiment_key,
        "backend": plan.backend.name,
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
    typer.echo(f"backend    : {plan.backend.name} ({plan.backend.label})")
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


def _render_template(rel: str, **ctx) -> str:
    from mako.lookup import TemplateLookup

    lookup = TemplateLookup(directories=[str(_TEMPLATES)], strict_undefined=False, imports=["import os"])
    return lookup.get_template(rel).render(now=_dt.datetime.now().isoformat(timespec="seconds"), **ctx)


_ARTEFACT_NAME = {
    "slurm": "run.sbatch",
    "snakemake": "Snakefile",
    "nextflow": "main.nf",
}


def _network_has_matrices(net) -> bool:
    """True when a network carries a real connectome (more than a placeholder node).

    A metadata-only experiment has ``number_of_nodes in (None, 0, 1)`` and no weights; such a network round-trips fine as inline YAML and needs no companion file.
    """
    if net is None:
        return False
    n = getattr(net, "number_of_nodes", None)
    if n and n > 1:
        return True
    try:
        import numpy as _np

        m = net.matrix("weight")
        return m is not None and int(_np.prod(m.shape)) > 1
    except Exception:
        return False


CONNECTOME = "network"
"""The name an experiment's own connectome is frozen under beside its spec: ``<name>.yaml``, its arrays in ``<name>.h5``."""


def _networks_parameters_read(experiment) -> list[tuple[object, Path]]:
    """``(used, sidecar)`` for each parameter of *experiment* that reads a network's quantity through ``used:``, such as its node strengths: the reference, and the file of the network it names (:func:`tvbo.data.dataref.names_a_network`)."""
    from tvbo.data.dataref import names_a_network
    from tvbo.utils import traverse_metadata

    source_dir = experiment._reference_context()["source_dir"]
    found = []

    def read(_name, param, _path):
        path = names_a_network(param.used, source_dir)
        if path is not None:
            found.append((param.used, path))

    traverse_metadata(experiment, callback=read)
    return found


def _freeze_referenced_networks(experiment, spec_dir: Path, restore: list[tuple[object, str, object]]) -> None:
    """Freeze every Network the run reads besides its own connectome into *spec_dir*: one an observation reaches through ``data_source``, and one a parameter reads a quantity of through ``used:`` (:func:`_networks_parameters_read`).

    A kit is self-contained only if EVERY network the run reads travels with it, not just the experiment's own connectome. An EEG/MEG/iEEG observation names its sensor array — and the gain matrix projecting regions onto it — through ``data_source.path``, and a parameter such as a region's node strength names its network by ``iri``; each resolves on the author's machine against the curated database or the study's own ``spec/`` and against neither on a compute node. Each such network is resolved as its readers read it (:func:`tvbo.data.network_io.load_declared_network`, running its ``graph_generator``, so a gain built from inputs the study may not redistribute is baked as numbers rather than as a path into ``sourcedata/``), saved beside the frozen spec under its own name, and the ``path`` or ``iri`` naming it rewritten to the bundled copy. Two networks of one name are refused, since one copy would stand for both, and so is one of the name the experiment's own connectome is frozen under (:data:`CONNECTOME`), which would overwrite it.

    Each reference is rewritten through :func:`_rewrite`, which records it in *restore* — the caller owns that list and undoes it in a ``finally``, so a network that fails to resolve halfway through leaves no half-rewritten spec behind. A ``data_source`` path that does not resolve is fatal (:func:`_common.die`), like an unresolvable dataset file: silently keeping the author's path ships a kit that fails on every node.
    """
    from tvbo.data.network_io import load_declared_network
    from tvbo.data.registry import database_dir
    from tvbo.utils import keyed_items

    source_file = getattr(experiment, "_source_file", None)
    try:
        curated = database_dir("Network")
    except Exception:  # no curated database on this install; the other bases still apply
        curated = None
    bases = [Path(source_file).parent if source_file else None, Path.cwd() / "spec", curated]
    named: list[tuple[object, str, Path]] = []
    for _name, obs in keyed_items(getattr(experiment, "observations", None), "observations"):
        ds = getattr(obs, "data_source", None)
        original = str(getattr(ds, "path", "") or "") if ds is not None else ""
        # Only a YAML reference is a Network; a `.mat`/`.npy` data_source is an array the dataset bundling handles, and rewriting its path here would break that.
        if not original or not original.endswith((".yaml", ".yml")):
            continue
        resolved = Path(original)
        if not resolved.is_absolute():
            for base in bases:
                if base and (Path(base) / original).exists():
                    resolved = Path(base) / original
                    break
        if not resolved.exists():
            _common.die(
                f"observation {getattr(obs, 'name', '?')!r} names data_source {original!r}, which "
                "does not resolve; a kit cannot bake a network it cannot find."
            )
        named.append((ds, "path", resolved))
    named += [(used, "iri", path) for used, path in _networks_parameters_read(experiment)]
    connectome = _network_has_matrices(getattr(experiment, "network", None))
    frozen = {CONNECTOME: "the experiment's own network"} if connectome else {}
    spec_dir.mkdir(parents=True, exist_ok=True)
    for path in dict.fromkeys(p.resolve() for _, _, p in named):
        if path.stem in frozen:
            _common.die(
                f"{frozen[path.stem]} and the network {path} would both be frozen as {path.stem}.yaml beside the spec; rename one of them."
            )
        frozen[path.stem] = f"the network {path}"
        load_declared_network(path).save(spec_dir / f"{path.stem}.yaml", binary_format="h5")
        _common.info(f"wrote spec/{path.stem}.yaml + spec/{path.stem}.h5")
    for holder, slot, path in named:
        _rewrite(restore, holder, slot, f"{path.stem}.yaml")


def _stage_sourced_parameters(experiment, out_dir: Path, written: set[Path]) -> None:
    """Copy the file each parameter of *experiment* reads through a relative ``source`` into the kit's ``constants/``, under its own name, and leave that ``source`` as declared.

    The file is the one the authoring run reads (:func:`tvbo.data.param_io._resolve_path`). In a kit the declared ``source`` resolves against the frozen spec's folder, which does not hold it, so the reader takes the file of that name under ``$TVBO_CONSTANTS_DIR`` or the run directory's ``constants/`` (:func:`tvbo.data.matrix_io.resolve_staged_path`), as a frozen script finds the arrays it loads, and a kit rule runs from the kit root. Two different files under one name are refused (:func:`_copy_into_bundle`, with *written* the emission's record of the files it has placed). An absolute ``source`` is staged with the arrays a frozen script loads (:func:`_bundle_script_artifacts`), and one that names no file is left to the run.
    """
    from tvbo.data.param_io import _resolve_path
    from tvbo.utils import traverse_metadata

    source_dir = experiment._reference_context()["source_dir"]

    def stage(_name, param, _path):
        source = str(param.source or "")
        file = _resolve_path(source, source_dir) if source and not Path(source).is_absolute() else None
        if file is not None and file.is_file():
            _copy_into_bundle(file, out_dir / "constants" / file.name, written)

    traverse_metadata(experiment, callback=stage)


def _freeze_spec_yaml(
    experiment,
    spec_dir: Path,
    *,
    workflow_spec: dict | None = None,
    dataset_bids_root: str | None = None,
    subject_details: bool = False,
) -> str:
    """Render the experiment as a self-contained YAML spec next to *spec_dir*.

    When the experiment has a connectome, its matrices are saved as an HDF5 companion (``network.h5``, :data:`CONNECTOME`) with a YAML sidecar (``network.yaml``) and the rendered spec references them through ``network.data_file`` while preserving any inline coupling / transforms / parameters. Without a connectome the plain metadata render already round-trips. The networks its observations and parameters read are saved beside it too (:func:`_freeze_referenced_networks`). Every slot the freeze rewrites on *experiment* is recorded where it is rewritten (:func:`_rewrite`) and restored, in reverse order, before this returns.

    The reference is built by :meth:`Network.as_data_file_reference`, which is also what freezes a result's provenance sidecar — one definition of "what a network has to carry to still be itself", since a field missing from only one of the two is a kit that fails on the compute node while the sidecar looks fine.

    *workflow_spec* is the effective merged workflow config (study < experiment < ``--set``). When given, the frozen spec's ``workflow`` block is rewritten to it, so the spec records exactly what ran and re-emits identically without the flags.

    *dataset_bids_root* rewrites the frozen ``dataset.bids_root`` to the kit's bundled tree (a path relative to *spec_dir*, see :func:`_bundle_dataset`) instead of the author's machine-specific path, and the frozen dataset then lists exactly the subjects the experiment fans over, since that tree may also hold other experiments' subjects. An experiment with no dataset of its own, which reads a cohort one of its study's datasets declares, is frozen with one that holds that tree and the cohorts (:func:`_kit_dataset_id`).

    A list the study keeps out of its recipe stays out of the frozen one. Subjects read from ``dataset.subjects_file``, whether or not the kit bundles the dataset's files, and the members of a bundled cohort read from ``members_file`` or admitted by a ``rule`` are written to files beside the frozen spec (:func:`_write_listing`) and the frozen dataset names those files, so the kit carries each list as data and its specification states no identifier the study's does not.

    A kit is copied to other machines, so of its dataset and subjects it carries what its runs compute from and not what the study states about them (:func:`tvbo.data.cohort.undescribed`), unless *subject_details* asks for that too.
    """
    from tvbo.data.cohort import dataset_subjects, find_cohort, lists_from_file, subject_entries, undescribed
    from tvbo.datamodel import Dataset
    from tvbo.utils import keyed_items

    net = getattr(experiment, "network", None)
    has_net = _network_has_matrices(net)

    own_ds = getattr(experiment, "dataset", None)
    ds = own_ds
    if own_ds is None and dataset_bids_root is not None:
        ds = Dataset(dataset_id=_kit_dataset_id(experiment))
    subjects_file = getattr(ds, "subjects_file", None) if ds is not None else None
    rebundle = dataset_bids_root is not None and ds is not None
    # Read while the dataset still names its own root and files, and before anything below needs restoring.
    bundled = experiment.bundled_cohorts() if rebundle and hasattr(experiment, "bundled_cohorts") else []
    fan_out = [str(s) for s in experiment.dataset_subject_ids()] if rebundle else []
    lists = rebundle or subjects_file
    listed = dataset_subjects(ds, experiment._reference_context()["source_dir"]) if lists else {}
    declaring = {str(c.cohort_id): find_cohort(experiment._reference_datasets(), c.cohort_id) for c in bundled}
    in_files = {cohort_id for cohort_id, (_, cohort) in declaring.items() if lists_from_file(cohort)}
    # A dataset that takes in the cohorts of another names no repository, which would then be stated of the other's files.
    elsewhere = any(str(dataset.dataset_id) != str(ds.dataset_id) for dataset, _ in declaring.values())
    restore: list[tuple[object, str, object]] = []
    written: dict = {}
    subjects = listed
    try:
        if rebundle:
            if own_ds is None:
                _rewrite(restore, experiment, "dataset", ds)
            _rewrite(restore, ds, "bids_root", dataset_bids_root)
            subjects = _fan_out_subjects(listed, fan_out)
            for cohort in bundled:
                if str(cohort.cohort_id) in in_files:
                    cohort.members_file = _write_listing(
                        spec_dir, "cohort", cohort.cohort_id, [str(m) for m in cohort.members], written
                    )
                    cohort.members = []
            if bundled:
                ids = {str(c.cohort_id) for c in bundled}
                kept = [c for _, c in keyed_items(ds.cohorts, "cohorts") if str(c.cohort_id) not in ids]
                _rewrite(restore, ds, "cohorts", {str(c.cohort_id): c for c in kept + bundled})
        if lists:
            _rewrite(restore, ds, "subjects", subjects)
        if elsewhere:
            _rewrite(restore, ds, "repository", None)
        if ds is not None and not subject_details:
            ds = undescribed(ds)
            _rewrite(restore, experiment, "dataset", ds)
        if subjects_file:
            entries = [{"subject_id": sid, **_to_plain(entry)} for sid, entry in subject_entries(ds.subjects).items()]
            _rewrite(restore, ds, "subjects", {})
            _rewrite(restore, ds, "subjects_file", _write_listing(spec_dir, "dataset", ds.dataset_id, entries, written))
        if workflow_spec:
            effective = _wf.workflow_config_from_spec(workflow_spec)
            if effective is not None:
                _rewrite(restore, experiment, "workflow", effective)
        _freeze_referenced_networks(experiment, spec_dir, restore)
        if not has_net:
            return experiment.render(format="yaml")

        spec_dir.mkdir(parents=True, exist_ok=True)
        # Bake real node labels into the frozen connectome so the kit is self-contained and label reconciliation works on reload (the bids- block that would hydrate them is dropped from the frozen spec).
        if hasattr(experiment, "bake_real_node_labels"):
            experiment.bake_real_node_labels()
        net.save(spec_dir / f"{CONNECTOME}.yaml", binary_format="h5")
        _common.info(f"wrote spec/{CONNECTOME}.yaml + spec/{CONNECTOME}.h5")

        _rewrite(restore, experiment, "network", net.as_data_file_reference(f"{CONNECTOME}.h5"))
        return experiment.to_yaml()
    finally:
        for obj, slot, original in reversed(restore):
            setattr(obj, slot, original)


def _undescribed_sidecar(sidecar: Path, folder: Path) -> Path:
    """The *sidecar* of an experiment's result as a kit carries it: itself, or, where the dataset of the experiment it records says more of its subjects than a run computes from (:func:`tvbo.data.cohort.undescribed`), a copy in *folder* without that and without the digest of the experiment, which may cover it."""
    import yaml

    from tvbo.data.cohort import undescribed
    from tvbo.datamodel import Dataset
    from tvbo.utils import to_dict
    from tvbo.utils.yaml_loader import read_recorded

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


def _rewrite(restore: list[tuple[object, str, object]], obj, slot: str, value) -> None:
    """Set *slot* of *obj* to *value* for a freeze, appending what it held to *restore*, which the freeze sets back in reverse order when it ends."""
    restore.append((obj, slot, getattr(obj, slot, None)))
    setattr(obj, slot, value)


def _kit_dataset_id(experiment) -> str:
    """The identifier a kit files *experiment*'s bundle under, ``data/<id>/``: its own dataset's, else that of the dataset declaring the first cohort it reads, since an experiment may read a cohort of its study's datasets and have none of its own."""
    from tvbo.data.cohort import find_cohort

    own = getattr(getattr(experiment, "dataset", None), "dataset_id", None)
    cohorts = [] if own else getattr(experiment, "referenced_cohorts", list)()
    if cohorts:
        own = find_cohort(experiment._reference_datasets(), cohorts[0])[0].dataset_id
    return str(own or "dataset")


def _file_safe(name) -> str:
    """*name* as a file-name component: every character that is not a letter, a digit, ``.``, ``-`` or ``_`` becomes ``_``."""
    return "".join(c if (c.isalnum() or c in ".-_") else "_" for c in str(name))


def _to_plain(entry) -> dict:
    """A subject entry as the mapping a list file states for it, without its identifier; a bare identifier states nothing more."""
    from tvbo.utils import to_dict

    return {} if isinstance(entry, str) else {k: v for k, v in to_dict(entry).items() if k != "subject_id"}


def _write_listing(spec_dir: Path, kind: str, ident, entries: list, written: dict) -> str:
    """Write the list of subjects of the *kind* (``dataset`` or ``cohort``) named *ident* beside the frozen spec in *spec_dir* and return the file's name, which the frozen spec records.

    A dataset's subjects go to ``dataset-<id>_subjects.yaml`` and a cohort's members to ``cohort-<id>_members.txt``, the identifier made file-safe (:func:`_file_safe`): one identifier per line for a list of identifiers, a YAML list for entries that state more. *written* maps each name this kit has written to the record it holds, so two records whose identifiers map to one name are refused rather than one list overwriting the other. The log line gives the count.
    """
    import yaml

    name = f"{kind}-{_file_safe(ident)}_{'subjects.yaml' if kind == 'dataset' else 'members.txt'}"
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
    _common.info(f"wrote {path.name} beside the frozen spec ({len(entries)} subjects)")
    return path.name


def _fan_out_subjects(listed, fan_out: list[str]) -> dict:
    """The dataset's own entries for the subjects in *fan_out*, keyed by subject id in fan-out order; a subject the dataset does not list (one found by discovery) gets a bare ``Subject``."""
    from tvbo.data.cohort import subject_entries
    from tvbo.datamodel import Subject

    entries = subject_entries(listed)
    return {sid: entries.get(sid) or Subject(subject_id=sid) for sid in fan_out}


def _bundle_callable_modules(spec_yaml_text: str, out_dir: Path) -> bool:
    """Copy the recipe's custom callable/builder modules into the kit's ``code/``.

    A recipe references user code by bare module name (``callable: {module: my_analysis}`` / ``builder: {module: my_networks}``). Those modules are importable at emit time (on the author's ``PYTHONPATH``) but are not installed packages, so the frozen spec cannot resolve them on a compute node unless they travel with the kit. Each referenced module that resolves to a **local** ``.py`` file (not under ``site-packages``/``dist-packages`` — installed deps are provisioned via ``requirements.txt``/``environment.yml`` instead) is copied into ``code/``. Returns True if anything was bundled (the sbatch then puts ``code`` on ``PYTHONPATH``).
    """
    import re

    names = set(re.findall(r'module:\s*["\']?([A-Za-z_][\w.]*)', spec_yaml_text))
    bundled = _bundle_modules(names, out_dir)
    if bundled:
        _common.info(f"bundled callable modules → code/: {', '.join(bundled)}")
    return bool(bundled)


def _module_file(name: str) -> str | None:
    """The file *name* is loaded from, found without running the module (:func:`importlib.util.find_spec`), or ``None`` when no module of that name can be found; a module already imported answers from :data:`sys.modules`, which also knows a helper its importer put on ``sys.path`` at run time."""
    import importlib.util
    import sys

    loaded = sys.modules.get(name)
    if loaded is not None:
        return getattr(loaded, "__file__", None)
    try:
        spec = importlib.util.find_spec(name)
    except (ImportError, ValueError):
        return None
    return spec.origin if spec is not None else None


def _installed_module(name: str, f: str) -> bool:
    """Whether module *name*, loaded from file *f*, comes with the environment a kit runs in rather than with its ``code/``: the stdlib, ``tvbo`` itself, or a file under the interpreter's own roots or a ``site-packages``/``dist-packages``, which the kit's requirements provision."""
    import sys

    top = name.split(".")[0]
    if top == "tvbo" or top in sys.stdlib_module_names:
        return True
    rf = Path(f).resolve()
    roots = {Path(p).resolve() for p in (sys.base_prefix, sys.prefix, sys.exec_prefix)}
    return any(rf.is_relative_to(root) for root in roots) or bool({"site-packages", "dist-packages"} & set(rf.parts))


def _local_module(name: str, f: str | None) -> bool:
    """Whether *f*, the file module *name* loads from, is a recipe's own helper the kit has to carry: a plain local ``.py`` that is not a package's ``__init__`` and not installed (:func:`_installed_module`)."""
    return bool(f) and f.endswith(".py") and Path(f).name != "__init__.py" and not _installed_module(name, f)


def _bundle_modules(names, out_dir: Path, *, seen: set[str] | None = None) -> list[str]:
    """Copy each LOCAL ``.py`` module in *names* (and its transitive local imports) into the kit's ``code/``; return the bundled filenames.

    A local module (:func:`_local_module`) is a study helper that must travel with the kit. Each is located by :func:`_module_file`, without importing it, so a module whose import fails at emit time (a dependency the emitting environment lacks) is still carried. It is still imported first, since a module may reach a helper of its own through a ``sys.path`` insert it runs on import; a failed import is reported with its error and with the warning that such helpers could not be followed; a name no module answers to is reported too, since the kit's run would fail on it. *seen* threads across calls so a study bundles its experiment callables and its figure ``code_modules`` into one ``code/`` without copying a shared helper twice.
    """
    import importlib

    seen = seen if seen is not None else set()
    bundled: list[str] = []
    code_dir = out_dir / "code"

    def _copy(name: str, f: str) -> None:
        _copy_into_bundle(Path(f), code_dir / Path(f).name)
        bundled.append(Path(f).name)
        seen.add(name)

    for name in sorted(set(names)):
        if name in seen:
            continue
        f = _module_file(name)
        if f is None:
            _common.warn(
                f"the recipe names module {name!r}, which is neither on its code path nor installed, so the kit does not carry it and a run that calls it fails."
            )
            continue
        if not _local_module(name, f):
            continue  # stdlib or installed — comes from the emitted requirements, not bundled
        _copy(name, f)
        try:
            importlib.import_module(name)  # runs the sys.path inserts by which it reaches helpers of its own
            failure = None
        except Exception as exc:
            failure = exc
        for dep_name, dep_f in _local_module_deps(f, seen):
            _copy(dep_name, dep_f)
        if failure is not None:
            _common.warn(
                f"module {name!r} ({f}) is in the kit's code/ but does not import here: {type(failure).__name__}: {failure}. The node needs what it imports, and the helpers it reaches only once imported could not be followed, so the kit may still miss some of them."
            )
    return bundled


def _local_module_deps(src: str, seen: set[str]):
    """Yield (name, file) for the LOCAL, STANDALONE modules the module in *src* transitively imports.

    A callable often imports a local helper of its own (Koller's ``wave_detection_methods``), which no ``module:`` reference names and no requirement installs, so it is followed too. Each imported name is located by :func:`_module_file` and kept when it is a local module (:func:`_local_module`), the shape of a recipe's own helper, so following it makes the emitted kit self-contained without vendoring the helper into the recipe tree.
    """
    import ast

    if not src or not src.endswith(".py"):
        return
    try:
        tree = ast.parse(Path(src).read_text(encoding="utf-8"))
    except Exception:
        return
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            imported.add(node.module.split(".")[0])
    for name in sorted(imported):
        if name in seen:
            continue
        f = _module_file(name)
        if not _local_module(name, f):
            continue
        seen.add(name)
        yield name, f
        yield from _local_module_deps(f, seen)


def _bundle_request(items: list[str]) -> dict[str, str]:
    """The ``--bundle-select`` pairs as the entity overrides the kit's dataset files are picked with (``{}`` for none).

    Each key is a BIDS entity as it appears in the target filename (``atlas``, ``desc``, ``cohort``, ``tpl`` …) or ``suffix``; the pairs pin exactly which per-subject file the kit carries when a subject directory holds several variants.
    """
    pairs = (_common.parse_assignment(raw, "--bundle-select", "KEY=VALUE (e.g. atlas=HCPMMP1)") for raw in items)
    return {k: v.strip() for k, v in pairs}


def _copy_into_bundle(src: Path, dst: Path, written: set[Path] | None = None) -> tuple[int, int, int]:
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
                _common.die(f"this emission already wrote {target}, with content that differs from {source}.")
            n_refreshed += 1
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(source, target)
        written.add(claimed)
        n_files += 1
        n_bytes += target.stat().st_size
    return n_files, n_bytes, n_refreshed


def _refreshed_note(n_refreshed: int) -> str:
    """How an emission reports the stale files it overwrote, empty when it overwrote none."""
    return f", {n_refreshed} of them refreshing a stale file from an earlier emission" if n_refreshed else ""


def _bundle_dataset(
    experiment, kit_dir: Path, spec_dir: Path, select: dict | None = None, written: set[Path] | None = None
) -> str | None:
    """Copy the dataset files *experiment* reads into the kit; return the root its frozen spec records, relative to *spec_dir*.

    *written* is the emission's record of the files it has placed (:func:`_copy_into_bundle`), shared by every experiment frozen into one kit; a call given none is an emission of its own.

    A kit carries its data: each fan-out subject's empirical targets and the file of every cohort member a reference of the experiment reads (:meth:`SimulationExperiment.dataset_bundle_files`, with *select* pinning the variant), so it runs on a host that has never seen the author's data tree. They land in ``<kit>/data/<dataset_id>/sub-<id>/`` (:func:`_kit_dataset_id`), one tree per dataset that every experiment of the kit reading that dataset shares, and the frozen spec's ``dataset.bids_root`` points there. Returns None for an experiment that reads no dataset file.

    A file that cannot be resolved (a missing file, an over-tight ``--bundle-select``) is a hard error: keeping the machine-specific root would ship a kit that fails on every node.
    """
    import os

    try:
        manifest = experiment.dataset_bundle_files(select or {})
    except (FileNotFoundError, LookupError, ValueError) as exc:
        _common.die(f"bundling the dataset of experiment {getattr(experiment, 'id', None)!r}: {exc}")
    if not manifest:
        return None
    dataset_id = _kit_dataset_id(experiment)
    dest_dir = kit_dir / "data" / _file_safe(dataset_id)
    written = set() if written is None else written
    n_files = n_bytes = n_held = n_refreshed = 0
    for subject, files in manifest.items():
        for f in files:
            copied, size, refreshed = _copy_into_bundle(f, dest_dir / f"sub-{subject}" / f.name, written)
            n_files, n_bytes, n_held, n_refreshed = (
                n_files + copied,
                n_bytes + size,
                n_held + (copied == 0),
                n_refreshed + refreshed,
            )
    root = Path(os.path.relpath(dest_dir, spec_dir)).as_posix()
    shared = f", {n_held} already held" if n_held else ""
    _common.info(
        f"bundled dataset {dataset_id}: {len(manifest)} subject(s), {n_files} file(s) copied{_refreshed_note(n_refreshed)}, {n_bytes / 1e6:.1f} MB{shared} "
        f"→ {dest_dir.relative_to(kit_dir)}/ (dataset.bids_root frozen as '{root}')"
    )
    return root


STUDY_SPEC = "spec/study.yaml"
"""Where a study kit freezes the analyses it runs, the spec each analysis rule hands to ``tvbo run --analysis``."""


def _reads_transform(record, *, source_dir=None) -> bool:
    """Whether *record* (a spec as plain data, or a datamodel object) holds a ``used:`` reference naming a ``transform`` anywhere in it, the one kind of binding a figure's ``code_modules`` may have to register before a run resolves it; given the *source_dir* its references resolve against, a ``used:`` naming a network (:func:`tvbo.data.dataref.names_a_network`) counts too, since the network resolves its layers with their own transforms applied, which *record* does not show."""
    from types import SimpleNamespace

    from tvbo.data.dataref import names_a_network

    if hasattr(record, "model_dump"):
        record = record.model_dump(exclude_none=True)
    if isinstance(record, dict):
        used = record.get("used")
        if isinstance(used, dict) and (
            used.get("transform") or (source_dir is not None and names_a_network(SimpleNamespace(**used), source_dir))
        ):
            return True
        return any(_reads_transform(v, source_dir=source_dir) for v in record.values())
    return isinstance(record, list) and any(_reads_transform(v, source_dir=source_dir) for v in record)


def _spec_reads_transform(spec_dir: Path) -> bool:
    """Whether a spec the kit froze into *spec_dir* reads a ``used:`` transform (:func:`_reads_transform`): the experiment's own and the networks frozen beside it, which carry their ``used:`` layers with them; a file that does not read as one YAML document is passed over."""
    import yaml

    def _read(f: Path):
        try:
            return yaml.safe_load(f.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, yaml.YAMLError):
            return None

    return any(_reads_transform(_read(f)) for f in sorted(spec_dir.glob("*.yaml")))


def _kit_imports(names, bundled: list[str]) -> list[str]:
    """The modules of *names* a kit's rules import: each carried into its ``code/`` under its own name (*bundled*, the files :func:`_bundle_modules` copied) or installed (:func:`_installed_module`).

    Any other module is left out with a warning naming it: a local package, which the kit does not carry, and a module inside one, which lands in ``code/`` flat under a name it does not import as. One neither on the code path nor installed is left out too; :func:`_bundle_modules` reports it, and a second time here when it became findable only once an earlier module was imported.
    """
    imports = []
    for name in names:
        f = _module_file(name)
        if f is None:
            continue
        if f"{name}.py" in bundled or _installed_module(name, f):
            imports.append(name)
        else:
            _common.warn(f"module {name!r} is not in the kit's code/ under its own name, so the kit's rules do not import it.")
    return imports


def _kit_analyses(
    study,
    read: set[str],
    exp_plans: list[dict],
    key_of: dict,
    source_dir,
    rule_prefix: str,
    owner: str,
    overrides: dict,
    profile: dict,
    engine: str = "snakemake",
) -> tuple[dict[str, dict], dict[str, dict]]:
    """The rule of each persisted analysis this kit can run, keyed by name in dependency order, and the ``table:`` conversions the kit stages instead of running (:func:`_stage_table_conversions`). An analysis can run when its ``used:`` edges (:func:`~tvbo.data.analysis_io.dependencies`), through every transient analysis it recomputes in its own process (:func:`~tvbo.data.analysis_io.analysis_closure`), read only analyses the kit runs or stages and experiments it runs whole or per subject. One that reads anything else is left out with a warning naming why, as is every analysis that reads it; one that reads an experiment the kit was not asked for is left out without.

    A conversion is no rule: it runs when the kit is built, so a rule that reads it reads its container, and the kit stages each one its rules, its experiments (*read*, the names their :meth:`SimulationExperiment.referenced_analyses` give) or the study's figures (:func:`tvbo.adapters.figure_workflow.analyses_read`) read, and no other, so a table only the report reads needs no file where the kit is built. Each is ``{rule_name, iri, output}`` with ``rule_name`` None, the entry an experiment or a figure reading it binds (:func:`tvbo.run.workflow.rule_output_expr`). A staged table whose axes the result of an experiment or an analysis labels (``TableIndex.labels``, :func:`~tvbo.data.analysis_io.dependencies`) is fatal: the kit computes or stages that result, so the table could be converted only after it, on a node that holds no table, and a conversion now would read the result this machine holds, which its digest does not cover. An analysis whose arguments name a foreign file (:func:`~tvbo.data.analysis_io.foreign_files`) stays out with every rule that reads it, and a warning names them and the conversion to read instead. An analysis that reads anything else (:func:`~tvbo.data.analysis_io.reads_outside_study`, an experiment the kit leaves out, or one whose fanned cells the kit does not gather, :func:`tvbo.run.workflow.gathers`) stays out, and an experiment of the kit that reads it is staged its container as before.

    *key_of* maps each spelling an experiment answers to (:func:`tvbo.run.study.experiment_ids`) to its kit key. Each rule is ``{rule_name, iri, output, experiments, analyses, reads_transform, block, gpu, retries, container, container_binds, container_args, requirements, axes, gathers, cell_output}``: its rule name under *rule_prefix*, as the experiments' are, the IRI its container is recorded under (:func:`tvbo.run.study.analysis_iri` of *owner*, :func:`tvbo.run.study.study_id`), its container's file name, the kit keys of the experiments it waits for, the file names of the analysis containers it reads, staged conversions among them, whether it or a transient analysis it recomputes may read a ``used:`` transform, through a network it names too (:func:`_reads_transform`), its block for the kit's *engine* under its workflow block, the ``--set`` *overrides* and the block the kit's *profile* takes its defaults from (:func:`tvbo.run.workflow.analysis_plan`), whether it runs on a GPU (:func:`tvbo.run.workflow.holds_gpu`), the retries and the image with its binds and flags (:func:`tvbo.run.workflow.container_settings`) that workflow sets, the ``requirements`` it sets, which the kit's one environment then holds (:func:`tvbo.run.workflow.kit_requirements`), the axes of its sweep it fans into one rule per cell, whether a gather rule then lays the cells out into the container (:func:`tvbo.run.workflow.gathers`), and the path under the kit's results its rule writes: the container, or, when it fans any axis, each cell's.
    """
    from tvbo.adapters.figure_workflow import analyses_read
    from tvbo.data.analysis_io import (
        _slot,
        analysis_closure,
        analysis_name,
        container_path,
        dependencies,
        foreign_files,
        is_persisted,
        reads_outside_study,
        schedule,
        study_analyses,
    )

    analyses, targets = study_analyses(study), study.targets
    by_name = {analysis_name(a): a for a in analyses}
    deps_of = {name: dependencies(a, source_dir, targets) for name, a in by_name.items()}
    outside = {name: reads_outside_study(a, targets) for name, a in by_name.items()}
    foreign = {name: foreign_files(a) for name, a in by_name.items()}

    def entry(name: str, rule_name: str | None = None) -> dict:
        return {"rule_name": rule_name, "iri": _study_run.analysis_iri(owner, name), "output": container_path(name).name}

    def held(name: str) -> bool:
        return name in tables or is_persisted(by_name[name])

    conversions = {name: entry(name) for name, a in by_name.items() if _slot(a, "table") is not None}
    tables = conversions.keys()
    readable = {
        ep["key"] for ep in exp_plans if _wf.gathers(ep) or all(a["parameter"] == _wf.SUBJECT_AXIS for a in ep["axes"])
    }
    ungathered = {
        ep["key"]: ", ".join(a["parameter"] for a in ep["axes"] if a["parameter"] != _wf.SUBJECT_AXIS)
        for ep in exp_plans
        if ep["key"] not in readable
    }
    rules: dict[str, dict] = {}
    staged = tables & (read | analyses_read(_study_figures(study), conversions))
    left_out: dict[str, set[str]] = {}  # each analysis the kit cannot run -> why, itself or through what it reads
    for analysis in (a for stage in schedule(analyses, source_dir, targets) for a in stage):
        name = analysis_name(analysis)
        if not is_persisted(analysis) or name in tables:
            continue
        closure = analysis_closure(analyses, [name], exists=held, source_dir=source_dir, targets=targets)
        upstream = {a for n in closure for a in deps_of[n]["analyses"]} - closure
        keys = {key_of.get(e) for n in closure for e in deps_of[n]["experiments"]}
        reasons = {
            *(
                f"analysis {n!r} names {', '.join(foreign[n])} in its arguments, a file only a foreign reader opens. Convert the file in a `table:` analysis and read that instead: `used: {{analysis: <conversion>, output: <variable>}}`."
                for n in closure
                if foreign[n]
            ),
            *(
                f"analysis {n!r} reads a cohort, a query or an `iri` that no experiment or analysis of this study makes, which the kit does not carry. Run the analyses left out from the study itself, with `tvbo run <study> --analysis <name>`."
                for n in closure
                if outside[n]
            ),
            *(
                f"experiment {key} runs {ungathered[key]} as separate jobs, whose results no job gathers into one. Keep the sweep inside the jobs with `distribute: {{vectorize: [{ungathered[key]}]}}` on a backend that can, or, without a subject fan-out, declare the exploration `each_cell: run`."
                for key in keys & ungathered.keys()
            ),
            *(reason for a in upstream for reason in left_out.get(a, ())),
        }
        if reasons:
            left_out[name] = reasons
            continue
        if not keys <= readable or not upstream <= rules.keys() | tables:
            continue
        staged |= upstream & tables
        try:
            spec, block, fanned = _wf.analysis_plan(study, analysis, overrides, profile, engine)
        except ValueError as exc:
            _common.die(str(exc))
        rule = entry(name, f"{rule_prefix}ana_{_rule_key(name)}")
        output = rule["output"]
        axes = [{"name": ax.name, "parameter": ax.parameter, "values": list(ax.values)} for ax in fanned]
        rules[name] = {
            **rule,
            "experiments": sorted(keys),
            "analyses": sorted(container_path(a).name for a in upstream),
            "reads_transform": any(_reads_transform(by_name[n], source_dir=source_dir) for n in closure),
            "block": block,
            "gpu": _wf.holds_gpu(analysis, block),
            "retries": int(spec.get("retries") or 0),
            **_wf.container_settings(spec, block),
            "requirements": _wf.required(study, spec, declared=[]),
            "axes": axes,
            "gathers": bool(axes),
            "cell_output": _wf.analysis_cell_relpath(output, axes) if axes else output,
        }
    for reason in sorted(set().union(*left_out.values())):
        _common.warn(f"the kit leaves out {', '.join(repr(n) for n in sorted(left_out) if reason in left_out[n])}: {reason}")
    for name in sorted(staged):
        results = [
            *(f"experiment {e}" for e in sorted(deps_of[name]["experiments"])),
            *(f"analysis {a!r}" for a in sorted(deps_of[name]["analyses"])),
        ]
        if results:
            _common.die(
                f"analysis {name!r} labels the axes of the table {_slot(_slot(by_name[name], 'table'), 'source')} from the result of {', '.join(results)}, which the kit computes or stages, so it could be converted only after that result, on a node, which would need the table there; converting it now would read whatever result this machine holds. Label its axes from the table itself."
            )
    return rules, {name: conversions[name] for name in staged}


def _freeze_study_analyses(study, study_key, out_dir: Path) -> bool:
    """Freeze the study's analyses, and the targets whose quantities they read, as the author declared them into the kit's :data:`STUDY_SPEC`, under the study's identity (*study_key*, :func:`_load_spec`, and its ``citekey``), and copy the modules they call into its ``code/``; True when any module was copied.

    The frozen study holds every analysis, so a rule finds each transient one it recomputes. It holds no experiment, since an analysis rule reads every experiment container from the results directory; the code its analyses call travels in ``code/``, which each rule puts on ``PYTHONPATH``, so it declares no ``code_source``. The identity is kept so the provenance a rule records names the study the authoring run names. The file a ``table:`` converts stays behind: the kit carries the container its conversion wrote (:func:`_stage_table_conversions`), and no rule opens the ``source`` the frozen declaration names.
    """
    import yaml

    from tvbo.analysis.targets import quantities
    from tvbo.data.analysis_io import analysis_refs, study_analyses
    from tvbo.utils import yaml_loader

    declared = yaml_loader.load_as_dict(str(study._source_file))
    read = {str(ref.quantity) for a in study_analyses(study) for ref in analysis_refs(a) if ref.quantity is not None}
    owners = {str(target.id) for name, (target, _) in quantities(study.targets).items() if name in read}
    targets = [t for t in declared.get("targets") or [] if str(t["id"]) in owners]
    citekey = getattr(study, "citekey", None)
    record = {
        "tvbo_class": "tvbo:SimulationStudy",
        "key": str(study_key),
        **({"citekey": str(citekey)} if citekey else {}),
        "title": str(study.title or study_key),
        "analyses": declared.get("analyses"),
        **({"targets": targets} if targets else {}),
    }
    text = yaml.safe_dump(record, sort_keys=False)
    study_spec = out_dir / STUDY_SPEC
    study_spec.parent.mkdir(parents=True, exist_ok=True)
    study_spec.write_text(text, encoding="utf-8")
    return _bundle_callable_modules(text, out_dir)


def _stage_table_conversions(study, spec: str, names, results_dir: Path, written: set[Path]) -> None:
    """Convert each ``table:`` analysis of *names* on this machine into the kit's *results_dir*, whose rules read its container and sidecar there under the name an analysis writes, so no rule converts it and no node opens its file.

    Each is converted as ``tvbo run <spec> --analysis <name> --results-root <the study's results> -o <results_dir>`` converts it (:func:`tvbo.run.study.run_named_analyses`), a transient one then copied out of this process's own directory. One whose staged sidecar records the digest a conversion would record now (``declaration_digest``, over its declaration and the bytes of its file, :func:`tvbo.data.analysis_io.source_digests`) is kept as it is, so an emission over an unchanged file reruns no rule and a changed file is converted again. A file not on this machine is fatal, as an unresolvable dataset file is; :func:`_kit_analyses` has refused a table whose axes a result labels. *written* is the emission's record of the files it has placed (:func:`_copy_into_bundle`).
    """
    import yaml

    from tvbo.data.analysis_io import (
        _slot,
        analysis_name,
        container_path,
        is_persisted,
        source_digests,
        study_analyses,
        table_path,
        used_cohorts,
    )
    from tvbo.data.dataref import locate_analysis_container, sidecar_path
    from tvbo.data.study_manifest import _analysis_fingerprint

    source_dir = _study_run.spec_base(spec)
    by_name = {analysis_name(a): a for a in study_analyses(study)}
    containers = {name: container_path(name, results_dir) for name in names}
    staged = {name: (container, sidecar_path(container)) for name, container in containers.items()}
    for name in names:
        source = table_path(_slot(by_name[name], "table"), source_dir)
        if not source.is_file():
            _common.die(
                f"analysis {name!r} converts the table {source}, which is not on this machine, so the kit cannot convert it."
            )

    def current(name) -> bool:
        container, sidecar = staged[name]
        if not (container.is_file() and sidecar.is_file()):
            return False
        analysis = by_name[name]
        cohorts = used_cohorts(analysis, getattr(study, "datasets", None), source_dir)
        recorded = (yaml.safe_load(sidecar.read_text(encoding="utf-8")) or {}).get("declaration_digest")
        return recorded == _analysis_fingerprint(
            analysis, cohorts, source_digests(analysis, source_dir, targets=study.targets)
        )

    stale = [name for name in names if not current(name)]
    if stale:
        reads = _study_run.results_root(spec, None)
        with _common.fatal():
            _study_run.run_named_analyses(study, spec, ",".join(stale), results_dir, reads=reads)
        for name in (n for n in stale if not is_persisted(by_name[n])):
            converted = locate_analysis_container(reads, name, transient=True)
            for source, target in zip((converted, sidecar_path(converted)), staged[name], strict=True):
                _copy_into_bundle(source, target, written)
    written.update(f.resolve() for files in staged.values() for f in files)
    _common.info(
        f"staged {len(names)} table conversion(s) into {results_dir}, {len(stale)} converted now and the rest unchanged: {', '.join(names)}"
    )


def _stage_reference_containers(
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

    *written* is the emission's record of the files it has placed (:func:`_copy_into_bundle`), shared by every experiment frozen into one kit; a call given none is an emission of its own. *made* names the analyses the kit runs as rules or stages as the container of a conversion it ran when it was built (:func:`_kit_analyses`), which are not staged here.

    A kit runs its own experiments and holds the analyses *made* names, not the other analyses nor the experiments it leaves out, so a container read from either has no rule to make it on the target host: the analysis containers its references read (:meth:`SimulationExperiment.referenced_analyses`: a cohort aggregate a network transform takes, a parameter sourced from an analysis), and the result of every experiment in *depends_on* that is not in *in_kit* (the group fit a per-subject fit warm-starts from). They travel instead, from the authoring study's results: an analysis container with its sidecar, found as a run finds it (:func:`~tvbo.data.dataref.locate_analysis_container`) and staged under the name an analysis writes, so the kit's run reads it whichever layout the study holds it in; a group run whole, a per-subject cohort as the shards of the subjects this experiment fans over, each result with its companions, its sidecar without what the study states about its subjects (:func:`_undescribed_sidecar`) unless *subject_details* asks for it. A missing one is fatal, as an unresolvable bundle is.
    """
    import tempfile

    from tvbo.data.dataref import (
        AmbiguousContainerError,
        analysis_container_path,
        locate_analysis_container,
        locate_exp_container,
        reference_results_root,
        sidecar_path,
    )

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
        _common.die(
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
            _common.die(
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
            _common.die(
                f"experiment {exp_id!r} reads experiment {source_id}, which this kit does not run: {exc} "
                "Run it before freezing the kit, or freeze both into one kit."
            )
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

        copied = [_copy_into_bundle(carried(src, dst), dst, written) for src, dst in files]
    n_files, n_bytes, n_refreshed = (sum(c[i] for c in copied) for i in range(3))
    staged = [*names, *(f"exp-{s}" for s in sources)]
    _common.info(
        f"staged {', '.join(staged)} into {results_dir}: {n_files} of {len(files)} file(s) copied{_refreshed_note(n_refreshed)}, {n_bytes / 1e6:.1f} MB, the rest already held"
    )
    if placed is not None:
        placed.extend(dst for _, dst in files)
    return staged


def _read_from_the_study(plan) -> None:
    """Point *plan*'s launched runs at the authoring study's results directory for what they read and do not write: an artefact printed to stdout has no kit whose results tree could hold it."""
    plan.reference_root = str(_study_run.results_root(plan.source_spec, None))


def _emit_slurm_kit(
    *, plan, experiment, out_dir: Path, bundle_select: dict | None = None, subject_details: bool = False
) -> Path:
    """Write a self-contained Slurm reproducibility kit under *out_dir*.

    Layout::

        out_dir/
          run.sbatch            # the array job (finalize.sbatch gathers a sweep cut into several tasks)
          scripts/<exp>.<ext>   # frozen backend code, the render of spec/<exp>.yaml
          spec/<exp>.yaml       # frozen YAML snapshot of the experiment
          data/<dataset_id>/    # the dataset files the experiment reads (see _bundle_dataset)
          README.md             # provenance + how-to-run

    The slurm array shards a sweep and lets the backend vectorize each shard (``--shard``); it has NO per-cell ``--pin`` fan-out. An experiment that EXPLICITLY declares ``distribute.workflow`` over model/coupling parameters asked for per-cell fan-out (e.g. a non-jittable host observation computed once per cell) — slurm would silently vectorize it, tracing that host observation inside the vmap (TracerArrayConversionError). Such an experiment is rejected here with a pointer to ``tvbo workflow snakemake``, which fans one ``--pin`` per cell (see :func:`_study_kit`'s fan-out note).
    """
    # Explicit per-cell distribute.workflow fan-out is the study kits' alone (see docstring).
    _explicit_wf = set((plan.workflow_spec.get("distribute") or {}).get("workflow") or [])
    _fanned_params = [
        ax
        for ax in plan.workflow_axes
        if ax.kind == "parameters" and (ax.parameter in _explicit_wf or ax.name in _explicit_wf)
    ]
    if _fanned_params:
        _axes = ", ".join(ax.parameter for ax in _fanned_params)
        _common.die(
            f"Experiment {plan.experiment_key!r} declares distribute.workflow over parameter "
            f"axis(es) [{_axes}]: a per-cell fan-out the slurm emitter cannot serve — it shards + "
            f"vectorizes, so a non-jittable per-cell observation (e.g. a host wave metric) traces "
            f"inside the vmap and crashes. Emit with `tvbo workflow snakemake` or `tvbo workflow nextflow` (one --pin per cell)."
        )

    parameter_networks = _networks_parameters_read(experiment)
    _refuse_network_references(experiment, parameter_networks)

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "scripts").mkdir(exist_ok=True)
    (out_dir / "spec").mkdir(exist_ok=True)
    _write_study_name(out_dir, experiment, plan.source_spec)

    spec_dir = out_dir / "spec"
    spec_path = spec_dir / f"{plan.experiment_key}.yaml"
    # Before the error-swallowing spec freeze, so a bundling failure is a hard error the user sees.
    written: set[Path] = set()
    bundle_root = _bundle_dataset(experiment, out_dir, spec_dir, bundle_select, written)
    spec_relpath = None
    bundled_code = False
    try:
        bundled_code = _freeze_experiment_spec(
            experiment,
            spec_path,
            out_dir,
            workflow_spec=plan.workflow_spec,
            bundle_root=bundle_root,
            written=written,
            subject_details=subject_details,
        )
        spec_relpath = str(spec_path.relative_to(out_dir))
    except typer.Exit:
        raise  # a deliberate abort (an unresolvable data_source network) is fatal, not a skipped snapshot
    except Exception as exc:
        if parameter_networks:
            _common.die(
                f"experiment {plan.experiment_key!r}: its spec did not freeze ({exc}), and a parameter of it reads a network that only the frozen spec carries, so the authoring spec the kit would run in its place fails on every node."
            )
        _common.info(f"(could not snapshot YAML spec: {exc}, so the kit runs the authoring spec and freezes no script)")
    _stage_reference_containers(
        experiment, out_dir / plan.out_dir, plan.depends_on, written=written, subject_details=subject_details
    )

    script_relpath = (
        _freeze_backend_script(
            spec_path, _authoring_results(experiment), out_dir, plan.backend.name, plan.experiment_key, written
        )
        if spec_relpath
        else None
    )

    artefact = out_dir / _ARTEFACT_NAME["slurm"]
    # BIDS result stem (no subject) so the engine can declare the exact output a per-subject `tvbo run` writes (sub-<subject>_<stem>.h5), not a bare result.h5.
    result_stem = _result_stem(experiment)
    text = _render_template(
        "slurm/run.sbatch.mako",
        plan=plan,
        block=plan.engine_block,
        script_relpath=script_relpath,
        spec_relpath=spec_relpath,
        bundled_code=bundled_code,
        result_stem=result_stem,
    )
    artefact.write_text(text, encoding="utf-8")
    _common.info(f"wrote {artefact.relative_to(out_dir)}")

    # A single-task array writes the canonical result directly, so it needs no gather job.
    if plan.n_array_tasks > 1:
        finalize = out_dir / "finalize.sbatch"
        finalize.write_text(
            _render_template(
                "slurm/finalize.sbatch.mako",
                plan=plan,
                block=plan.engine_block,
                bundled_code=bundled_code,
                spec_relpath=spec_relpath,
                result_stem=result_stem,
            ),
            encoding="utf-8",
        )
        _common.info(f"wrote {finalize.relative_to(out_dir)}")

    # A container with declared requirements gets a setup.sh layering them onto the base image, so a study adds `igl` without rebuilding the SIF.
    _write_env_files(out_dir, plan, setup=plan.needs_container_layer)
    _write_readme(
        out_dir,
        engine="slurm",
        plans=[plan],
        script_relpath=script_relpath,
        spec_layout=spec_relpath or f"spec/{plan.experiment_key}.yaml",
    )
    return out_dir


_NEXTFLOW_SLOTS = ("executor", "queue", "options", "env")
"""The engine-block slots the Nextflow emitter writes: two into nextflow.config by name, `options` as process directives, `env` as exports in the task script."""


def _refuse_unrendered_nextflow_slots(block: dict) -> None:
    """Stop a Nextflow kit whose engine block sets a slot the emitter writes nowhere, naming it and the slot that takes its place."""
    unrendered = sorted(k for k, v in (block or {}).items() if k not in _NEXTFLOW_SLOTS and v not in (None, "", [], {}))
    if unrendered:
        _common.die(
            f"workflow.nextflow sets {', '.join(unrendered)}, which the Nextflow emitter writes nowhere, so the tasks would run without it. "
            "State it as a process directive through `options`, e.g. `options: [{name: memory, value: '16 GB'}]`, `{name: time, value: '2h'}`, "
            "`{name: clusterOptions, value: '--account=...'}` or `{name: beforeScript, value: 'module load ...'}`."
        )


def _refuse_network_references(experiment, parameter_networks) -> None:
    """Stop a kit whose experiment reads an array out of a network file a reference names by ``iri``, other than one of *parameter_networks*, the networks its parameters read (:func:`_networks_parameters_read`).

    A kit carries the files of the experiment's dataset, the containers of the analyses and experiments it reads and the networks its parameters read (:func:`_freeze_referenced_networks`); any other network file named by a reference is none of these, so the run would fail on the node looking for it. A curated network (``tvbo:<id>``) is installed with the package on the node and passes.
    """
    import tvbo
    from tvbo.data import dataref

    package = Path(tvbo.__file__).resolve().parent
    source_dir = experiment._reference_context().get("source_dir")
    frozen = {id(used) for used, _ in parameter_networks}
    named = []
    for ref in experiment.declared_references():
        path = dataref.names_a_network(ref, source_dir)
        if path is not None and id(ref) not in frozen and package not in Path(path).resolve().parents:
            named.append(ref)
    if named:
        _common.die(
            f"Experiment {getattr(experiment, 'id', None)!r} reads {getattr(named[0], 'output', None)!r} from the network `{named[0].iri}` through a reference, and a kit does not carry a network file a reference names. "
            "Read it in an analysis and point the experiment at that analysis: its container travels with the kit."
        )


def _result_stem(experiment) -> str:
    """The BIDS result stem (no subject) a local ``ExperimentResult.save`` writes for *experiment*, or ``result`` when it cannot be derived."""
    try:
        return experiment.get_result_stem()
    except Exception:
        return "result"


_UNSET = object()


def _shard_stem(experiment) -> str:
    """The result stem ``tvbo run --shard 0/N`` writes for *experiment*, the pattern every shard's file name follows."""
    held = getattr(experiment, "_active_split", _UNSET)
    experiment._active_split = 0
    try:
        return _result_stem(experiment)
    finally:
        if held is _UNSET:
            del experiment._active_split
        else:
            experiment._active_split = held


def _shard_axes(plan, experiment) -> list[dict]:
    """The one axis a fully vectorised sweep cut into shards fans over (``distribute.chunk``), its values the shards' labels; empty for a sweep that runs as one task, and for an on-device cohort, whose one job writes a result per subject.

    A sweep the shards cannot be counted or gathered for runs as one job, with a notice saying why: one sized at run time, one whose parts would not hold the points of the whole sweep (:func:`_unsplittable`), and one whose result stem names no shard.
    """
    if plan.workflow_axes or plan.n_array_tasks <= 1 or plan.cohort_subjects:
        return []
    reason = (
        "its sweep is sized at run time, so a shard may hold no cell and write no container, which a Snakemake rule cannot declare"
        if any(ax.runtime_sized for ax in plan.vectorize_axes)
        else _unsplittable(experiment)
        or (
            "its result stem names no shard, so the kit cannot say which file each shard writes"
            if "split-" + _wf.shard_label(0) not in _shard_stem(experiment)
            else None
        )
    )
    if reason:
        _common.info(f"experiment {plan.experiment_key}: {reason}; it runs as one job.")
        return []
    return [{"name": "shard", "parameter": _wf.SHARD_AXIS, "values": [_wf.shard_label(i) for i in range(plan.n_array_tasks)]}]


def _unsplittable(experiment) -> str | None:
    """Why the jobs of a partial fan, or the shards, of *experiment*'s sweep would not hold the points a run of the whole sweep writes, or None when they would: each job runs every exploration, a paired exploration keeps sweeping its other axes in full, an adaptive search runs a search of its own in each job, a sequential scan needs every point before the next, and an optimization seeded by the exploration fits each job's share alone."""
    from tvbo.classes.optimization import seed_name
    from tvbo.utils import keyed_items

    explorations = keyed_items(getattr(experiment, "explorations", None), "explorations")
    if len(explorations) > 1:
        return "it has several explorations, and each job would run every one of them"
    if any(str(getattr(e, "mode", None) or "product") != "product" for _, e in explorations):
        return "its exploration pairs its axes (mode: zip), so a job would not hold the points paired with its share"
    if any(str(getattr(e, "strategy", None) or "grid") != "grid" for _, e in explorations):
        return "its exploration is an adaptive search, so each job would run a search of its own"
    if any(str(getattr(e, "sweep_seeding", None) or "") == "from_previous" for _, e in explorations):
        return "its exploration is a sequential scan (sweep_seeding: from_previous), each point starting from the state the one before it settled in, so each job would run the whole scan"
    names = {str(n) for key, e in explorations for n in (key, getattr(e, "name", None)) if n is not None}
    seeded = [
        str(name)
        for name, opt in keyed_items(getattr(experiment, "optimizations", None), "optimizations")
        if seed_name(opt) in names
    ]
    if seeded:
        return f"its optimization {', '.join(seeded)} starts from the exploration, so each job would fit its own share of the sweep"
    return None


def _freeze_experiment_spec(
    experiment,
    spec_path: Path,
    out_dir: Path,
    *,
    workflow_spec: dict,
    bundle_root: str | None,
    written: set[Path],
    subject_details: bool = False,
) -> bool:
    """Freeze *experiment* to *spec_path*, copy the custom modules it names into the kit's ``code/`` and the files its parameters read through a relative ``source`` into its ``constants/``; True when any module was copied.

    Its connectome and every network its observations and parameters read are saved beside *spec_path* (see :func:`_freeze_spec_yaml`), which also records *workflow_spec* as the effective ``workflow`` block and *bundle_root* — the relative root of a dataset already bundled there — as ``dataset.bids_root``. The sourced files are staged by :func:`_stage_sourced_parameters`, with *written* the emission's record of the files it has placed.
    """
    yaml_text = _freeze_spec_yaml(
        experiment,
        spec_path.parent,
        workflow_spec=workflow_spec,
        dataset_bids_root=bundle_root,
        subject_details=subject_details,
    )
    spec_path.write_text(yaml_text, encoding="utf-8")
    _stage_sourced_parameters(experiment, out_dir, written)
    return _bundle_callable_modules(yaml_text, out_dir)


def _write_env_files(out_dir: Path, plan, *, setup: bool) -> None:
    """Write the kit's environment files from *plan*'s ``requirements``, the study's declared ones (:func:`tvbo.run.workflow.declared_requirements`) unless the workflow block replaces them.

    ``requirements.txt`` + ``environment.yml`` whenever requirements are declared, and — when *setup* — a one-time ``setup.sh`` that provisions them into a venv (on the container image when one is declared), which the Slurm ``run.sbatch`` and every Snakemake rule put on ``PYTHONPATH``.
    """
    if plan.pip_specs:
        (out_dir / "requirements.txt").write_text(_render_template("requirements.txt.mako", plan=plan), encoding="utf-8")
        (out_dir / "environment.yml").write_text(_render_template("environment.yml.mako", plan=plan), encoding="utf-8")
        _common.info("wrote requirements.txt + environment.yml")
    if setup:
        path = out_dir / "setup.sh"
        path.write_text(_render_template("setup.sh.mako", plan=plan), encoding="utf-8")
        path.chmod(0o755)
        _common.info("wrote setup.sh (provisions declared requirements into a venv)")


def _setup_image(rules: list[dict], default: str | None) -> str | None:
    """The image ``setup.sh`` builds the kit's one requirements venv in: the one the *rules* that import it run in, or *default*, with a warning, where they run in several, since a venv holds packages compiled for one interpreter."""
    images = {r["container"] for r in rules if r["needs_env_layer"]}
    if len(images) == 1:
        return images.pop()
    if images:
        host = "the surrounding environment"
        _common.warn(
            f"the rules of this kit that need its declared requirements run in different environments ({', '.join(sorted(c or host for c in images))}), but setup.sh builds one venv, on {default or host}, whose compiled packages may not load in the others. Declare one container for all of them, or install the requirements in the images."
        )
    return default


def _kit_container(head, declared: list[tuple[str, dict]], carrier: str):
    """*head* with the image, binds and flags the kit's engine runs its containers with: its own, or without an image those of the first of *declared*, each rule's name and its :func:`tvbo.run.workflow.container_settings`, that names one.

    Binds and flags reach the container through one call for the whole run, *carrier*, so a warning names the rules that declare others.
    """
    contained = {what: own for what, own in declared if own["container"]}
    if contained and not head.container:
        first = next(iter(contained.values()))
        head = replace(head, **{k: first[k] for k in ("container", "container_binds", "container_args")})
    passed = (head.container_binds, head.container_args)
    divergent = [what for what, own in contained.items() if (own["container_binds"], own["container_args"]) != passed]
    if divergent:
        _common.warn(
            f"{', '.join(divergent)} declare container_binds/container_args other than the kit passes; {carrier} per run, so {head.container_exec_flags or 'no flags'} is used for all rules. Declare the binds every rule needs in the study's workflow block, or emit them as their own kit."
        )
    return head


def _write_readme(
    out_dir: Path, *, engine: str, plans, script_relpath: str | None, spec_layout: str, head=None, analyses=()
) -> None:
    """Write the kit's README covering every experiment frozen into it, or, for a study that declares none, the *analyses* it runs under *head*, the study's own plan.

    *plans* holds one plan per frozen experiment, and *spec_layout* is where the emitter actually put the frozen specs — ``spec/<key>.yaml`` for a one-file kit, ``spec/<experiment>/experiment.yaml`` for the per-experiment directories of a study kit (which it uses for a single experiment too, so the layout follows the emitter, not the plan count). Provenance is summed over the whole list, so a study kit reports its real totals rather than whichever experiment happened to be frozen last.
    """
    plans = list(plans)
    text = _render_template(
        "readme.md.mako",
        engine=engine,
        artefact=_ARTEFACT_NAME[engine],
        plans=plans,
        head=head or plans[0],
        study=len(plans) != 1,
        analyses=list(analyses),
        script_relpath=script_relpath,
        spec_layout=spec_layout,
    )
    (out_dir / "README.md").write_text(text, encoding="utf-8")


# Commands


@app.command("plan", help="Show the resolved workflow plan (no artefact emitted).")
def plan_cmd(
    spec: _common.SpecArg,
    backend: BackendOpt = None,
    engine: str = typer.Option("local", "--engine", "-e"),
    experiment: ExperimentOpt = None,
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
    scope = "whole study" if experiment is None else "selected"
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


def _study_figures(study) -> list:
    """The study's ``Figure`` objects as a list, or ``[]`` when it declares none.

    A bare-experiment SPEC (``study is None``) never carries figures, so the figure emission is skipped and existing experiment-rule emission is untouched.
    """
    if study is None:
        return []
    return as_list(getattr(study, "figures", None))


def _figure_base_dir(study, out_dir: Path) -> str:
    """Root the figures' ``used`` containers resolve against.

    Prefers the study's source-file directory, which is the root its layout resolves against at author time; falls back to the kit dir. ``bsplot`` asks the layout for the ``results`` role under that base and reads ``exp-<id>_*_result.h5`` from it.
    """
    src = getattr(study, "_source_file", None)
    return str(Path(src).parent) if src else str(out_dir)


def _bundle_script_artifacts(code: str, out_dir: Path, written: set[Path] | None = None) -> int:
    """Copy every array a frozen backend script loads into the kit's ``constants/`` dir, so ``--rendered`` execution finds it on a node that lacks the author's files. Covers every emitted reader — ``_load_constant`` for a sourced/produced observer operator, ``_load_param`` for a sourced model or coupling parameter, ``_load_covariance`` for a sourced noise covariance and ``read_staged`` for an array bound with ``used:`` — because every baked path is an author-machine path that resolves nowhere else. All of them go through ``matrix_io.resolve_staged_path``, which looks a missing path up by basename under ``$TVBO_CONSTANTS_DIR`` or the run dir's ``constants/``, so two different arrays under one name are refused, within the script and among the files the emission has placed (*written*, :func:`_copy_into_bundle`). Returns the number staged."""
    import re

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
            _common.die(
                f"two artifacts are named {src.name!r} but come from different files:\n"
                f"  - {prior}\n  - {src.resolve()}\n"
                "The kit resolves them by basename, so one would silently stand in for "
                "the other. Rename one, or point both at the same file."
            )
        _copy_into_bundle(src, dest / src.name, written)
        staged[src.name] = src.resolve()
    if missing:
        _common.warn(
            "these artifacts were not found on this machine and are NOT in the kit; the "
            "job will fail on the node unless they exist there:\n  - " + "\n  - ".join(missing)
        )
    return len(staged)


def _binds_a_kit_result(experiment, in_kit) -> bool:
    """Whether an argument of *experiment* is bound to the result of an experiment the kit runs (:meth:`SimulationExperiment.bound_arguments`), whose value exists only once that rule has run, so the code is rendered on the node after it and no script is frozen."""
    source_file = getattr(experiment, "_source_file", None)
    return any(_wf.reference_experiment(argument.used, source_file) in in_kit for _, argument in experiment.bound_arguments())


def _binds_per_subject(experiment) -> list[str]:
    """The sources of the arguments of *experiment* bound to a value of the running subject's own (:meth:`SimulationExperiment.bound_arguments`), as ``cohort '<name>'`` for a cohort reference that follows the run and ``experiment <id>`` for the result of an experiment saved as one shard per subject (:func:`tvbo.data.dataref.saved_per_subject`); empty when there is none. No script frozen before a subject runs holds such a value, so the code is rendered on the node."""
    from tvbo.data.cohort import follows_run
    from tvbo.data.dataref import reference_results_root, saved_per_subject

    source_file = getattr(experiment, "_source_file", None)
    root = reference_results_root(source_dir=Path(source_file).parent if source_file else None)
    sources = []
    for _, argument in experiment.bound_arguments():
        source = _wf.reference_experiment(argument.used, source_file)
        if follows_run(argument.used):
            sources.append(f"cohort {argument.used.cohort!r}")
        elif root is not None and saved_per_subject(root, source):
            sources.append(f"experiment {source}")
    return sources


def _refuse_per_subject_values_without_subjects(experiment) -> None:
    """Raise, naming the experiment and its sources, where *experiment* binds a value saved per subject (:func:`_binds_per_subject`) but runs for no subject of its own (:func:`tvbo.run.workflow.writes_per_subject`), so its rule would find no one value to read on the node."""
    sources = _binds_per_subject(experiment)
    if sources and not _wf.writes_per_subject(experiment):
        raise ValueError(
            f"Experiment {experiment.id} binds an argument to {', '.join(sources)}, which is saved per subject, but runs for no subject of its own, so no rule of the kit has one value to read. Fan the experiment over its dataset's subjects, or bind a value that is not saved per subject."
        )


def _refuse_results_of_another_study(experiment) -> None:
    """Raise, naming them, for the ``used:`` references of *experiment* to another study's results (:func:`tvbo.run.workflow.of_another_study`): a kit stages only its own study's results, so on the node such a reference would find none, or this study's result of the same name."""
    source_file = getattr(experiment, "_source_file", None)
    foreign = [str(ref.iri) for ref in experiment.declared_references() if _wf.of_another_study(ref, source_file)]
    if foreign:
        raise ValueError(
            f"Experiment {experiment.id} reads a result of another study ({', '.join(foreign)}), which a kit does not stage. Copy that result into this study's results and reference it there, or run the experiment outside a kit."
        )


def _authoring_results(experiment):
    """The results directory of the study *experiment* was loaded from (:func:`tvbo.data.dataref.reference_results_root`), which holds what its kit stages; ``None`` for one loaded from no study."""
    from tvbo.data.dataref import reference_results_root

    return reference_results_root(source_dir=experiment._reference_context()["source_dir"])


def _freeze_backend_script(
    spec_path: Path, results_root, out_dir: Path, backend_name: str, key: str, written: set[Path] | None = None
) -> str | None:
    """Freeze the backend script of *spec_path*, a spec the kit froze, under ``out_dir/scripts/<key>.<ext>``, staging every array it loads into ``constants/`` (:func:`_bundle_script_artifacts`, with *written* the emission's record of the files it has placed).

    The rendered tvboptim/jax/… code imports only stable tvbo runtime modules (never codegen), so a kit executes it as-is via ``tvbo run … --rendered`` — no code generation on the node. Returns the kit-relative path, or ``None`` when the render fails, in which case the kit falls back to re-rendering from the frozen spec and a warning names the experiment and the error, since that run is no longer the frozen code the kit was meant to carry. A deliberate abort (:func:`_common.die`), such as two staged arrays under one name, stops the emission.

    The script is the code spec mode renders on the node: the frozen spec, loaded from *spec_path*, rendered through :meth:`SimulationExperiment.render_code` inside :meth:`SimulationExperiment.references_bound`, which binds its references as a run binds them, against *results_root*, the results of the authoring study, which hold what the kit stages. It renders with the kit's ``constants/`` as ``$TVBO_CONSTANTS_DIR``, as a kit rule does, so it reads the files the kit staged there and stages what its bound arguments hold there. So it reads the network and the files the kit carries, never the author's files a network loaded from a BIDS folder names, and, since ``render_code`` configures the experiment first, it is the code ``run()`` executes: a network whose delays all vanish (an infinite conduction speed, or tract lengths of zero) freezes the instantaneous coupling a run integrates, not the delayed coupling its couplings declare. The script is frozen before any subject runs, so an experiment that reads the running subject's own member of a cohort is left unbound (*subject_pending*), and each subject's run binds its own member on the node.
    """
    from unittest import mock

    from tvbo import SimulationExperiment
    from tvbo import export as _export

    try:
        fmt = _export.resolve(backend_name)
        ext = (fmt.extension or ".py").lstrip(".")
        frozen = SimulationExperiment.from_file(str(spec_path))
        constants = str((out_dir / "constants").resolve())
        with (
            mock.patch.dict(os.environ, {"TVBO_CONSTANTS_DIR": constants}),
            frozen.references_bound(results_root, subject_pending=True),
        ):
            code = frozen.render_code(backend_name)
        scripts_dir = out_dir / "scripts"
        scripts_dir.mkdir(parents=True, exist_ok=True)
        path = scripts_dir / f"{key}.{ext}"
        path.write_text(code, encoding="utf-8")
        rel = str(path.relative_to(out_dir))
        _common.info(f"wrote {rel}")
        staged = _bundle_script_artifacts(code, out_dir, written)
        if staged:
            _common.info(f"staged {staged} producer constant(s) → constants/")
        return rel
    except typer.Exit:
        raise
    except Exception as exc:
        _common.warn(f"experiment {key}: its {backend_name!r} script did not render ({exc}), so its kit runs it in spec mode")
        return None


def _frozen_files(out_dir: Path) -> list[Path]:
    """Every file an emission freezes again in the kit at *out_dir*: those under ``spec/`` and ``scripts/`` and the figure declarations."""
    from tvbo.adapters.figure_workflow import FIGURE_SPECS

    return [f for top in ("spec", "scripts", FIGURE_SPECS) for f in (out_dir / top).rglob("*")]


def _file_stamps(paths) -> dict[Path, tuple[str, int]]:
    """Each of *paths* that is a file, with its content digest and modification time in nanoseconds."""
    from tvbo.data.provenance import digest_of

    return {f: (digest_of(f).value, f.stat().st_mtime_ns) for f in paths if f.is_file()}


def _keep_unchanged_times(before: dict[Path, tuple[str, int]]) -> None:
    """Give every file of *before* (:func:`_file_stamps`) that was written again with the same content its earlier modification time back, and one whose content changed the current time, so Snakemake reruns exactly the rules that read a changed file."""
    for f, (digest, _) in _file_stamps(before).items():
        old_digest, old_time = before[f]
        when = old_time if digest == old_digest else time.time_ns()
        os.utime(f, ns=(when, when))


def _rule_key(name) -> str:
    """*name* spelled as the identifier part of a Snakemake rule name: every character that is not an ASCII letter or digit becomes ``_``."""
    return re.sub(r"[^0-9A-Za-z]", "_", str(name))


def _refuse_clashing_rules(exp_plans, kit_analyses: dict, figures) -> None:
    """Stop the emission where two declarations of a study kit would render as one Snakemake rule: a rule name keeps only the letters and digits of what it is named for (:func:`_rule_key`) and a fanned rule's gather appends ``_gather``, so an experiment or analysis ``a-b`` meets ``a_b``, and the gather of ``x`` meets ``x_gather``."""
    owners = [(ep, f"experiment {ep['key']}") for ep in exp_plans]
    owners += [(r, f"analysis {name!r}") for name, r in kit_analyses.items() if r["rule_name"]]
    rules = [(rule["rule_name"], what) for rule, what in owners]
    rules += [(f"{rule['rule_name']}_gather", f"the gather of {what}") for rule, what in owners if _wf.gathers(rule)]
    rules += [(f["rule_name"], f"figure {f['name']!r}") for f in figures]
    seen: dict[str, str] = {}
    for rule, what in rules:
        if rule in seen:
            _common.die(f"{seen[rule]} and {what} would both be the Snakemake rule {rule}; rename one of them.")
        seen[rule] = what


def _refuse_kit_cells(experiment, frozen: Path, key: str, networks: list) -> None:
    """Stop the emission where a whole-run cell of *experiment* would run otherwise from the spec the kit froze at *frozen* than from the study's own (:func:`tvbo.run.cells.refuse_kit_cells`), *networks* the network each cell built when its plan built it (:attr:`tvbo.run.workflow.WorkflowPlan.cell_networks`), naming the experiment by its *key*."""
    from tvbo.classes.experiment import SimulationExperiment
    from tvbo.run.cells import refuse_kit_cells

    try:
        refuse_kit_cells(experiment, SimulationExperiment.from_file(frozen), networks)
    except _study_run.CELL_ERRORS as exc:
        _common.die(f"experiment {key}: {exc}")


@dataclass
class _StudyKit:
    """A study kit resolved for one engine (:func:`_study_kit`), whose engine's own files are still to be written: where it goes and whether it is only printed (*stdout*), its experiments' rules and plans, the analyses it runs and those it holds (*made*, :func:`_kit_analyses`), the study-level *block*, whether it carries a ``code/`` directory, the study's figure code_modules its rules import, its figures and their rule contexts, the plan its environment is written from (*head*), whether its jobs are timed, and the times of its frozen files before it was written (:func:`_keep_unchanged_times`)."""

    study: Any
    out_dir: Path
    stdout: bool
    exp_plans: list[dict]
    plans: list
    kit_analyses: dict[str, dict]
    made: dict[str, dict]
    block: dict
    bundled_code: bool
    code_modules: list[str]
    figures: list
    fig_ctxs: list[dict]
    fig_base: str
    fig_workflow: dict
    fig_records: dict | None
    head: Any
    benchmark: bool
    stamps: dict


def _study_kit(
    engine: str,
    *,
    spec: str,
    backend: str,
    experiment: str | None,
    output: Path | None,
    override: list[str],
    stdout: bool = False,
    bundle_select: dict | None = None,
    code_source: str = "spec",
    subject_details: bool = False,
) -> _StudyKit:
    """The study kit of *spec* for *engine*, every file the engines share written: each experiment fanned (and, per experiment, over every subject / sweep cell) into jobs of its own, and, in kit mode, each analysis it can run (:func:`_kit_analyses`) as a rule of its own from the frozen :data:`STUDY_SPEC`, after the rules whose containers it reads and before the experiments and figures that read it, with the container of each ``table:`` conversion the kit reads staged, converted when the kit is built (:func:`_stage_table_conversions`). In kit mode each experiment is frozen BOTH as a self-contained ``spec/<key>/experiment.yaml`` (re-rendered at run time) AND as ``scripts/<key>.<ext>``, the code that spec renders, pre-rendered (run as-is, no codegen). Each rule picks between them at run time from ``$TVBO_CODE_SOURCE`` (default *code_source*, ``'spec'``), so ONE kit runs either way; with *stdout* nothing is written and the rules run ``tvbo run <source-spec> --experiment <id>``.

    Fan-out note: an experiment that fans a ``parameters`` axis over the workflow (one ``--pin`` per cell, e.g. a per-cell host observation) is emitted spec-mode ONLY, with NO frozen script. A frozen script bakes the model/coupling/network parameters at a single point and hardcodes the whole grid, so the per-cell ``--pin`` can never reach them — pins collapse the exploration on the experiment OBJECT, which only a spec-mode re-render reads. Skipping the (invalid) frozen script also means a run forcing ``--code-source frozen`` still falls back to spec for these rules. Subject / seed / IC fans keep their frozen script: their per-cell value reaches the frozen run at call time (``--subject``, seed / initial-condition kwargs).
    """
    from tvbo.data.analysis_io import _tree_files
    from tvbo.utils import deep_merge

    study, experiments, study_key = _study_experiments(spec, experiment)
    spec = _common.followed_document(spec, study or experiments[0])
    out_dir = output or _kits_root(spec) / str(study_key) / engine
    if not stdout:
        out_dir.mkdir(parents=True, exist_ok=True)
        _write_study_name(out_dir, study or experiments[0], spec)
    stamps = {} if stdout else _file_stamps(_frozen_files(out_dir))
    parsed = _parse_overrides(override)
    # Run modifiers rather than workflow-block fields, so they leave the overrides before any plan or freeze reads them.
    max_iterations = parsed["merged"].pop("max_iterations", None)
    if parsed["merged"].pop("smoke", False) and max_iterations is None:
        max_iterations = 1
    benchmark = bool(parsed["merged"].pop("benchmark", True))

    def _san(s):
        return "".join(c if (c.isalnum() or c in ".-") else "_" for c in str(s))

    # Every spelling an experiment answers to (experiment_ids) -> its sanitized workflow key, so a from_experiment dependency or an analysis's `used:` edge resolves to that experiment's rule and output dir however the recipe names it.
    _key_of = {ref: _san(_wf.experiment_key(_e)) for _e in experiments for ref in _study_run.experiment_ids(_e)}

    exp_plans, block, plans, bundled_code = [], {}, [], False
    written: set[Path] = set()
    study_rule = _rule_key(study_key)
    for exp in experiments:
        key = _san(_wf.experiment_key(exp))
        plan = _plan_for(study, exp, parsed, spec=spec, study_key=study_key, backend=backend, engine=engine, selector=key)
        if engine == "nextflow":
            _refuse_unrendered_nextflow_slots(plan.engine_block)
        # The study-level block, the profile's defaults: the cluster identity (partition/account) is a property of the run, not of one experiment, so take the first experiment that declares one — matching how the Snakefile's global `container:` keys off exp_plans[0]. Per-rule resources come from each plan's own block (see exp_plans below).
        block = block or (plan.engine_block or {})
        plans.append(plan)
        if stdout:
            _read_from_the_study(plan)
        # A fanned `parameters` sweep can't be frozen (see the docstring's fan-out note), nor whole-run cells, each of which renders its own run, nor an argument bound to the result of a rule of this kit or to a value per subject.
        _whole_run = any(ax.whole_run for ax in plan.workflow_axes)
        _fanned_parameter = _whole_run or any(ax.kind == "parameters" for ax in plan.workflow_axes)
        _spec_only = _fanned_parameter or _binds_a_kit_result(exp, _key_of) or _binds_per_subject(exp)
        scripts_relpath, inputs, reads_transform = None, [], False
        if stdout:
            spec_relpath, select = spec, key
        else:
            edir = out_dir / "spec" / key
            edir.mkdir(parents=True, exist_ok=True)  # non-connectome freeze doesn't create it
            bundle_root = _bundle_dataset(exp, out_dir, edir, bundle_select, written)
            # Custom callable/builder modules the recipe references travel with the kit (shared code/ dir), so `tvbo run` resolves them on the node.
            bundled_code = (
                _freeze_experiment_spec(
                    exp,
                    edir / "experiment.yaml",
                    out_dir,
                    workflow_spec=plan.workflow_spec,
                    bundle_root=bundle_root,
                    written=written,
                    subject_details=subject_details,
                )
                or bundled_code
            )
            spec_relpath, select = f"spec/{key}/experiment.yaml", None
            _refuse_results_of_another_study(exp)
            if _whole_run:
                _refuse_kit_cells(exp, edir / "experiment.yaml", key, plan.cell_networks)
            reads_transform = _spec_reads_transform(edir)
            inputs = sorted(str(f.relative_to(out_dir)) for f in _tree_files(edir))
            # Freeze the backend script that spec renders ALONGSIDE it, so the SAME kit runs either way: `--code-source frozen` runs `scripts/<key>.<ext>` with no codegen on the node. A render failure is non-fatal — the spec path still works; the rule falls back to it when the script is absent.
            if not _spec_only:
                scripts_relpath = _freeze_backend_script(
                    edir / "experiment.yaml", _authoring_results(exp), out_dir, plan.backend.name, key, written
                )
                inputs += [scripts_relpath] if scripts_relpath else []
                _common.info(f"froze experiment {key} ({len(plan.workflow_axes)} fan-out axes)")
            elif _fanned_parameter:
                _fanned = "axis(es) of whole-run cells" if _whole_run else "fanned parameter axis(es)"
                _common.info(f"experiment {key}: {len(plan.workflow_axes)} {_fanned} → spec-mode per cell (no frozen script)")
            else:
                _refuse_per_subject_values_without_subjects(exp)
                _common.info(
                    f"experiment {key}: an argument reads the result of a rule of this kit or a value per subject → spec-mode (no frozen script)"
                )
        plan.cell_networks.clear()  # read by the kit's check alone, so the networks of every experiment's cells are not held to the end
        # Study-prefixed so the snakemake plugin's hardcoded `--comment=rule_<name>` still maps a queued job to its study+experiment (the slurm engine tags jobs directly; skip when standalone).
        exp_rule = _rule_key(key)
        exp_plans.append(
            {
                "key": key,
                "rule_name": ("exp_" + exp_rule) if study_rule == exp_rule else (study_rule + "_exp_" + exp_rule),
                "spec_relpath": spec_relpath,
                # The frozen spec files and the frozen script the rule declares as input, so Snakemake reruns it when one is edited; empty in --stdout mode, where no kit is written.
                "inputs": inputs,
                # Pre-rendered backend script (frozen alongside the spec); None in --stdout mode or if the render failed, in which case the rule always uses the spec.
                "scripts_relpath": scripts_relpath,
                # Whether its spec reads a `used:` transform, so its run imports the study's figure code_modules first.
                "reads_transform": reads_transform,
                # Emit-time default code source baked into the rule (overridable at run time via $TVBO_CODE_SOURCE); an experiment with no frozen script is spec-only.
                "code_source": "spec" if _spec_only else code_source,
                # Whether the experiment's code binds an argument when it renders on the node, which needs a tvbo that binds and a place to stage what it binds.
                "binds_arguments": bool(exp.bound_arguments()),
                "select": select,
                # The plan resolves an unset backend to the experiment's execution.backend (else tvboptim) and the rule passes that resolved name, never the raw None; a whole-run cell passes only the backend asked for, so a cell resolves its own once pinned.
                "backend": backend if _whole_run else plan.backend.name,
                # Smoke iteration cap threaded to the rule's `tvbo run --max-iterations` (None => uncapped).
                "max_iterations": max_iterations,
                # Snakemake's native `benchmark:` directive (a near-zero-overhead resource TSV per cell); on unless --no-benchmark / --set benchmark=false.
                "benchmark": benchmark,
                "out_dir": plan.out_dir,
                "reference_root": plan.reference_root,
                "result_stem": _result_stem(exp),
                "container": plan.container,
                # Whether this rule's `tvbo run` must prepend the requirements venv (setup.sh built it — native, or on the image) to PYTHONPATH — see needs_env_layer.
                "needs_env_layer": plan.needs_env_layer,
                "extras_venv": plan.container_extras_venv,
                # Resources are declared per experiment (a per-subject fit and a group analysis need different walltime/memory), so each rule carries its own block rather than sharing one study-wide dict.
                "block": plan.engine_block or {},
                "cell_blocks": plan.cell_blocks,
                # workflow.retries: re-run a failed cell N times, each attempt raising host time/mem (CPU) or shrinking the on-device batch (GPU).
                "retries": int(getattr(plan, "retries", 0) or 0),
                "axes": [{"name": ax.name, "parameter": ax.parameter, "values": list(ax.values)} for ax in plan.workflow_axes]
                or _shard_axes(plan, exp),
                "vectorized": bool(plan.vectorize_axes),
                "whole_run": _whole_run,
                "shard_stem": _shard_stem(exp),
                # on_device cohort: the subjects this single job produces one result each for.
                "cohort_subjects": list(plan.cohort_subjects),
                "cohort_result_files": list(plan.cohort_result_files),
                "depends_on": [_key_of.get(str(d), _san(str(d))) for d in plan.depends_on],
            }
        )
        # A whole-run cell is the experiment pinned at its point, every other exploration intact, as a local run runs it.
        unsplittable = _unsplittable(exp) if _wf.gathers(exp_plans[-1]) and not _whole_run else None
        if unsplittable:
            _common.die(
                f"experiment {key}: the kit fans {', '.join(ax.parameter for ax in plan.workflow_axes)} while the rest of the sweep runs inside each job, but {unsplittable}, so the jobs cannot be gathered into what a run of the whole sweep writes. Vectorise every axis, or split the experiment."
            )

    # What the kit's own files and its analysis rules take their settings from: the first experiment's plan, or the study's own when it declares none.
    head = (
        plans[0]
        if plans
        else _wf.study_plan(
            study,
            study_key=str(study_key),
            workflow_spec=deep_merge(_wf.merge_workflow_spec(study), parsed["merged"]),
            overrides=parsed["records"],
            source_spec=spec,
            engine=engine,
        )
    )
    block = block or head.engine_block

    # An analysis rule writes into OUT_DIR, so it runs only in a written kit whose every experiment reads from there and whose study has a file to freeze its analyses from.
    one_root = all(ep["reference_root"] == head.out_dir for ep in exp_plans)
    if not one_root and getattr(study, "analyses", None) and not stdout:
        _common.warn(
            "the kit leaves out every analysis: its experiments write into different directories, and an analysis rule reads one. Give them one `workflow.out_dir`."
        )
    study_dir = _study_run.spec_base(spec)
    referenced = [list(getattr(exp, "referenced_analyses", list)()) for exp in experiments]
    kit_analyses, conversions = (
        ({}, {})
        if stdout or not one_root or not getattr(study, "_source_file", None)
        else _kit_analyses(
            study,
            set().union(*referenced),
            exp_plans,
            _key_of,
            study_dir,
            rule_prefix=f"{study_rule}_",
            owner=_study_run.study_id(study, spec),
            overrides=parsed["merged"],
            profile=block,
            engine=engine,
        )
    )
    # What the kit holds of the study's analyses: the containers its rules write and those it stages from a conversion.
    made = {**kit_analyses, **conversions}
    for ep, names in zip(exp_plans, referenced, strict=True):
        ep["analyses"] = [made[n]["output"] for n in names if n in made]
    if conversions:
        _stage_table_conversions(study, spec, list(conversions), out_dir / head.out_dir, written)
    if not stdout:
        for ep, exp, plan in zip(exp_plans, experiments, plans, strict=True):
            staged: list[Path] = []
            _stage_reference_containers(
                exp,
                out_dir / plan.out_dir,
                plan.depends_on,
                in_kit=_key_of,
                written=written,
                made=made,
                placed=staged,
                subject_details=subject_details,
            )
            ep["inputs"] = sorted({*ep["inputs"], *(str(f.relative_to(out_dir)) for f in staged)})
    if kit_analyses:
        bundled_code = _freeze_study_analyses(study, study_key, out_dir) or bundled_code
        _common.info(f"froze {STUDY_SPEC}: {len(kit_analyses)} analysis rule(s), {', '.join(kit_analyses)}")

    # Figures are resolved BEFORE the kit renders: their outputs join the default target (so `tvbo workflow submit` renders them right after the grid) and their code_modules bundle into code/ and are passed to each experiment and analysis rule that reads a `used:` transform (so plot.py imports and that transform resolve on a node).
    figs = _study_figures(study)
    fig_base = _figure_base_dir(study, out_dir)

    # Figures inherit the study workflow WITH the `--set` overrides merged in (same effective config the experiment rules get), so a `--set slurm.venv=…`/partition/etc. reaches the render rule too — otherwise the figure runs in the wrong (system) interpreter.
    fig_workflow = deep_merge(_wf._as_plain_dict(getattr(study, "workflow", None)), parsed["merged"])
    fig_ctxs: list[dict] = []
    fig_records = None
    fig_mods = [] if stdout else _study_run.figure_code_modules(figs)
    fig_bundled = _bundle_modules(fig_mods, out_dir) if fig_mods else []
    if fig_bundled:
        bundled_code = True
        _common.info(f"bundled figure modules → code/: {', '.join(fig_bundled)}")
    if figs:
        from tvbo.adapters import figure_workflow

        src = getattr(study, "_source_file", None)
        fig_records = figure_workflow.figure_records(src) if src and not stdout else None
        fig_ctxs = figure_workflow.figure_contexts(
            figs,
            base_dir=fig_base,
            workflow=fig_workflow,
            exp_plans=exp_plans,
            bundled_code=bundled_code,
            records=fig_records,
            kit_analyses=made,
            profile=block,
            engine=engine,
            results_dir=head.out_dir,
        )
        stranded = [c["name"] for c in fig_ctxs if not c["kit_satisfiable"]]
        if stranded:
            left = (
                "the pipeline leaves them out"
                if engine == "nextflow"
                else "are excluded from the default target (run by name where those containers live)"
            )
            _common.info(
                f"{len(stranded)} figure(s) read containers this kit does not produce and {left}: {', '.join(stranded)}"
            )

    if not (exp_plans or kit_analyses or any(c["kit_satisfiable"] for c in fig_ctxs)):
        why = (
            "--stdout writes no kit, which a study's analyses run from. Leave out --stdout."
            if stdout and getattr(study, "analyses", None)
            else "it declares no experiment, and none of its analyses or figures can run in a kit, which holds only what the study itself computes or converts. Run it with `tvbo run`."
        )
        _common.die(f"study {str(study_key)!r} gives a kit nothing to run: {why}")

    # The kit's environment files hold what every rule needs.
    head = replace(
        head,
        requirements=_wf.kit_requirements(plans or [head], [r for a in kit_analyses.values() for r in a["requirements"]]),
    )
    # An analysis rule prepends the kit's requirements venv unless its own block runs it in a venv of its own (needs_env_layer).
    for rule in kit_analyses.values():
        rule["needs_env_layer"] = replace(head, engine_block=rule["block"]).needs_env_layer
        rule["extras_venv"] = head.container_extras_venv
    _refuse_clashing_rules(exp_plans, kit_analyses, fig_ctxs)
    if engine == "nextflow":
        for rule in [*kit_analyses.values(), *fig_ctxs]:
            _refuse_unrendered_nextflow_slots(rule["block"])
    reads_transform = any(r["reads_transform"] for r in [*exp_plans, *kit_analyses.values()])
    return _StudyKit(
        study=study,
        out_dir=out_dir,
        stdout=stdout,
        exp_plans=exp_plans,
        plans=plans,
        kit_analyses=kit_analyses,
        made=made,
        block=block,
        bundled_code=bundled_code,
        code_modules=_kit_imports(fig_mods, fig_bundled) if reads_transform else [],
        figures=figs,
        fig_ctxs=fig_ctxs,
        fig_base=fig_base,
        fig_workflow=fig_workflow,
        fig_records=fig_records,
        head=head,
        benchmark=benchmark,
        stamps=stamps,
    )


def _write_kit_files(kit: _StudyKit, carrier: str):
    """Write the environment files (:func:`_write_env_files`) and the README of *kit*, setup.sh where any rule prepends its venv, and return the plan whose image, binds and flags the one container call every rule shares takes (:func:`_kit_container`), holding a GPU where any run uses one, so that call passes ``--nv``. *carrier* says which call that is."""
    rules = [*kit.exp_plans, *kit.kit_analyses.values()]
    declared = [
        *((f"experiment {p.experiment_key}", vars(p)) for p in kit.plans),
        *((f"analysis {name}", rule) for name, rule in kit.kit_analyses.items()),
        *((f"figure {c['name']}", c) for c in kit.fig_ctxs),
    ]
    head = replace(
        _kit_container(kit.head, declared, carrier),
        gpu=any(p.gpu for p in kit.plans) or any(r["gpu"] for r in kit.kit_analyses.values()),
    )
    _write_env_files(
        kit.out_dir,
        replace(head, container=_setup_image(rules, kit.head.container)),
        setup=any(r["needs_env_layer"] for r in rules),
    )
    _write_readme(
        kit.out_dir,
        engine=head.engine,
        plans=kit.plans,
        script_relpath=None,
        spec_layout="spec/<experiment>/experiment.yaml" if kit.plans else STUDY_SPEC,
        head=head,
        analyses=kit.kit_analyses,
    )
    return head


def _emit_snakemake_study(**options) -> Path | None:
    """Emit the study kit of *options* (:func:`_study_kit`) as one Snakefile, a rule per experiment, gather, analysis and figure, with the SLURM profile that runs it; with ``stdout`` the Snakefile and the figure rules are printed and nothing is written."""
    kit = _study_kit("snakemake", **options)
    out_dir = kit.out_dir
    held = [] if kit.stdout else _wf.carried_files(out_dir)
    carried = [f for f in held if not {"{", "}"} & set(f)]
    if len(carried) < len(held):
        _common.warn(
            f"Snakemake reads a brace in a file name as a wildcard, so no rule runs again when one of these changes; rename them: {', '.join(sorted({*held} - {*carried}))}"
        )
    if carried:
        for ctx in kit.fig_ctxs:
            ctx["inputs"].append({"raw": True, "value": repr(_wf.KIT_FILES)})
    text = _render_template(
        "snakemake/study.smk.mako",
        carried=carried,
        exp_plans=kit.exp_plans,
        kit_analyses=kit.kit_analyses,
        study_spec=STUDY_SPEC,
        results_dir=kit.head.out_dir,
        block=kit.block,
        bundled_code=kit.bundled_code,
        code_modules=kit.code_modules,
        figure_outputs=[c["output"] for c in kit.fig_ctxs if c["kit_satisfiable"]],
    )
    if kit.stdout:
        typer.echo(text)
        if kit.figures:
            from tvbo.adapters import figure_workflow

            typer.echo(
                figure_workflow.emit_figure_rules(
                    kit.figures,
                    base_dir=kit.fig_base,
                    workflow=kit.fig_workflow,
                    include_all=True,
                    exp_plans=kit.exp_plans,
                    bundled_code=kit.bundled_code,
                    records=kit.fig_records,
                    contexts=kit.fig_ctxs,
                )
            )
        return None
    (out_dir / "Snakefile").write_text(text, encoding="utf-8")
    _common.info(f"wrote Snakefile ({len(kit.exp_plans)} experiment rule(s))")
    _write_snakemake_profile(out_dir, kit.block, plan=_write_kit_files(kit, "Snakemake applies one --apptainer-args"))
    if kit.figures:
        from tvbo.adapters import figure_workflow

        # A study is its experiments PLUS the figures that read their results: freeze each figure's declaration and self-contained plot.py + the render rules, then wire them in. The figure outputs are in `rule all` already, so the default target renders them right after the grid — a fanned figure's `input:` is its experiment's gathered container, or every file of a fan-out nothing gathers, so it waits for the whole sweep.
        figure_workflow.write_figure_kit(
            kit.figures,
            base_dir=kit.fig_base,
            out_dir=out_dir,
            workflow=kit.fig_workflow,
            include_all=True,
            exp_plans=kit.exp_plans,
            bundled_code=kit.bundled_code,
            records=kit.fig_records,
            contexts=kit.fig_ctxs,
            kit_analyses=kit.made,
            results_dir=kit.head.out_dir,
        )
        with (out_dir / "Snakefile").open("a", encoding="utf-8") as fh:
            fh.write(f'\n\ninclude: "{figure_workflow.FIGURE_RULES.as_posix()}"\n')
        _common.info(
            f"wrote {figure_workflow.FIGURE_RULES} + {sum(1 for c in kit.fig_ctxs if c['script'])} figure plot script(s) (run: `snakemake all_figures`)"
        )
    _keep_unchanged_times(kit.stamps)
    return out_dir


def _emit_nextflow_study(**options) -> Path | None:
    """Emit the study kit of *options* (:func:`_study_kit`) as one Nextflow pipeline, a process per experiment, gather, analysis and figure whose every input the kit produces (:func:`tvbo.run.nextflow.processes`), and the ``nextflow.config`` beside it; with ``stdout`` the pipeline is printed and nothing is written."""
    from tvbo.run import nextflow

    kit = _study_kit("nextflow", **options)
    out_dir = kit.out_dir
    figures = [c for c in kit.fig_ctxs if c["kit_satisfiable"]]
    if figures and not kit.stdout:
        from tvbo.adapters import figure_workflow

        kept = {c["name"] for c in figures}
        figure_workflow.freeze_figures(
            [f for f, c in zip(kit.figures, kit.fig_ctxs, strict=True) if c["name"] in kept],
            kit.fig_base,
            out_dir,
            figures,
            kit.fig_records,
            kit.exp_plans,
            kit.made,
            kit.head.out_dir,
        )
    try:
        processes = nextflow.processes(
            kit.exp_plans,
            kit.kit_analyses,
            kit.made,
            figures,
            STUDY_SPEC,
            kit.code_modules,
            kit.bundled_code,
            None if kit.stdout else out_dir,
            results_dir=kit.head.out_dir,
        )
    except ValueError as exc:
        _common.die(str(exc))
    heading = [
        f"{label:<11} : {', '.join(names)}"
        for label, names in (
            ("experiments", [ep["key"] for ep in kit.exp_plans]),
            ("analyses", list(kit.kit_analyses)),
            ("figures", [c["name"] for c in figures]),
        )
        if names
    ]
    text = _render_template("nextflow/main.nf.mako", processes=processes, heading=heading)
    if kit.stdout:
        typer.echo(text)
        return None
    (out_dir / "main.nf").write_text(text, encoding="utf-8")
    head = _write_kit_files(kit, "Nextflow passes one singularity.runOptions")
    in_image = any("container" in p["directives"] for p in processes)
    config = _render_template(
        "nextflow/nextflow.config.mako",
        processes=processes,
        container_flags=head.container_exec_flags if in_image else None,
        trace=kit.benchmark,
    )
    (out_dir / "nextflow.config").write_text(config, encoding="utf-8")
    _common.info(f"wrote main.nf + nextflow.config ({len(processes)} process(es))")
    _keep_unchanged_times(kit.stamps)
    return out_dir


def _write_snakemake_profile(out_dir: Path, block: dict, plan=None) -> None:
    """Ship a SLURM profile so the kit runs from a login node with one command.

    Snakemake 8+/9 submits to the scheduler via an executor plugin: the lightweight ``snakemake`` process runs on the login node and dispatches each rule as its own SLURM job (with the per-rule ``resources:`` in the Snakefile). The profile carries the compute-environment settings — ``executor: slurm``, the concurrent-jobs cap, and the cluster-identity default-resources (partition/account) that don't belong in the workflow definition. Run: ``snakemake --profile profile`` from the kit dir.

    The concurrent-jobs cap comes from the workflow block's ``jobs`` (100 when unset), beside the partition and account it belongs with: a site's queue limit is a property of the run, and a 1000-subject fan-out throttled to a baked-in 100 is a silent slowdown with nothing in the recipe to change.
    """
    _container_args = getattr(plan, "container_exec_flags", "") or ""
    text = _render_template(
        "snakemake/profile.yaml.mako",
        jobs=int(block.get("jobs") or 100),
        container=getattr(plan, "container", None),
        container_args=_container_args,
        # YAML 1.2 is a JSON superset, so a JSON string literal is always a valid — and correctly escaped — YAML scalar. container_args is free-form, so it may contain the quote that would otherwise terminate the scalar early.
        container_args_yaml=json.dumps(_container_args),
        partition=block.get("partition"),
        account=block.get("account"),
        retries=1,
    )
    prof = out_dir / "profile"
    prof.mkdir(parents=True, exist_ok=True)
    (prof / "config.yaml").write_text(text, encoding="utf-8")
    _common.info("wrote profile/config.yaml (SLURM executor — `snakemake --profile profile`)")


def _pack_kit(out_dir: Path) -> Path:
    """Archive the kit into ``<out_dir>.tar.gz`` and remove the loose directory.

    The tarball IS the shippable artifact: ``tvbo workflow submit <archive>`` (and any run) re-extracts it, so keeping the uncompressed directory beside it is pure clutter. The archive holds the kit directory at top level, so submit extracts and runs it directly (see :func:`_resolve_kit_dir`). Emit without ``--pack`` when the loose directory is what you want (e.g. to ``sbatch`` it in place).
    """
    import shutil

    out_dir = Path(out_dir)
    archive = shutil.make_archive(str(out_dir), "gztar", root_dir=str(out_dir.parent), base_dir=out_dir.name)
    shutil.rmtree(out_dir)
    _common.info(f"packed {Path(archive).name} (removed loose {out_dir.name}/)")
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
    for spec_file in sorted(spec_dir.glob("*.yaml")):
        try:
            text = spec_file.read_text(encoding="utf-8")
        except OSError:
            continue
        for m in re.finditer(r"^\s*bids_root:\s*(\S.*?)\s*$", text, re.MULTILINE):
            root = m.group(1).strip().strip("'\"")
            if root.startswith("/"):
                seen.add(root)
    for root in sorted(seen):
        _common.warn(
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
    from tvbo.adapters.figure_workflow import FIGURE_RULES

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
    _common.warn(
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

    Each row gives the file, the spelling a kit file used for it, its size and the kit files that name it, so staging what the kit reads at run time without carrying it, such as a surface mesh, a parcellation or a template volume, is one rsync of a named list. A file the kit carries is not listed: one under the kit, one staged in ``constants/`` under its own name, and one beside the kit file that names it. Nor is a foreign file (:func:`tvbo.export.is_foreign`) the kit's frozen study names, which no rule opens: each foreign file an analysis names is a table the kit converted when it was built or does not read (:func:`_stage_table_conversions`), or the file of an analysis it leaves out (:func:`_kit_analyses`). A CSV or TSV any other kit file names, such as a network's delimited matrix or a cohort's members, is read on the node and listed. A result's sidecar is not read for paths at all: it records the run that wrote the result, such as the command that built the kit, and no rule opens a path it names.

    A relative path is read kit-relative first, since the emitted rules name ``results/…`` and ``figures/…`` targets the kit makes itself. One the kit carries beside the file that names it, where a frozen spec resolves it (a network :func:`_freeze_referenced_networks` freezes), is the kit's too, as long as it stays inside the kit. Any other relative path is resolved against the authoring study's directory, *source_dir*, which is what it meant when it was written.
    """
    from tvbo.export import is_foreign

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


def _kits_root(spec: str) -> Path:
    """Where kits packaged from *spec* are written by default.

    The study's own build root (:mod:`tvbo.utils.study_layout`, role ``kits``), so a kit lands beside the study it was packaged from rather than in a ``output/`` directory relative to wherever the CLI happened to run. ``--output`` overrides the location and nothing else.
    """
    from tvbo.utils.study_layout import study_path

    return study_path("kits", root=_study_run.spec_base(spec))


def _write_plan_revision(out_dir: Path, source: Path | None) -> None:
    """Write the revision of *source* into the kit at *out_dir* for its runs to record (:func:`tvbo.data.provenance.plan_revision`), empty where *source* has none, so that a kit inside a repository does not take that repository's."""
    from tvbo.data.provenance import REVISION_FILE

    revision = _study_run.followed_revision(source, _study_run.provenance_root(str(source), None)) if source else None
    (out_dir / REVISION_FILE).write_text(f"{revision or ''}\n", encoding="utf-8")


def _write_study_name(out_dir: Path, owner, spec: str) -> None:
    """Write the name *owner*, the study or experiment at *spec* the kit at *out_dir* was written for, is recorded under into the kit, for its runs to be recorded under it too (:func:`tvbo.run.study.study_id`)."""
    from tvbo.data.provenance import STUDY_FILE

    (out_dir / STUDY_FILE).write_text(f"{_study_run.study_id(owner, spec)}\n", encoding="utf-8")


def _finalize_kit(out_dir: Path, *, pack: bool, source: Path | None = None) -> Path:
    """State the revision of *source*, the document the kit was written from, warn on portability hazards, optionally pack, and return the artifact path.

    Returns the ``<kit>.tar.gz`` when *pack* (the loose dir is removed), else the kit directory — so the caller always gets a path that exists.
    """
    _warn_machine_specific_bids_root(out_dir)
    _warn_unsatisfiable_figure_inputs(out_dir)
    _write_plan_revision(out_dir, source)
    external = _write_external_inputs_manifest(out_dir, source.parent if source is not None else None)
    if external:
        _common.info(
            f"wrote external_inputs.tsv: {external} file(s) this kit names but does not "
            f"carry — stage them at those paths on the target host"
        )
    return _pack_kit(out_dir) if pack else out_dir


def _emit(
    engine: str,
    *,
    spec: str,
    backend: str,
    experiment: str | None,
    output: Path | None,
    override: list[str],
    stdout: bool,
    pack: bool = False,
    bundle_select: dict | None = None,
    code_source: str = "spec",
    subject_details: bool = False,
) -> None:
    if engine in ("snakemake", "nextflow"):
        emit_study = _emit_snakemake_study if engine == "snakemake" else _emit_nextflow_study
        out_dir = emit_study(
            spec=spec,
            backend=backend,
            experiment=experiment,
            output=output,
            override=override,
            stdout=stdout,
            bundle_select=bundle_select,
            code_source=code_source,
            subject_details=subject_details,
        )
        if out_dir is None:
            return None
        return _finalize_kit(out_dir, pack=pack, source=_study_run.spec_file(_common.followed_document(spec)))
    plan, exp = _build_plan(spec, engine=engine, backend=backend, experiment=experiment, overrides=override)
    if stdout:
        _read_from_the_study(plan)
        text = _render_template("slurm/run.sbatch.mako", plan=plan, block=plan.engine_block, script_relpath=None)
        typer.echo(text)
        return None
    if output:
        out_dir = output
    else:
        # A standalone experiment has study_key == experiment_key (same fallback), so collapse the redundant level: <kits>/<experiment>/<engine> not …/x/x/….
        parts = [plan.experiment_key] if plan.study_key == plan.experiment_key else [plan.study_key, plan.experiment_key]
        out_dir = _kits_root(plan.source_spec).joinpath(*parts, engine)
    _emit_slurm_kit(plan=plan, experiment=exp, out_dir=out_dir, bundle_select=bundle_select, subject_details=subject_details)
    return _finalize_kit(out_dir, pack=pack, source=_study_run.spec_file(plan.source_spec))


_LAUNCHER = {"slurm": "sbatch", "snakemake": "snakemake", "nextflow": "nextflow"}


def _resolve_launcher(name: str) -> str | None:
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
    """The ``datalad`` launcher :func:`_resolve_launcher` finds, which ``--datalad`` runs; aborts the CLI when DataLad is not installed."""
    found = _resolve_launcher("datalad")
    if found is None:
        _common.die("--datalad needs the `datalad` command, which is not on PATH; install DataLad or leave out --datalad.")
    return found


def _experiment_targets(kit_dir: Path, experiment: str) -> list:
    """Map a ``--experiment`` selector (``'41,50'``) to a study kit's Snakemake rule targets (``exp_41 exp_50``), so ONE full-study pack runs any subset of its experiments at submit time. Validated against the kit's Snakefile — a typo or an experiment not in the pack fails here, not with an opaque Snakemake ``MissingRuleException`` mid-run."""
    snakefile = kit_dir / _ARTEFACT_NAME["snakemake"]
    if not snakefile.is_file():
        _common.die(f"--experiment needs the kit's {snakefile.name} to validate against, and {kit_dir} has none.")
    # Rules emit as `exp_<key>` (standalone kit) or `<study>_exp_<key>` (study pack); a fanned experiment's rule carries the fan's wildcards, so its `_gather` rule is the target.
    rules = set(re.findall(r"^rule\s+([A-Za-z0-9_]+)\s*:", snakefile.read_text(), re.M))
    rules.discard("all")
    targets, missing = [], []
    for tok in (t.strip() for t in str(experiment).split(",") if t.strip()):
        key = _rule_key(tok)
        match = [r for r in rules if r == "exp_" + key or r.endswith("_exp_" + key)]
        if match:
            gather = match[0] + "_gather"
            targets.append(gather if gather in rules else match[0])
        else:
            missing.append(key)
    if missing:
        _common.die(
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
    # Resolve to an absolute launcher so a venv-installed console script is found even when that venv's bin/ is not on PATH (see :func:`_resolve_launcher`).
    exe = _resolve_launcher(_LAUNCHER.get(engine, "")) or _LAUNCHER.get(engine, "")
    if experiment and engine != "snakemake":
        _common.die(f"--experiment selects experiments from a snakemake study kit; this is a {engine!r} kit.")
    if engine == "slurm":
        cmd = [exe]
        if dry_run:
            cmd.append("--test-only")
        if slurm_array is not None:
            cmd.append(f"--array={slurm_array}")
        cmd.append(artefact.name)
    elif engine == "snakemake":
        has_scheduler = bool(_resolve_launcher("sbatch"))  # checks the venv sibling AND $PATH
        use_profile = profile or ("profile" if (artefact.parent / "profile" / "config.yaml").exists() else None)
        run_local = cores is not None or not has_scheduler
        if run_local and cores is None:
            _common.info("no SLURM scheduler found (no `sbatch`); running locally")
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
    else:
        _common.die(f"unsupported engine {engine!r}; expected {'|'.join(_ARTEFACT_NAME)}")
    # Select the frozen-vs-spec code source for this run by exporting TVBO_CODE_SOURCE into the engine's environment; each rule's shell reads it (default = the kit's emit-time default). Inherited by a local run and by any executor that forwards the environment.
    env = None
    if code_source is not None:
        env = {**os.environ, "TVBO_CODE_SOURCE": code_source}
        _common.info(f"code source: TVBO_CODE_SOURCE={code_source}")
    _common.info("$ " + " ".join(shlex.quote(c) for c in cmd))
    subprocess.run(cmd, check=True, cwd=artefact.parent, env=env)


def _execute_emitted(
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
            _common.die(f"--experiment selects experiments from a snakemake study kit; this is a {engine!r} kit.")
        _submit_slurm_chain(out_dir, slurm_array=slurm_array, code_source=code_source)
    else:
        _execute_engine_artefact(
            engine,
            out_dir / _ARTEFACT_NAME[engine],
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
        _common.info(f"code source: TVBO_CODE_SOURCE={code_source}")
    cmd.append(_ARTEFACT_NAME["slurm"])
    _common.info("$ " + " ".join(shlex.quote(c) for c in cmd))
    res = subprocess.run(cmd, check=True, cwd=out_dir, capture_output=True, text=True, env=env)
    job_id = (res.stdout or "").strip().split(";")[0]
    _common.info(f"submitted array job {job_id}")

    finalize = out_dir / "finalize.sbatch"
    if finalize.exists() and job_id:
        base = job_id.split("_")[0]
        fcmd = ["sbatch", f"--dependency=afterok:{base}", "--export=ALL,TVBO_SHARD_DIR=shards", finalize.name]
        _common.info("$ " + " ".join(shlex.quote(c) for c in fcmd))
        subprocess.run(fcmd, check=True, cwd=out_dir)
        _common.info(f"submitted gather job (afterok:{base}) — one result when the array finishes")


def _detect_engine_from_kit(kit_dir: Path) -> str | None:
    """Infer an already-emitted kit's engine from its artefact file.

    A kit carries exactly one engine artefact (``run.sbatch`` / ``Snakefile`` / ``main.nf``); its presence names the engine to submit with.
    """
    for engine, artefact in _ARTEFACT_NAME.items():
        if (kit_dir / artefact).exists():
            return engine
    return None


@app.command("slurm", help="Emit a self-contained sbatch kit (artefact + scripts + spec).")
def slurm(
    spec: _common.SpecArg,
    backend: BackendOpt = None,
    experiment: ExperimentOpt = None,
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
        help="Emit-time DEFAULT code source baked into each rule or process: 'spec' re-renders backend "
        "code from the frozen spec at run time (back-compat); 'frozen' runs the "
        "pre-rendered scripts/<key> as-is (no codegen — needs only the node's tvbo "
        "runtime). BOTH artefacts are always emitted, so the SAME kit runs either way; "
        "override per run with $TVBO_CODE_SOURCE (see `tvbo workflow submit --code-source`).",
        callback=_validate_code_source,
    ),
]


@app.command("snakemake", help="Emit a self-contained Snakemake kit (Snakefile + scripts + spec).")
def snakemake(
    spec: _common.SpecArg,
    backend: BackendOpt = None,
    experiment: ExperimentOpt = None,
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
def nextflow(
    spec: _common.SpecArg,
    backend: BackendOpt = None,
    experiment: ExperimentOpt = None,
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


def _kit_specs(spec_dir: Path) -> list[Path]:
    """The experiment and study specs in a kit's *spec_dir*, a Slurm kit's ``<key>.yaml`` or a Snakemake kit's ``<key>/experiment.yaml``: those whose top level declares ``dynamics``, ``network`` or ``experiments`` and which are not a frozen network (``tvbo_class: tvbo:Network``, whose per-node ``dynamics`` an experiment's can look like); a subject listing declares none of them. Each is read with tvbo's loader, so a spec that includes a fragment with ``!include`` is read as a run reads it, and a file that loader cannot read is passed over."""
    import yaml

    from tvbo.utils.yaml_loader import declared_class, load_as_dict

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


@app.command("finalize", help="Gather a fanned or sharded run's parts into one keyed result artifact.")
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
    experiment: ExperimentOpt = None,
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
    from tvbo.data.types import part_files, reassemble_experiment_results, write_dataset_description
    from tvbo.run.cells import axis_names

    sidecar = spec
    if sidecar is None:
        specs = _kit_specs(Path("spec"))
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
        _study_run.import_code_modules(code_module)  # after the load, which puts the spec's own code/ on the path
        if len(experiments) != 1:
            raise typer.BadParameter(
                f"{sidecar} holds {len(experiments)} experiments; name the one whose cells these are with --experiment."
            )
        ctx = _study_run.provenance_ctx(str(sidecar), study or experiments[0], output, experiment=experiments[0])
        return experiments[0], ctx

    def _declared():
        return _loaded()[0]

    @functools.cache
    def _gathered() -> tuple[dict[str, tuple], frozenset[str]]:
        from tvbo.run.cells import refuse_run_cell_slots

        refuse_run_cell_slots(_declared())
        return _wf.gathered_axes(_declared())

    def _recipe(out_dir: str) -> str:
        declared = _declared()
        declared._bind_network_references(None if results_root is None else str(results_root))
        declared.configure()  # the resolution a run makes at its execution boundary, which its recipe records
        return declared.freeze_yaml(out_dir, network_stem=f"{stem.rsplit('_', 1)[0]}_network")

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
            whole_run=_gathered()[1] if has_spec else frozenset(),
            names=axis_names(_declared()) if has_spec else None,
        )
        if has_spec:
            written += write_dataset_description(str(output), _declared())
            _study_run.record_gathered(_loaded()[1], _declared(), paths, written[0])
    except (FileNotFoundError, ValueError) as exc:  # the gather's refusals, each naming the part it refuses
        _common.die(str(exc))
    for w in written:
        _common.info(f"wrote {w}")


@app.command("run", help="Emit a workflow kit and execute it with the selected engine.")
def run_workflow(
    engine: Annotated[str, typer.Argument(help="Execution engine: slurm | snakemake | nextflow.")],
    spec: _common.SpecArg,
    backend: BackendOpt = None,
    experiment: ExperimentOpt = None,
    output: OutputOpt = None,
    override: SetOpt = (),
    array: str = typer.Option(
        None,
        "--array",
        help="Slurm array index or range to submit (e.g. '0' for smoke, '0-3' for four tasks). Ignored for non-Slurm engines.",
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
    if engine not in _ARTEFACT_NAME:
        _common.die(f"`tvbo workflow run` expects engine one of: {', '.join(_ARTEFACT_NAME)}")
    # Each id becomes its own kit, job and output subdir, so they run in parallel on the cluster.
    _exp_ids = [e.strip() for e in str(experiment).split(",") if e.strip()] if experiment else []
    if len(_exp_ids) > 1:
        for _eid in _exp_ids:
            _out_i = (output / f"exp{_eid}") if output else _kits_root(_common.followed_document(spec)) / f"exp{_eid}"
            _common.info(f"── experiment {_eid} → {_out_i}")
            run_workflow(engine, spec, backend, _eid, _out_i, override, array, array_throttle, profile, cores, code_source)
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
    # The emitted kit already defaults to code_source; export it too so a non-default choice reaches the job even on an executor that only forwards the environment.
    _execute_emitted(
        engine,
        out_dir,
        slurm_array=_slurm_array(array, array_throttle),
        profile=profile,
        cores=cores,
        code_source=code_source if code_source != "spec" else None,
    )


def _slurm_array(array: str | None, throttle: int | None) -> str | None:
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


def _resolve_kit_dir(kit: Path, force: bool = False, dest_override: Path | None = None) -> Path:
    """Resolve a kit path that may be a directory or a packaged archive.

    A directory is returned as-is. A ``.tar.gz`` / ``.tgz`` / ``.tar`` / ``.zip`` archive is extracted into *dest_override* (default: next to itself) and the kit root inside it (the directory holding the engine artefact) is returned, so a shipped kit runs without a manual unzip. Point *dest_override* at a fresh directory to run a second copy in parallel without touching an in-progress kit's ``results/`` + ``logs/``. An already-extracted kit at the destination is reused rather than re-extracted, so a re-submit never clobbers an in-progress ``results/`` — unless *force*, which re-extracts a freshly re-uploaded archive over the stale kit files (Snakefile/spec/code/profile) while leaving ``results/`` and ``.snakemake/`` (not in the archive) untouched, so the run resumes anew; a file the archive holds unchanged keeps its modification time (:func:`_keep_unchanged_times`), so Snakemake keeps the results made from it.
    """
    if kit.is_dir():
        return kit
    if not kit.is_file():
        _common.die(f"not a kit directory or archive: {kit}")
    name = kit.name.lower()
    is_tar = name.endswith((".tar.gz", ".tgz", ".tar"))
    is_zip = name.endswith(".zip")
    if not (is_tar or is_zip):
        _common.die(f"{kit} is neither a kit directory nor a .tar.gz/.tgz/.tar/.zip archive.")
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
                if d.is_dir() and _detect_engine_from_kit(d):
                    _common.info(f"kit already extracted → {d} (reusing; pass --force to re-extract)")
                    return d
        stamps = _file_stamps(dest / n for n in names)
        # results/ and .snakemake/ are not in the archive, so they survive and the run resumes.
        arc.extractall(dest) if is_zip else _tar_extractall_safe(arc, dest)
        _keep_unchanged_times(stamps)
    for t in tops:
        d = dest / t
        if d.is_dir() and _detect_engine_from_kit(d):
            _common.info(f"extracted kit → {d}")
            return d
    if _detect_engine_from_kit(dest):  # artefact sat at the archive root
        return dest
    _common.die(f"{kit} did not contain an engine artefact ({', '.join(_ARTEFACT_NAME.values())}).")


@app.command("submit", help="Submit an already-emitted kit (directory or .tar.gz/.zip) to its engine.")
def submit_kit(
    kit: Path = typer.Argument(
        ...,
        help="Path to an emitted kit directory OR a .tar.gz/.tgz/.tar/.zip archive of one (holds run.sbatch / Snakefile / main.nf).",
    ),
    engine: str = typer.Option(None, "--engine", "-e", help="Engine to submit with; auto-detected from the kit when omitted."),
    experiment: str = typer.Option(
        None,
        "--experiment",
        help="Snakemake study kit only: run only these experiments from the full pack (e.g. "
        "'41,50' -> the exp_41 and exp_50 rules). Validated against the kit's Snakefile; "
        "omit to run the whole study (the `all` target).",
    ),
    array: str = typer.Option(
        None,
        "--array",
        help="Slurm array index or range to submit (e.g. '0' for a smoke task, '0-3' for four). Ignored for non-Slurm engines.",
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
        "kit be submitted both ways for verification. Forwarded to the job by a local run "
        "and by any executor that exports its environment (Slurm `--export=ALL`).",
        callback=_validate_code_source,
    ),
) -> None:
    """Submit a kit already emitted by ``tvbo workflow slurm|snakemake|nextflow``.

    Runs only the *execute* half of ``tvbo workflow run`` against an existing kit — no recipe, no re-emit. The kit may be a directory or a packaged ``.tar.gz`` / ``.zip`` archive of one; an archive is extracted next to itself first, so a shipped kit runs without a manual unzip. For Slurm this submits ``run.sbatch`` (the array job) and chains ``finalize.sbatch`` with an ``afterok`` dependency, so you get one reassembled result without touching ``sbatch`` yourself. The engine is inferred from the kit's artefact file unless ``--engine`` is given.
    Run it from a login node (Slurm) or wherever the engine's launcher is available.
    """
    kit = _resolve_kit_dir(kit.expanduser().resolve(), force=force, dest_override=out.expanduser().resolve() if out else None)
    eng = (engine or "").lower() or _detect_engine_from_kit(kit)
    if eng is None:
        _common.die(f"could not detect an engine in {kit} (expected one of: {', '.join(_ARTEFACT_NAME.values())}).")
    if eng not in _ARTEFACT_NAME:
        _common.die(f"unknown engine {eng!r}; expected one of: {', '.join(_ARTEFACT_NAME)}")
    if not (kit / _ARTEFACT_NAME[eng]).exists():
        _common.die(f"{kit} has no {_ARTEFACT_NAME[eng]} (needed for engine {eng!r}).")
    launcher = _LAUNCHER[eng]
    if _resolve_launcher(launcher) is None:
        _common.die(
            f"{launcher!r} was not found next to this interpreter or on PATH — "
            f"{eng} kits are launched with {launcher}. "
            f"Install it in the same environment as tvbo, or run this where "
            f"{launcher} is available" + (" (a Slurm login node)." if eng == "slurm" else ".")
        )
    # Before submitting, so a containerized kit needs no manual setup step; idempotent and cheap.
    _provision_env_layer(kit, dry_run=dry_run)
    _execute_emitted(
        eng,
        kit,
        slurm_array=_slurm_array(array, array_throttle),
        dry_run=dry_run,
        profile=profile,
        cores=cores,
        code_source=code_source,
        experiment=experiment,
    )


def _provision_env_layer(kit: Path, *, dry_run: bool) -> None:
    """Run the kit's one-time setup.sh (provisions declared requirements into a venv).

    No-op when the kit declares no layer (no setup.sh). On a dry run it only reports the step. A failure is fatal: without the layer, every task crashes on the first import of a declared dependency, far from here — better to stop at submit with a clear message.
    """
    setup = kit / "setup.sh"
    if not setup.exists():
        return
    if dry_run:
        _common.info(f"[dry-run] would run {setup.name} (provision declared requirements into a venv)")
        return
    _common.info("provisioning the declared-requirements venv (setup.sh)…")
    result = subprocess.run(["bash", setup.name], cwd=str(kit))
    if result.returncode != 0:
        _common.die(
            f"setup.sh failed (exit {result.returncode}). The requirements venv is not in "
            f"place, so every task would crash on its first import — refusing to submit. "
            f"For a containerized kit, check the image and `apptainer`/`singularity` are available here."
        )


@app.command("backends", help="List backends and their ontology-derived capabilities.")
def backends(
    json: bool = typer.Option(False, "--json"),
) -> None:
    """List execution backends and their ontology-derived capabilities (continuous/spiking/jit/etc.)."""
    rows = []
    for spec in list_backends():
        rows.append(
            {
                "name": spec.name,
                "label": spec.label,
                "tasks": sorted(spec.tasks),
                "capabilities": sorted(spec.capabilities),
                "vectorize_axes": sorted(spec.vectorize_axes),
            }
        )
    if json:
        import json as _json

        typer.echo(_json.dumps(rows, indent=2))
        return
    for r in rows:
        typer.echo(f"{r['name']}  ({r['label']})")
        typer.echo(f"  tasks         : {', '.join(r['tasks'])}")
        typer.echo(f"  capabilities  : {', '.join(r['capabilities'])}")
        typer.echo(f"  vectorize_axes: {', '.join(r['vectorize_axes']) or '(none — workflow handles all)'}")
        typer.echo("")
