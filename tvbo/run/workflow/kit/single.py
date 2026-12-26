"""Writes the kit of one experiment for Slurm or Nextflow."""

from __future__ import annotations

import logging
from pathlib import Path

from tvbo.run.study.errors import StudyRunError
from tvbo.run.workflow.kit.files import bundle_dataset, stage_reference_containers
from tvbo.run.workflow.kit.frozen import (
    authoring_results,
    freeze_backend_script,
    freeze_experiment_spec,
    networks_parameters_read,
)
from tvbo.run.workflow.kit.names import ARTEFACT_NAME, TEMPLATE_PATH, result_stem_of
from tvbo.run.workflow.kit.refusals import refuse_network_references, refuse_unrendered_nextflow_slots
from tvbo.run.workflow.kit.written import read_from_the_study, render_template, write_env_files, write_readme, write_study_name

logger = logging.getLogger(__name__)


def engine_file(engine: str, plan, name: str | None = None, **frozen) -> str:
    """The file *engine* starts a kit from, for *plan*, or its companion template *name*. *frozen* is what the kit holds of the experiment; without it, the file runs the authoring study, reading the results that lie there."""
    if not frozen:
        read_from_the_study(plan)
        frozen = {"script_relpath": None}
    return render_template(name or TEMPLATE_PATH[engine], plan=plan, block=plan.engine_block, **frozen)


def _refuse_fanned_parameters(plan) -> None:
    """Refuse a sweep that asks for a job per cell (``distribute.workflow``), which a Slurm array cannot give: it cuts the sweep into shards and each runs vectorised, so an observation computed on the host, once per cell, would be traced inside the vmap."""
    asked = set((plan.workflow_spec.get("distribute") or {}).get("workflow") or [])
    fanned = [ax.parameter for ax in plan.workflow_axes if ax.kind == "parameters" and {ax.parameter, ax.name} & asked]
    if fanned:
        raise StudyRunError(
            f"Experiment {plan.experiment_key!r} declares distribute.workflow over parameter axis(es) [{', '.join(fanned)}]: a per-cell fan-out the slurm emitter cannot serve — it shards + vectorizes, so a non-jittable per-cell observation (e.g. a host wave metric) traces inside the vmap and crashes. Emit with `tvbo workflow snakemake` (one --pin per cell)."
        )


def _freeze(experiment, plan, out_dir: Path, bundle_select, networks) -> dict:
    """Freeze *experiment* into ``spec/<key>.yaml`` with the files and the modules it reads, and the script that spec renders. A spec that cannot be written leaves the kit running the authoring one, which is refused where a parameter reads one of *networks*, held by the frozen spec alone."""
    spec, written = out_dir / "spec" / f"{plan.experiment_key}.yaml", set()
    bundle_root = bundle_dataset(experiment, out_dir, spec.parent, bundle_select, written)
    frozen = {"script_relpath": None, "spec_relpath": None, "bundled_code": False}
    try:
        frozen["bundled_code"] = freeze_experiment_spec(
            experiment, spec, out_dir, workflow_spec=plan.workflow_spec, bundle_root=bundle_root, written=written
        )
        frozen["spec_relpath"] = str(spec.relative_to(out_dir))
    except StudyRunError:
        raise
    except Exception as exc:
        if networks:
            raise StudyRunError(
                f"experiment {plan.experiment_key!r}: its spec did not freeze ({exc}), and a parameter of it reads a network that only the frozen spec carries, so the authoring spec the kit would run in its place fails on every node."
            ) from exc
        logger.info(f"(could not snapshot YAML spec: {exc}, so the kit runs the authoring spec and freezes no script)")
    stage_reference_containers(experiment, out_dir / plan.out_dir, plan.depends_on, written=written)
    if frozen["spec_relpath"]:
        results = authoring_results(experiment)
        frozen["script_relpath"] = freeze_backend_script(spec, results, out_dir, plan.backend.key, plan.experiment_key)
    return frozen


def emit_kit(*, engine: str, plan, experiment, out_dir: Path, bundle_select: dict | None = None) -> Path:
    """Write the kit of *experiment* for *engine* under *out_dir*, complete to be moved and run elsewhere.

    Layout::

        out_dir/
          <artefact>            # run.sbatch (with finalize.sbatch) or main.nf (with nextflow.config)
          scripts/<exp>.<ext>   # the code spec/<exp>.yaml renders
          spec/<exp>.yaml       # the experiment as it was frozen
          data/<dataset_id>/    # the dataset files the experiment reads
          README.md             # where it comes from and how to run it
    """
    if engine == "slurm":
        _refuse_fanned_parameters(plan)
    if engine == "nextflow":
        refuse_unrendered_nextflow_slots(plan.engine_block)
    networks = networks_parameters_read(experiment)
    refuse_network_references(experiment, networks)
    for folder in ("scripts", "spec"):
        (out_dir / folder).mkdir(parents=True, exist_ok=True)
    write_study_name(out_dir, experiment, plan.source_spec)
    frozen = _freeze(experiment, plan, out_dir, bundle_select, networks)
    files = {ARTEFACT_NAME[engine]: None}
    if engine == "nextflow":
        files["nextflow.config"] = "nextflow.config.mako"
    if engine == "slurm" and plan.n_array_tasks > 1:
        files["finalize.sbatch"] = "finalize.sbatch.mako"
    for file, template in files.items():
        text = engine_file(engine, plan, template, **frozen, result_stem=result_stem_of(experiment))
        (out_dir / file).write_text(text, encoding="utf-8")
        logger.info(f"wrote {file}")
    write_env_files(out_dir, plan, setup=plan.needs_container_layer)
    spec_layout = frozen["spec_relpath"] or f"spec/{plan.experiment_key}.yaml"
    script = frozen["script_relpath"]
    write_readme(out_dir, engine=engine, plans=[plan], script_relpath=script, spec_layout=spec_layout)
    return out_dir
