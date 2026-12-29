"""Writes the Slurm kit of one experiment: an array job over the shards of its sweep and the job that gathers them."""

from __future__ import annotations

import logging
from pathlib import Path

from tvbo.run.axes import SUBJECT_AXIS
from tvbo.run.study.errors import StudyRunError
from tvbo.run.workflow.engines import ENGINES
from tvbo.run.workflow.kit.files import bundle_dataset, stage_reference_containers
from tvbo.run.workflow.kit.frozen import (
    authoring_results,
    freeze_backend_script,
    freeze_experiment_spec,
    networks_parameters_read,
)
from tvbo.run.workflow.kit.names import result_stem_of
from tvbo.run.workflow.kit.refusals import refuse_network_references
from tvbo.run.workflow.kit.written import (
    read_from_the_study,
    render_kit_template,
    write_env_files,
    write_readme,
    write_study_name,
)

logger = logging.getLogger(__name__)


NOTHING_FROZEN = {"script_relpath": None, "spec_relpath": None, "bundled_code": False}
"""What a kit holds of an experiment until it is frozen into it: no script, no spec and no modules of its own."""


def slurm_script(plan, name: str = "run.sbatch.mako", **frozen) -> str:
    """The script that starts the array job of *plan*, or the one its companion template *name* gives. *frozen* is what the kit holds of the experiment; without it, the script runs the authoring study, reading the results that lie there."""
    if not frozen:
        read_from_the_study(plan)
        frozen = NOTHING_FROZEN
    return render_kit_template(name, plan=plan, block=plan.engine_block, **frozen)


def _refuse_fanned_axes(plan) -> None:
    """Refuse a sweep that runs one job per cell, which a Slurm array cannot give: it cuts the sweep into shards and each runs vectorised. An axis the backend does not vectorise needs a job per cell, and so does a parameter ``distribute.workflow`` names, for an observation computed on the host once per cell would be traced inside the vmap."""
    asked = set((plan.workflow_spec.get("distribute") or {}).get("workflow") or [])
    fanned = [
        ax.parameter
        for ax in plan.workflow_axes
        if ax.parameter != SUBJECT_AXIS
        and (not plan.backend.can_vectorize(ax.kind) or (ax.kind == "parameters" and {ax.parameter, ax.name} & asked))
    ]
    if fanned:
        raise StudyRunError(
            f"Experiment {plan.experiment_key!r} runs one job per cell of {', '.join(fanned)}, because the {plan.backend.key} backend does not vectorize it or distribute.workflow names it, and a slurm array only shards a sweep the backend vectorizes. Emit with `tvbo workflow snakemake` or `tvbo workflow nextflow` (one --pin per cell)."
        )


def _freeze(experiment, plan, out_dir: Path, bundle_select, networks, subject_details: bool) -> dict:
    """Freeze *experiment* into ``spec/<key>.yaml`` with the files and the modules it reads, and the script that spec renders. A spec that cannot be written leaves the kit running the authoring one, which is refused where a parameter reads one of *networks*, held by the frozen spec alone."""
    spec, written = out_dir / "spec" / f"{plan.experiment_key}.yaml", set()
    bundle_root = bundle_dataset(experiment, out_dir, spec.parent, bundle_select, written)
    frozen = dict(NOTHING_FROZEN)
    try:
        frozen["bundled_code"] = freeze_experiment_spec(
            experiment,
            spec,
            out_dir,
            workflow_spec=plan.workflow_spec,
            bundle_root=bundle_root,
            written=written,
            subject_details=subject_details,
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
    stage_reference_containers(
        experiment, out_dir / plan.out_dir, plan.depends_on, written=written, subject_details=subject_details
    )
    if frozen["spec_relpath"]:
        results = authoring_results(experiment)
        frozen["script_relpath"] = freeze_backend_script(
            spec, results, out_dir, plan.backend.key, plan.experiment_key, written
        )
    return frozen


def write_slurm_kit(plan, experiment, out_dir: Path, bundle_select: dict | None = None, subject_details: bool = False) -> Path:
    """Write the kit of *experiment* for Slurm under *out_dir*, complete to be moved and run elsewhere.

    Layout::

        out_dir/
          run.sbatch            # the array job
          finalize.sbatch       # the gather of a sweep cut into several tasks
          scripts/<exp>.<ext>   # the code spec/<exp>.yaml renders
          spec/<exp>.yaml       # the experiment as it was frozen
          data/<dataset_id>/    # the dataset files the experiment reads
          README.md             # where it comes from and how to run it
    """
    _refuse_fanned_axes(plan)
    networks = networks_parameters_read(experiment)
    refuse_network_references(experiment, networks)
    for folder in ("scripts", "spec"):
        (out_dir / folder).mkdir(parents=True, exist_ok=True)
    write_study_name(out_dir, experiment, plan.source_spec)
    frozen = _freeze(experiment, plan, out_dir, bundle_select, networks, subject_details)
    for file in [ENGINES["slurm"].artefact, *(["finalize.sbatch"] if plan.n_array_tasks > 1 else [])]:
        text = slurm_script(plan, f"{file}.mako", **frozen, result_stem=result_stem_of(experiment))
        (out_dir / file).write_text(text, encoding="utf-8")
        logger.info(f"wrote {file}")
    write_env_files(out_dir, plan, setup=plan.needs_container_layer)
    spec_layout = frozen["spec_relpath"] or f"spec/{plan.experiment_key}.yaml"
    write_readme(out_dir, engine="slurm", plans=[plan], script_relpath=frozen["script_relpath"], spec_layout=spec_layout)
    return out_dir
