"""The names a kit gives its files, its rules and the results they write."""

from __future__ import annotations

import logging
import re
from pathlib import Path

from tvbo.run.workflow.outputs import SHARD_AXIS, shard_label
from tvbo.specify.records import slot_of
from tvbo.specify.sources.study_layout import spec_base

logger = logging.getLogger(__name__)


ARTEFACT_NAME = {
    "slurm": "run.sbatch",
    "snakemake": "Snakefile",
    "nextflow": "main.nf",
}


def kit_dataset_id(experiment) -> str:
    """The identifier a kit files *experiment*'s bundle under, ``data/<id>/``: its own dataset's, else that of the dataset declaring the first cohort it reads, since an experiment may read a cohort of its study's datasets and have none of its own."""
    own = getattr(getattr(experiment, "dataset", None), "dataset_id", None)
    if own:
        return str(own)
    cohorts = getattr(experiment, "referenced_cohorts", list)()
    if cohorts:
        from tvbo.specify.sources.cohort import find_cohort

        return str(slot_of(find_cohort(experiment._reference_datasets(), cohorts[0])[0], "dataset_id") or "dataset")
    return "dataset"


def file_safe(name) -> str:
    """*name* as a file-name component: every character that is not a letter, a digit, ``.``, ``-`` or ``_`` becomes ``_``."""
    return "".join(c if (c.isalnum() or c in ".-_") else "_" for c in str(name))


FIGURE_SPECS = Path("figures") / "specs"
"""Where a kit keeps each figure's frozen declaration, the file its render rule hands to ``tvbo figure render``."""

FIGURE_RULES = Path("rules") / "figures.smk"
"""Where a kit keeps its figure rules, relative to the Snakefile that includes them (Snakemake's standard layout puts included rule files in ``rules/``)."""

STUDY_SPEC = "spec/study.yaml"
"""Where a study kit freezes the analyses it runs, the spec each analysis rule hands to ``tvbo run --analysis``."""


def result_stem_of(experiment) -> str:
    """The BIDS result stem (no subject) a local ``ExperimentResult.save`` writes for *experiment*, or ``result`` when it cannot be derived."""
    try:
        return experiment.get_result_stem()
    except Exception:
        return "result"


_UNSET = object()


def shard_stem(experiment) -> str:
    """The result stem ``tvbo run --shard 0/N`` writes for *experiment*, the pattern every shard's file name follows."""
    held = getattr(experiment, "_active_split", _UNSET)
    experiment._active_split = 0
    try:
        return result_stem_of(experiment)
    finally:
        if held is _UNSET:
            del experiment._active_split
        else:
            experiment._active_split = held


def shard_axes(plan, experiment) -> list[dict]:
    """The one axis a fully vectorised sweep cut into shards fans over (``distribute.chunk``), its values the shards' labels; empty for a sweep that runs as one task, and for an on-device cohort, whose one job writes a result per subject.

    A sweep the shards cannot be counted or gathered for runs as one job, with a notice saying why: one sized at run time, one whose parts would not hold the points of the whole sweep (:func:`unsplittable`), and one whose result stem names no shard.
    """
    if plan.workflow_axes or plan.n_array_tasks <= 1 or plan.cohort_subjects:
        return []
    reason = (
        "its sweep is sized at run time, so a shard may hold no cell and write no container, which a Snakemake rule cannot declare"
        if any(ax.runtime_sized for ax in plan.vectorize_axes)
        else unsplittable(experiment)
        or (
            "its result stem names no shard, so the kit cannot say which file each shard writes"
            if "split-" + shard_label(0) not in shard_stem(experiment)
            else None
        )
    )
    if reason:
        logger.info(f"experiment {plan.experiment_key}: {reason}; it runs as one job.")
        return []
    return [{"name": "shard", "parameter": SHARD_AXIS, "values": [shard_label(i) for i in range(plan.n_array_tasks)]}]


def unsplittable(experiment) -> str | None:
    """Why the jobs of a partial fan, or the shards, of *experiment*'s sweep would not hold the points a run of the whole sweep writes, or None when they would: each job runs every exploration, a paired exploration keeps sweeping its other axes in full, an adaptive search runs a search of its own in each job, a sequential scan needs every point before the next, and an optimization seeded by the exploration fits each job's share alone."""
    from tvbo.specify.elaboration.optimization import seed_name
    from tvbo.specify.records import keyed_items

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


def rule_key(name) -> str:
    """*name* spelled as the identifier part of a Snakemake rule name: every character that is not an ASCII letter or digit becomes ``_``."""
    return re.sub(r"[^0-9A-Za-z]", "_", str(name))


def kits_root(spec: str) -> Path:
    """Where kits packaged from *spec* are written by default.

    The study's own build root (:mod:`tvbo.specify.sources.study_layout`, role ``kits``), so a kit lands beside the study it was packaged from rather than in a ``output/`` directory relative to wherever the CLI happened to run. ``--output`` overrides the location and nothing else.
    """
    from tvbo.specify.sources.study_layout import study_path

    return study_path("kits", root=spec_base(spec))
