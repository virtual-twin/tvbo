"""The files the jobs of a fanned run write and the flags each is started with."""

from __future__ import annotations

from pathlib import Path

from tvbo.run.axes import SUBJECT_AXIS


def _wildcard(name: str) -> str:
    """A Snakemake wildcard placeholder, doubled for the f-string that carries it.

    Every emitted path lands inside an f-string that interpolates ``OUT_DIR``; a single brace would make the f-string evaluate the wildcard name as a Python variable. Doubling leaves the literal ``{name}`` that Snakemake's ``expand()`` / ``output:`` need.
    """
    return "{{" + name + "}}"


def cell_out_relpath(ep: dict, wildcard=_wildcard) -> str:
    """Per-cell output path under ``results/<key>/`` — exactly the file ``tvbo run`` writes.

    A dataset (subject) fan-out writes ``sub-<subject>_<stem>.h5``; an exploration fan writes one nested ``<axis>=<val>/…/<stem>.h5`` per cell; a sharded sweep writes ``shards/<stem with split-<i>>.h5`` per shard, the name ``tvbo run --shard`` gives it; a group run writes ``<stem>.h5``.
    *wildcard* spells an axis's placeholder in the launcher's own syntax. The default is Snakemake's, doubled (see :func:`_wildcard`) so the carrying f-string leaves it intact.
    This is the single source of truth for the fanned-cell path — the Snakefile's cell rule and gather rule and the Nextflow task's output directory resolve to the same pattern.
    """
    axes = ep["axes"]
    stem = ep["result_stem"]
    if len(axes) == 1 and axes[0]["parameter"] == SUBJECT_AXIS:
        return "sub-" + wildcard("subject") + "_" + stem + ".h5"
    if len(axes) == 1 and axes[0]["parameter"] == SHARD_AXIS:
        first = "split-" + shard_label(0)
        if ep["shard_stem"].count(first) != 1:
            raise ValueError(
                f"experiment {ep['key']}: its shard result stem {ep['shard_stem']!r} does not name the shard once as {first!r}, so the kit cannot say which file each shard writes."
            )
        return "shards/" + ep["shard_stem"].replace(first, "split-" + wildcard(axes[0]["name"])) + ".h5"
    if axes:
        return "/".join("{}={}".format(a["name"], wildcard(a["name"])) for a in axes) + "/" + stem + ".h5"
    return stem + ".h5"


def analysis_cell_relpath(output: str, axes: list[dict], wildcard=_wildcard) -> str:
    """The path under the kit's results where one cell of an analysis whose container is *output* writes, its sweep fanned over *axes*: beside the container, under ``<name>_cells/``, the cell's own path as an experiment's (:func:`cell_out_relpath`), each axis spelled by *wildcard*."""
    cells = {"axes": axes, "result_stem": output.removesuffix(".h5")}
    return f"{output.removesuffix('_result.h5')}_cells/{cell_out_relpath(cells, wildcard)}"


SHARD_AXIS = "sweep.shard"
"""The parameter name of the axis a sharded sweep fans over: its values are the shards' labels, not values of a model parameter."""


def shard_label(index: int) -> str:
    """Shard *index* as the ``split-`` entity of its result file spells it, which is also what ``--shard`` reads back as the index."""
    return f"{int(index):04d}"


def gathers(ep: dict) -> bool:
    """Whether the experiment's jobs each write a part of one result, which a gather job then assembles: a sweep fanned over some of its axes or cut into shards, each job sweeping the rest, or the cells of an exploration whose every cell is a whole run (``ep["whole_run"]``). A per-subject fan-out writes one result per subject and gathers nothing, and any other fan over every axis leaves each job its base run alone, which holds none of the exploration's output a run of the whole sweep writes, so its cells stay as they are. An analysis rule states it as ``gathers`` (:func:`tvbo.run.workflow.kit.analyses.kit_analyses`)."""
    if "gathers" in ep:
        return ep["gathers"]
    return (
        bool(ep["axes"])
        and bool(ep.get("vectorized") or ep.get("whole_run"))
        and not cohort_out_relpaths(ep)
        and all(a["parameter"] != SUBJECT_AXIS for a in ep["axes"])
    )


def result_relpath(ep: dict, wildcard=_wildcard) -> str:
    """The path under ``results/<key>/`` a reader of the experiment waits for: the gathered ``<stem>.h5`` of a fanned or sharded sweep (:func:`gathers`), else what its one rule writes (:func:`cell_out_relpath`)."""
    return ep["result_stem"] + ".h5" if gathers(ep) else cell_out_relpath(ep, wildcard)


def cell_run_flag(parameter: str, value: str) -> str:
    """The ``tvbo run`` flag that puts one cell of a fanned axis at *value*: ``--subject`` for the dataset fan-out, ``--shard`` for a shard of a vectorised sweep (*value* is ``<index>/<count>``), ``--pin`` for an exploration axis.

    ``--pin`` sets the axis's parameter and drops it from the sweep, so the cell is a single point, its base run and every declared observation computed there; a plain ``--set`` of a swept parameter would neither resolve nor collapse the sweep.
    """
    if parameter == SUBJECT_AXIS:
        return f"--subject={value}"
    return f"--shard={value}" if parameter == SHARD_AXIS else f"--pin={parameter}={value}"


def cohort_file_names(experiment, subjects: list[str]) -> list[str]:
    """Canonical per-subject result filenames for an on_device cohort, one per subject.

    Built through the same :func:`tvbo.specify.sources.bids.build_result_path` that :meth:`ExperimentResult.save` writes through — the subject is injected as the ``_active_subject`` entity, exactly as the per-subject save does — so the rule's declared outputs cannot drift from the files the cohort job actually produces.
    """
    from tvbo.specify.sources.bids import build_result_path

    saved = getattr(experiment, "_active_subject", None)
    files: list[str] = []
    try:
        for sid in subjects:
            experiment._active_subject = str(sid)
            files.append(build_result_path(experiment, extension=".h5"))
    finally:
        experiment._active_subject = saved
    return files


def cohort_out_relpaths(ep: dict) -> list[str]:
    """Per-subject output relpaths an on_device cohort job writes (one per subject).

    The whole cohort runs as ONE vectorised job that saves one result per subject (the same filenames the fan-out produces), so the rule declares them all as its outputs.
    The filenames are the canonical :func:`cohort_file_names` set computed at plan time. Empty for a non-cohort experiment.
    """
    return list(ep.get("cohort_result_files") or [])


def fan_expand_kwargs(ep: dict) -> str:
    """``axis=EXP_<RULE>_<AXIS>`` kwargs binding an ``expand()`` to the fan's value lists.

    The value lists (``EXP_<RULE>_<AXIS> = [...]``) are emitted at the top of the Snakefile, so any rule in the same Snakefile (including an ``include:``-d figure rule) can reference them to expand a fanned experiment's whole grid of cells.
    """
    return ", ".join("{}={}".format(a["name"], ep["rule_name"].upper() + "_" + a["name"].upper()) for a in ep["axes"])


def rule_output_expr(ep: dict) -> str:
    """A Snakemake input expression naming ALL of *ep*'s output files through its rule, so a reading rule plugs into the experiment's rule instead of restating where it writes.

    A group run, a cohort and an analysis are ``rules.<rule>.output``; a sweep whose jobs are gathered (:func:`gathers`), an analysis's fanned cells included, is its gather rule's output, the one container a reader opens; a per-subject fan-out is the ``expand()`` of that rule's output pattern over its wildcard-value lists, so the reader waits for every subject. A container the kit stages, which no rule makes (``rule_name`` None, a ``table:`` conversion run when the kit was built, :func:`tvbo.run.workflow.kit.analyses.kit_analyses`), is its file under the kit's ``OUT_DIR``. Snakemake resolves ``rules.<rule>`` when the reading rule is parsed, so the experiment's rule must be defined first, as it is for the figure rules ``rules/figures.smk`` adds at the end of the Snakefile.
    """
    if ep.get("rule_name") is None:
        return f'f"{{OUT_DIR}}/{ep["output"]}"'
    ref = f"rules.{producing_rule(ep)}.output"
    if gathers(ep) or cohort_out_relpaths(ep) or not ep["axes"]:
        return ref
    return f"expand({ref}[0], {fan_expand_kwargs(ep)})"


def producing_rule(ep: dict) -> str | None:
    """The rule a reader of *ep*, an experiment's or an analysis's rule, waits for: its gather where its jobs are gathered (:func:`gathers`), since that writes the one container a reader opens, else the rule itself, every job of a fan-out nothing gathers; ``None`` for a container the kit stages, which no rule makes."""
    if ep.get("rule_name") is None:
        return None
    return ep["rule_name"] + "_gather" if gathers(ep) else ep["rule_name"]


BINDING_CHECK = 'if ! python -c \'from tvbo.specify.methods.experiment import SimulationExperimentMethods as S; S.arguments_bound\' >/dev/null 2>&1 && [ -z "${TVBO_SKIP_BINDING_CHECK:-}" ]; then echo "this experiment binds an argument with used:, which its code reads when it renders, and the tvbo on this node does not bind arguments. Run it under a tvbo that does, or set TVBO_SKIP_BINDING_CHECK=1." >&2; exit 1; fi'
"""The shell line a kit job runs before an experiment that binds an argument renders on the node: a tvbo without the binding would drop it, so the job stops unless ``TVBO_SKIP_BINDING_CHECK`` is set."""


KIT_FILES = ".kit_files"
"""The file of a Snakemake kit that is written again whenever a file the kit carries (:func:`carried_files`) changed, which every rule reading them takes as input."""


def carried_files(root: Path) -> list[str]:
    """The files the kit at *root* carries under ``code/``, ``data/`` and ``constants/``, relative to it and sorted: the modules, the dataset and the arrays a frozen spec names without their content, so a rule reads them unlisted.

    An array a job may itself have staged there (:data:`tvbo.specify.sources.param_io.STAGED_ARRAY`) is left out: its name holds its digest.
    """
    from tvbo.run.analysis.digests import tree_files
    from tvbo.specify.sources.param_io import STAGED_ARRAY

    held = (f for top in ("code", "data", "constants") for f in tree_files(root / top) if not f.match(STAGED_ARRAY))
    return sorted(f.relative_to(root).as_posix() for f in held)


def code_source_lines(script: str, default: str) -> list[str]:
    """The shell lines with which a kit job picks, when it runs, between its experiment's frozen *script* and its frozen spec: ``$TVBO_CODE_SOURCE``, else *default*, set to ``frozen`` runs the script as it is where it exists, and anything else renders the spec again; they leave the ``tvbo run`` flag in ``$RENDERED``."""
    return [
        f'CODE_SOURCE="${{TVBO_CODE_SOURCE:-{default}}}"',
        f'if [ "$CODE_SOURCE" = frozen ] && [ -f {script} ]; then RENDERED="--rendered {script}"; else RENDERED=""; fi',
    ]
