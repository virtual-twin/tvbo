"""The processes of a Nextflow study kit.

Each rule of a study kit (`tvbo.run.workflow.kit.study.StudyKit`), an experiment's, the gather of its cells, an analysis's, the gather of its cells and a figure's render, becomes the Nextflow process that runs it: one task per cell of the axes it fans, each running from the kit's root the command the Snakemake kit's rule runs and writing into the kit's results tree, which every rule reads and writes, as the Snakemake kit's rules do. A task leaves a ``done`` marker in its work directory, and a process starts once every task of the processes whose results it reads has left one, so the pipeline runs the Snakefile's graph. Nextflow publishes a task's outputs after it ends without waiting for the copy, so a task reading the published tree could start before what it reads is there; the tasks therefore write the results tree themselves.

Everything here is resolved into the Groovy text the templates ``nextflow/main.nf.mako`` and ``nextflow/nextflow.config.mako`` lay out.
"""

from __future__ import annotations

import functools
import hashlib
import itertools
import os
import shlex
from collections.abc import Callable
from pathlib import Path

from tvbo.common.ordering import CyclicReads, in_reading_order
from tvbo.run.analysis.digests import tree_files
from tvbo.run.cells import label_text
from tvbo.run.provenance import digest_of
from tvbo.run.workflow.outputs import (
    BINDING_CHECK,
    SHARD_AXIS,
    analysis_cell_relpath,
    cell_out_relpath,
    cell_run_flag,
    code_source_lines,
    cohort_out_relpaths,
    gathers,
    producing_rule,
    result_relpath,
)
from tvbo.run.workflow.resources import gather_block
from tvbo.specify.sources.param_io import STAGED_ARRAY

PROJECT_DIR = "projectDir"
"""The Groovy variable a task's script names the kit's root by: the directory of ``main.nf``."""

CONTINUE = " \\\\\n        "
"""What joins the words of a long command in a task script: a backslash the Groovy string keeps for the shell, which reads it as the line going on."""


def _nf(name: str) -> str:
    """The Groovy interpolation of *name*."""
    return "${" + name + "}"


def groovy(text, keep=()) -> str:
    """Shell *text* as a task script's Groovy string holds it: each backslash and dollar sign the shell's, escaped, and the interpolation ``${name}`` of each name in *keep* left to Groovy."""
    out = str(text).replace("\\", "\\\\").replace("$", "\\$")
    for name in keep:
        out = out.replace("\\" + _nf(name), _nf(name))
    return out


def literal(value) -> str:
    """*value* as a Groovy single-quoted string, which interpolates nothing."""
    return "'" + str(value).replace("\\", "\\\\").replace("'", "\\'") + "'"


def _labels(axis: dict) -> list[str]:
    """The label of each value of *axis* as a kit spells it in a path and a ``--pin`` value (:func:`tvbo.run.cells.label_text`)."""
    return [label_text(v) for v in axis["values"]]


def _cells(axes: list[dict]) -> list[dict[str, str]]:
    """Every cell of *axes*, their whole product, as the label of each axis by its name."""
    names = [a["name"] for a in axes]
    return [dict(zip(names, labels, strict=True)) for labels in itertools.product(*map(_labels, axes))]


def _cell_flags(axes: list[dict]) -> list[str]:
    """The ``tvbo run`` flag of each fanned axis (:func:`tvbo.run.workflow.outputs.cell_run_flag`), its value the task's own, a shard's with the shard count."""
    return [
        cell_run_flag(a["parameter"], _nf(a["name"]) + (f"/{len(a['values'])}" if a["parameter"] == SHARD_AXIS else ""))
        for a in axes
    ]


def _imports(rule: dict, code_modules: list[str]) -> str:
    """The flags importing the study's figure *code_modules*, placed right after the spec of a rule's command, when the rule reads a ``used:`` transform."""
    return "".join(f" --code-module {shlex.quote(m)}" for m in code_modules) if rule.get("reads_transform") else ""


def _prelude(rule: dict, block: dict, bundled_code: bool) -> list[str]:
    """The shell lines a task runs from the kit's root before its command: the venv ``setup.sh`` provisioned where the rule prepends it, the kit's ``code/``, tvbo's cache inside the kit for a task in an image, whose own is read-only, then the variables the rule's *block* declares, which may set that cache elsewhere."""
    lines = []
    if rule.get("needs_env_layer"):
        lines.append(f'export PYTHONPATH=$(echo "$PWD/{rule["extras_venv"]}"/lib/python*/site-packages):${{PYTHONPATH:-}}')
    if bundled_code:
        lines.append('export PYTHONPATH="$PWD/code:${PYTHONPATH:-}"')
    if rule.get("container"):
        lines.append('export TVBO_CACHE="$PWD/.cache/tvbo"')
    return lines + [f"export {e['name']}={e['value']}" for e in block.get("env") or []]


def _reader(root: Path | None) -> Callable[[list[str]], list[str]]:
    """What spells the shell line naming the digest of the content of the kit's files a task reads, given the paths it reads by name, so that its script, and with it the task's hash, changes when one of them does and ``-resume`` runs it again.

    The digest covers every file the kit at *root* carries under ``code/``, ``data/`` and ``constants/`` besides, since a frozen spec names the modules, the dataset and the arrays it reads and not their content. An array a task may itself have staged there (:data:`tvbo.specify.sources.param_io.STAGED_ARRAY`) is left out: its name holds its digest. It is no line where the kit is not written (*root* None).
    """
    if root is None:
        return lambda paths: []
    digest = functools.cache(lambda path: digest_of(root / path).value)
    held = (f for top in ("code", "data", "constants") for f in tree_files(root / top) if not f.match(STAGED_ARRAY))
    carried = {f.relative_to(root).as_posix() for f in held}

    def reads(paths: list[str]) -> list[str]:
        found = sorted(carried.union(p for p in paths if (root / p).is_file()))
        listing = "".join(f"{p} {digest(p)}\n" for p in found)
        return [f": reads {hashlib.sha256(listing.encode()).hexdigest()[:16]}"]

    return reads


def _gathering(parts: list[str], output: str, command: list[str]) -> list:
    """The shell lines that gather the cells *parts* into *output* by *command*, which reads their paths from a file beside *output*, removed once it has, since a fan of thousands of cells overflows one argument."""
    listing = shlex.quote(f"{output}.parts")
    return [
        "printf '%s\\n' " + " ".join(map(shlex.quote, parts)) + f" > {listing}",
        [*command, f"--parts-from {listing}", _out(output)],
        f"rm {listing}",
    ]


def _out(path: str) -> str:
    """The ``-o`` flag of a command that writes *path*: its directory."""
    return f"-o {shlex.quote(os.path.dirname(path))}"


def _directives(block: dict, rule: dict) -> dict[str, str]:
    """The Nextflow directives of a process running *rule*, as ``nextflow.config`` sets them: the rule's image, the executor and queue its *block* names, a retry of each failed task as many times as the rule retries one, and the block's ``options``, each a directive by its own name, last so that one of them wins."""
    out = {}
    if rule.get("container"):
        out["container"] = literal(rule["container"])
    for key in ("executor", "queue"):
        if block.get(key):
            out[key] = literal(block[key])
    if rule.get("retries"):
        out |= {"errorStrategy": literal("retry"), "maxRetries": str(int(rule["retries"]))}
    return out | {o["name"]: literal(o["value"]) for o in block.get("options") or []}


def _process(name: str, tag: str, axes: list[dict], after: list[str], lines: list, directives: dict) -> dict:
    """A process of the kit: its *name*, the *tag* of its tasks, the *axes* whose cells are its tasks, the processes every task of which it waits for (*after*), its task script of shell *lines*, each a line or a command's words, run from the kit's root, and its *directives*."""
    keep = [PROJECT_DIR, *(a["name"] for a in axes)]
    script = [groovy('task_dir="$PWD"'), f'cd "{_nf(PROJECT_DIR)}"']
    script += [
        CONTINUE.join(groovy(w, keep) for w in line) if isinstance(line, list) else groovy(line, keep) for line in lines
    ]
    return {
        "name": name,
        "tag": groovy(tag, keep),
        "axes": [a["name"] for a in axes],
        "values": [list(map(literal, _labels(a))) for a in axes],
        "after": sorted(set(after)),
        "script": [*script, groovy('touch "$task_dir/done"')],
        "directives": directives,
    }


def _gather(rule: dict, label: str, lines: list, block: dict) -> dict:
    """The process that lays the cells of *rule* out into its one container by the command among *lines*, after every cell, allocated as a gather of *block* (:func:`tvbo.run.workflow.resources.gather_block`)."""
    directives = _directives(gather_block(block), rule)
    return _process(f"{rule['rule_name']}_gather", f"{label} gather", [], [rule["rule_name"]], lines, directives)


def _tag(label: str, axes: list[dict]) -> str:
    """The tag of a task of a process labelled *label*: the label, then the task's value of each of *axes*."""
    return " ".join([label, *(f"{a['name']}={_nf(a['name'])}" for a in axes)])


def _experiment(
    ep: dict,
    kit_out: str,
    after: list[str],
    staged: list[str],
    code_modules: list[str],
    bundled_code: bool,
    reads: Callable,
) -> list[dict]:
    """The processes of experiment *ep*: one task per cell of its fan, writing under ``<kit_out>/<key>/`` what its Snakemake rule writes, its hash holding the files and the *staged* containers it *reads* (:func:`_reader`), and where its cells are gathered (:func:`tvbo.run.workflow.outputs.gathers`), the gather, which lays them out into the experiment's one container."""
    axes, block, key = ep["axes"], ep.get("block") or {}, ep["key"]
    cohort = cohort_out_relpaths(ep)
    spec = f"{shlex.quote(ep['spec_relpath'])}{_imports(ep, code_modules)}"
    select = [f"--experiment={shlex.quote(ep['select'])}"] if ep.get("select") else []
    results = f"--results-root {shlex.quote(ep['reference_root'])}"
    prelude = _prelude(ep, block, bundled_code)
    lines: list = [*reads([*(ep.get("inputs") or []), *filter(None, [ep.get("scripts_relpath")]), *staged]), *prelude]
    if ep.get("scripts_relpath"):
        lines += code_source_lines(ep["scripts_relpath"], ep["code_source"])
    if ep.get("binds_arguments"):
        lines += [BINDING_CHECK, 'export TVBO_CONSTANTS_DIR="$PWD/constants"']
    lines.append(
        [
            f"tvbo run {spec}",
            *(["$RENDERED"] if ep.get("scripts_relpath") else []),
            *([f"--backend={ep['backend']}"] if ep.get("backend") else []),
            *select,
            *([f"--max-iterations {ep['max_iterations']}"] if ep.get("max_iterations") is not None else []),
            *_cell_flags(axes),
            results,
            _out(f"{kit_out}/{key}/{cohort[0] if cohort else cell_out_relpath(ep, _nf)}"),
        ]
    )
    processes = [_process(ep["rule_name"], _tag(key, axes), axes, after, lines, _directives(block, ep))]
    if gathers(ep):
        parts = [f"{kit_out}/{key}/{cell_out_relpath(ep, cell.get)}" for cell in _cells(axes)]
        finalize = ["tvbo workflow finalize", f"--stem {ep['result_stem']}", f"--spec {spec}", results, *select]
        gathering = _gathering(parts, f"{kit_out}/{key}/{result_relpath(ep)}", finalize)
        processes.append(_gather(ep, key, [*prelude, *gathering], block))
    return processes


def _analysis(
    name: str,
    ap: dict,
    study_spec: str,
    kit_out: str,
    after: list[str],
    staged: list[str],
    code_modules: list[str],
    bundled_code: bool,
    reads: Callable,
) -> list[dict]:
    """The processes of the analysis *name* the kit runs (*ap*, :func:`tvbo.run.workflow.kit.analyses.kit_analyses`): one task per cell of the axes it fans, run from the frozen study *study_spec*, its hash holding that and the *staged* containers it *reads* (:func:`_reader`), and writing its container under *kit_out*, or each cell's, and where it fans any, the gather, which lays the cells out into the container."""
    axes, block = ap["axes"], ap["block"]
    run = f"tvbo run {shlex.quote(study_spec)}{_imports(ap, code_modules)} --analysis={shlex.quote(name)}"
    results = f"--results-root {shlex.quote(kit_out)}"
    cell = analysis_cell_relpath(ap["output"], axes, _nf) if axes else ap["output"]
    prelude = _prelude(ap, block, bundled_code)
    lines = [*reads([study_spec, *staged]), *prelude, [run, *_cell_flags(axes), results, _out(f"{kit_out}/{cell}")]]
    processes = [_process(ap["rule_name"], _tag(name, axes), axes, after, lines, _directives(block, ap))]
    if gathers(ap):
        parts = [f"{kit_out}/{analysis_cell_relpath(ap['output'], axes, cell.get)}" for cell in _cells(axes)]
        gathering = _gathering(parts, f"{kit_out}/{ap['output']}", [run, results])
        processes.append(_gather(ap, name, [*prelude, *gathering], block))
    return processes


def _figure(ctx: dict, staged: list[str], reads: Callable) -> dict:
    """The process rendering the figure of the rule context *ctx* (:func:`tvbo.run.workflow.kit.figures.figure_contexts`) from the kit's root, after the rules whose results it reads, its hash holding the files it renders from and the *staged* containers it *reads* (:func:`_reader`)."""
    lines = [
        *reads([*ctx["reads"], *staged]),
        *_prelude(ctx, ctx["block"], ctx["pythonpath_code"]),
        f"mkdir -p {ctx['figures_dir']}",
        ctx["command"],
    ]
    return _process(ctx["rule_name"], f"figure {ctx['name']}", [], ctx["after"], lines, _directives(ctx["block"], ctx))


def processes(
    exp_plans: list[dict],
    kit_analyses: dict[str, dict],
    made: dict[str, dict],
    figures: list[dict],
    study_spec: str,
    code_modules: list[str],
    bundled_code: bool,
    root: Path | None = None,
) -> list[dict]:
    """Every process of a study kit, each after those it waits for: those of the experiments the kit runs (*exp_plans*), of the analyses it runs (*kit_analyses*) and of the *figures* whose every input it produces (their rule contexts), each waiting for the rules whose results it reads (:func:`tvbo.run.workflow.outputs.producing_rule`), and for none where it reads a container the kit stages among *made*. *study_spec* is the frozen study the analyses run from, *code_modules* the study's figure code_modules a rule reading a ``used:`` transform imports, *bundled_code* whether the kit carries a ``code/`` directory, and *root* the kit's directory, whose files each task's hash holds (:func:`_reader`), None where no kit is written.

    An experiment that reads the result of another waits for every task of that one, a per-subject run included, where a Snakemake kit starts a subject's run once that subject's source has run.

    Raises:
        ValueError: The rules read one another's results in a circle, so none could start.
    """
    by_key = {ep["key"]: ep for ep in exp_plans}
    by_output = {rule["output"]: rule for rule in made.values()}
    kit_out = exp_plans[0]["out_dir"] if exp_plans else "results"

    def producers(keys, outputs) -> list[str]:
        rules = [by_key[k] for k in keys if k in by_key] + [by_output[o] for o in outputs if o in by_output]
        return [p for p in map(producing_rule, rules) if p]

    def staged(outputs) -> list[str]:
        return [f"{kit_out}/{o}" for o in outputs if o in by_output and not producing_rule(by_output[o])]

    reads = _reader(root)
    found = []
    for ep in exp_plans:
        after = producers(ep.get("depends_on") or [], ep.get("analyses") or [])
        found += _experiment(ep, kit_out, after, staged(ep.get("analyses") or []), code_modules, bundled_code, reads)
    for name, ap in kit_analyses.items():
        after = producers(ap["experiments"], ap["analyses"])
        found += _analysis(name, ap, study_spec, kit_out, after, staged(ap["analyses"]), code_modules, bundled_code, reads)
    found += [_figure(ctx, staged(ctx["analyses"]), reads) for ctx in figures]
    named = {p["name"]: p for p in found}
    try:
        order = in_reading_order({p["name"]: p["after"] for p in found})
    except CyclicReads as exc:
        raise ValueError(
            f"the rules {', '.join(exc.names)} read one another's results in a circle, so none of them can start."
        ) from exc
    return [named[name] for name in order]


def call(process: dict) -> str:
    """The Groovy arguments the pipeline calls *process* with: the channel of its cells, the whole product of its axes' values, then the sorted list of the ``done`` markers of every task of the processes it waits for, which each task's hash holds, so a task whose source ran again runs again on ``-resume`` and one whose sources were only cached in another order does not."""
    cells = [f"channel.of({', '.join(values)})" for values in process["values"]]
    args = [cells[0] + "".join(f".combine({c})" for c in cells[1:])] if cells else []
    done = [f"{p}.out.done" for p in process["after"]]
    if not done:
        return ", ".join([*args, "channel.value([])"])
    mixed = done[0] + (f".mix({', '.join(done[1:])})" if done[1:] else "")
    return ", ".join([*args, mixed + ".map { done -> done.toString() }.collect(sort: true)"])
