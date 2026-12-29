"""Figure -> distributed-workflow emitter.

Wires TVBO's declarative :class:`~tvbo.specify.datamodel.pydantic.Figure` codegen into the HPC/workflow emission so that figures render as their own scheduler jobs, siblings of the experiment rules ``tvbo workflow snakemake`` already emits.

The idea in one line: *a figure's PROV ``used`` edges are its workflow dependency edges.* Every layer of a figure binds to an experiment result container (via ``tvbo.report.figures.containers.container_path``); those containers are exactly the render rule's ``input:``, so the rule schedules after the experiments that produce them. The per-figure resource request comes from ``Figure.workflow_overrides`` (a ``WorkflowConfig``) merged over the study-level ``workflow`` — the same override pattern experiments use.

Resolution (used->inputs, workflow_overrides->resources, unit conversion) lives here in Python; the rule *structure* lives in ``tvbo/run/workflow/templates/snakemake/tvbo-figure-rule.smk.mako`` (the house codegen rule). ``emit_figure_rules`` returns the Snakemake rule text; ``write_figure_kit`` also freezes each figure's declaration, the self-contained ``plot.py`` of each figure whose rule runs one, and the ``.smk`` snippet to disk.
"""

from __future__ import annotations

import re
import shlex
from pathlib import Path

from tvbo.run.workflow.config import as_plain_dict, canonicalize_engine_maps, engine_resources
from tvbo.run.workflow.containers import container_settings
from tvbo.run.workflow.kit.names import FIGURE_RULES, FIGURE_SPECS
from tvbo.run.workflow.kit.written import render_kit_template
from tvbo.run.workflow.outputs import cohort_out_relpaths, gathers, producing_rule, result_relpath, rule_output_expr
from tvbo.run.workflow.resources import gpu_where_asked, rule_resources
from tvbo.specify.records import as_list, deep_merge, sanitize_name
from tvbo.specify.sources import yaml_loader
from tvbo.specify.sources.references import experiment_id as _experiment_id
from tvbo.specify.sources.study_layout import relpath, study_path

# --------------------------------------------------------------------------- helpers


def _figure_block(workflow, overrides, profile=None, engine="snakemake"):
    """The ``(spec, block)`` of a figure's render rule: the study's *workflow* refined by the figure's ``workflow_overrides`` *overrides*, and its block for the kit's *engine* (:func:`tvbo.run.workflow.config.engine_resources`), which holds a GPU only where the overrides ask for one, under the kit's *profile* (:func:`tvbo.run.workflow.resources.gpu_where_asked`), since a render computes on the host."""
    own = canonicalize_engine_maps(as_plain_dict(overrides))
    spec = deep_merge(canonicalize_engine_maps(as_plain_dict(workflow)), own)
    block = engine_resources(spec, engine, None)
    return spec, gpu_where_asked(block, engine_resources(own, engine, None), profile)


def _exp_key_of(iri, keys) -> str | None:
    """The kit experiment key a figure ``used.iri`` points at, or ``None`` for an external reference.

    Uses the same STRICT matcher as ``tvbo.report.figures.containers.container_path`` (``dataref.experiment_id``, which requires the last segment to BE an experiment token): a name that merely contains a digit — an analysis called ``fig2_spectrum``, a curated ``rec-avgMatrix_atlas-HCPMMP1`` — must not be read as experiment 2 and bound to that rule's outputs. A loose digit strip made the workflow disagree with the ``plot.py`` about which container a layer meant.
    """
    if not iri:
        return None
    last = re.split(r"[:/#]", str(iri))[-1]
    if last in keys:
        return last
    eid = _experiment_id(iri)
    return next((c for c in (f"exp{eid}", f"exp-{eid}", eid) if c in keys), None) if eid else None


def _panel_bindings(panel) -> list:
    """Every ``DataRef`` a panel's render opens: each layer's ``used`` and ``label_used``, the panel's ``title_used``, each annotation's ``used``, ``significance.used`` and ``tail_used``, the ``used`` naming a surface's mesh or an equation panel's experiment, and the ``used`` of a heatmap's ``row_tree`` and ``row_groups`` and of a faceted grid's ``groups``, the panel's own and those of every grid cell (``cells:``) and inset it draws, which are drawn as panels are. A grid's ``cell:`` template adds only its surface's mesh, which every cell draws; its layers and annotations are not drawn."""
    layers = getattr(panel, "layers", None) or []
    annotations = getattr(panel, "annotations", None) or []
    sources = (  # the meshes and the experiment a panel draws from
        getattr(panel, "surface", None),
        getattr(getattr(panel, "cell", None), "surface", None),
        getattr(panel, "equation", None),
    )
    clusters = (
        getattr(panel, "row_tree", None),
        getattr(panel, "row_groups", None),
        getattr(getattr(panel, "grid", None), "groups", None),
    )
    refs = [getattr(holder, "used", None) for holder in (*layers, *annotations, *sources, *clusters)]
    refs += [getattr(getattr(a, "significance", None), "used", None) for a in annotations]
    refs += [getattr(a, "tail_used", None) for a in annotations]
    refs += [getattr(layer, "label_used", None) for layer in layers] + [getattr(panel, "title_used", None)]
    drawn = (*as_list(getattr(panel, "cells", None)), *as_list(getattr(panel, "insets", None)))
    return [ref for ref in refs if ref is not None] + [ref for part in drawn for ref in _panel_bindings(part)]


def _figure_bindings(figure) -> list:
    """Every ``DataRef`` a figure's render opens: those of its panels (:func:`_panel_bindings`) and the ``used`` of each end of its ``connectors``."""
    ends = [end for line in as_list(getattr(figure, "connectors", None)) for end in (line.start, line.end)]
    panels = [ref for panel in as_list(getattr(figure, "panels", None)) for ref in _panel_bindings(panel)]
    return panels + [end.used for end in ends if end.used is not None]


def _kit_analysis_name(used, made: dict) -> str | None:
    """The name of the kit analysis a ``used`` edge names, among *made* (name to rule, :func:`tvbo.run.workflow.kit.analyses.kit_analyses`), or ``None``: by its short ``analysis:`` form, or by the IRI its container is recorded under (``tvbo:ana/<study>/<name>``), compared as :func:`tvbo.specify.sources.references.iri_scope` reads it, so an analysis of the same name in another study is not taken for it."""
    from tvbo.specify.sources.references import iri_scope

    name = getattr(used, "analysis", None)
    if name is not None:
        return str(name) if str(name) in made else None
    scope = iri_scope(getattr(used, "iri", None))
    rule = made.get(str(scope[2]))
    return str(scope[2]) if rule is not None and iri_scope(rule["iri"]) == scope else None


def _kit_analysis(used, made: dict) -> dict | None:
    """The rule of the kit analysis a ``used`` edge names (:func:`_kit_analysis_name`), or ``None``."""
    name = _kit_analysis_name(used, made)
    return None if name is None else made[name]


def analyses_read(figures, made: dict) -> set[str]:
    """The names of the analyses among *made* (name to rule) a binding of *figures* names (:func:`_kit_analysis_name`)."""
    return {name for figure in figures for used in _figure_bindings(figure) if (name := _kit_analysis_name(used, made))}


def _figure_inputs(figure, base_dir: Path, exp_plans_by_key: dict, made: dict) -> list[dict]:
    """This figure's ``used`` result dependencies, deduped, as ``{value, raw}`` items, one a rule of the kit writes also naming that rule as ``after`` (:func:`~tvbo.run.workflow.outputs.producing_rule`), the rule an engine that orders its jobs by rule rather than by file waits for.

    A ``used`` edge to a KIT experiment resolves to that experiment's rule output (:func:`~tvbo.run.workflow.outputs.rule_output_expr`): a gathered sweep's one container, or the ``expand()`` over the files of a fan-out nothing gathers so the figure waits for every one, emitted RAW so Snakemake evaluates it, and one to an analysis the kit runs (*made*) to that analysis rule's output, or to the file the kit stages for a conversion no rule runs. A ``used`` edge to something the kit does not produce (an external/author-time container, or an analysis's own container) falls back to the single container path the ``plot.py`` reads, from the same ``tvbo.report.figures.containers.container_path`` with ``planned``, emitted as a quoted string: an analysis's container is that path whether or not the analysis has written it yet, so the rule names the file it waits for, and an experiment edge whose container does not resolve is dropped.

    The reference is read through ``tvbo.report.figures.containers.used_ref``, so the short ``experiment:`` and ``analysis:`` forms register their dependency exactly as a full ``iri`` does. Every binding :func:`_figure_bindings` lists carries the same PROV edge, a layer's plotted result as much as an annotation's printed statistic, its significance, its arrow tail or a connector's end, so all are walked: a figure whose only binding to an experiment is a computed annotation still waits for that run.
    """
    from tvbo.report.figures.containers import container_path, used_ref

    inputs, seen = [], set()
    for used in _figure_bindings(figure):
        iri = used_ref(used)
        key = _exp_key_of(iri, exp_plans_by_key)
        rule = exp_plans_by_key[key] if key is not None else _kit_analysis(used, made)
        if rule is not None:
            item = {"value": rule_output_expr(rule), "raw": True, "after": producing_rule(rule)}
        else:
            container = container_path(iri, Path(base_dir), planned=True)
            if not container:
                continue
            item = {"value": container, "raw": False}
        dedup = (item["raw"], item["value"])
        if dedup not in seen:
            seen.add(dedup)
            inputs.append(item)
    return inputs


def _has_unresolved_used(figure, base_dir: Path, exp_plans_by_key: dict, made: dict) -> bool:
    """True when a ``used`` edge names data neither the kit nor the author's tree holds.

    ``_figure_inputs`` drops such an edge to an experiment, which is not one of the kit's, and names an analysis the kit does not run (*made*) by the path the analysis writes, which nothing in the kit writes. Read here with the lookup that finds only what exists, so the figure is kept out of the default target rather than added to it with a dependency nothing makes. An edge to a network (:func:`~tvbo.specify.sources.files.names_a_network`) is read where the network is declared and names no container, so it is resolved.
    """
    from tvbo.report.figures.containers import container_path, used_ref
    from tvbo.specify.sources.files import names_a_network

    for used in _figure_bindings(figure):
        iri = used_ref(used)
        if (
            not iri
            or _exp_key_of(iri, exp_plans_by_key) is not None
            or _kit_analysis(used, made) is not None
            or names_a_network(used, base_dir)
        ):
            continue
        if not container_path(iri, Path(base_dir)):
            return True
    return False


def _spec_relpath(name: str) -> Path:
    """The kit-relative path of figure *name*'s frozen declaration."""
    return FIGURE_SPECS / f"{name}.yaml"


def _kit_out(exp_plans, results_dir: str | None) -> str | None:
    """The directory the kit's rules write their results to: *results_dir* when given, else the one the first of *exp_plans* declares, or ``None`` without either."""
    return results_dir or (exp_plans[0].get("out_dir") if exp_plans else None) or None


def figure_records(study_file) -> dict[str, dict]:
    """Each figure of the study at *study_file* by its name, as a study of that one figure: its declaration with includes resolved, and the ``theme`` of the study that prints it. The record a kit freezes under :data:`FIGURE_SPECS`, so a kit lays the figure's own look over the study's as a render of the study itself does (:func:`~tvbo.report.figures.theme.theme_spec`)."""
    data = yaml_loader.load_as_dict(str(study_file))
    look = {"theme": data["theme"]} if data.get("theme") else {}
    return {f["name"]: {**look, "figures": [f]} for f in as_list(data.get("figures")) if isinstance(f, dict) and f.get("name")}


def _plot_script(name: str, frozen: bool, kit_out: str | None) -> str | None:
    """The kit-relative ``plot.py`` a figure's render rule runs, or ``None`` when the rule runs ``tvbo figure render`` on the frozen declaration instead, which it does when the figure has one and the kit writes its results to the layout's results directory, where that command reads the experiments' containers."""
    if frozen and kit_out and Path(kit_out) == study_path("results", root=Path()):
        return None
    return f"figures/scripts/plot_{sanitize_name(name)}.py"


def _figure_context(
    figure,
    base_dir,
    workflow,
    exp_plans_by_key,
    bundled_code,
    records,
    kit_out: str | None,
    made: dict,
    profile=None,
    engine="snakemake",
) -> dict:
    """Resolve one ``Figure`` into the template context for its render rule, allocated the *engine* block it states (:func:`_figure_block`); a figure among *records* has a frozen declaration, which its rule renders and depends on.

    ``kit_satisfiable`` decides whether the figure joins the kit's default target. A ``raw`` input is an ``expand()`` over a kit experiment's own outputs or the output of an analysis the kit runs or stages (*made*, name to rule); anything else is a container resolved against the AUTHOR's tree, which the kit neither produces nor ships, an analysis's included whether or not it has been written yet — as is an experiment edge that resolved to nothing and was dropped from ``input:``. Either way the figure keeps its rule but leaves every default target, because a target that cannot be satisfied on the target host reads as a broken kit.

    ``pythonpath_code`` puts the kit's bundled ``code/`` on ``PYTHONPATH`` for the figure's custom-panel ``code_modules``, exactly as the experiment rules do, ``after`` names the kit's rules whose results the render reads, ``reads`` the kit's files it renders from, its ``plot.py`` or its frozen declaration, and ``analyses`` the containers of the analyses among *made* it reads.
    """
    from tvbo.report.figures.script import output_format

    base_dir = Path(base_dir)
    name = figure.name or "figure"
    frozen = name in (records or {})
    fmt = output_format(figure)
    _spec, block = _figure_block(workflow, getattr(figure, "workflow_overrides", None), profile, engine)
    inputs = _figure_inputs(figure, base_dir, exp_plans_by_key, made)
    script = _plot_script(name, frozen, kit_out)
    if frozen:
        inputs.append({"raw": True, "value": repr(_spec_relpath(name).as_posix())})  # an edited declaration reruns the render
    return {
        "name": name,
        "rule_name": "fig_" + sanitize_name(name).replace("-", "_"),  # a Snakemake rule name must be a Python identifier
        "inputs": inputs,
        "after": sorted({i["after"] for i in inputs if i.get("after")}),
        "kit_satisfiable": all(i["raw"] for i in inputs)
        and not _has_unresolved_used(figure, base_dir, exp_plans_by_key, made),
        "output": f"figures/{name}.{fmt}",
        "figures_dir": "figures",
        "script": script,
        "reads": [script] if script else [_spec_relpath(name).as_posix()],
        "analyses": sorted(made[a]["output"] for a in analyses_read([figure], made)),
        "command": f"python {script}"
        if script
        else f"tvbo figure render {_spec_relpath(name).as_posix()} --base-dir . -o figures",
        "pythonpath_code": bool(bundled_code),
        "threads": int(block.get("cpus_per_task") or block.get("cores") or 1),
        "block": block,
        "resources": rule_resources(block),
        **container_settings(_spec, block),
        # Activation runs in the rule shell before plot.py, exactly as the experiment rules do: a fresh compute-node shell inherits nothing, so `modules`/`venv` must be put in place or `python`/`bsplot` is the wrong (system) interpreter and the render fails.
        "activation": _activation_lines(block),
        "env": block.get("env") or [],
    }


def _activation_lines(block: dict) -> list[str]:
    """Shell lines that put the declared environment in place (modules, then venv, then the verbatim ``setup`` lines) — mirrors the experiment rules' ``_activation`` so a figure renders in the same interpreter its data was produced with."""
    lines = [f"module load {m}" for m in (block.get("modules") or [])]
    if block.get("venv"):
        lines.append("source {}/bin/activate".format(shlex.quote(str(block["venv"]))))
    return lines + list(block.get("setup") or [])


def figure_contexts(
    figures,
    base_dir=".",
    workflow=None,
    exp_plans=None,
    bundled_code=False,
    records=None,
    kit_analyses=None,
    profile=None,
    engine="snakemake",
    results_dir: str | None = None,
) -> list[dict]:
    """Per-figure template contexts (fan-aware inputs). ``exp_plans`` are the emitter's per-experiment dicts and ``kit_analyses`` the rule of each analysis it runs or stages by name (:func:`tvbo.run.workflow.kit.analyses.kit_analyses`); without them (author-time render) inputs fall back to the author's own result containers. ``records`` (:func:`figure_records`) names the figures whose declaration the kit freezes, so their rule runs ``tvbo figure render``, and *profile* is the block the kit's profile takes its defaults from and *engine* the kit's engine (:func:`_figure_block`). *results_dir* is the directory the kit's rules write to, the first experiment plan's when not given. Public so the study emitter can read the figure outputs it must add to the default target before it renders the kit."""
    keys = {ep["key"]: ep for ep in (exp_plans or [])}
    made = kit_analyses or {}
    kit_out = _kit_out(exp_plans, results_dir)
    return [
        _figure_context(f, base_dir, workflow, keys, bundled_code, records, kit_out, made, profile, engine) for f in figures
    ]


# --------------------------------------------------------------------------- emit


def emit_figure_rules(
    figures,
    base_dir=".",
    workflow=None,
    kit_dir="kit",
    include_all: bool = False,
    exp_plans=None,
    bundled_code: bool = False,
    records=None,
    contexts: list[dict] | None = None,
) -> str:
    """Render Snakemake render rules for *figures* — one rule per figure.

    Args:
        figures: An iterable of ``Figure`` objects (e.g. ``study.figures``).
        base_dir: Root the experiment result containers live under; each figure's
            ``used`` IRIs resolve against the ``results`` role under ``base_dir``.
        workflow: The study-level ``WorkflowConfig`` (or ``None``); each figure's
            ``workflow_overrides`` merges over it for that figure's resources.
        kit_dir: Directory the companion :func:`write_figure_kit` writes to (kept for
            API symmetry; rule paths are kit-relative and independent of it).
        include_all: When True, prepend an aggregate ``all_figures`` target rule, which the Snakefile that includes the snippet builds with ``snakemake all_figures``; the snippet does not run standalone, since a figure's ``input:`` names the experiment rules defined there.
        exp_plans: The emitter's per-experiment dicts; a figure ``used`` edge to one of them becomes an ``expand()`` over that experiment's fanned cells (the whole grid), so the render waits for the sweep. Without them, inputs fall back to the author's own result containers.
        bundled_code: Whether the kit carries a ``code/`` dir the figure's custom-panel modules were bundled into (put on the rule's ``PYTHONPATH``).
        records: The figures' declarations as :func:`figure_records` gives them; a figure among them renders with ``tvbo figure render`` on its frozen declaration.
        contexts: The rule contexts :func:`figure_contexts` gives for these arguments, when the caller has already built them.

    Returns:
        The Snakemake rule text. Each rule's ``input:`` is the figure's ``used`` dependencies and its ``resources:`` reflect ``workflow_overrides`` over *workflow*; the rule runs ``tvbo figure render`` on the figure's frozen declaration, or its frozen ``plot.py`` when it has none.
    """
    fig_ctxs = (
        contexts if contexts is not None else figure_contexts(figures, base_dir, workflow, exp_plans, bundled_code, records)
    )
    return render_kit_template("tvbo-figure-rule.smk.mako", figures=fig_ctxs, include_all=include_all)


def _kit_containers(figure, exp_plans_by_key: dict, out_dir: str, made: dict) -> dict[str, str]:
    """The KIT path of every container *figure* reads from a kit experiment or from an analysis the kit runs or stages (*made*), keyed by its ``used`` reference: ``<out_dir>/<key>/<stem>`` or ``<out_dir>/ana-<name>_result.h5``, the paths ``_figure_inputs`` puts in the render rule's ``input:``.

    Bound with :func:`tvbo.report.figures.containers.reading_containers` while the frozen ``plot.py`` is generated, so the script reads the result where the kit's own rule writes it, whether or not the study has run where the kit was emitted. A single-file experiment is bound: a group run, an on-device grid, and a fanned sweep through the container its gather writes. A fan-out nothing gathers and an on-device cohort both resolve to several files with no single container a plot could point at, so they are left to the author-time resolution.
    """
    from tvbo.report.figures.containers import used_ref

    paths = {}
    for used in _figure_bindings(figure):
        iri = used_ref(used)
        key = _exp_key_of(iri, exp_plans_by_key)
        analysis = _kit_analysis(used, made)
        if analysis is not None:
            paths[str(iri)] = f"{out_dir}/{analysis['output']}"
            continue
        if key is None:
            continue
        plan = exp_plans_by_key[key]
        if cohort_out_relpaths(plan) or (plan.get("axes") and not gathers(plan)):
            continue
        paths[str(iri)] = f"{out_dir}/{key}/{result_relpath(plan)}"
    return paths


def freeze_figures(
    figures,
    base_dir,
    out_dir,
    contexts: list[dict],
    records=None,
    exp_plans=None,
    kit_analyses=None,
    results_dir: str | None = None,
) -> None:
    """Freeze into the kit at *out_dir* what the render rules of *figures*, whose rule contexts are *contexts* (:func:`figure_contexts`), read: each figure's declaration among *records* under :data:`FIGURE_SPECS`, and the self-contained ``plot.py`` of each figure whose rule runs one, reading the containers the kit's own rules write (:func:`_kit_containers`) for *exp_plans* and *kit_analyses* in *results_dir*, the first experiment plan's when not given.

    A figure whose rule runs ``tvbo figure render`` on its declaration gets no script here: that command writes the same ``figures/scripts/plot_<name>.py`` as it renders. Each ``plot_<name>.py`` is ``tvbo.report.figures.script.render_code(figure, base_dir, outfile=…)`` with ``outfile`` set to the rule's declared ``output`` (``figures/<name>.<fmt>``), so running ``python figures/scripts/plot_<name>.py`` from the kit root produces exactly what the rule promises. The kit mirrors the local render layout — image in ``figures/``, script in ``figures/scripts/`` — so a cluster run and a laptop run put the same artefact in the same place.
    """
    import yaml

    from tvbo.report.figures.containers import reading_containers
    from tvbo.report.figures.script import render_code

    out_dir = Path(out_dir)
    for name, record in (records or {}).items():
        spec = out_dir / _spec_relpath(name)
        spec.parent.mkdir(parents=True, exist_ok=True)
        spec.write_text(yaml.safe_dump(record, sort_keys=False, allow_unicode=True), encoding="utf-8")
    keys = {ep["key"]: ep for ep in (exp_plans or [])}
    kit_out = _kit_out(exp_plans, results_dir) or relpath("results")
    made = kit_analyses or {}
    for figure, ctx in zip(figures, contexts, strict=True):
        if ctx["script"] is None:
            continue
        with reading_containers(_kit_containers(figure, keys, kit_out, made)):
            code = render_code(figure, base_dir=base_dir, outfile=ctx["output"])
        script = out_dir / ctx["script"]
        script.parent.mkdir(parents=True, exist_ok=True)
        script.write_text(code, encoding="utf-8")


def write_figure_kit(
    figures,
    base_dir=".",
    out_dir="kit",
    workflow=None,
    include_all: bool = True,
    exp_plans=None,
    bundled_code: bool = False,
    records=None,
    contexts: list[dict] | None = None,
    kit_analyses=None,
    results_dir: str | None = None,
) -> Path:
    """Freeze a figure workflow kit to disk: what the render rules read (:func:`freeze_figures`) and the ``.smk`` snippet of the rules; *contexts* are the rule contexts :func:`figure_contexts` gives for these arguments, when the caller has already built them, and *kit_analyses* the rule of each analysis the kit runs or stages by name, which write to *results_dir*, the first experiment plan's when not given.

    Layout::

        out_dir/
          rules/figures.smk          # the render rules (from emit_figure_rules)
          figures/specs/<name>.yaml     # the figure as declared (from records), what its rule renders
          figures/<name>.<fmt>          # the rendered image (what the rule declares)
          figures/scripts/plot_<name>.py  # self-contained bsplot script of a figure its rule renders with it

    Returns the kit directory.
    """
    out_dir = Path(out_dir)
    if contexts is None:
        contexts = figure_contexts(
            figures, base_dir, workflow, exp_plans, bundled_code, records, kit_analyses, results_dir=results_dir
        )
    freeze_figures(figures, base_dir, out_dir, contexts, records, exp_plans, kit_analyses, results_dir)
    rules = emit_figure_rules(
        figures,
        base_dir,
        workflow=workflow,
        kit_dir=str(out_dir),
        include_all=include_all,
        exp_plans=exp_plans,
        bundled_code=bundled_code,
        records=records,
        contexts=contexts,
    )
    smk = out_dir / FIGURE_RULES
    smk.parent.mkdir(exist_ok=True)
    smk.write_text(rules, encoding="utf-8")
    return out_dir
