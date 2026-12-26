"""The analyses of a study a kit runs as rules of their own, and the tables it carries converted."""

from __future__ import annotations

import logging

from tvbo.run.study.errors import StudyRunError
from tvbo.run.study.recording import analysis_iri
from tvbo.run.workflow.containers import run_container
from tvbo.run.workflow.kit.frozen import reads_transform
from tvbo.run.workflow.kit.names import rule_key
from tvbo.run.workflow.outputs import SUBJECT_AXIS, cell_out_relpath, gathers
from tvbo.run.workflow.planner import analysis_plan
from tvbo.run.workflow.requirements import required
from tvbo.specify.records import as_list, slot_of

logger = logging.getLogger(__name__)


def kit_analyses(
    study,
    read: set[str],
    exp_plans: list[dict],
    key_of: dict,
    source_dir,
    rule_prefix: str,
    owner: str,
    overrides: dict,
    profile: dict,
) -> tuple[dict[str, dict], dict[str, dict]]:
    """The rule of each persisted analysis this kit can run, keyed by name in dependency order, and the ``table:`` conversions the kit stages instead of running (:func:`_stage_table_conversions`). An analysis can run when its ``used:`` edges (:func:`~tvbo.run.analysis.order.dependencies`), through every transient analysis it recomputes in its own process (:func:`~tvbo.run.analysis.order.analysis_closure`), read only analyses the kit runs or stages and experiments it runs whole or per subject.

    A conversion is no rule: it runs when the kit is built, so a rule that reads it reads its container, and the kit stages each one its rules, its experiments (*read*, the names their :meth:`SimulationExperiment.referenced_analyses` give) or the study's figures (:func:`tvbo.report.figures.workflow.analyses_read`) read, and no other, so a table only the report reads needs no file where the kit is built. Each is ``{rule_name, iri, output}`` with ``rule_name`` None, the entry an experiment or a figure reading it binds (:func:`tvbo.run.workflow.outputs.rule_output_expr`). A staged table whose axes the result of an experiment or an analysis labels (``TableIndex.labels``, :func:`~tvbo.run.analysis.order.dependencies`) is fatal: the kit computes or stages that result, so the table could be converted only after it, on a node that holds no table, and a conversion now would read the result this machine holds, which its digest does not cover. An analysis whose arguments name a foreign file (:func:`~tvbo.run.analysis.digests.foreign_files`) stays out with every rule that reads it, and a warning names them and the conversion to read instead. An analysis that reads anything else (:func:`~tvbo.run.analysis.order.reads_outside_study`, an experiment the kit leaves out, or one whose fanned cells the kit does not gather, :func:`tvbo.run.workflow.outputs.gathers`) stays out, and an experiment of the kit that reads it is staged its container as before.

    *key_of* maps each spelling an experiment answers to (:func:`tvbo.specify.elaboration.references.experiment_ids`) to its kit key. Each rule is ``{rule_name, iri, output, experiments, analyses, reads_transform, block, retries, container, requirements, axes, gathers, cell_output}``: its rule name under *rule_prefix*, as the experiments' are, the IRI its container is recorded under (:func:`tvbo.run.study.recording.analysis_iri` of *owner*, :func:`tvbo.run.study.recording.study_id`), its container's file name, the kit keys of the experiments it waits for, the file names of the analysis containers it reads, staged conversions among them, whether it or a transient analysis it recomputes may read a ``used:`` transform, through a network it names too (:func:`reads_transform`), its Snakemake resources under its workflow block, the ``--set`` *overrides* and the block the kit's *profile* takes its defaults from (:func:`tvbo.run.workflow.planner.analysis_plan`), the retries and the image (:func:`tvbo.run.workflow.containers.run_container`) that workflow sets, the ``requirements`` it sets, which the kit's one environment then holds (:func:`tvbo.run.workflow.requirements.kit_requirements`), the axes of its sweep it fans into one rule per cell, whether a gather rule then lays the cells out into the container (:func:`tvbo.run.workflow.outputs.gathers`), and the path under the kit's results its rule writes: the container, or, when it fans any axis, each cell's.
    """
    from tvbo.report.figures.workflow import analyses_read
    from tvbo.run.analysis.container import container_path
    from tvbo.run.analysis.digests import foreign_files
    from tvbo.run.analysis.order import analysis_closure, dependencies, reads_outside_study, schedule
    from tvbo.specify.elaboration.analyses import analysis_name, is_persisted, study_analyses

    analyses, targets = study_analyses(study), study.targets
    by_name = {analysis_name(a): a for a in analyses}
    deps_of = {name: dependencies(a, source_dir, targets) for name, a in by_name.items()}
    outside = {name: reads_outside_study(a, targets) for name, a in by_name.items()}
    foreign = {name: foreign_files(a) for name, a in by_name.items()}

    def entry(name: str, rule_name: str | None = None) -> dict:
        return {"rule_name": rule_name, "iri": analysis_iri(owner, name), "output": container_path(name).name}

    def held(name: str) -> bool:
        return name in tables or is_persisted(by_name[name])

    conversions = {name: entry(name) for name, a in by_name.items() if slot_of(a, "table") is not None}
    tables = conversions.keys()
    readable = {ep["key"] for ep in exp_plans if gathers(ep) or all(a["parameter"] == SUBJECT_AXIS for a in ep["axes"])}
    rules: dict[str, dict] = {}
    staged = tables & (read | analyses_read(as_list(study.figures), conversions))
    left_out: dict[str, set[str]] = {}  # an analysis left out for the foreign files it reads -> the analyses that read them
    for analysis in (a for stage in schedule(analyses, source_dir, targets) for a in stage):
        name = analysis_name(analysis)
        if not is_persisted(analysis) or name in tables:
            continue
        closure = analysis_closure(analyses, [name], exists=held, source_dir=source_dir, targets=targets)
        upstream = {a for n in closure for a in deps_of[n]["analyses"]} - closure
        readers = {n for n in closure if foreign[n]} | {r for a in upstream for r in left_out.get(a, ())}
        if readers:
            left_out[name] = readers
            continue
        if any(outside[n] for n in closure):
            continue
        keys = {key_of.get(e) for n in closure for e in deps_of[n]["experiments"]}
        if not keys <= readable or not upstream <= rules.keys() | tables:
            continue
        staged |= upstream & tables
        try:
            spec, block, fanned = analysis_plan(study, analysis, overrides, profile)
        except ValueError as exc:
            raise StudyRunError(str(exc)) from exc
        rule = entry(name, f"{rule_prefix}ana_{rule_key(name)}")
        output = rule["output"]
        axes = [{"name": ax.name, "parameter": ax.parameter, "values": list(ax.values)} for ax in fanned]
        cells = {"axes": axes, "result_stem": output.removesuffix(".h5")}
        rules[name] = {
            **rule,
            "experiments": sorted(keys),
            "analyses": sorted(container_path(a).name for a in upstream),
            "reads_transform": any(reads_transform(by_name[n], source_dir=source_dir) for n in closure),
            "block": block,
            "retries": int(spec.get("retries") or 0),
            "container": run_container(spec, block),
            "requirements": required(study, spec, declared=[]),
            "axes": axes,
            "gathers": bool(axes),
            "cell_output": f"{output.removesuffix('_result.h5')}_cells/{cell_out_relpath(cells)}" if axes else output,
        }
    for reader in sorted(set().union(*left_out.values())):
        after = ", ".join(sorted(n for n, readers in left_out.items() if reader in readers and n != reader))
        logger.warning(
            f"analysis {reader!r} names {', '.join(foreign[reader])} in its arguments, a file only a foreign reader opens, so the kit leaves it out{f', and with it {after}, which read it' if after else ''}. "
            "Convert the file in a `table:` analysis and read that instead: `used: {analysis: <conversion>, output: <variable>}`."
        )
    for name in sorted(staged):
        results = [
            *(f"experiment {e}" for e in sorted(deps_of[name]["experiments"])),
            *(f"analysis {a!r}" for a in sorted(deps_of[name]["analyses"])),
        ]
        if results:
            raise StudyRunError(
                f"analysis {name!r} labels the axes of the table {slot_of(slot_of(by_name[name], 'table'), 'source')} from the result of {', '.join(results)}, which the kit computes or stages, so it could be converted only after that result, on a node, which would need the table there; converting it now would read whatever result this machine holds. Label its axes from the table itself."
            )
    return rules, {name: conversions[name] for name in staged}
