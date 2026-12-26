"""Writes the Snakemake kit of a study: a rule per experiment, analysis and figure."""

from __future__ import annotations

import json
import logging
from dataclasses import replace
from pathlib import Path

from tvbo.run.study.errors import StudyRunError
from tvbo.run.study.recording import study_id
from tvbo.run.study.selection import figure_code_modules
from tvbo.run.workflow.axes import experiment_key
from tvbo.run.workflow.config import as_plain_dict
from tvbo.run.workflow.kit.analyses import kit_analyses
from tvbo.run.workflow.kit.code import bundle_modules, kit_imports
from tvbo.run.workflow.kit.files import bundle_dataset, stage_reference_containers, stage_table_conversions
from tvbo.run.workflow.kit.frozen import (
    authoring_results,
    freeze_backend_script,
    freeze_experiment_spec,
    freeze_study_analyses,
    keep_unchanged_spec_times,
    spec_reads_transform,
    spec_stamps,
)
from tvbo.run.workflow.kit.names import STUDY_SPEC, file_safe, result_stem_of, rule_key, shard_axes, shard_stem, unsplittable
from tvbo.run.workflow.kit.refusals import (
    binds_a_kit_result,
    binds_per_subject,
    refuse_cells_run_otherwise,
    refuse_clashing_rules,
    refuse_per_subject_values_without_subjects,
    refuse_results_of_another_study,
)
from tvbo.run.workflow.kit.written import (
    read_from_the_study,
    render_template,
    write_env_files,
    write_readme,
    write_study_name,
)
from tvbo.run.workflow.outputs import gathers
from tvbo.run.workflow.planner import plan_under
from tvbo.run.workflow.requirements import kit_requirements
from tvbo.specify.elaboration.references import experiment_ids
from tvbo.specify.records import as_list, deep_merge
from tvbo.specify.sources.study_layout import spec_base

logger = logging.getLogger(__name__)


class StudyKit:
    """One Snakefile that gives each experiment of a study a job of its own, per subject and sweep cell where it fans them out, each analysis the kit can run (`kit_analyses`) a rule after the containers it reads, and each figure a rule after all of them.

    `write` freezes each experiment twice, as ``spec/<key>/experiment.yaml``, which a job renders, and as ``scripts/<key>.<ext>``, the code that spec renders. Each rule picks one when it runs from ``$TVBO_CODE_SOURCE``, *code_source* unless set. `text` writes nothing: its rules run ``tvbo run <spec> --experiment <id>``.

    An experiment has no frozen script where a job changes what is rendered: a fanned parameter or a whole-run cell, which each job pins on the record, an argument bound to the result of a rule of this kit, and one bound to a value per subject. Subjects, seeds and initial conditions reach a frozen script as arguments of the run.

    Args:
        study: The study, None for an experiment alone.
        experiments: Its experiments, as they run.
        study_key: The name the rules carry.
        spec: The document they were read from.
        backend: The backend asked for, None for the one each experiment declares.
        overrides: The ``--set`` assignments (`tvbo.run.workflow.config.Overrides`).
        code_source: What a job runs by default, ``spec`` or ``frozen``.
    """

    def __init__(self, study, experiments, study_key, *, spec: str, backend: str | None, overrides, code_source: str = "spec"):
        self.study, self.experiments, self.study_key = study, experiments, str(study_key)
        self.spec, self.backend, self.code_source = spec, backend, code_source
        self.overrides, modifiers = overrides.without("max_iterations", "smoke", "benchmark")
        self.max_iterations = modifiers.get("max_iterations") or (1 if modifiers.get("smoke") else None)
        self.benchmark = bool(modifiers.get("benchmark", True))
        self.key_of = {ref: file_safe(experiment_key(e)) for e in experiments for ref in experiment_ids(e)}
        self.plans, self.rules, self.block, self.written = [], [], {}, set()
        self.analyses, self.tables, self.bundled_code = {}, {}, False
        self.figures = as_list(getattr(study, "figures", None))
        self.figure_contexts, self.figure_modules, self.bundled_modules, self.figure_records = [], [], [], None

    @property
    def made(self) -> dict[str, dict]:
        """What the kit holds of the study's analyses, by name: the containers its rules write and those it carries converted."""
        return {**self.analyses, **self.tables}

    def text(self) -> str:
        """The Snakefile and the rules of the figures, for a run beside the study's own files."""
        self._plan_experiments(None, None)
        self._plan_figures(None)
        rules = [self._snakefile()]
        if self.figures:
            from tvbo.report.figures.workflow import emit_figure_rules

            rules.append(emit_figure_rules(self.figures, **self._figure_slots(None), include_all=True))
        return "\n".join(rules)

    def write(self, out_dir: Path, bundle_select: dict | None = None) -> Path:
        """Write the kit into *out_dir*, its dataset files picked by *bundle_select*. A spec that has not changed keeps the time it was written, so Snakemake reruns nothing for it."""
        out_dir.mkdir(parents=True, exist_ok=True)
        write_study_name(out_dir, self.experiments[0], self.spec)
        stamps = spec_stamps(out_dir)
        self._plan_experiments(out_dir, bundle_select)
        self._carry_what_is_read(out_dir)
        self._plan_figures(out_dir)
        (out_dir / "Snakefile").write_text(self._snakefile(), encoding="utf-8")
        logger.info(f"wrote Snakefile ({len(self.rules)} experiment rule(s))")
        self._write_surroundings(out_dir)
        if self.figures:
            self._write_figures(out_dir)
        keep_unchanged_spec_times(out_dir, stamps)
        return out_dir

    # ── the experiments ──────────────────────────────────────────────────

    def _plan_experiments(self, out_dir: Path | None, bundle_select: dict | None) -> None:
        """The rule of each experiment, its spec and script frozen into *out_dir* where one is given. The block of the first experiment that declares one is the profile's, since the partition and the account belong to the run."""
        for experiment in self.experiments:
            key = file_safe(experiment_key(experiment))
            plan = plan_under(
                self.study,
                experiment,
                self.overrides,
                study_key=self.study_key,
                backend=self.backend,
                engine="snakemake",
                source_spec=self.spec,
                experiment_selector=key,
            )
            self.block = self.block or (plan.engine_block or {})
            self.plans.append(plan)
            pinned = any(ax.whole_run or ax.kind == "parameters" for ax in plan.workflow_axes)
            bound = binds_a_kit_result(experiment, self.key_of) or binds_per_subject(experiment)
            if out_dir is None:
                read_from_the_study(plan)
                frozen = {
                    "spec_relpath": self.spec,
                    "select": key,
                    "inputs": [],
                    "scripts_relpath": None,
                    "reads_transform": False,
                }
            else:
                frozen = self._freeze(experiment, plan, key, out_dir, bundle_select, renders_per_job=pinned or bound)
            plan.cell_networks.clear()
            self.rules.append(
                self._rule(experiment, plan, key) | frozen | ({"code_source": "spec"} if pinned or bound else {})
            )
            self._refuse_ungatherable(experiment, plan, self.rules[-1])

    def _freeze(self, experiment, plan, key: str, out_dir: Path, bundle_select, *, renders_per_job: bool) -> dict:
        """Freeze *experiment* into ``spec/<key>/`` with the dataset files and the modules it reads and, unless each job renders its own run, the script the spec renders. A rule declares every file of ``spec/<key>/`` as its input, so Snakemake reruns it when one changes."""
        place = out_dir / "spec" / key
        place.mkdir(parents=True, exist_ok=True)
        spec = place / "experiment.yaml"
        bundle_root = bundle_dataset(experiment, out_dir, place, bundle_select, self.written)
        self.bundled_code |= freeze_experiment_spec(
            experiment, spec, out_dir, workflow_spec=plan.workflow_spec, bundle_root=bundle_root, written=self.written
        )
        refuse_results_of_another_study(experiment)
        if any(ax.whole_run for ax in plan.workflow_axes):
            refuse_cells_run_otherwise(experiment, spec, key, plan.cell_networks)
        script = None
        if renders_per_job:
            refuse_per_subject_values_without_subjects(experiment)
            logger.info(f"experiment {key}: each job renders its own run, so no script is frozen")
        else:
            script = freeze_backend_script(spec, authoring_results(experiment), out_dir, plan.backend.key, key)
            logger.info(f"froze experiment {key} ({len(plan.workflow_axes)} fan-out axes)")
        return {
            "spec_relpath": f"spec/{key}/experiment.yaml",
            "select": None,
            "inputs": sorted(str(f.relative_to(out_dir)) for f in place.rglob("*") if f.is_file()),
            "scripts_relpath": script,
            "reads_transform": spec_reads_transform(place),
        }

    def _rule(self, experiment, plan, key: str) -> dict:
        """What ``study.smk.mako`` writes the rule of *experiment* from. Its name carries the study, which Snakemake's Slurm plugin shows in the queue."""
        study, own = rule_key(self.study_key), rule_key(key)
        whole_run = any(ax.whole_run for ax in plan.workflow_axes)
        axes = [{"name": ax.name, "parameter": ax.parameter, "values": list(ax.values)} for ax in plan.workflow_axes]
        return {
            "key": key,
            "rule_name": f"exp_{own}" if study == own else f"{study}_exp_{own}",
            "code_source": self.code_source,
            "binds_arguments": bool(experiment.bound_arguments()),
            "backend": self.backend if whole_run else plan.backend.key,
            "max_iterations": self.max_iterations,
            "benchmark": self.benchmark,
            "out_dir": plan.out_dir,
            "reference_root": plan.reference_root,
            "result_stem": result_stem_of(experiment),
            "shard_stem": shard_stem(experiment),
            "container": plan.container,
            "needs_env_layer": plan.needs_env_layer,
            "extras_venv": plan.container_extras_venv,
            "block": plan.engine_block or {},
            "cell_blocks": plan.cell_blocks,
            "retries": int(plan.retries or 0),
            "axes": axes or shard_axes(plan, experiment),
            "vectorized": bool(plan.vectorize_axes),
            "whole_run": whole_run,
            "cohort_subjects": list(plan.cohort_subjects),
            "cohort_result_files": list(plan.cohort_result_files),
            "depends_on": [self.key_of.get(str(d), file_safe(str(d))) for d in plan.depends_on],
        }

    @staticmethod
    def _refuse_ungatherable(experiment, plan, rule: dict) -> None:
        """Refuse a sweep whose jobs cannot be gathered into what one run of it writes. A whole-run cell is the experiment pinned on its point, every other sweep of it whole, as a local run has it."""
        reason = unsplittable(experiment) if gathers(rule) and not rule["whole_run"] else None
        if reason:
            raise StudyRunError(
                f"experiment {rule['key']}: the kit fans {', '.join(ax.parameter for ax in plan.workflow_axes)} while the rest of the sweep runs inside each job, but {reason}, so the jobs cannot be gathered into what a run of the whole sweep writes. Vectorise every axis, or split the experiment."
            )

    # ── the analyses and what is read ────────────────────────────────────

    def _carry_what_is_read(self, out_dir: Path) -> None:
        """The analyses as rules, and the containers the kit reads and does not write staged into *out_dir*. An analysis writes into the results of the kit, so it is a rule only where every experiment reads from there and the study is a file its analyses can be frozen from."""
        referenced = [list(getattr(e, "referenced_analyses", list)()) for e in self.experiments]
        one_root = all(rule["reference_root"] == self.rules[0]["out_dir"] for rule in self.rules)
        if one_root and getattr(self.study, "_source_file", None):
            self.analyses, self.tables = kit_analyses(
                self.study,
                set().union(*referenced),
                self.rules,
                self.key_of,
                spec_base(self.spec),
                rule_prefix=f"{rule_key(self.study_key)}_",
                owner=study_id(self.study, self.spec),
                overrides=self.overrides.values,
                profile=self.block,
            )
        if self.tables:
            results = out_dir / self.rules[0]["out_dir"]
            stage_table_conversions(self.study, self.spec, list(self.tables), results, self.written)
        for rule, experiment, plan, names in zip(self.rules, self.experiments, self.plans, referenced, strict=True):
            rule["analyses"] = [self.made[name]["output"] for name in names if name in self.made]
            staged: list[Path] = []
            stage_reference_containers(
                experiment,
                out_dir / plan.out_dir,
                plan.depends_on,
                in_kit=self.key_of,
                written=self.written,
                made=self.made,
                placed=staged,
            )
            rule["inputs"] = sorted({*rule["inputs"], *(str(f.relative_to(out_dir)) for f in staged)})
        if self.analyses:
            self.bundled_code |= freeze_study_analyses(self.study, self.study_key, out_dir)
            logger.info(f"froze {STUDY_SPEC}: {len(self.analyses)} analysis rule(s), {', '.join(self.analyses)}")

    # ── the figures ──────────────────────────────────────────────────────

    def _figure_slots(self, out_dir: Path | None) -> dict:
        """What every writer of the figure rules takes: where their containers resolve, their workflow with the ``--set`` assignments in, and what the kit makes."""
        source = getattr(self.study, "_source_file", None)
        return {
            "base_dir": str(Path(source).parent) if source else str(out_dir or ""),
            "workflow": deep_merge(as_plain_dict(getattr(self.study, "workflow", None)), self.overrides.values),
            "exp_plans": self.rules,
            "bundled_code": self.bundled_code,
            "records": self.figure_records,
            **({"contexts": self.figure_contexts} if self.figure_contexts else {}),
        }

    def _plan_figures(self, out_dir: Path | None) -> None:
        """The rule of each figure. One that reads a container this kit does not make stays out of the default target."""
        source = getattr(self.study, "_source_file", None)
        if out_dir is not None:
            self.figure_modules = figure_code_modules(self.figures)
            self.bundled_modules = bundle_modules(self.figure_modules, out_dir) if self.figure_modules else []
        if self.bundled_modules:
            self.bundled_code = True
            logger.info(f"bundled figure modules → code/: {', '.join(self.bundled_modules)}")
        if not self.figures:
            return
        from tvbo.report.figures.workflow import figure_contexts, figure_records

        self.figure_records = figure_records(source) if source and out_dir is not None else None
        slots = self._figure_slots(out_dir)
        self.figure_contexts = figure_contexts(self.figures, **slots, kit_analyses=self.made, profile=self.block)
        stranded = [context["name"] for context in self.figure_contexts if not context["kit_satisfiable"]]
        if stranded:
            logger.info(
                f"{len(stranded)} figure(s) read containers this kit does not produce and are excluded from the default target (run by name where those containers live): {', '.join(stranded)}"
            )

    def _write_figures(self, out_dir: Path) -> None:
        """The declaration and the plot script of each figure, and their rules, which the Snakefile includes."""
        from tvbo.report.figures.workflow import FIGURE_RULES, write_figure_kit

        write_figure_kit(
            self.figures, out_dir=out_dir, **self._figure_slots(out_dir), include_all=True, kit_analyses=self.made
        )
        with (out_dir / "Snakefile").open("a", encoding="utf-8") as snakefile:
            snakefile.write(f'\n\ninclude: "{FIGURE_RULES.as_posix()}"\n')
        scripts = sum(1 for context in self.figure_contexts if context["script"])
        logger.info(f"wrote {FIGURE_RULES} + {scripts} figure plot script(s) (run: `snakemake all_figures`)")

    # ── the kit ──────────────────────────────────────────────────────────

    def _head(self):
        """The plan the kit's one environment, profile and container are written from: the first experiment's, with what every rule needs."""
        needed = [package for rule in self.analyses.values() for package in rule["requirements"]]
        return replace(self.plans[0], requirements=kit_requirements(self.plans, needed))

    def _snakefile(self) -> str:
        """The Snakefile. An analysis rule runs in the kit's environment unless its own block names another."""
        head = self._head()
        for rule in self.analyses.values():
            rule["needs_env_layer"] = replace(head, engine_block=rule["block"]).needs_env_layer
            rule["extras_venv"] = head.container_extras_venv
        refuse_clashing_rules(self.rules, self.analyses, self.figure_contexts)
        transforms = any(rule["reads_transform"] for rule in [*self.rules, *self.analyses.values()])
        return render_template(
            "study.smk.mako",
            exp_plans=self.rules,
            kit_analyses=self.analyses,
            study_spec=STUDY_SPEC,
            block=self.block,
            bundled_code=self.bundled_code,
            code_modules=kit_imports(self.figure_modules, self.bundled_modules) if transforms else [],
            figure_outputs=[context["output"] for context in self.figure_contexts if context["kit_satisfiable"]],
        )

    def _write_surroundings(self, out_dir: Path) -> None:
        """The environment files, the profile and the README. Snakemake hands Apptainer one set of arguments per run, so experiments that bind other paths than the first are named in a warning; it carries ``--nv`` when any rule uses a GPU."""
        head = self._head()
        layered = any(rule["needs_env_layer"] for rule in [*self.rules, *self.analyses.values()])
        write_env_files(out_dir, head, setup=layered)
        declared = (head.container_binds, head.container_args)
        apart = sorted({p.experiment_key for p in self.plans[1:] if (p.container_binds, p.container_args) != declared})
        if apart:
            logger.warning(
                f"experiments {', '.join(apart)} declare container_binds/container_args differing from {head.experiment_key}'s; Snakemake applies one --apptainer-args per run, so {head.experiment_key}'s are used for all rules. Emit those experiments as their own kit if they need different binds."
            )
        _write_snakemake_profile(out_dir, self.block, plan=replace(head, gpu=any(p.gpu for p in self.plans)))
        layout = "spec/<experiment>/experiment.yaml"
        write_readme(out_dir, engine="snakemake", plans=self.plans, script_relpath=None, spec_layout=layout)


def _write_snakemake_profile(out_dir: Path, block: dict, plan=None) -> None:
    """Ship a SLURM profile so the kit runs from a login node with one command.

    Snakemake 8+/9 submits to the scheduler via an executor plugin: the lightweight ``snakemake`` process runs on the login node and dispatches each rule as its own SLURM job (with the per-rule ``resources:`` in the Snakefile). The profile carries the compute-environment settings — ``executor: slurm``, the concurrent-jobs cap, and the cluster-identity default-resources (partition/account) that don't belong in the workflow definition. Run: ``snakemake --profile profile`` from the kit dir.

    The concurrent-jobs cap comes from the workflow block's ``jobs`` (100 when unset), beside the partition and account it belongs with: a site's queue limit is a property of the run, and a 1000-subject fan-out throttled to a baked-in 100 is a silent slowdown with nothing in the recipe to change.
    """
    _container_args = getattr(plan, "container_exec_flags", "") or ""
    text = render_template(
        "profile.yaml.mako",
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
    logger.info("wrote profile/config.yaml (SLURM executor — `snakemake --profile profile`)")
