"""Plans the kit of a study, a rule per experiment, analysis and figure, and writes what every workflow engine shares of it."""

from __future__ import annotations

import logging
from dataclasses import replace
from pathlib import Path

from tvbo.run.analysis.digests import networks_read_once, tree_files
from tvbo.run.axes import SUBJECT_AXIS
from tvbo.run.requirements import kit_requirements
from tvbo.run.study.errors import StudyRunError
from tvbo.run.study.recording import study_id
from tvbo.run.study.selection import figure_code_modules
from tvbo.run.workflow.config import as_plain_dict, merge_workflow_spec
from tvbo.run.workflow.containers import setup_image, shared_container
from tvbo.run.workflow.kit.analyses import kit_analyses
from tvbo.run.workflow.kit.code import bundle_modules, kit_imports
from tvbo.run.workflow.kit.figures import figure_contexts, figure_records
from tvbo.run.workflow.kit.files import (
    bundle_dataset,
    file_stamps,
    keep_unchanged_times,
    stage_reference_containers,
    stage_table_conversions,
)
from tvbo.run.workflow.kit.frozen import (
    authoring_results,
    freeze_backend_script,
    freeze_experiment_spec,
    freeze_study_analyses,
    frozen_files,
    spec_reads_transform,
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
    write_env_files,
    write_readme,
    write_study_name,
)
from tvbo.run.workflow.outputs import gathers
from tvbo.run.workflow.planner import plan_under, study_plan
from tvbo.specify.elaboration.references import experiment_ids, experiment_key
from tvbo.specify.records import as_list, deep_merge
from tvbo.specify.sources.study_layout import spec_base

logger = logging.getLogger(__name__)


class StudyKit:
    """One pipeline that gives each experiment of a study a job of its own, per subject and sweep cell where it fans them out, each analysis the kit can run (`kit_analyses`) a rule after the containers it reads, and each figure a rule after all of them. A study that declares no experiment gives the kit of its analyses and figures.

    A class of an engine (`tvbo.run.workflow.kit.snakemake.SnakemakeKit`, `tvbo.run.workflow.kit.nextflow.NextflowKit`) names itself in `engine` and writes the engine's own files from the plan: `_text` and `_write_engine_files`.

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
        subject_details: Whether the kit carries all the study states of its subjects and cohorts, not only what its runs compute from.
    """

    engine: str
    """The workflow engine the kit is written for."""

    container_call: str
    """How the engine starts the containers of a run, for the warning that every rule shares one set of binds."""

    stranded: str
    """What becomes of a figure that reads a container the kit does not make."""

    def __init__(
        self,
        study,
        experiments,
        study_key,
        *,
        spec: str,
        backend: str | None,
        overrides,
        code_source: str = "spec",
        subject_details: bool = False,
    ):
        self.study, self.experiments, self.study_key = study, experiments, str(study_key)
        self.spec, self.backend, self.code_source = spec, backend, code_source
        self.subject_details = subject_details
        self.overrides, modifiers = overrides.without("max_iterations", "smoke", "benchmark")
        self.max_iterations = modifiers.get("max_iterations", 1 if modifiers.get("smoke") else None)
        self.benchmark = bool(modifiers.get("benchmark", True))
        self.key_of = {ref: file_safe(experiment_key(e)) for e in experiments for ref in experiment_ids(e)}
        self.plans, self.rules, self.block, self.written = [], [], {}, set()
        self.analyses, self.tables, self.bundled_code = {}, {}, False
        self.figures = as_list(getattr(study, "figures", None))
        self.figure_contexts, self.figure_modules, self.bundled_modules, self.figure_records = [], [], [], None
        self.head = None

    @property
    def made(self) -> dict[str, dict]:
        """What the kit holds of the study's analyses, by name: the containers its rules write and those it carries converted."""
        return {**self.analyses, **self.tables}

    @property
    def kit_figures(self) -> list[dict]:
        """The contexts of the figures whose every input the kit makes."""
        return [context for context in self.figure_contexts if context["kit_satisfiable"]]

    def text(self) -> str:
        """What the engine runs, for a run beside the study's own files."""
        self._plan(None, None)
        return self._text()

    def write(self, out_dir: Path, bundle_select: dict | None = None) -> Path:
        """Write the kit into *out_dir*, its dataset files picked by *bundle_select*. A frozen file that has not changed keeps the time it was written, so Snakemake reruns nothing for it."""
        out_dir.mkdir(parents=True, exist_ok=True)
        write_study_name(out_dir, self.study or self.experiments[0], self.spec)
        stamps = file_stamps(frozen_files(out_dir))
        self._plan(out_dir, bundle_select)
        self._write_engine_files(out_dir)
        keep_unchanged_times(stamps)
        return out_dir

    def _text(self) -> str:
        """The planned kit as the engine reads it."""
        raise NotImplementedError

    def _write_engine_files(self, out_dir: Path) -> None:
        """Write what only this engine reads into *out_dir*."""
        raise NotImplementedError

    def _check_block(self, block: dict) -> None:
        """Refuse a rule's engine *block* that asks for what the engine's files cannot state."""

    @networks_read_once()
    def _plan(self, out_dir: Path | None, bundle_select: dict | None) -> None:
        """Every rule of the kit, what the rules read frozen into *out_dir* where one is given."""
        self._plan_experiments(out_dir, bundle_select)
        self.head = self.plans[0] if self.plans else self._study_plan()
        self.block = self.block or self.head.engine_block
        if out_dir is not None:
            self._carry_what_is_read(out_dir)
        self._plan_figures(out_dir)
        self._refuse_empty(out_dir is not None)
        self._settle_environment()
        refuse_clashing_rules(self.rules, self.analyses, self.figure_contexts)
        for rule in [*self.analyses.values(), *self.figure_contexts]:
            self._check_block(rule["block"])

    def _study_plan(self):
        """What the kit's own files and its analysis rules take their settings from where the study declares no experiment."""
        return study_plan(
            self.study,
            study_key=self.study_key,
            workflow_spec=deep_merge(merge_workflow_spec(self.study), self.overrides.values),
            overrides=self.overrides.records,
            source_spec=self.spec,
            engine=self.engine,
        )

    def _refuse_empty(self, written: bool) -> None:
        """Refuse a kit that would run nothing, one that is not *written* freezing no analysis."""
        if self.rules or self.analyses or self.kit_figures:
            return
        why = (
            "it declares no experiment, and none of its analyses or figures can run in a kit, which holds only what the study itself computes or converts. Run it with `tvbo run`."
            if written or not getattr(self.study, "analyses", None)
            else "--stdout writes no kit, which a study's analyses run from. Leave out --stdout."
        )
        raise StudyRunError(f"study {self.study_key!r} gives a kit nothing to run: {why}")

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
                engine=self.engine,
                source_spec=self.spec,
                experiment_selector=key,
            )
            self._check_block(plan.engine_block)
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
        """Freeze *experiment* into ``spec/<key>/`` with the dataset files and the modules it reads and, unless each job renders its own run, the script the spec renders. A rule declares every file of ``spec/<key>/`` and the script as its input, so Snakemake reruns it when one changes."""
        place = out_dir / "spec" / key
        place.mkdir(parents=True, exist_ok=True)
        spec = place / "experiment.yaml"
        bundle_root = bundle_dataset(experiment, out_dir, place, bundle_select, self.written)
        self.bundled_code |= freeze_experiment_spec(
            experiment,
            spec,
            out_dir,
            workflow_spec=plan.workflow_spec,
            bundle_root=bundle_root,
            written=self.written,
            subject_details=self.subject_details,
        )
        refuse_results_of_another_study(experiment)
        if any(ax.whole_run for ax in plan.workflow_axes):
            refuse_cells_run_otherwise(experiment, spec, key, plan.cell_networks)
        script = None
        if renders_per_job:
            refuse_per_subject_values_without_subjects(experiment)
            logger.info(f"experiment {key}: each job renders its own run, so no script is frozen")
        else:
            results = authoring_results(experiment)
            script = freeze_backend_script(spec, results, out_dir, plan.backend.key, key, self.written)
            logger.info(f"froze experiment {key} ({len(plan.workflow_axes)} fan-out axes)")
        return {
            "spec_relpath": f"spec/{key}/experiment.yaml",
            "select": None,
            "inputs": [
                *sorted(str(f.relative_to(out_dir)) for f in tree_files(place)),
                *([script] if script else []),
            ],
            "scripts_relpath": script,
            "reads_transform": spec_reads_transform(place),
        }

    def _rule(self, experiment, plan, key: str) -> dict:
        """What the engine writes the rule of *experiment* from. Its name carries the study, which Snakemake's Slurm plugin shows in the queue."""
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
        fanned_whole = not plan.vectorize_axes and any(ax.parameter != SUBJECT_AXIS for ax in plan.workflow_axes)
        reason = unsplittable(experiment) if not rule["whole_run"] and (fanned_whole or gathers(rule)) else None
        if reason:
            raise StudyRunError(
                f"experiment {rule['key']}: the kit fans {', '.join(ax.parameter for ax in plan.workflow_axes)} into jobs of their own, but {reason}, so the jobs would not write what a run of the whole sweep writes. Vectorise every axis on a backend that can, such as tvboptim, or split the experiment."
            )

    # ── the analyses and what is read ────────────────────────────────────

    def _carry_what_is_read(self, out_dir: Path) -> None:
        """The analyses as rules, and the containers the kit reads and does not write staged into *out_dir*. An analysis writes into the results of the kit, so it is a rule only where every experiment reads from there and the study is a file its analyses can be frozen from."""
        referenced = [list(getattr(e, "referenced_analyses", list)()) for e in self.experiments]
        one_root = all(rule["reference_root"] == self.head.out_dir for rule in self.rules)
        if not one_root and getattr(self.study, "analyses", None):
            logger.warning(
                "the kit leaves out every analysis: its experiments write into different directories, and an analysis rule reads one. Give them one `workflow.out_dir`."
            )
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
                engine=self.engine,
            )
        if self.tables:
            results = out_dir / self.head.out_dir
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
                subject_details=self.subject_details,
            )
            rule["inputs"] = sorted({*rule["inputs"], *(str(f.relative_to(out_dir)) for f in staged)})
        if self.analyses:
            self.bundled_code |= freeze_study_analyses(self.study, self.study_key, out_dir)
            logger.info(f"froze {STUDY_SPEC}: {len(self.analyses)} analysis rule(s), {', '.join(self.analyses)}")

    # ── the figures ──────────────────────────────────────────────────────

    def _figure_slots(self, out_dir: Path | None) -> dict:
        """What every reader of the figures takes: where their containers resolve, their workflow with the ``--set`` assignments in, and what the kit makes."""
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
        """The rule of each figure. One that reads a container this kit does not make is no part of what the kit runs by default."""
        source = getattr(self.study, "_source_file", None)
        if out_dir is not None:
            self.figure_modules = figure_code_modules(self.figures)
            self.bundled_modules = bundle_modules(self.figure_modules, out_dir) if self.figure_modules else []
        if self.bundled_modules:
            self.bundled_code = True
            logger.info(f"bundled figure modules → code/: {', '.join(self.bundled_modules)}")
        if not self.figures:
            return
        self.figure_records = figure_records(source) if source and out_dir is not None else None
        slots = self._figure_slots(out_dir)
        self.figure_contexts = figure_contexts(
            self.figures,
            **slots,
            kit_analyses=self.made,
            profile=self.block,
            engine=self.engine,
            results_dir=self.head.out_dir,
        )
        stranded = [context["name"] for context in self.figure_contexts if not context["kit_satisfiable"]]
        if stranded:
            logger.info(
                f"{len(stranded)} figure(s) read containers this kit does not produce and {self.stranded}: {', '.join(stranded)}"
            )

    # ── the environment ──────────────────────────────────────────────────

    def _settle_environment(self) -> None:
        """The plan the kit's one environment and container are written from, with what every rule needs, and whether each analysis rule runs in that environment, which it does unless its own block names another."""
        needed = [package for rule in self.analyses.values() for package in rule["requirements"]]
        self.head = replace(self.head, requirements=kit_requirements(self.plans or [self.head], needed))
        for rule in self.analyses.values():
            rule["needs_env_layer"] = replace(self.head, engine_block=rule["block"]).needs_env_layer
            rule["extras_venv"] = self.head.container_extras_venv

    @property
    def code_modules(self) -> list[str]:
        """The figure modules the kit carries that a rule reading a ``used:`` transform imports, none where no rule does."""
        transforms = any(rule["reads_transform"] for rule in [*self.rules, *self.analyses.values()])
        return kit_imports(self.figure_modules, self.bundled_modules) if transforms else []

    def _write_shared_files(self, out_dir: Path):
        """Write the environment files and the README, and return the plan every container call is made from (`shared_container`), which holds a GPU when any rule uses one. ``setup.sh`` is written where a rule prepends the environment it builds."""
        rules = [*self.rules, *self.analyses.values()]
        declared = [
            *((f"experiment {plan.experiment_key}", vars(plan)) for plan in self.plans),
            *((f"analysis {name}", rule) for name, rule in self.analyses.items()),
            *((f"figure {context['name']}", context) for context in self.figure_contexts),
        ]
        head = replace(
            shared_container(self.head, declared, self.container_call),
            gpu=any(plan.gpu for plan in self.plans) or any(rule["gpu"] for rule in self.analyses.values()),
        )
        built_on = replace(head, container=setup_image(rules, self.head.container))
        write_env_files(out_dir, built_on, setup=any(rule["needs_env_layer"] for rule in rules))
        write_readme(
            out_dir,
            engine=self.engine,
            plans=self.plans,
            script_relpath=None,
            spec_layout="spec/<experiment>/experiment.yaml" if self.plans else STUDY_SPEC,
            head=head,
            analyses=self.analyses,
        )
        return head
