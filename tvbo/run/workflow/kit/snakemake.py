"""Writes the Snakemake kit of a study: a Snakefile, the rules of its figures and the profile that submits them."""

from __future__ import annotations

import json
import logging
from pathlib import Path

from tvbo.run.workflow.kit.figures import emit_figure_rules, write_figure_kit
from tvbo.run.workflow.kit.names import FIGURE_RULES, STUDY_SPEC
from tvbo.run.workflow.kit.study import StudyKit
from tvbo.run.workflow.kit.written import render_kit_template
from tvbo.run.workflow.outputs import KIT_FILES, carried_files

logger = logging.getLogger(__name__)


class SnakemakeKit(StudyKit):
    """The kit of a study as one Snakefile, a rule per experiment, gather and analysis, which includes the rules of the figures."""

    engine = "snakemake"
    container_call = "Snakemake applies one --apptainer-args"
    stranded = "are excluded from the default target (run by name where those containers live)"

    def _text(self) -> str:
        """The Snakefile and the rules of the figures after it."""
        rules = [self._snakefile()]
        if self.figures:
            rules.append(emit_figure_rules(self.figures, **self._figure_slots(None), include_all=True))
        return "\n".join(rules)

    def _write_engine_files(self, out_dir: Path) -> None:
        """The Snakefile, the environment, the profile and the rules of the figures with what each reads. The profile carries ``--nv`` when any rule uses a GPU."""
        (out_dir / "Snakefile").write_text(self._snakefile(self._watched(out_dir)), encoding="utf-8")
        logger.info(f"wrote Snakefile ({len(self.rules)} experiment rule(s))")
        write_profile(out_dir, self.block, self._write_shared_files(out_dir))
        if self.figures:
            self._write_figures(out_dir)

    def _watched(self, out_dir: Path) -> list[str]:
        """The files the kit at *out_dir* carries that Snakemake can watch, which every figure rule then takes as input through `KIT_FILES`, as the Snakefile's own rules do."""
        held = carried_files(out_dir)
        watched = [file for file in held if not {"{", "}"} & set(file)]
        if len(watched) < len(held):
            logger.warning(
                f"Snakemake reads a brace in a file name as a wildcard, so no rule runs again when one of these changes; rename them: {', '.join(sorted({*held} - {*watched}))}"
            )
        if watched:
            for context in self.figure_contexts:
                context["inputs"].append({"raw": True, "value": repr(KIT_FILES)})
        return watched

    def _snakefile(self, carried=()) -> str:
        """The rules of the experiments and the analyses, run again when one of the *carried* files changes."""
        return render_kit_template(
            "study.smk.mako",
            carried=list(carried),
            exp_plans=self.rules,
            kit_analyses=self.analyses,
            study_spec=STUDY_SPEC,
            results_dir=self.head.out_dir,
            block=self.block,
            bundled_code=self.bundled_code,
            code_modules=self.code_modules,
            figure_outputs=[context["output"] for context in self.kit_figures],
        )

    def _write_figures(self, out_dir: Path) -> None:
        """The declaration and the plot script of each figure, and their rules, which the Snakefile includes."""
        write_figure_kit(
            self.figures,
            out_dir=out_dir,
            **self._figure_slots(out_dir),
            include_all=True,
            kit_analyses=self.made,
            results_dir=self.head.out_dir,
        )
        with (out_dir / "Snakefile").open("a", encoding="utf-8") as snakefile:
            snakefile.write(f'\n\ninclude: "{FIGURE_RULES.as_posix()}"\n')
        scripts = sum(1 for context in self.figure_contexts if context["script"])
        logger.info(f"wrote {FIGURE_RULES} + {scripts} figure plot script(s) (run: `snakemake all_figures`)")


def write_profile(out_dir: Path, block: dict, plan) -> None:
    """Ship a SLURM profile so the kit runs from a login node with one command.

    Snakemake 8+/9 submits to the scheduler via an executor plugin: the lightweight ``snakemake`` process runs on the login node and dispatches each rule as its own SLURM job (with the per-rule ``resources:`` in the Snakefile). The profile carries the compute-environment settings — ``executor: slurm``, the concurrent-jobs cap, and the cluster-identity default-resources (partition/account) that don't belong in the workflow definition. Run: ``snakemake --profile profile`` from the kit dir.

    The concurrent-jobs cap comes from the workflow block's ``jobs`` (100 when unset), beside the partition and account it belongs with: a site's queue limit is a property of the run, and a 1000-subject fan-out throttled to a baked-in 100 is a silent slowdown with nothing in the recipe to change.
    """
    text = render_kit_template(
        "profile.yaml.mako",
        jobs=int(block.get("jobs") or 100),
        container=plan.container,
        container_args=plan.container_exec_flags,
        # YAML 1.2 is a JSON superset, so a JSON string literal is always a valid — and correctly escaped — YAML scalar. container_args is free-form, so it may contain the quote that would otherwise terminate the scalar early.
        container_args_yaml=json.dumps(plan.container_exec_flags),
        partition=block.get("partition"),
        account=block.get("account"),
        retries=1,
    )
    prof = out_dir / "profile"
    prof.mkdir(parents=True, exist_ok=True)
    (prof / "config.yaml").write_text(text, encoding="utf-8")
    logger.info("wrote profile/config.yaml (SLURM executor — `snakemake --profile profile`)")
