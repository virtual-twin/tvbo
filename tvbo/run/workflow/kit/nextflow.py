"""Writes the Nextflow kit of a study: one pipeline and the configuration beside it."""

from __future__ import annotations

import logging
from pathlib import Path

from tvbo.run.study.errors import StudyRunError
from tvbo.run.workflow.kit.figures import freeze_figures
from tvbo.run.workflow.kit.names import STUDY_SPEC
from tvbo.run.workflow.kit.processes import processes
from tvbo.run.workflow.kit.refusals import refuse_unrendered_nextflow_slots
from tvbo.run.workflow.kit.study import StudyKit
from tvbo.run.workflow.kit.written import render_kit_template

logger = logging.getLogger(__name__)


class NextflowKit(StudyKit):
    """The kit of a study as one ``main.nf``, a process per experiment, gather, analysis and figure whose every input the kit makes (`tvbo.run.workflow.kit.processes`)."""

    engine = "nextflow"
    container_call = "Nextflow passes one singularity.runOptions"
    stranded = "the pipeline leaves them out"

    def _check_block(self, block: dict) -> None:
        """Refuse a block with a slot the pipeline states nowhere."""
        refuse_unrendered_nextflow_slots(block)

    def _text(self) -> str:
        """The pipeline alone."""
        return self._pipeline(self._processes(None))

    def _write_engine_files(self, out_dir: Path) -> None:
        """The figures' declarations and scripts first, since each task's hash holds the content of what it reads, then the pipeline, the environment and the configuration."""
        if self.kit_figures:
            self._freeze_figures(out_dir)
        found = self._processes(out_dir)
        (out_dir / "main.nf").write_text(self._pipeline(found), encoding="utf-8")
        flags = self._write_shared_files(out_dir).container_exec_flags
        in_image = any("container" in process["directives"] for process in found)
        config = render_kit_template(
            "nextflow.config.mako", processes=found, container_flags=flags if in_image else None, trace=self.benchmark
        )
        (out_dir / "nextflow.config").write_text(config, encoding="utf-8")
        logger.info(f"wrote main.nf + nextflow.config ({len(found)} process(es))")

    def _freeze_figures(self, out_dir: Path) -> None:
        """What the render of each figure the kit draws reads."""
        drawn = [
            figure for figure, context in zip(self.figures, self.figure_contexts, strict=True) if context["kit_satisfiable"]
        ]
        base_dir = self._figure_slots(out_dir)["base_dir"]
        freeze_figures(
            drawn,
            base_dir,
            out_dir,
            self.kit_figures,
            self.figure_records,
            self.rules,
            self.made,
            self.head.out_dir,
        )

    def _processes(self, root: Path | None) -> list[dict]:
        """Every process, each after those it waits for; *root* is the written kit, whose files the tasks' hashes hold."""
        try:
            return processes(
                self.rules,
                self.analyses,
                self.made,
                self.kit_figures,
                STUDY_SPEC,
                self.code_modules,
                self.bundled_code,
                root,
                results_dir=self.head.out_dir,
            )
        except ValueError as exc:
            raise StudyRunError(str(exc)) from exc

    def _pipeline(self, found: list[dict]) -> str:
        """``main.nf``, headed by what the kit runs."""
        runs = {
            "experiments": [rule["key"] for rule in self.rules],
            "analyses": list(self.analyses),
            "figures": [context["name"] for context in self.kit_figures],
        }
        heading = [f"{kind:<11} : {', '.join(names)}" for kind, names in runs.items() if names]
        return render_kit_template("main.nf.mako", processes=found, heading=heading)
