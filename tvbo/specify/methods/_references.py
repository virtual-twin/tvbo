"""What the references of a record name. A base of the records that read other runs, analyses and cohorts, not a behaviour itself, so it attaches to nothing by name."""

from __future__ import annotations


class Referencing:
    """The experiments, cohorts and analyses the ``used:`` references of a record (`declared_references`) read, in declaration order."""

    def _referenced(self, where: str) -> list[str]:
        """The distinct names the references give for *where*, ``experiment``, ``cohort`` or ``analysis``."""
        return list(dict.fromkeys(str(name) for ref in self.declared_references() if (name := getattr(ref, where, None))))

    def referenced_experiments(self) -> list[str]:
        """The experiments whose results a reference reads."""
        return self._referenced("experiment")

    def referenced_cohorts(self) -> list[str]:
        """The cohorts a reference names, whichever of their members it reads: the ones a kit has to carry."""
        return self._referenced("cohort")

    def per_subject_cohorts(self) -> list[str]:
        """The cohorts a reference reads the running subject's own member of (:func:`tvbo.specify.sources.cohort.follows_run`). A run's subject has to belong to all of them, so they narrow the fan-out; a reference pinned to named members reads those whichever subject runs and narrows nothing."""
        from tvbo.specify.sources.cohort import follows_run

        return list(dict.fromkeys(str(ref.cohort) for ref in self.declared_references() if follows_run(ref)))

    def referenced_analyses(self) -> list[str]:
        """The analyses whose containers a reference reads, so a run needs them under its results directory."""
        return self._referenced("analysis")
