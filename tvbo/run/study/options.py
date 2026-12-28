"""What a run is asked for, and where its results go."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tvbo.specify.sources.study_layout import spec_base, study_path


@dataclass(frozen=True)
class RunOptions:
    """How each experiment of one run executes and saves; the recipe itself is never modified.

    The defaults run the recipe as written and save its recorded outputs compressed. Each field is the `tvbo run` flag named beside it.

    Attributes:
        backend: Backend for every experiment, over each one's declared `execution.backend` (`--backend`).
        overrides: `(dotted.path, value)` assignments applied to each experiment before it runs (`--set`).
        pins: `(axis parameter, value)` pairs, each setting that parameter and dropping its exploration axis, or for `<parameter>[<element>]` holding that one element while the others keep sweeping (`--pin`).
        max_iterations: Cap on every algorithm's and stage's `n_iterations` (`--max-iterations`, `--smoke`).
        duration: `integration.duration` in ms (`--duration`).
        subject: Active subject of a per-subject dataset experiment (`--subject`).
        session: Active session of that subject, for a subject whose data has several (`--session`).
        results_root: Where a `from_experiment` warm start looks for its source run, in place of this run's results directory (`--results-root`).
        rendered_code: A pre-rendered backend script run as-is in place of generated code, for a single experiment (`--rendered`).
        limit: Run at most this many cells of a sweep, a spread sample; ignored under `shard` (`--limit`).
        shard: `(i, n)`, running the sweep cells `j` with `j % n == i` (`--shard`).
        compress: gzip the result containers (`--compress/--no-compress`).
        record_only: Save the recorded outputs only, not every intermediate observation (cleared by `--save-all`).
        subject_details: Keep the sex, age, diagnosis and other details of subjects in the experiment saved beside each container (`--subject-details`).
    """

    backend: str | None = None
    overrides: Sequence[tuple[str, Any]] = ()
    pins: Sequence[tuple[str, Any]] = ()
    max_iterations: int | None = None
    duration: float | None = None
    subject: str | None = None
    session: str | None = None
    results_root: Path | str | None = None
    rendered_code: str | None = None
    limit: int | None = None
    shard: tuple[int, int] | None = None
    compress: bool = True
    record_only: bool = True
    subject_details: bool = False

    @property
    def sample(self) -> int | None:
        """The cell count a `--limit` run samples each sweep to; ``None`` for a run that takes its sweeps whole or as a shard, which ignores the limit."""
        return self.limit if self.shard is None else None

    @property
    def as_declared(self) -> bool:
        """Whether the run runs its experiment through the experiment's own code, takes every sweep whole and iterates as often as declared; a `--limit` or `--shard` slice, a `--pin`, a `--max-iterations` cap or a `--rendered` script does not, so its record holds no digest of the experiment."""
        return (
            self.rendered_code is None
            and self.limit is None
            and self.shard is None
            and self.max_iterations is None
            and not self.pins
        )

    def backend_kwargs(self) -> dict:
        """The keyword arguments `SimulationExperiment.run` takes from these options."""
        kwargs: dict = {}
        if self.subject is not None:
            kwargs["active_subject"] = self.subject
        if self.session is not None:
            kwargs["active_session"] = self.session
        if self.rendered_code is not None:
            kwargs["rendered_code"] = self.rendered_code
        return kwargs


def results_root(spec: str, out_dir: Path | None, *, base: Path | None = None, sample: int | None = None) -> Path:
    """The directory holding THIS run's result containers.

    The results directory of the study root the run writes into (:mod:`tvbo.specify.sources.study_layout`, role ``results``), holding ``exp-<id>_*_result.h5`` for a run and ``ana-<name>_result.h5`` for an analysis, flat. That root is *base*, defaulting to the recipe's own directory. *out_dir* (``-o``) overrides the location and nothing else. Writer and reader ask this one function, because two independent answers disagreeing is invisible: a run would render this run's experiments against a previous run's analyses and report success.

    A run sampled to *sample* cells per sweep (``--limit``) has a directory of its own beside that one, ``<results>-limit-<N>``, holding its containers, its analyses and its figures, so a sample never mixes with a whole run. Beside it, not inside it, because the container lookups glob the results directory recursively.
    """
    root = (
        Path(out_dir).resolve()
        if out_dir is not None
        else study_path("results", Path(base).resolve() if base is not None else spec_base(spec))
    )
    return root.with_name(f"{root.name}-limit-{sample}") if sample is not None else root


def sampled_roots(results: Path) -> list[Path]:
    """The directories beside the results directory *results* that runs sampled with ``--limit`` wrote into (:func:`results_root`)."""
    return sorted(Path(results).parent.glob(f"{Path(results).name}-limit-*"))
