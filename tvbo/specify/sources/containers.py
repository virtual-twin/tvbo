"""Finds the containers a run has written: of an experiment, one per subject or shard, or of an analysis."""

from __future__ import annotations

import re
from collections.abc import Iterable
from contextlib import contextmanager
from contextvars import ContextVar
from functools import cache
from pathlib import Path
from typing import NamedTuple

from tvbo.specify.sources.references import experiment_id, place_named


class _Sample(NamedTuple):
    """A ``--limit`` sample run's reading rule: its own directory, the whole run's results directory, and what the sample run produces."""

    own: Path
    whole: Path
    experiments: frozenset[str]
    analyses: frozenset[str]


_SAMPLE: ContextVar[_Sample | None] = ContextVar("sample", default=None)


@contextmanager
def reading_sample(own: Path, whole: Path, *, experiments: Iterable, analyses: Iterable[str]):
    """Read a ``--limit`` sample's inputs by what the sample run produces, for the duration of the block.

    A lookup in the sample's own directory *own* for one of *experiments* (ids in any spelling :func:`experiment_id` reads) or *analyses* (names) reads it there, since this run writes it; any other experiment or analysis is read from the whole run's results directory *whole*. Decided by what the run produces, never by what is on disk, so an older sample left in *own* is never read in place of the whole run.
    """
    produced = _Sample(
        Path(own).resolve(),
        Path(whole).resolve(),
        frozenset(i for i in map(experiment_id, experiments) if i is not None),
        frozenset(map(str, analyses)),
    )
    token = _SAMPLE.set(produced)
    try:
        yield
    finally:
        _SAMPLE.reset(token)


def _read_root(results_root, *, experiment=None, analysis=None):
    """The directory a lookup in *results_root* reads *experiment* or *analysis* from: *results_root* itself, except inside :func:`reading_sample` for an input the sample run does not produce, which is read from the whole run."""
    sample = _SAMPLE.get()
    if sample is None or results_root is None or Path(results_root).resolve() != sample.own:
        return results_root
    produced = experiment_id(experiment) in sample.experiments if experiment is not None else str(analysis) in sample.analyses
    return results_root if produced else sample.whole


class AmbiguousContainerError(LookupError):
    """Several saved runs of one experiment answer a container lookup, so none can be chosen without guessing which run a reference meant."""


_SHARD_PREFIX = re.compile(r"^sub-([A-Za-z0-9]+)_(?:ses-([A-Za-z0-9]+)_)?")
"""The BIDS ``sub-<label>_[ses-<label>_]`` entities a per-subject shard's file name starts with: its subject, and the session of that subject it ran, if any."""


EXPERIMENT_ENTITIES = ("exp", "sim")
"""The entity under which a result names its experiment: ``exp-<id>`` as a run writes it, and ``sim-<id>`` in a dataset in the layout the revised BEP034 proposes (:mod:`tvbo.share.bep034`)."""


SUBJECT_DIM = "subject"
"""The dimension a whole cohort is stacked along, its coordinate the members' identifiers."""


def _without_gathered_parts(candidates: list[Path]) -> list[Path]:
    """*candidates* less the inputs of a gathered sweep: every container lying below one that carries its name without the ``split-`` entity and declares itself gathered (``gathered_parts``), as a shard or a pinned cell lies below the container gathered from it. A run archived under the same name below a gathered container is taken for one of its parts too, since the container records how many parts it joined, not which; a run below one that was not gathered, and a shard or a sample nothing was gathered from, stay candidates. Each candidate looks only in the directories above it, and each container is opened once, so a fan of thousands of cells costs one pass."""
    import h5py

    known = set(candidates)

    @cache
    def _gathered(whole: Path) -> bool:
        try:
            with h5py.File(whole, "r") as h5:
                return "gathered_parts" in h5.attrs
        except OSError:  # a container still being written, or truncated, declares nothing
            return False

    def _part(path: Path) -> bool:
        name = re.sub(r"_split-\d+", "", path.name)
        return any((whole := parent / name) != path and whole in known and _gathered(whole) for parent in path.parents)

    return [candidate for candidate in candidates if not _part(candidate)]


def exp_candidates(results_root, source_id) -> tuple[list[Path], bool]:
    """Experiment ``source_id``'s saved containers under ``results_root``, and whether they are ONE per-subject cohort.

    Globs by the ``exp-<id>_`` file stem, and by ``sim-<id>_`` as a dataset in the BEP034 layout names it (:data:`EXPERIMENT_ENTITIES`), skipping the ``*network*`` sidecar; the ``_`` boundary is what keeps ``exp-1`` from matching ``exp-10``. Raises ``FileNotFoundError`` when no ``results_root`` is given, since a search of the working directory would take a result of any study below it, and when nothing is found (the actionable "run experiment N first" error every consumer shares) and :class:`AmbiguousContainerError` when the matches are DIFFERENT RUNS of the same experiment, because no rule here can say which one a spec meant — two types, so a reader that treats a missing result as "not run yet" cannot swallow the ambiguity along with it.

    A per-subject COHORT is not that case: the fan-out writes one ``sub-<id>_[ses-<id>_]exp-<N>_…_result.h5`` shard per subject, and per session of a subject run by session, into a single directory, so the glob legitimately matches many files that differ only in their ``sub-`` and ``ses-`` entities. A cohort is recognised only when EVERY candidate carries a ``sub-`` entity, they collapse to one stem, and no name repeats: an aggregate container beside a shard collapses to that same stem while being a different run, and a repeated name is one shard copied into two directories.
    """
    results_root = _read_root(results_root, experiment=source_id)
    if results_root is None:
        raise FileNotFoundError(
            f"cross-experiment sourcing: experiment {source_id} is read from another run's result and no results directory is known, since the experiment reading it was not loaded from a study and no results root was given. Load it from its study (`SimulationStudy.from_file`), whose results it then reads, or run it with a results root (`run(results_root=...)`, `tvbo run --results-root`)."
        )
    root = Path(results_root)
    from tvbo.specify.sources.study_layout import is_network_companion

    cands = sorted(
        {
            p
            for entity in EXPERIMENT_ENTITIES
            for p in root.glob(f"**/*{entity}-{source_id}_*.h5")
            if not is_network_companion(p)
        }
    )
    cands = _without_gathered_parts(cands)
    if not cands:
        raise FileNotFoundError(
            f"cross-experiment sourcing: no saved result for experiment {source_id} "
            f"in {root} (looked for 'exp-{source_id}_*result.h5' and 'sim-{source_id}_*result.h5'). Run experiment "
            f"{source_id} first so its result is available."
        )
    stems = {_SHARD_PREFIX.sub("", p.name) for p in cands}
    is_cohort = (
        all(_SHARD_PREFIX.match(p.name) for p in cands) and len(stems) == 1 and len({p.name for p in cands}) == len(cands)
    )
    if len(cands) > 1 and not is_cohort:
        listed = "\n  ".join(str(p) for p in cands[:10])
        more = f"\n  … and {len(cands) - 10} more" if len(cands) > 10 else ""
        raise AmbiguousContainerError(
            f"cross-experiment sourcing: {len(cands)} saved results for experiment "
            f"{source_id} under {root}, which are different runs of the same experiment:"
            f"\n  {listed}{more}\n"
            f"Point the results root at the ONE canonical container for this study (or move "
            f"the archived runs out of it). Picking one here would bind a figure or a warm "
            f"start to whichever path sorts first."
        )
    return cands, is_cohort


def locate_exp_container(results_root, source_id, subject=None, session=None) -> Path:
    """Path to experiment ``source_id``'s saved result container in ``results_root``.

    The candidates and their ambiguity rules are :func:`exp_candidates`. A single run is returned whatever ``subject`` says: a group source (one container, no ``sub-`` entity) is shared by every subject that reads it, which is how a per-subject fit warm-starts from the group fit.

    A per-subject cohort is answered per subject. With ``subject`` given, the shard carrying that ``sub-`` entity is returned, and its absence raises: a per-subject run reading another subject's shard is a plausible wrong answer that nothing downstream can detect. Without ``subject`` the first shard is returned, the whole-cohort read being :func:`cohort_shards`.

    A subject run by session has one shard per session, and ``session`` (the reading run's own) names the one to read. A shard of the subject that carries no ``ses-`` entity is read by a reader that names no session, and for every session the subject has no shard of, since it is shared by the sessions of that subject as a group source is by every subject (:func:`of_session`). A subject whose only shard is one session's is read by a reader that names none. A session the subject has no shard for raises ``FileNotFoundError``, and several sessions with none named and no shard without one raise :class:`AmbiguousContainerError`, naming them.
    """
    return _pick(*exp_candidates(results_root, source_id), source_id, subject, session)


def session_label(session) -> str | None:
    """*session* as a file name spells it (:func:`tvbo.specify.sources.bids.entity_label`); ``None`` for none."""
    if session is None:
        return None
    from tvbo.specify.sources.bids import entity_label

    return entity_label("ses", session)


def of_session(held: dict, session) -> list:
    """The keys of *held*, ``{file: its session label, or None for a file of no session}``, that a reader of *session* takes: those of that session, else those of no session, which the sessions of a subject share. A reader of no session that finds no such file takes every one."""
    wanted = session_label(session)
    own = [item for item, label in held.items() if label == wanted] or [item for item, label in held.items() if label is None]
    return own or ([] if wanted is not None else list(held))


def _pick(cands, is_cohort, source_id, subject=None, session=None) -> Path:
    """The container a reader with *subject* and *session* takes out of :func:`exp_candidates`' answer, by the rules :func:`locate_exp_container` states; a cohort's shards share one directory, which a missing shard's refusal names."""
    if subject is None or not is_cohort:
        return cands[0]
    from tvbo.specify.sources.bids import entity_label

    sub = entity_label("sub", subject)
    shards = {p: m.group(2) for p in cands if (m := _SHARD_PREFIX.match(p.name)).group(1) == sub}
    if not shards:
        raise FileNotFoundError(
            f"cross-experiment sourcing: experiment {source_id} is a per-subject cohort ({len(cands)} shard(s) under {cands[0].parent}) with no shard for subject {str(subject)!r}. Run experiment {source_id} for this subject first; reading another subject's shard would silently mix subjects."
        )
    own = of_session(shards, session)
    if len(own) == 1:
        return own[0]
    sessions = ", ".join(f"ses-{s}" for s in sorted(s for s in shards.values() if s is not None))
    if own:
        raise AmbiguousContainerError(
            f"cross-experiment sourcing: experiment {source_id} has {len(own)} shards for subject {sub!r} under {cands[0].parent}, one per session ({sessions}), and the reader names no session. Run the reader with the session it reads; picking one here would silently mix sessions."
        )
    raise FileNotFoundError(
        f"cross-experiment sourcing: experiment {source_id} has no shard for session {str(session)!r} of subject {sub!r} under {cands[0].parent}; it has {sessions}. Run experiment {source_id} for this session first."
    )


def cohort_shards(results_root, source_id) -> dict[str, Path] | None:
    """``{subject: shard}`` when experiment ``source_id`` is a per-subject cohort, else ``None``.

    The whole-cohort read behind a DataRef that names a per-subject experiment from a context with no subject of its own (a study analysis): every shard, keyed by the ``sub-`` entity its name carries, in subject order.
    """
    return shards_by_subject(*exp_candidates(results_root, source_id))


def saved_per_subject(results_root, source) -> bool:
    """Whether the experiment *source* names, however a recipe spells it (:func:`experiment_id`), is saved under *results_root* as one shard per subject, or per session of a subject (:func:`exp_candidates`). One not run yet, or run more than once, is not: reading it reports either."""
    eid = experiment_id(source)
    try:
        return eid is not None and exp_candidates(results_root, eid)[1]
    except (FileNotFoundError, LookupError):
        return False


def shards_by_subject(cands, is_cohort) -> dict[str, Path] | None:
    """:func:`exp_candidates`' answer as ``{subject: shard}`` when it is a cohort, else ``None``.

    Raises:
        AmbiguousContainerError: A subject has one shard per session. A cohort is stacked along ``subject`` alone, and stacking over subject and session is not supported.
    """
    if not is_cohort:
        return None
    shards: dict[str, Path] = {}
    for p in cands:
        subject = _SHARD_PREFIX.match(p.name).group(1)
        first = shards.setdefault(subject, p)
        if first != p:
            raise AmbiguousContainerError(
                f"cross-experiment sourcing: subject {subject!r} has one shard per session under {cands[0].parent}: {first.name}, {p.name}. A cohort is read stacked along `{SUBJECT_DIM}` alone; stacking over subject and session is not supported, so read these results from a run of one subject and session."
            )
    return shards


def analysis_container_path(results_root, name) -> Path:
    """``<results_root>/ana-<name>_result.h5`` — the analysis-container name, once.

    Flat and entity-prefixed, like an experiment's own container: ``ana-`` marks a derived result and ``exp-`` a run, so both live in one directory and a cross-reference between them resolves against a single base. The name is built by the same entity machinery the run's own containers use, so ``calcium_c10`` reaches ``ana-calciumc10_result.h5`` from the writer and the reader alike — spelling it as an f-string here is how the two came to disagree.

    Always the flat name, whether or not anything is on disk: this is where an analysis is WRITTEN, and the figure adapter reads that one directory flat, so a write that landed anywhere else would be invisible to every panel. The pre-record layout is a read-side concern only — see :func:`legacy_analysis_container_path`.
    """
    from bids.layout.writing import build_path

    from tvbo.specify.sources.bids import RESULT_PATTERNS, analysis_entities

    root = Path(results_root) if results_root else Path.cwd()
    return root / build_path(analysis_entities(name), RESULT_PATTERNS)


def legacy_analysis_container_path(results_root, name) -> Path:
    """``<results_root>/results/<name>/result.h5`` — the pre-record analysis layout.

    Read-only: a container produced before the flat layout still resolves, so a study keeps rendering mid-migration, while every new write goes to :func:`analysis_container_path` and shadows it.
    """
    root = Path(results_root) if results_root else Path.cwd()
    return root / "results" / str(name) / "result.h5"


_TRANSIENT: dict[tuple[str, str], Path] = {}
"""The containers of this process's transient analyses (``persist: false``), by (study results root, analysis name), consulted before that root by the in-process ``used:`` resolver."""


_TRANSIENT_DIR: list[Path] = []
"""The one temporary directory this process writes transient containers under, created by :func:`transient_root`."""


def _root_key(results_root) -> str:
    """The registry key of a study results root: its resolved path, or ``""`` for the default root."""
    return "" if results_root is None else str(Path(results_root).resolve())


def transient_root(results_root=None) -> Path:
    """This process's directory for the transient analysis containers of the study whose results live in *results_root*: one per study, so two studies' transient analyses of one name never share a file, all under one temporary directory created on first use outside any study and removed when the process exits."""
    import atexit
    import hashlib
    import shutil
    import tempfile

    if not _TRANSIENT_DIR:
        root = Path(tempfile.mkdtemp(prefix="tvbo-transient-"))
        _TRANSIENT_DIR.append(root)
        atexit.register(shutil.rmtree, root, True)
    return _TRANSIENT_DIR[0] / hashlib.sha256(_root_key(results_root).encode()).hexdigest()[:16]


def register_transient(results_root, name, path) -> None:
    """Make *path*, the container just written for transient analysis ``name`` of the study whose results live in ``results_root``, the one its in-process readers resolve. ``None`` says the analysis was last written under the study, so an earlier transient container of it is no longer what anything reads."""
    key = (_root_key(results_root), str(name))
    if path is None:
        _TRANSIENT.pop(key, None)
    else:
        _TRANSIENT[key] = Path(path)


def locate_analysis_container(results_root, name, *, transient: bool = False) -> Path:
    """Path to the container a study analysis named ``name`` writes in ``results_root``.

    :func:`analysis_container_path` is the one place the convention is spelled, so the writer (:mod:`tvbo.run.analysis.execute`), the run-time resolver and the figure adapter cannot disagree about where an analysis result lives, and a container left by the pre-record layout still resolves until the analysis is next written. With ``transient=True``, the call is the in-process ``used:`` resolver's and a transient analysis of this study computed earlier in this process (:func:`register_transient`) resolves first, from outside the study; a figure, report, kit or study reader leaves it unset and is refused such an analysis by name, since it keeps no container. Raises when the container has not been produced, with the command that produces it.
    """
    results_root = _read_root(results_root, analysis=name)
    registered = _TRANSIENT.get((_root_key(results_root), str(name)))
    if registered is not None:
        if transient and registered.is_file():
            return registered
        if not transient:
            raise FileNotFoundError(
                f"analysis {name!r} is declared `persist: false`: it keeps no container under the study, so only an analysis or experiment of the same run can read it, not a figure, report or kit."
            )
    path = analysis_container_path(results_root, name)
    if not path.is_file():
        legacy = legacy_analysis_container_path(results_root, name)
        if legacy.is_file():
            return legacy
        raise FileNotFoundError(
            f"analysis sourcing: no saved result for analysis {str(name)!r} (looked for "
            f"{path}). Run the study (`tvbo run <Study>.yaml`) so its analyses execute."
        )
    return path


def locate_container(ref, *, results_root=None, fallback_experiment=None, subject=None, session=None) -> Path:
    """Resolve a ``DataRef``'s WHERE (:func:`place_named`) to a result-container path.

    ``subject`` is the reading run's own subject and ``session`` the session of that subject it runs: against a per-subject cohort they select that subject's shard (:func:`locate_exp_container`), and they are inert for every other kind of container. A transient analysis keeps no container, so a reference to one is refused here (:func:`locate_analysis_container`): a provenance record names only what is left on disk.
    """
    return container_at(place_named(ref, results_root, fallback_experiment), subject, session=session)


def container_at(where, subject=None, candidates=None, *, session=None, transient: bool = False) -> Path:
    """The container a resolved WHERE (:func:`place_named`) names; *candidates* reuses an experiment's :func:`exp_candidates` answer already in hand, and *transient* lets an analysis resolve to a transient container of this process (:func:`locate_analysis_container`)."""
    if where[0] == "exp":
        return _pick(*(candidates or exp_candidates(where[1], where[2])), where[2], subject, session)
    if where[0] == "ana":
        return locate_analysis_container(where[1], where[2], transient=transient)
    return where[1]
