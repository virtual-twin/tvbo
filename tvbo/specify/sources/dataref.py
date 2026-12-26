"""Resolve a :class:`DataRef` to a labelled array — the one cross-container reference path.

A ``DataRef`` (``schema/common.yaml``) points at one labelled array in another experiment's result, a dataset, or a curated entity: WHERE (``experiment`` id, ``analysis`` name, ``cohort`` id or ``iri``), WHICH (``output``), SLICE (``sel``), and an optional node ``reconcile``.
It is the single primitive behind four authoring surfaces — a figure ``Layer.used``, a sourced ``Argument.used``, a sourced ``Parameter.used``, and (via the same container + label semantics) the ``initial_state.from_experiment`` seed. This module is their shared resolver, so "find the source container, take the array, slice it, reconcile it by label" lives in exactly one place.

The resolver is deliberately backend-independent and free of JAX: it returns a plain ``xarray.DataArray`` and takes its reader's nodes (their labels in order and the alias map) by injection, so both the run-time experiment resolvers and the figure codegen adapter can reuse the same primitives without dragging in each other's dependencies.
Every selection is keyed by label, never positional.
"""

from __future__ import annotations

import os
import re
from collections import Counter
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import cache, lru_cache
from pathlib import Path
from typing import Any, NamedTuple

from tvbo.specify.records import keyed_items
from tvbo.specify.sources.array_transforms import apply_transform

# --------------------------------------------------------------------------- WHERE


def experiment_id(iri) -> str | None:
    """Experiment id of an ``iri`` whose last segment IS an experiment token, else ``None``.

    ``tvbo:exp/<study>/exp-32`` / ``exp-32`` / ``exp32`` / a bare ``32`` -> ``"32"``. A curated / dataset iri whose last segment merely *contains* digits (``rec-avgMatrix_atlas-HCPMMP1``) returns ``None`` — so it is not misread as an experiment (which would silently bind to ``exp-1``); ``locate_container`` then treats it as a path / curated reference instead.
    """
    if not iri:
        return None
    key = re.split(r"[:/#]", str(iri))[-1]
    m = re.fullmatch(r"(?:exp-?)?(\d+)", key)
    return m.group(1) if m else None


_IRI_KINDS = ("exp", "ana")
"""The container kinds a tvbo result IRI can name: a run, or a declared analysis."""


def iri_scope(iri) -> tuple[str | None, str | None, str | None]:
    """``(kind, study, name)`` of a tvbo result IRI, or three ``None``.

    ``tvbo:exp/<study>/exp-<id>`` and ``tvbo:ana/<study>/<name>`` each name what kind of container they point at, which study owns it, and the container itself. The kind is READ from its own segment, never inferred from the shape of the last one: a curated IRI whose tail happens to look like an analysis name must not be resolved as one.
    """
    if not iri:
        return (None, None, None)
    segments = [s for s in re.split(r"[:/#]", str(iri)) if s]
    for index, segment in enumerate(segments[:-2]):
        if segment in _IRI_KINDS:
            return (segment, segments[index + 1], segments[index + 2])
    return (None, None, None)


def names_a_container(iri) -> bool:
    """Whether *iri* names a result container: by an ``exp/`` or ``ana/`` scope (:func:`iri_scope`), or by the experiment number it ends on (:func:`experiment_id`)."""
    return iri_scope(iri)[0] is not None or experiment_id(iri) is not None


def _source_id_int(value) -> int:
    """Numeric experiment id from an Experiment, an ``exp-N``/``N`` string, or an int.

    Normalises the spellings the workflow planner accepts (``exp-3`` as written in a recipe, a bare ``3``, an Experiment object with an ``id``) to the integer ``locate_exp_container`` globs by, so resolve-time matches plan-time (which reads the id via ``experiment_id``/``str``) instead of raising on ``int('exp-3')``.
    """
    eid = experiment_id(getattr(value, "id", value))
    if eid is None:
        raise ValueError(
            f"cross-experiment sourcing: cannot read an experiment id from {value!r} "
            f"(expected an experiment, an 'exp-N'/'N' string, or an integer)."
        )
    return int(eid)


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


def _exp_candidates(results_root, source_id) -> tuple[list[Path], bool]:
    """Experiment ``source_id``'s saved containers under ``results_root``, and whether they are ONE per-subject cohort.

    Globs by the ``exp-<id>_`` file stem, and by ``sim-<id>_`` as a dataset in the BEP034 layout names it (:data:`EXPERIMENT_ENTITIES`), skipping the ``*network*`` sidecar; the ``_`` boundary is what keeps ``exp-1`` from matching ``exp-10``. Raises ``FileNotFoundError`` when nothing is found (the actionable "run experiment N first" error every consumer shares) and :class:`AmbiguousContainerError` when the matches are DIFFERENT RUNS of the same experiment, because no rule here can say which one a spec meant — two types, so a reader that treats a missing result as "not run yet" cannot swallow the ambiguity along with it.

    A per-subject COHORT is not that case: the fan-out writes one ``sub-<id>_[ses-<id>_]exp-<N>_…_result.h5`` shard per subject, and per session of a subject run by session, into a single directory, so the glob legitimately matches many files that differ only in their ``sub-`` and ``ses-`` entities. A cohort is recognised only when EVERY candidate carries a ``sub-`` entity, they collapse to one stem, and no name repeats: an aggregate container beside a shard collapses to that same stem while being a different run, and a repeated name is one shard copied into two directories.
    """
    results_root = _read_root(results_root, experiment=source_id)
    root = Path(results_root) if results_root else Path.cwd()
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

    The candidates and their ambiguity rules are :func:`_exp_candidates`. A single run is returned whatever ``subject`` says: a group source (one container, no ``sub-`` entity) is shared by every subject that reads it, which is how a per-subject fit warm-starts from the group fit.

    A per-subject cohort is answered per subject. With ``subject`` given, the shard carrying that ``sub-`` entity is returned, and its absence raises: a per-subject run reading another subject's shard is a plausible wrong answer that nothing downstream can detect. Without ``subject`` the first shard is returned, the whole-cohort read being :func:`cohort_shards`.

    A subject run by session has one shard per session, and ``session`` (the reading run's own) names the one to read. A shard of the subject that carries no ``ses-`` entity is read by a reader that names no session, and for every session the subject has no shard of, since it is shared by the sessions of that subject as a group source is by every subject (:func:`of_session`). A subject whose only shard is one session's is read by a reader that names none. A session the subject has no shard for raises ``FileNotFoundError``, and several sessions with none named and no shard without one raise :class:`AmbiguousContainerError`, naming them.
    """
    return _pick(*_exp_candidates(results_root, source_id), source_id, subject, session)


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
    """The container a reader with *subject* and *session* takes out of :func:`_exp_candidates`' answer, by the rules :func:`locate_exp_container` states; a cohort's shards share one directory, which a missing shard's refusal names."""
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
    return _shards_by_subject(*_exp_candidates(results_root, source_id))


def saved_per_subject(results_root, source) -> bool:
    """Whether the experiment *source* names, however a recipe spells it (:func:`experiment_id`), is saved under *results_root* as one shard per subject, or per session of a subject (:func:`_exp_candidates`). One not run yet, or run more than once, is not: reading it reports either."""
    eid = experiment_id(source)
    try:
        return eid is not None and _exp_candidates(results_root, eid)[1]
    except (FileNotFoundError, LookupError):
        return False


def _shards_by_subject(cands, is_cohort) -> dict[str, Path] | None:
    """:func:`_exp_candidates`' answer as ``{subject: shard}`` when it is a cohort, else ``None``.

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


def sidecar_path(container) -> Path:
    """The one metadata sidecar beside a result container.

    YAML, and the only sidecar: a second JSON copy of a subset of the same fields is free to drift from it. ``tvbo export`` writes the JSON form from the pydantic representation when a publication step needs it.
    """
    return Path(container).with_suffix(".yaml")


def result_record(container) -> dict | None:
    """The recipe the run of a result container was frozen as, or ``None`` when it has none.

    It is the YAML beside the container (:func:`sidecar_path`), an empty one being a recipe that states nothing. A container named by ``sim-<id>`` in a dataset in the BEP034 layout has none beside it: its recipe is the description of that experiment in the dataset, with the values of its subject and of its session laid over it (:func:`tvbo.specify.sources.bids.read_description`), and it has none when the nearest dataset above it describes no such experiment.
    """
    from tvbo.explore.database import stem_entities
    from tvbo.specify.sources.study_layout import study_root
    from tvbo.specify.sources.yaml_loader import read_recorded

    container = Path(container)
    beside = sidecar_path(container)
    if beside.is_file():
        return read_recorded(beside) or {}
    entities = stem_entities(container.stem)
    if "sim" not in entities:
        return None
    from tvbo.specify.sources.bids import read_description

    try:
        return read_description(study_root(container), entities["sim"], entities.get("sub"), entities.get("ses"))
    except FileNotFoundError:
        return None


def network_companion_path(container) -> Path:
    """The frozen connectome of a result container's run: the file a run writes beside the container, named by the result's stem with ``_network`` in place of its last suffix (``exp-1_model-M_result.h5`` gives ``exp-1_model-M_network.yaml``), the rule `SimulationExperiment.get_network_stem` names it by. A ``sim-<id>`` container in a dataset in the BEP034 layout has none beside it, and its connectome is the network description its recipe names (:func:`result_record`)."""
    path = Path(container)
    beside = path.with_name(f"{path.stem.rsplit('_', 1)[0]}_network.yaml")
    if beside.is_file() or sidecar_path(path).is_file():
        return beside
    network = (result_record(path) or {}).get("network")
    described = network.get("data_file") if isinstance(network, dict) else None
    return Path(described) if described else beside


def source_producers(container) -> list[str]:
    """The algorithms a result container's run declared, last-declared first, read from its recipe (:func:`result_record`).

    A run with several algorithms records one copy of every observation per algorithm, and the last-declared one is where the run finished. A consumer that declares the same algorithms can name that order itself; one that declares none (a forward run warm-started from a fit) has only the source's own record to read it from. Empty when the container has no recipe, the recipe cannot be parsed, or it declares no algorithms.
    """
    import json

    import yaml

    try:
        spec = result_record(container) or {}
    except (yaml.YAMLError, json.JSONDecodeError):
        return []
    algs = spec.get("algorithms") if isinstance(spec, dict) else None
    names = list(algs.keys()) if isinstance(algs, dict) else [a.get("name") for a in algs or [] if isinstance(a, dict)]
    return [str(n) for n in reversed(names) if n]


@lru_cache(maxsize=64)
def run_dynamics(container: str) -> dict:
    """The ``dynamics`` entry of the recipe of *container* (:func:`result_record`), the model its run was integrated with; parsed once per container, so a caller that changes it works on a copy.

    Raises:
        ValueError: If the container has no recipe or the recipe records no dynamics, which is the case for an analysis result.
    """
    record = result_record(container)
    if record is None:
        raise ValueError(
            f"{Path(container).name} has no recipe, neither the provenance sidecar {sidecar_path(container).name} beside it nor the description of its experiment in a BEP034 dataset, so the model it was run with is unknown."
        )
    if not isinstance(record, dict) or not record.get("dynamics"):
        raise ValueError(
            f"The recipe of {Path(container).name} records no dynamics: only an experiment's result carries the model it was run with."
        )
    return record["dynamics"]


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

    :func:`analysis_container_path` is the one place the convention is spelled, so the writer (:mod:`tvbo.run.analysis.analysis_io`), the run-time resolver and the figure adapter cannot disagree about where an analysis result lives, and a container left by the pre-record layout still resolves until the analysis is next written. With ``transient=True``, the call is the in-process ``used:`` resolver's and a transient analysis of this study computed earlier in this process (:func:`register_transient`) resolves first, from outside the study; a figure, report, kit or study reader leaves it unset and is refused such an analysis by name, since it keeps no container. Raises when the container has not been produced, with the command that produces it.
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


def is_local_ref(ref) -> bool:
    """A ``DataRef`` with no WHERE (no ``experiment``, ``analysis``, ``cohort``, ``quantity`` or ``iri``).

    Such a reference names one of *this* experiment's own outputs (the local end of the reference spectrum, subsuming an ``Argument.value: "observations.x"``); it is resolved by the in-run observation machinery, not by opening a sibling container.
    Consumers test this to route a local reference to the right resolver.
    """
    return all(getattr(ref, w, None) is None for w in ("experiment", "analysis", "cohort", "quantity", "iri"))


def _where(ref, results_root=None, fallback_experiment=None) -> tuple:
    """A ``DataRef``'s WHERE, before any file is picked: ``("exp", root, id)``, ``("ana", root, name)`` or ``("path", path)``.

    Precedence ladder (matches the design's one rule): an explicit ``experiment`` id, an ``analysis`` name, or an ``iri`` naming an ``ana/<study>/<name>`` scope or carrying a trailing experiment number resolves against ``results_root``; a filesystem ``iri`` that exists is taken as-is (a curated / external container); a reference with no WHERE falls back to ``fallback_experiment`` (the enclosing ``initial_state.source_experiment``, so the warm-start ergonomic of naming the sibling once is preserved). Raises when none applies.
    """
    exp = getattr(ref, "experiment", None)
    if exp is not None:
        return ("exp", results_root, _source_id_int(exp))

    ana = getattr(ref, "analysis", None)
    if ana is not None:
        return ("ana", results_root, ana)

    iri = getattr(ref, "iri", None)
    if iri:
        p = Path(str(iri))
        if p.exists():
            return ("path", p)
        kind, owner, name = iri_scope(iri)
        # A reference naming a study names a container in THAT study's results; resolving its experiment number against the referring study's root is how a binding silently reads the wrong run.
        if owner and results_root is not None:
            from tvbo.specify.sources.study_layout import sibling_study_root, study_path

            owned = sibling_study_root(owner, results_root)
            results_root = study_path("results", root=owned) if owned else results_root
        if kind == "ana":
            return ("ana", results_root, name)
        eid = experiment_id(iri)
        if eid is not None:
            return ("exp", results_root, int(eid))
        raise FileNotFoundError(
            f"cross-experiment sourcing: could not resolve DataRef iri {iri!r} to a "
            "container (not an existing path, no `ana/<study>/<name>` scope, and no "
            "trailing experiment number)."
        )

    if fallback_experiment is not None:
        return ("exp", results_root, _source_id_int(fallback_experiment))

    raise ValueError(
        "cross-experiment sourcing: DataRef has neither 'experiment' nor 'iri' and no "
        "source_experiment fallback — a local reference must be resolved in-run, not here."
    )


def reference_results_root(results_root=None, source_dir=None):
    """Where an ``analysis`` or ``experiment`` reference finds its container: *results_root* when one is stated, else the results directory the study layout gives the study holding *source_dir*, else ``None``."""
    from tvbo.specify.sources.study_layout import study_path, study_root

    if results_root is not None:
        return results_root
    if not source_dir:
        return None
    try:
        return study_path("results", root=study_root(source_dir))
    except (StopIteration, LookupError, OSError):
        return None


NETWORK_SIDECARS = (".yaml", ".yml", ".json")
"""The file types a network's sidecar is written in. A result container is HDF5, so one of these under ``iri`` names a network."""


def network_file(iri, source_dir=None) -> Path | None:
    """The sidecar of the network an ``iri`` names, or ``None`` when it names something else.

    A network is named by its sidecar on disk, as written or relative to the study that holds *source_dir*, or by the exact id of a curated one (``tvbo:<file stem>``). An ``exp/`` or ``ana/`` scope, a bare experiment number and any other existing file name a result container, which :func:`_where` resolves.
    """
    if not iri or names_a_container(iri):
        return None
    for path in _places(iri, source_dir):
        if path.is_file():
            return path if path.suffix.lower() in NETWORK_SIDECARS else None
    from tvbo.explore.database import local_name
    from tvbo.specify.datamodel import Network

    curated = Network._resolve_network_iri(str(iri))
    return Path(curated) if curated and Path(curated).stem.lower() == local_name(str(iri)).lower() else None


def located(iri, source_dir, what: str) -> Path:
    """The first of :func:`_places` where *iri* exists, made absolute with its links kept; refused where it is at none of them, the message opening with *what*."""
    places = _places(iri, source_dir)
    found = next((path for path in places if path.exists()), None)
    if found is None:
        raise FileNotFoundError(f"{what} at none of {[str(p) for p in places]}.")
    return Path(os.path.abspath(found))


def _places(iri, source_dir=None) -> list[Path]:
    """Where a filesystem ``iri`` may be: as written, then, when relative, under the study that holds *source_dir*."""
    given = Path(str(iri))
    places = [given]
    if source_dir and not given.is_absolute():
        from tvbo.specify.sources.study_layout import study_root

        try:
            places.append(Path(study_root(source_dir)) / given)
        except (StopIteration, LookupError, OSError):
            places.append(Path(source_dir) / given)
    return places


def file_iri(ref) -> str | None:
    """The ``iri`` of a reference that names a file or folder to hand over as its path, one that declares no ``output`` and no other WHERE, else ``None``."""
    iri = getattr(ref, "iri", None)
    if not iri or getattr(ref, "output", None) is not None:
        return None
    return None if any(getattr(ref, where, None) is not None for where in ("experiment", "analysis", "cohort")) else str(iri)


def file_path(ref, source_dir=None) -> Path | None:
    """The file or folder a reference names as a path (:func:`file_iri`), the first place :func:`_places` finds it, made absolute with its links kept, since a virtual environment's interpreter is a link that works only by its own path; ``None`` for a reference that names none.

    Refused, naming the reference: a ``sel``, ``transform`` or ``reconcile: by_label``, which have no meaning on a path, and a path at none of those places.
    """
    iri = file_iri(ref)
    if iri is None:
        return None
    unapplied = [name for name in ("sel", "transform") if getattr(ref, name, None)]
    unapplied += ["reconcile"] if reconcile_mode(ref) == "by_label" else []
    if unapplied:
        raise ValueError(
            f"{reference_text(ref)} declares no `output`, so a command reads it as a path, and {', '.join(unapplied)} has no meaning on a path; name the array to read in `output:`."
        )
    return located(iri, source_dir, f"{reference_text(ref)} names a file or folder")


def names_a_network(ref, source_dir=None) -> Path | None:
    """The network a reference reads a layer of (:func:`network_file`), or ``None``: an ``experiment`` or an ``analysis`` beside the ``iri`` is the WHERE, as in :func:`_where`."""
    if any(getattr(ref, where, None) is not None for where in ("experiment", "analysis", "cohort")):
        return None
    return network_file(getattr(ref, "iri", None), source_dir)


def network_reference_array(ref, network, where: str, **context):
    """The array the reference *ref* reads from a network, or ``None`` where it names none.

    A reference whose ``iri`` names a network (:func:`names_a_network`) reads it through :func:`resolve_dataref` with *context*. A local one (:func:`is_local_ref`) whose ``output`` is ``network.<name>`` names this run's network, as it does from the network a saved run froze (:func:`_run_network`), so it reads what *network*, the network of the experiment that declares it, delivers as *name* (:func:`tvbo.specify.sources.cohort.network_array`). Its ``sel`` picks by node label, a label read from a reference read first (:func:`with_referenced_labels`) against *context*; a label the network does not hold, and a selection on a dimension the array has no labels on, are refused, *where* naming the reference and the labels it holds.
    """
    if names_a_network(ref, context.get("source_dir")) is not None:
        return resolve_dataref(ref, **context)
    output = str(getattr(ref, "output", None) or "")
    if network is None or not is_local_ref(ref) or not output.startswith("network."):
        return None
    from tvbo.specify.sources.cohort import network_array

    name = output.removeprefix("network.")
    da = network_array(network, name, where)
    ref = with_referenced_labels(ref, lambda used: resolve_dataref(used, **{**context, "node_order": None}))
    sel = sel_dict(ref)
    for dim, value in sel.items():
        value = plain_label(value)
        if dim not in da.coords:
            raise ValueError(
                f"{where}: `sel` selects on `{dim}`, on which the network's `{name}` has no labels; it has labels on {list(da.coords)}."
            )
        held = [str(label) for label in da.coords[dim].values]
        missing = [label for label in (value if isinstance(value, (list, tuple)) else [value]) if str(label) not in held]
        if missing:
            raise ValueError(f"{where}: `sel` names {missing} on `{dim}`, which the network does not hold; it holds {held}.")
    return _finish(select_labeled(da, sel), ref)


def locate_container(ref, *, results_root=None, fallback_experiment=None, subject=None, session=None) -> Path:
    """Resolve a ``DataRef``'s WHERE (:func:`_where`) to a result-container path.

    ``subject`` is the reading run's own subject and ``session`` the session of that subject it runs: against a per-subject cohort they select that subject's shard (:func:`locate_exp_container`), and they are inert for every other kind of container. A transient analysis keeps no container, so a reference to one is refused here (:func:`locate_analysis_container`): a provenance record names only what is left on disk.
    """
    return _container_at(_where(ref, results_root, fallback_experiment), subject, session=session)


def _container_at(where, subject=None, candidates=None, *, session=None, transient: bool = False) -> Path:
    """The container a resolved WHERE (:func:`_where`) names; *candidates* reuses an experiment's :func:`_exp_candidates` answer already in hand, and *transient* lets an analysis resolve to a transient container of this process (:func:`locate_analysis_container`)."""
    if where[0] == "exp":
        return _pick(*(candidates or _exp_candidates(where[1], where[2])), where[2], subject, session)
    if where[0] == "ana":
        return locate_analysis_container(where[1], where[2], transient=transient)
    return where[1]


# --------------------------------------------------------------------------- WHICH


def match_output(keys: Iterable[str], output: str, prefer: Iterable[str] = ()) -> str:
    """Container data-var key for ``output`` — exact, or the ``<producer>__<name>`` suffix.

    A recorded state variable matches by name; a declared observation / estimate is stored ``observation__<name>`` / ``estimate__<name>``, so the trailing-``__`` suffix matches too. An EXACT match always wins: a container holding both a recorded ``power`` and an ``observation__power`` would otherwise resolve by dict iteration order, so one spec could bind different arrays in different containers. Shared by every consumer (figure layers, warm-start parameters, state seeds) so ``output`` addresses them all identically.

    An AMBIGUOUS bare name raises. A run with several algorithms records one copy of every observation per algorithm (``algorithm__fic__mean_H_e`` beside ``algorithm__fic_eib__mean_H_e``), so a bare name can have more than one suffix match, and returning the first by iteration order is the very failure the exact-match rule above exists to prevent — one spec binding different arrays in different containers. For a state seed it silently picks the wrong endpoint and nothing fails. *prefer* names producers in priority order and is how a caller RESOLVES such an ambiguity rather than merely refusing it: the first matching producer wins. A single candidate needs neither, so *prefer* is inert when the name is unambiguous.
    """
    keys = [str(k) for k in keys]
    for k in keys:
        if k == output:
            return k
    candidates = [k for k in keys if k.endswith(f"__{output}")]
    if len(candidates) == 1:
        return candidates[0]
    if candidates:
        for producer in prefer:
            hit = [k for k in candidates if f"__{producer}__" in k or k.startswith(f"{producer}__")]
            if hit:
                return hit[0]
        raise KeyError(
            f"cross-experiment sourcing: '{output}' is recorded by {len(candidates)} producers "
            f"({sorted(candidates)})"
            + (f" and none of them is one of {list(prefer)}" if prefer else "")
            + ". Qualify the output with its producer so the choice is declared, not guessed."
        )
    raise KeyError(
        f"cross-experiment sourcing: source container does not hold '{output}' "
        f"(looked for an exact match or a '*__{output}' observation/estimate; "
        f"have {sorted(keys)[:12]}{' …' if len(keys) > 12 else ''})."
    )


def network_trial(output, sel) -> tuple:
    """The trial a selection names for a ``network.`` output, as its value where it was read from a reference (:class:`Label`), and the selection without it: the trial goes to the per-trial check (:func:`output_array`), since the network a run froze holds one realisation and has no ``trial`` axis to select on. Any other output keeps its whole selection."""
    sel = dict(sel or {})
    trial = sel.pop("trial", None) if str(output).startswith("network.") else None
    return plain_label(trial), sel


def output_array(ds, container, output, trial=None):
    """The array ``output`` names in the result container at *container*, open as *ds*: the one reading of a reference's WHICH that :func:`resolve_dataref`, a figure layer and a custom panel's ``load_layer`` share.

    ``network.<name>`` and ``dynamics.<name>`` read what the run used from what it wrote beside its container, never by building it again: the network it froze (:func:`_run_network`) and a parameter value its recipe declares (:func:`_run_parameter`). Any other name is a data-variable of *ds*, found by :func:`match_output`. *trial* is the trial a reference's `sel` names for a ``network.`` output, which :func:`_run_network` checks against the trial the frozen network holds. A data-variable comes back under the axis names its producer declared (:func:`declared_axes`).
    """
    text = str(output)
    if text.startswith("network."):
        return _run_network(container, text.removeprefix("network."), trial)
    if text.startswith("dynamics."):
        return _run_parameter(container, ds, text.removeprefix("dynamics."))
    key = match_output(ds.data_vars, output)
    return declared_axes(ds[key], key)


def declared_axes(da, key: str):
    """*da*, read from the container variable *key*, with the axes and coordinates the writer prefixed ``<key>__`` back under their declared names.

    A saved ``ExperimentResult`` renames an axis to ``<variable>__<axis>`` whenever two of its variables carry same-named axes at different sizes, and the axis's coordinate with it. The prefix is a storage detail of the file, so the array a reader is handed says ``time`` where its observation declared ``time``, with the sample times on it. The padding mask a gather of whole-run cells keeps for such an axis, ``cell_holds__<variable>__<axis>`` (:data:`HOLDS`), is renamed with it, so :func:`trim_to_cell` finds the axis it masks. A name whose declared spelling the array already holds is left as stored.
    """
    prefix = f"{key}__"
    held = {str(n) for n in (*da.dims, *da.coords)}
    stored = {n: n.removeprefix(prefix) for n in held if n.startswith(prefix) and n.removeprefix(prefix) not in held}
    stored |= {HOLDS + n: HOLDS + name for n, name in stored.items() if HOLDS + n in held}
    return da.rename(stored) if stored else da


def _frozen_network(container):
    """The network the run that wrote *container* froze beside it (:func:`network_companion_path`), loaded where it stands."""
    from tvbo.specify.sources.network_io import load_network

    companion = network_companion_path(container)
    if not companion.is_file():
        raise ValueError(
            f"{Path(container).name}: its run wrote no network beside it ({companion.name}), so a `network.` output has nothing to read. A single-node run writes none, an analysis result is no run, and a run written before its network was frozen under that name gains one when it runs again."
        )
    return load_network(companion)


def _run_network(container, name: str, trial=None):
    """``network.<name>`` of the run that wrote *container*: what the network it froze (:func:`_frozen_network`) delivers as *name* (:func:`tvbo.specify.sources.cohort.network_array`), such as ``weight``, ``positions``, ``instrength`` or ``nodes.<attribute>``.

    A network that takes a layer or a transform argument through a ``used:`` reference is frozen with the reference, not with what the run read, so it is refused: reading it would read that source as it is now. On a network realised anew for each trial the companion holds trial 0's realisation, so what can differ from trial to trial, the weights, the tract lengths and the in-strength, is served only to a read whose *trial* is the one it holds and refused otherwise (:func:`tvbo.specify.sources.param_io.refuse_per_trial_read`); the node data every trial shares is served.
    """
    from tvbo.specify.sources.cohort import network_array
    from tvbo.specify.sources.param_io import refuse_per_trial_read

    net, companion = _frozen_network(container), network_companion_path(container).name
    references = net.declared_references()
    if references:
        raise ValueError(
            f"{companion}: the network its run froze takes {'; '.join(map(reference_text, references))} when it is bound to a run, and keeps the reference rather than what the run read, so `network.{name}` is not read from it; read that source where it is kept."
        )
    refuse_per_trial_read(net, name, companion, trial)
    return network_array(net, name, companion)


def _run_parameter(container, ds, name: str):
    """``dynamics.<name>`` of the run that wrote *container*, open as *ds*: the value its recipe declares for parameter *name* (:func:`run_dynamics`), as a 0-d ``DataArray``.

    Only a value the run held is answered. A parameter the run varied is refused, naming where its values are: under a name of its own in *ds* (an axis or coordinate a sweep or a continuation ran along, named ``<Model>.<name>`` or ``<name>``, an ``estimate__`` an algorithm tuned, an optimization's ``__fitted__`` value), a ``distribution`` it is drawn from, or the nodes of the network the run froze (``network.nodes.<name>``).
    """
    import xarray as xr

    from tvbo.specify.records import normalize_params
    from tvbo.specify.sources.param_io import resolve_network_node

    where = Path(container).name
    declared = normalize_params(run_dynamics(str(container)).get("parameters"))
    if name not in declared:
        raise KeyError(f"{where}: the run's dynamics declares no parameter {name!r}; it declares {sorted(declared)}.")
    record = declared[name]
    fits = [k for k in ds.data_vars if str(k).startswith("estimate__") or "__fitted__" in str(k)]
    recorded = sorted(
        {str(k) for k in [*ds.sizes, *ds.coords, *fits] if str(k).rsplit("__", 1)[-1].rsplit(".", 1)[-1] == name}
    )
    varied = [f"`{k}`" for k in recorded]
    if record.get("distribution") is not None:
        varied.append("its `distribution`")
    if network_companion_path(container).is_file() and resolve_network_node(_frozen_network(container), name) is not None:
        varied.append(f"`network.nodes.{name}`")
    if varied:
        raise ValueError(
            f"{where}: the run did not hold {name!r} at the one value its recipe declares; its values are in {', '.join(varied)}."
        )
    value = record.get("value")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{where}: the run's recipe declares {value!r} for {name!r}, not one number.")
    return xr.DataArray(float(value), name=name)


# --------------------------------------------------------------------------- SLICE


def _is_numeric(value) -> bool:
    vals = value if isinstance(value, (list, tuple)) else [value]
    return all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in vals)


def resolve_dim(da, dim: str) -> str:
    """The axis *dim* names on *da*, seeing through the container's per-variable prefix.

    A saved ``ExperimentResult`` renames an axis to ``<variable>__<axis>`` whenever two of its variables carry same-named axes at different sizes (a Dataset cannot hold both). That prefix is a storage detail: a spec says ``sel: {node: PFC}`` about the quantity, and must keep saying it whether or not a sibling observation happened to force the rename.

    Searches dims AND non-dimension coordinates, because :func:`select_labeled` selects on either: a branch-point array is dimmed by ``branch_point`` with ``K`` a 1-D coordinate along it, and the container prefixes that coordinate by the same collision rule it applies to axes. Resolves only when exactly one name carries the suffix; two would make the reference ambiguous, and guessing between them is how a selection silently reads the wrong axis. The stored spelling ``<variable>__<axis>`` names the same axis on an array :func:`declared_axes` handed back under its declared names. Returns *dim* unchanged when it is already an axis or coordinate, or when nothing matches, so the caller's own error still reports the real dims.
    """
    dims = [str(d) for d in getattr(da, "dims", ())]
    coords = [str(c) for c in getattr(da, "coords", {})]
    if dim in dims or dim in coords:
        return dim
    declared = dim.removeprefix(f"{getattr(da, 'name', None)}__")
    if declared in dims or declared in coords:
        return declared
    suffix = f"__{dim}"
    hits = list(dict.fromkeys(d for d in dims + coords if d.endswith(suffix)))
    if len(hits) == 1:
        return str(hits[0])
    if hits:
        raise KeyError(
            f"selection key {dim!r} matches more than one axis of the sourced array "
            f"({sorted(str(h) for h in hits)}); name the one you mean."
        )
    return dim


def resolve_sel_keys(da, sel: Mapping[str, object] | None) -> dict:
    """*sel* with every key resolved to the axis it names on *da* (see :func:`resolve_dim`).

    For a caller that applies ``.sel`` itself and only needs the keys corrected — the emitted figure script, which passes its own ``method``. Values pass through untouched.
    """
    return {resolve_dim(da, str(k)): v for k, v in (sel or {}).items()}


def index_bare_axes(da, sel: Mapping[str, object] | None):
    """*da* with a ``0 .. n-1`` coordinate on every axis *sel* selects that carries none.

    A container written without labels on an axis (a sweep's ``point``, a node axis of a network that named no regions) still has to be selectable by name, and an unlabelled axis's only labels are its positions, which is what xarray itself numbers it by. An axis that has a coordinate keeps it, so a labelled selection is never read positionally.
    """
    import numpy as np

    bare = {
        d: np.arange(da.sizes[d])
        for d in (resolve_dim(da, str(k)) for k in (sel or {}))
        if d in da.dims and d not in da.coords
    }
    return da.assign_coords(bare) if bare else da


def _is_unordered_number_axis(index) -> bool:
    """Whether *index* holds distinct numbers in neither rising nor falling order, as a sweep over values declared in another order does; xarray's ``method="nearest"`` refuses such an axis even for a value it holds. An axis that repeats a number is left to xarray, which refuses it, since that number names no one entry."""
    ordered = index.is_monotonic_increasing or index.is_monotonic_decreasing
    return index.dtype.kind in "iuf" and index.is_unique and not ordered


def _at_nearest(da, axis: str, labels, value):
    """*da* at the entries along *axis* whose number in *labels* lies nearest *value*: one entry for a number, which drops the axis, and one per number of a list, which keeps it. A NaN label, the padding of a branch, matches nothing."""
    import numpy as np

    numbers = np.asarray(labels, dtype=float)
    at = [int(np.nanargmin(np.abs(numbers - float(v)))) for v in (value if isinstance(value, (list, tuple)) else [value])]
    return da.isel({axis: at if isinstance(value, (list, tuple)) else at[0]})


def select_labeled(
    da, sel: Mapping[str, object] | None, cells: Collection[str] = (), skipped: Collection[str] = (), values: bool = True
):
    """Apply a label-keyed ``.sel`` to ``da``, never positional.

    Each entry selects along a dimension by coordinate label (``method="nearest"`` for a numeric selection, e.g. the sampled K on a continuous sweep; exact for a label, and for the cells of an exploration whose every cell is a whole run, whose axis is marked ``each_cell: run`` (:data:`WHOLE_RUN_AXIS`), so a cell that was never run is refused rather than answered with its neighbour, and for a :class:`Label` read from a reference, on an axis or coordinate that holds labels, :func:`_select_label`).
    A selection key that is a *non-dimension* coordinate defined along a single dimension is honoured too (the operating-point-out-of-a-branch case: the container is dimmed by ``branch_point`` with ``K`` a coordinate along it) — the nearest index along that coordinate is taken. An array read from a container whose cells were padded onto one grid comes back with the padding taken off, its marks kept along *cells* for a reader that takes those cells one at a time and taken off along *skipped* for one that skips the padding there itself, and the machines its cells name kept unread for a read of no *values* (:func:`trim_to_cell`); any other array comes back unchanged for an empty sel.
    """
    if not sel:
        return trim_to_cell(da, cells, skipped, values)
    import numpy as np

    da = index_bare_axes(da, {dim: value for dim, value in sel.items() if not isinstance(value, Label)})
    laid = {}
    for dim, value in sel.items():
        dim = resolve_dim(da, dim)
        if isinstance(value, Label):
            da = _select_label(da, dim, value, laid)
        elif dim in da.dims and da[dim].attrs.get(WHOLE_RUN_AXIS) == "run":
            missing = [v for v in (value if isinstance(value, (list, tuple)) else [value]) if v not in da.indexes[dim]]
            if missing:
                raise KeyError(
                    f"cross-experiment sourcing: no cell at {dim} = {', '.join(map(repr, missing))}; the whole-run cells gathered hold {da[dim].values.tolist()}."
                )
            da = da.sel({dim: value})
        elif dim in da.dims and _is_numeric(value) and _is_unordered_number_axis(da.indexes[dim]):
            da = _at_nearest(da, dim, da.indexes[dim], value)
        elif dim in da.dims:
            da = da.sel({dim: value}, method="nearest" if _is_numeric(value) else None)
        elif dim in da.coords:
            coord = da.coords[dim]
            if coord.ndim != 1:
                raise ValueError(
                    f"cross-experiment sourcing: cannot select on coordinate '{dim}' "
                    f"with {coord.ndim} dimensions; sel supports 1-D coordinates only."
                )
            axis = coord.dims[0]
            if _is_numeric(value):
                da = _at_nearest(da, axis, coord.values, value)
            else:
                wanted = value if isinstance(value, (list, tuple)) else [value]
                mask = np.isin(np.asarray(coord.values), np.asarray(wanted))
                da = da.isel({axis: np.flatnonzero(mask)})
        else:
            raise KeyError(
                f"cross-experiment sourcing: selection key '{dim}' is neither a "
                f"dimension nor a coordinate of the sourced array (dims {tuple(da.dims)}, "
                f"coords {tuple(da.coords)})."
            )
    return trim_to_cell(da, cells, skipped, values)


WHOLE_RUN_AXIS = "each_cell"
"""Attribute, set to ``run``, of each axis of a container gathered from the cells of an exploration whose every cell is a whole run (:func:`tvbo.run.results.shards.reassemble_experiment_results`), whose cells a selection matches by exact value."""

HOLDS = "cell_holds__"
"""Prefix of the coordinate a container whose cells were padded onto one grid, a gather of whole-run cells or an analysis sweep (:func:`tvbo.run.results.padding.recorded_extents`), keeps for an axis its cells hold at different extents: ``cell_holds__<axis>``, over the gathered axes and that axis, true where the cell holds the label."""

CELL_DTYPE = "cell_dtype"
"""Attribute naming the integer or boolean type the cells stored a variable in, which the NaN padding of a container whose cells were padded onto one grid widened to float."""

CELLS_WITHOUT = "cells_without"
"""Attribute of a variable some cells of a container padded onto one grid never wrote: the labels of each of those cells on the axes they were joined along, as a JSON list of ``{coordinate: label}``."""

CELL_MACHINE = "cell_machine__"
"""Prefix of the coordinates that name, over the axes some cells were joined along, the machine each cell's timing record names where the cells name more than one class (:func:`machines_apart`), as a gather of pinned cells (:func:`tvbo.run.results.shards.reassemble_experiment_results`) and a read of a per-subject cohort (:func:`resolve_dataref`) keep them: ``cell_machine__<field>`` for each field of the machine (:func:`tvbo.run.timing.machine`), empty where a cell names none. Each variable of that record carries :data:`MACHINE_PER_CELL` in place of a machine of its own; :func:`trim_to_cell` reads them."""

MACHINE_PER_CELL = "machine_per_cell"
"""Attribute, set to 1, of each variable of a timing record whose cells name their machines in the ``cell_machine__`` coordinates (:data:`CELL_MACHINE`), which also lie along the variables of those cells that are no timing record."""


def _cell_label(point: Mapping[str, object]) -> str:
    return ", ".join(f"{axis} = {value}" for axis, value in point.items())


def _span(labels) -> str:
    return f"{len(labels)} labels ({labels[0]} to {labels[-1]})" if len(labels) else "no label"


def carries_padding(da) -> bool:
    """Whether *da* still carries the marks of cells padded onto one grid or timed on different machine classes (:func:`trim_to_cell`)."""
    return CELLS_WITHOUT in da.attrs or MACHINE_PER_CELL in da.attrs or any(str(name).startswith(HOLDS) for name in da.coords)


def trim_to_cell(da, cells: Collection[str] = (), skipped: Collection[str] = (), values: bool = True):
    """*da*, read from a container whose cells were padded onto one grid (:func:`tvbo.run.results.padding.recorded_extents`), with the padding taken off, or a refusal where the read would reach that padding.

    Along an axis the cells hold at different labels, an array of one cell (every gathered axis selected) keeps only the labels its cell holds, so it reads back label by label what the cell wrote, and a variable the padding widened to float is returned in its stored integer or boolean type once it holds no NaN. An array across several cells passes only where every cell holds every label it reads; one that reaches labels some cells do not hold is refused, naming each cell's extent and the extent all of them share, since the padding there would pass for data and shrink every statistic over the cells without saying so. So is a read of a variable some of the cells it reads never wrote. A timing record whose cells name their machines (:data:`CELL_MACHINE`) is read as the record of the one machine class the cells it reads were timed on, and refused across two (:func:`_on_one_machine`); those coordinates are dropped from every other variable. The ``cell_holds__`` and ``cell_machine__`` coordinates and the ``cell_dtype``, ``cells_without`` and ``machine_per_cell`` attributes are dropped, so none reaches what is derived from the array; an array from any other container comes back unchanged.

    *cells* names axes along which the reader takes the cells one at a time and trims each itself, as an analysis mapped over them does (:func:`tvbo.specify.sources.arguments.argument_value`): a mark over cells the array still holds along those axes alone is neither applied nor refused here, nor are the machines a timing record names where any axis they lie along is one of those, since that reader reads the machines of each cell it takes along the rest, and every mark is kept for that reader. *skipped* names axes along which the reader takes the cells one at a time and skips their padding itself, as a function that declares them in ``skips_padding_along`` does: a mark over cells the array holds along those axes alone is taken off with the labels the gather gave an axis no cell labels, the padding left as NaN where a cell did not write, and one over those and *cells* is deferred as a mark over *cells* is. The machines a timing record names along *skipped* alone are read here, as along an axis the reader does not take cell by cell, since that function reads the record of every cell along them at once.

    A read of no *values*, as a ``coordinate`` read alone is (:func:`reads_values`), takes no timing, so the machines its cells name are neither applied nor refused, and the ``cell_machine__`` coordinates are kept for it to read which machine each cell was timed on.

    Raises:
        ValueError: The read reaches padding: labels some of its cells do not hold, or a variable some of its cells never wrote, naming besides each axis of *skipped* the array carries as neither an axis nor a coordinate, such as a misspelt one; or it reads a timing record across cells timed on different machine classes.
    """
    from itertools import product

    import numpy as np

    reached, either = never_written(da), [*cells, *skipped]
    refused = [point for point, axes in reached if not deferred(axes, either)]
    if refused:
        raise _padding_refused(
            da,
            skipped,
            f"{da.name!r} was never written by the cell at {'; '.join(map(_cell_label, refused))}, so the read would return padding for it. Read the cells that wrote it with `sel`.",
        )
    kept = any(not deferred(axes, skipped) for _, axes in reached)
    for name in [name for name in da.coords if str(name).startswith(HOLDS)]:
        mask, dim = da.coords[name], str(name)[len(HOLDS) :]
        gathered = [d for d in mask.dims if d != dim]
        if deferred(gathered, skipped):
            da = da.drop_vars([name, dim] if mask.attrs.get("positional") and dim in da.dims else name)
            continue
        if deferred(gathered, either):
            kept = True
            continue
        if not gathered and dim in da.dims:
            da = da.isel({dim: mask.values.astype(bool)})
            if mask.attrs.get("positional"):
                da = da.drop_vars(dim)
        elif not bool(mask.all()):
            points = [dict(zip(gathered, p, strict=True)) for p in product(*(mask[d].values.tolist() for d in gathered))]
            if dim not in mask.dims:
                short = [p for p in points if not bool(mask.sel(p))]
                raise _padding_refused(
                    da,
                    skipped,
                    f"the read takes {dim!r} at {mask[dim].item()}, which the cell at {'; '.join(map(_cell_label, short))} does not hold, so it would return padding there. Select a label every cell holds, or read one cell with `sel` on {', '.join(gathered)}.",
                )
            labels = mask[dim].values
            extents = "; ".join(f"{_cell_label(p)}: {_span(labels[mask.sel(p).values])}" for p in points)
            shared = labels[mask.values.all(axis=tuple(mask.dims.index(d) for d in gathered))]
            raise _padding_refused(
                da,
                skipped,
                f"the cells read hold {dim!r} at different extents ({extents}), and every cell holds {_span(shared)}, so a read across them would return padding beyond that. Select within the shared extent (`sel` on {dim}), or read one cell with `sel` on {', '.join(gathered)}.",
            )
        da = da.drop_vars(name)
    machines = [name for name in da.coords if str(name).startswith(CELL_MACHINE)] if values else []
    if machines and MACHINE_PER_CELL not in da.attrs:
        da = da.drop_vars(machines)
    elif machines and set(da.coords[machines[0]].dims) & set(cells):
        kept = True
    elif machines:
        da = _on_one_machine(da, machines)
    if kept:
        return da
    dtype = da.attrs.get(CELL_DTYPE)
    if dtype is None and CELLS_WITHOUT not in da.attrs:
        return da
    da = da.copy(deep=False)
    da.attrs.pop(CELLS_WITHOUT, None)
    da.attrs.pop(CELL_DTYPE, None)
    return da if dtype is None or np.isnan(da.values).any() else da.astype(dtype)


def _on_one_machine(da, names: list):
    """*da*, a timing record whose cells name their machines in the coordinates *names* (:data:`CELL_MACHINE`), as the record of the one machine class the cells it reads were timed on, as a gather of cells of one class stores it: that class as its attributes, with the ``host`` where every one of those cells names the same, and those coordinates dropped.

    Raises:
        ValueError: The cells it reads were timed on different classes, which the read would set side by side; it names two classes and a cell of each.
    """
    from tvbo.specify.sources.dataref import machine_attrs, one_class

    classes = _cells_by_class(da, names)
    one_class(
        f"cross-experiment sourcing: {da.name!r}",
        classes,
        "select the cells of one machine class with `sel`, map the analysis over the cells (`apply_on_dimension`), or compare machines by stacking the records along a declared axis (`stack`), which labels each with its machine.",
    )
    one = da.drop_vars(names).copy(deep=False)
    del one.attrs[MACHINE_PER_CELL]
    one.attrs |= machine_attrs(next(iter(classes.values()))) if classes else {}
    hosts = set(da.coords[f"{CELL_MACHINE}host"].values.flat) if f"{CELL_MACHINE}host" in da.coords else {""}
    if len(hosts) == 1 and "" not in hosts:
        one.attrs["host"] = str(hosts.pop())
    return one


def _cells_by_class(da, names: list) -> dict:
    """The machine class of the first cell of *da* timed on each, keyed by that cell's label, the machines read from the coordinates *names* (:data:`CELL_MACHINE`) and their class as :func:`tvbo.specify.sources.dataref.machine_class` reads it; a cell that names no CPU is no timing record and left out."""
    import numpy as np

    from tvbo.specify.sources.dataref import machine_class

    marks = da.coords[names[0]]
    first: dict[tuple, int] = {}
    for at in range(marks.size):
        machine = {str(name)[len(CELL_MACHINE) :]: str(da.coords[name].values.flat[at]) for name in names}
        if machine.get("cpu_model"):
            first.setdefault(machine_class(machine), at)
    return {
        f"the cell at {_cell_label(cell_labels(da, dict(zip(marks.dims, np.unravel_index(at, marks.shape), strict=True))))}": machine
        for machine, at in first.items()
    }


def cell_labels(grid, where: Mapping[str, int]) -> dict:
    """The labels of the cell at *where* (``{axis: index}``) on *grid*: each axis's own label, or the labels its one-dimensional coordinates give that entry where the axis has none, as a zip of an analysis's axes lays them on ``point``."""
    labels = {}
    for dim, i in where.items():
        coords = [dim] if dim in grid.indexes else [str(n) for n, c in grid.coords.items() if c.dims == (dim,)]
        labels.update({name: grid[name][i].item() for name in coords})
    return labels


def joined_attrs(attrs: Sequence[Mapping], context=None) -> dict:
    """The attributes of cells joined into one array, in a gather of pinned cells (:func:`tvbo.run.results.shards.reassemble_experiment_results`), a read of a per-subject cohort (:func:`resolve_dataref`) and the grid of an analysis computed cell by cell (:func:`tvbo.run.analysis.analysis_io._product_grid`): those every cell gives with the same value, compared as xarray's ``drop_conflicts`` compares them, so the array names a machine class only where every cell names that one and a host only where every cell names the same one. It is the ``combine_attrs`` xarray joins them with, which hands it the *attrs* of each cell and a *context* it does not read."""
    from xarray.core.utils import equivalent

    first, *rest = attrs or [{}]
    return {
        key: value for key, value in first.items() if all(key in other and equivalent(other[key], value) for other in rest)
    }


def machines_apart(cells: list[list]) -> list[dict]:
    """The machine each of *cells*, the variables of each of the cells about to be joined, names in its timing record (``{field: value}``, :func:`tvbo.run.timing.machine`, empty for a cell that names none), where they name more than one class (:func:`tvbo.specify.sources.dataref.machine_of`), a cell that names none counting as a class of its own beside one that names one: that machine is then taken off each variable of the record in place and the variable marked :data:`MACHINE_PER_CELL`, for the joined cells to name each one's in their coordinates (:func:`with_cell_machines`). Empty, and every variable untouched, where every cell names one class or none does, the join keeping that class as the record's attributes."""
    from tvbo.specify.sources.dataref import MACHINE, machine_of

    records = [[variable for variable in cell if machine_of(variable) is not None] for cell in cells]
    if len({machine_of(record[0]) if record else None for record in records}) < 2:
        return []
    fields = ("host", *MACHINE)
    machines = [
        {field: str(record[0].attrs[field]) for field in fields if field in record[0].attrs} if record else {}
        for record in records
    ]
    timed = {variable.name for record in records for variable in record}
    for variable in (variable for cell in cells for variable in cell if variable.name in timed):
        for field in fields:
            variable.attrs.pop(field, None)
        variable.attrs[MACHINE_PER_CELL] = 1
    return machines


def with_cell_machines(grid, machines: list, positions: Sequence[Mapping[str, int]]):
    """*grid* with the machine each of its cells' timing record named (*machines*, :func:`machines_apart`), the cell at each of *positions* (``{axis: index}``), as the ``cell_machine__`` coordinates (:data:`CELL_MACHINE`) over those axes, a field empty where a cell names none; *grid* unchanged without machines."""
    import numpy as np

    if not machines:
        return grid
    dims = list(positions[0])
    coords = {}
    for field in sorted({field for machine in machines for field in machine}):
        values = np.full([grid.sizes[d] for d in dims], "", dtype=object)
        for machine, at in zip(machines, positions, strict=True):
            values[tuple(at[d] for d in dims)] = machine.get(field, "")
        coords[f"{CELL_MACHINE}{field}"] = (dims, values)
    return grid.assign_coords(coords)


def _with_own_machines(parts: list) -> tuple[list, list[str]]:
    """*parts*, the records of a per-subject cohort's subjects about to be stacked along ``subject``, each naming each of its cells' machine in the ``cell_machine__`` coordinates (:data:`CELL_MACHINE`) where any of them is a gather of cells of several machine classes that names them so, and the names of those coordinates, for the stack to join them along ``subject`` and the axes that gather names them along. A part of one class names its record's machine for each of its cells, taken off its attributes, the stack spreading it along an axis the part does not hold, as a run of the whole sweep in one job holds none, and a part that is no timing record names none; *parts* are returned as they are, and no names, where none is such a gather."""
    import numpy as np

    from tvbo.specify.sources.dataref import MACHINE

    held = sorted({str(name) for part in parts for name in part.coords if str(name).startswith(CELL_MACHINE)})
    if not held:
        return parts, []
    dims = next(part.coords[name].dims for part in parts for name in held if name in part.coords)
    owns = [{field: str(part.attrs.pop(field)) for field in ("host", *MACHINE) if field in part.attrs} for part in parts]
    names = sorted({*held, *(f"{CELL_MACHINE}{field}" for own in owns for field in own)})
    for part, own in zip(parts, owns, strict=True):
        if own:
            part.attrs[MACHINE_PER_CELL] = 1
    filled = []
    for part, own in zip(parts, owns, strict=True):
        held = [d for d in dims if d in part.dims]
        machine = {
            name: (held, np.full([part.sizes[d] for d in held], own.get(name[len(CELL_MACHINE) :], ""), dtype=object))
            for name in names
            if name not in part.coords
        }
        filled.append(part.assign_coords(machine))
    return filled, names


def uncarried(axes: Collection[str], *values) -> tuple[list[str], list[str]]:
    """The entries of *axes* that none of *values* carries as an axis or a coordinate, and, sorted, the axes and coordinates they carry, the marks a gather keeps of its cells (:data:`HOLDS`, :data:`CELL_MACHINE`) aside; a value that is no array carries none."""
    carried = {
        str(name)
        for value in values
        for name in (*getattr(value, "dims", ()), *getattr(value, "coords", ()))
        if not str(name).startswith((HOLDS, CELL_MACHINE))
    }
    return [axis for axis in axes if axis not in carried], sorted(carried)


def _padding_refused(da, skipped: Collection[str], reason: str) -> ValueError:
    """The refusal of a read of *da* that would return padding for *reason* (:func:`trim_to_cell`), naming besides each axis of *skipped*, along which its reader skips padding itself, that *da* carries as neither an axis nor a coordinate, such as a misspelt one (:func:`uncarried`)."""
    unknown, carried = uncarried(skipped, da)
    named = (
        f" Of the axes its reader skips the padding along (`skips_padding_along`), {', '.join(map(repr, unknown))} {'is' if len(unknown) == 1 else 'are'} neither an axis nor a coordinate of {da.name!r}, which carries {carried}."
        if unknown
        else ""
    )
    return ValueError(f"cross-experiment sourcing: {reason}{named}")


def never_written(da) -> list[tuple[dict, set]]:
    """``(point, axes)`` for each cell *da* reaches that never wrote it: its labels on the axes its cells were joined along (:data:`CELLS_WITHOUT`), and the axes *da* still holds it along, none where *da* holds that cell alone (:func:`deferred`).

    The labels of one cell are matched together: those of coordinates along one axis at one entry of it, as a zip sweep labels each entry of ``point`` with a value of each of its axes, and an axis without labels at its positions, its labels as a selection reads them (:func:`index_bare_axes`). Each coordinate is read once for every recorded cell.
    """
    import json

    import numpy as np

    points = json.loads(da.attrs.get(CELLS_WITHOUT, "[]"))
    names = {name for point in points for name in point}
    labelled = index_bare_axes(da, dict.fromkeys(names))
    coords = {name: (labelled[name].dims, np.asarray(labelled[name].values)) for name in names if name in labelled.coords}
    reached = []
    for point in points:
        if any(name not in coords for name in point):
            continue
        along: dict[tuple, np.ndarray] = {}
        for name, label in point.items():
            dims, values = coords[name]
            along[dims] = along.get(dims, True) & (values == label)
        if all(np.any(hit) for hit in along.values()):
            reached.append((point, {d for dims in along for d in dims}))
    return reached


def deferred(axes, cells: Collection[str]) -> bool:
    """Whether a mark over cells along *axes* is left to a reader that takes the cells along *cells* one at a time, as an analysis mapped over them does (:func:`trim_to_cell`)."""
    return bool(axes) and set(axes) <= set(cells)


def refuse_padding(da, sel: Mapping[str, object] | None = None) -> None:
    """Raise where *da*, whole as a transform receives it, reaches the padding of a container whose cells were padded onto one grid or sets timing records of different machine classes side by side (:func:`trim_to_cell`): the check a reader runs before a layer's transform reads the array, since what the transform derives no longer carries the marks of what it read, and the selection *sel* made after it does not narrow what it read.

    The refusal names the reference's own ``transform``, which reads what *sel* selected, where every entry of *sel* names an axis or coordinate of *da*; an entry that names one the transform makes cannot be read before it, so the refusal then names an analysis that reads the cells *sel* would select and computes the transform, from whose output the layer picks that entry.
    """
    if not carries_padding(da):
        return
    try:
        trim_to_cell(da)
    except ValueError as e:
        made = ", ".join(repr(key) for key in sel or {} if resolve_dim(da, key) not in {*da.dims, *da.coords})
        route = (
            f"the reference's own `transform` would read after that `sel`, and its `sel` on {made} picks from what the transform makes, so compute the transform in an analysis whose argument reads the cells with `sel`, and draw that analysis's output with the `sel` on {made}."
            if made
            else "declare it as the reference's own `transform`, which reads what that `sel` selected."
        )
        raise ValueError(f"{e} A layer's `transform` reads the array whole, before the reference's `sel`; {route}") from e


def refuse_machines_along(da, dim: str, where: str) -> None:
    """Raise, naming *where*, where *da*, a timing record whose cells name their machines (:data:`CELL_MACHINE`), holds cells of different machine classes along *dim* at any one cell of its other axes: the check a reader runs before it reduces the cells along *dim* together, as an equation's ``aggregate`` over an axis it maps over does (:func:`tvbo.run.analysis.analysis_io._per_cell`). Anything else passes."""
    from itertools import product

    from tvbo.specify.sources.dataref import one_class

    names = [name for name in getattr(da, "coords", ()) if str(name).startswith(CELL_MACHINE)]
    if not names or MACHINE_PER_CELL not in da.attrs or dim not in da.coords[names[0]].dims:
        return
    others = [d for d in da.coords[names[0]].dims if d != dim]
    for at in product(*(range(da.sizes[d]) for d in others)):
        one_class(
            where,
            _cells_by_class(da.isel(dict(zip(others, at, strict=True))), names),
            f"aggregate over {dim!r} only cells timed on one machine class, or compare machines by stacking the records along a declared axis (`stack`), which labels each with its machine.",
        )


def refuse_whole_run_source(ds, source) -> None:
    """Raise where *ds*, the container of experiment *source* that ``initial_state.from_experiment`` starts from, was gathered from whole-run cells (:data:`WHOLE_RUN_AXIS`): a settle to ``source_point`` picks a cell by position, which reads the gather's padding where the cells ran to different extents."""
    axes = [str(name) for name, coord in ds.coords.items() if coord.attrs.get(WHOLE_RUN_AXIS) == "run"]
    if axes:
        raise ValueError(
            f"initial_state.from_experiment: source experiment {source} holds whole-run cells on {axes} (`each_cell: run`), which a settle to `source_point` would pick by position, reading the gather's padding where the cells ran to different extents. "
            f"Start from one cell: run the source pinned at it (`tvbo run --pin <axis>=<value>`), or read that cell's state through a `used:` reference with `sel` on {', '.join(axes)}."
        )


# --------------------------------------------------------------------------- RECONCILE


def reference_source(ref) -> tuple[str, Any] | None:
    """The slot naming what a reference reads from, and its value; ``None`` for a reference that names none."""
    named = ((slot, getattr(ref, slot, None)) for slot in ("experiment", "analysis", "cohort", "iri"))
    return next(((slot, value) for slot, value in named if value is not None), None)


def reference_text(ref) -> str:
    """How an error names a reference: what it reads from and the ``output`` it takes."""
    if (source := reference_source(ref)) is None:
        return "a reference"
    output = getattr(ref, "output", None)
    return f"the reference to {source[0]} {str(source[1])!r}" + (f", output {str(output)!r}" if output else "")


def node_axes(da) -> list:
    """The axes of ``da`` that can carry node labels: every dimension with string coordinates, except the one a whole cohort is stacked along (:data:`SUBJECT_DIM`), whose labels are member identifiers even where they coincide with node labels."""
    return [d for d in da.dims if d != SUBJECT_DIM and d in da.coords and da.coords[d].dtype.kind in "USO"]


def reconcile_by_label(
    da,
    alias_map: Mapping[str, str],
    model_labels: Sequence[str],
    node_dims: Sequence[str] | None = None,
    what: str | None = None,
):
    """Align every labelled node axis of ``da`` (:func:`node_axes`) to the model's node order, by label.

    Each is relabelled source -> canonical through ``alias_map`` (alias-aware, so a divergent nomenclature or a hemisphere-swapped convention still matches) then restricted to ``model_labels`` in the model's order — on *both* axes of a per-edge matrix. Unlabelled axes are left untouched (assumed already in model order). Pass ``node_dims`` to restrict reconciliation to a known set of node axes (so a labelled *non-node* dimension is not mistaken for one); the default reconciles every node axis that shares a label with the model. Whether a reference is laid out at all is :func:`on_node_order`'s decision.

    An axis that already carries the model's labels in the model's order stays where it is, a label the model itself repeats included. Otherwise a model label a node axis does not carry, or carries more than once, raises a ``ValueError`` that names the labels, the axis, *what* is being reconciled and the labels the axis offers: all of them on a short axis, the nearest by spelling on a long one (:func:`tvbo.specify.elaboration.connections.labels_offered`). Labels the model does not have are left out, repeated or not. An axis that has to move beside an unlabelled one as long that is named as a node axis (:data:`~tvbo.specify.elaboration.dims.NODE_AXES`), the other half of a per-edge matrix, raises too, since only its own half would be reordered. An empty ``model_labels``, a network with no nodes, raises naming *what*, since there is no order to lay anything out on.
    """
    from tvbo.specify.elaboration.dims import NODE_AXES

    where = what or "an array"
    if len(model_labels) == 0:
        raise ValueError(
            f"`reconcile: by_label` on {where} lays it out on the network's node order by label, and the network has no nodes to lay it out against. "
            "Give the network its `nodes`, or drop `reconcile`."
        )
    order = [str(m) for m in model_labels]
    model_set = set(order)
    for d in node_axes(da):
        if node_dims is not None and d not in node_dims:
            continue
        mapped = [alias_map.get(str(v), str(v)) for v in da.coords[d].values]
        offered = set(mapped)
        if node_dims is None and not (model_set & offered):
            continue  # an axis sharing no label with the model is not a node axis
        if mapped == order:
            da = da.assign_coords({d: mapped})
            continue
        absent = [m for m in order if m not in offered]
        if absent:
            from tvbo.specify.elaboration.connections import labels_offered

            raise ValueError(
                f"{where}: its nodes are matched by name, and no entry along {d!r} is labelled {absent[:6]}{', ...' if len(absent) > 6 else ''}. "
                f"The axis carries {len(mapped)} label(s): {labels_offered(absent, mapped)}. `reconcile: none` reads the array in its stored order instead."
            )
        repeated = [m for m, count in Counter(mapped).items() if count > 1 and m in model_set]
        if repeated:
            raise ValueError(
                f"{where}: its nodes are matched by name, and {repeated[:6]}{', ...' if len(repeated) > 6 else ''} label more than one entry along {d!r}, so a name picks no single one. `reconcile: none` reads the array in its stored order instead."
            )
        unlabelled = [o for o in da.dims if o in NODE_AXES and o not in da.coords and da.sizes[o] == da.sizes[d]]
        if unlabelled:
            raise ValueError(
                f"{where}: its nodes are matched by name, and {d!r} names them in another order than the network while its node axis {unlabelled[0]!r} carries no labels, so only one of the two would be reordered. Label {unlabelled[0]!r} with its nodes; `reconcile: none` reads the array in its stored order instead."
            )
        position = {label: at for at, label in enumerate(mapped)}
        da = da.assign_coords({d: mapped}).isel({d: [position[m] for m in order]})
    return da


def on_node_order(da, mode: str | None, node_order: Callable[[], tuple] | None, what: str):
    """*da* laid out on its reader's nodes by name (:func:`reconcile_by_label`): the one rule every reader of a ``DataRef`` applies, *mode* being the reference's (:func:`reconcile_mode`) and *what* naming it in an error.

    *node_order* gives the reader's ``(node labels, region alias map)``, asked for only where *da* carries names to match, or is ``None`` for a reader with no nodes to lay anything out on. Unset, every axis that shares a name with the reader's nodes is laid out on them, and an unlabelled one, or one that shares none, is read as stored. ``by_label`` asks for the same and refuses a reader that gives no nodes. ``none`` reads the stored order.
    """
    by_label = mode == "by_label"
    if mode == "none" or not (by_label or node_axes(da)):
        return da
    if node_order is None:
        if not by_label:
            return da
        raise ValueError(
            f"`reconcile: by_label` on {what} lays it out on a node order by label, and nothing gave it one, so it would come back in its source's order. "
            "An experiment and its network give one to what they read, and a study analysis lays its labelled arguments out on one order between them; anywhere else, drop `reconcile`."
        )
    labels, aliases = node_order()
    if not (labels or by_label):
        return da
    return reconcile_by_label(da, aliases, labels, what=what)


def source_aliases(ref, *, results_root=None, datasets=None, source_dir=None, **context) -> dict[str, str]:
    """The region aliases of the network that names the nodes of what *ref* reads (:meth:`tvbo.specify.datamodel.Network.region_alias_map`), and none where no network does.

    That network is a cohort's member file, the network an ``iri`` names, or the one the run of a result froze beside it. Where it declares no ``parcellation``, the atlas its ``bids:`` block states is the one its regions are named in. The arguments are what :func:`resolve_dataref` read *ref* against, the rest of them in *context*.
    """
    from tvbo.specify.methods.network.bids import _name_atlas

    read_against = dict(results_root=results_root, datasets=datasets, source_dir=source_dir, **context)
    ref = with_referenced_labels(ref, lambda used: resolve_dataref(used, **read_against))
    if getattr(ref, "quantity", None) is not None:
        return {}
    if getattr(ref, "cohort", None) is not None:
        from tvbo.specify.sources.cohort import cohort_network

        network = cohort_network(ref, datasets, source_dir)
    elif (path := names_a_network(ref, source_dir)) is not None:
        from tvbo.specify.sources.network_io import load_declared_network

        network = load_declared_network(path)
    else:
        container = _container_at(_where(ref, results_root), transient=True)
        if not network_companion_path(container).is_file():
            return {}
        network = _frozen_network(container)
    _name_atlas(network, getattr(network.bids, "atlas", None))
    return network.region_alias_map()


# --------------------------------------------------------------------------- sel extraction


@dataclass(frozen=True)
class Label:
    """A ``sel`` label read from a reference (``sel: {dim: {used: ...}}``) once that reference is resolved (:func:`with_referenced_labels`), one label or a labelled array of them, which :func:`select_labeled` matches exactly, a float label within roundoff (:func:`_select_label`); *source* names the reference."""

    label: Any
    source: str = "a reference"


def sel_dict(ref) -> dict:
    """``DataRef.sel`` (a collection of ``Argument``) as a plain ``{dim: value}`` mapping.

    The Argument name is the dimension/coordinate; its ``value`` the coordinate label.
    Keyed by name, never positional. Empty when the reference carries no ``sel``.

    Both spellings resolve: the keyed dict a study writes (``sel: {variable: phi}``) and the list of Arguments a dataclass build produces. An entry that reads its label from a reference is its :class:`Label` once :func:`with_referenced_labels` resolved it, and refused by name before, since only a reader that resolves references (:func:`resolve_dataref`) can read it.
    """
    return {name: _sel_label(ref, name, arg) for name, arg in _sel_items(ref)}


def _sel_items(ref) -> list:
    """``(dim, entry)`` for each named entry of *ref*'s ``sel``, in either spelling (:func:`tvbo.specify.records.keyed_items`), the dim a plain ``str`` and the entry as written."""
    return [(str(name), arg) for name, arg in keyed_items(getattr(ref, "sel", None), "sel") if name is not None]


def sel_entry(ref, dim: str):
    """The entry *ref*'s ``sel`` holds for *dim* as written, or ``None`` when it holds none: a label, an ``Argument`` that gives one or reads it from a reference (``used``), or the :class:`Label` :func:`with_referenced_labels` read. Nothing is resolved."""
    return dict(_sel_items(ref)).get(dim)


def label_references(ref) -> list:
    """The references *ref*'s ``sel`` entries read their labels from (``sel: {dim: {used: ...}}``), in entry order."""
    return [used for _, arg in _sel_items(ref) if (used := getattr(arg, "used", None)) is not None]


def plain_label(value):
    """A ``sel`` label as a value, for a reader that takes one label or a list of them (a trial, a cohort's members, a network's nodes): what a :class:`Label` read from a reference holds, its one value where it holds one, along an axis or not, and a list where it holds several; any other label as it is."""
    import numpy as np

    if not isinstance(value, Label):
        return value
    labels = np.ravel(value.label).tolist()
    return labels[0] if len(labels) == 1 else labels


def _sel_label(ref, name, arg):
    """The label of *ref*'s ``sel`` entry *name*, refused by name when it is read from a reference that is not resolved yet."""
    used = getattr(arg, "used", None)
    if used is not None:
        raise ValueError(
            f"`sel` of {reference_text(ref)}: {str(name)!r} takes its label from {reference_text(used)}, which only a reader that resolves the reference (`resolve_dataref`) reads; read it through one, or give the label as written."
        )
    return getattr(arg, "value", arg)


def with_label_references(refs: list) -> list:
    """*refs*, each followed by the references its ``sel`` reads its labels from (:func:`label_references`), and theirs in turn: every reference a reader of *refs* depends on."""
    return [r for ref in refs for r in (ref, *with_label_references(label_references(ref)))]


def with_referenced_labels(ref, read):
    """*ref* with each ``sel`` entry that reads its label from a reference replaced by that label (:class:`Label`), the one value *read* gives for the reference where it gives a scalar, or the array of them, its axes kept however many it holds; *ref* itself where no entry reads one. Refused, naming the dim: a reference holding no value."""
    import numpy as np

    if not label_references(ref):
        return ref
    sel = {}
    for dim, arg in _sel_items(ref):
        used = getattr(arg, "used", None)
        if used is None:
            sel[dim] = arg
            continue
        value = read(used)
        if np.size(value) == 0:
            raise ValueError(
                f"`sel` of {reference_text(ref)}: {dim!r} takes its label from {reference_text(used)}, which holds no value; select one or more with that reference's own `sel`."
            )
        sel[dim] = Label(np.asarray(value).item() if np.ndim(value) == 0 else value, reference_text(used))
    return ref.model_copy(update={"sel": sel})


def _select_label(da, dim: str, label: Label, laid: dict):
    """*da* at *label* along *dim*, a dimension or a one-dimensional coordinate, matched exactly, a float label within the roundoff by which two float labels name the same entry (:func:`tvbo.specify.elaboration.dims.matching_labels`). *label* holds one label, or a labelled array of them, read from a reference of several values, which selects at each of its entries and lays the result along that array's own axes in place of *dim*: labels along one axis read from two references pick one point each, as the cells one container lists pick those cells of another's grid. *laid* maps each axis a label of several values laid out before to the reference it came from, and gains this one's.

    Refused, naming the labels held (:func:`tvbo.specify.elaboration.connections.labels_offered`): an axis that holds none, which would match a label against positions; several labels that carry no axis of their own; a label array laid along an axis *da* already holds other than the one it selects, from an earlier label or of its own, with other labels or another length, naming both, since the two would be paired by position; a label the axis does not hold, and one it holds more than once, each named with its reason.
    """
    import numpy as np
    import xarray as xr

    from tvbo.specify.elaboration.connections import labels_offered
    from tvbo.specify.elaboration.dims import labels_agree, matching_labels

    values, source = label.label, label.source
    many = np.ndim(values) > 0
    if many and not isinstance(values, xr.DataArray):
        raise ValueError(
            f"`sel`: {dim!r} takes {np.size(values)} labels from {source}, which carry no axis of their own to lay the selection along; read the labels as a labelled array, one output of a run or an analysis."
        )
    values = values if many else xr.DataArray(values)
    wanted = np.ravel(values.values)
    told = f"the label{'s' if many else ''} {', '.join(map(repr, wanted[:5].tolist()))}"
    if dim in da.dims and dim not in da.coords:
        raise ValueError(
            f"`sel`: {dim!r} takes {told} from {source}, and the array holds no labels along it, so the label would be matched against positions."
        )
    if dim not in da.coords or da.coords[dim].ndim != 1:
        raise ValueError(
            f"`sel`: {dim!r} takes {told} from {source}, and is no axis or one-dimensional coordinate of the array (dims {list(da.dims)}, coords {list(da.coords)})."
        )
    coord = da.coords[dim]
    for axis in values.dims:
        if axis != coord.dims[0] and axis in da.dims and not labels_agree([values, da], axis):
            raise ValueError(
                f"`sel`: {dim!r} takes labels from {source} along {axis!r}, on which they hold {_axis_text(values, axis)} where {laid.get(axis, 'the array itself')} holds {_axis_text(da, axis)}, so the two would be paired by position; lay both on the same labels of {axis!r} first."
            )
    held = np.asarray(coord.values)
    counts, at = matching_labels(held, wanted)
    missing, twice = wanted[counts == 0].tolist(), wanted[counts > 1].tolist()
    if missing or twice:
        reasons = [
            f"{', '.join(map(repr, wrong[:5]))} {'are' if len(wrong) > 1 else 'is'} {why}"
            for wrong, why in ((missing, "not among"), (twice, "held more than once among"))
            if wrong
        ]
        raise ValueError(
            f"`sel`: {dim!r} takes {told} from {source}, of which {' and '.join(reasons)} the labels {labels_offered(missing + twice, held.tolist()) or '(none)'} the array holds along it."
        )
    index = xr.DataArray(
        at.reshape(values.shape), dims=values.dims, coords={k: v for k, v in values.coords.items() if k not in da.coords}
    )
    for axis in values.dims:
        laid.setdefault(axis, source)
    return da.isel({coord.dims[0]: index})


def _axis_text(da, axis: str) -> str:
    """How many entries *da* holds along *axis*, and their labels, for a refusal."""
    return f"{da.sizes[axis]} entries " + (
        f"labelled {da.coords[axis].values.tolist()[:5]}" if axis in da.coords else "unlabelled"
    )


def reconcile_mode(ref) -> str | None:
    """How the reference states its nodes are matched, as a plain string (``'by_label'`` / ``'none'``), or ``None`` where it leaves that to the default (:func:`on_node_order`)."""
    mode = getattr(ref, "reconcile", None)
    return None if mode is None else str(mode)


# --------------------------------------------------------------------------- full pipeline


def resolve_dataref(
    ref,
    *,
    results_root=None,
    fallback_experiment=None,
    node_order: Callable[[], tuple] | None = None,
    subject=None,
    session=None,
    datasets=None,
    source_dir=None,
    transient: bool = True,
    reconcile: bool = True,
    cells: Collection[str] = (),
    labels: bool = False,
    skipped: Collection[str] = (),
    targets=None,
):
    """Resolve a container-backed ``DataRef`` to a labelled :class:`xarray.DataArray`.

    Runs the four steps in order — WHERE (:func:`locate_container`), WHICH (:func:`match_output`), SLICE (:func:`select_labeled`), RECONCILE (:func:`on_node_order`, by name unless the reference asks for ``none``) — and returns the array detached from the source file. A ``sel`` entry that reads its label from a reference (``sel: {repetition: {used: {analysis: drawn, output: seed}}}``) is resolved first, against the same context, and selects by that label exactly in the SLICE step, as a label written there does, a reference of several values at each of them along its own axes (:func:`with_referenced_labels`). *node_order* is the consuming network's (:meth:`tvbo.specify.datamodel.Network.node_order`), injected so this stays network-agnostic. Without one the array is returned in its source's order, and a ``by_label`` reference raises, naming it, since that would pass for an alignment that never happened; *reconcile* False leaves the step to a caller that lays several references out on one node order itself, as a study analysis does with its arguments (:mod:`tvbo.run.analysis.analysis_io`). The reference a ``sel`` label is read from is given no node order, since it holds labels and no nodes.

    An ``output`` naming a DataFrame-backed container as a whole returns the frame instead (:func:`as_table`). SLICE and RECONCILE do not apply to a table, so a reference that declares one of them against that shape raises rather than returning something the directive was never applied to.

    A reference to a per-subject COHORT is read per subject. ``subject`` (the reading run's own, e.g. a per-subject experiment sourcing its fitted parameters) selects that subject's shard. Without one (a study analysis) the reference means the whole cohort: the selected array of every shard, stacked along a leading ``subject`` dimension whose coordinate is the ``sub-`` entity of each shard, so the reader never sees one subject posing as the cohort. The stack keeps the attributes every subject's array gives alike (:func:`joined_attrs`), and timing records of subjects timed on different machine classes are stacked with each subject's machine named along ``subject`` (:func:`machines_apart`), and those of subjects whose own containers name each cell's machine with every cell's named along ``subject`` and the axes they name them along (:func:`_with_own_machines`), and read as a gather's cells are (:func:`trim_to_cell`). ``session`` is the reading run's own session of its subject: it selects that session's shard of a subject run by session, and that session's file of a cohort member the run follows. A cohort whose subjects were run by session is not stacked (:func:`_shards_by_subject`).

    A reference to a dataset ``cohort`` follows the same rule one level down, on the members' own files instead of result shards (:func:`tvbo.specify.sources.cohort.read_cohort`): *datasets* are the study's, where the cohort is declared, and *source_dir* resolves a relative ``bids_root``.

    A reference whose ``iri`` names a network (:func:`network_file`) reads ``output`` as that network delivers it, an edge layer with its declared transforms applied or a per-node quantity, and follows the cohort rule when the network itself reads per subject (:func:`tvbo.specify.sources.cohort.read_network`).

    An ``output`` under ``network.`` or ``dynamics.`` reads what the run of an experiment used, from what it wrote beside its container (:func:`output_array`), and a per-subject cohort's from beside each shard.

    An analysis reference reads a transient analysis this process computed (:func:`locate_analysis_container`) unless *transient* is False, which a reader of kept results (a report's number) passes to be refused it by name.

    *cells* names the axes an analysis maps over: a container whose cells were padded onto one grid keeps its marks along them for the analysis to trim cell by cell (:func:`trim_to_cell`), unless the reference declares a ``transform`` or a ``coordinate``, which read the array whole. *labels* reads the array for its labels alone, as a sheet's index does (:func:`tvbo.run.analysis.analysis_io._index_labels`), every mark kept, since no value is read. *skipped* names the axes the analysis's function skips that padding along itself (``skips_padding_along``): the marks along them are taken off, the padding left as NaN where a cell did not write, before a ``transform`` or a ``coordinate`` reads the array too.

    A reference to a target ``quantity`` reads its published side among *targets*, the study's ``targets:``, as a 0-d array (:func:`tvbo.specify.sources.quantities.published`), and is refused by name where *targets* is None, a reader not handed them.

    A *local* reference (no WHERE) raises, as it does in :func:`locate_container`; callers test :func:`is_local_ref` first and route those to the in-run resolver.
    """
    import xarray as xr

    if getattr(ref, "quantity", None) is not None:
        from tvbo.specify.sources.quantities import published

        return published(ref, targets, results_root, source_dir)

    context = dict(
        results_root=results_root,
        fallback_experiment=fallback_experiment,
        subject=subject,
        session=session,
        datasets=datasets,
        source_dir=source_dir,
        transient=transient,
        reconcile=reconcile,
        targets=targets,
    )
    ref = with_referenced_labels(ref, lambda used: resolve_dataref(used, **context))

    if getattr(ref, "cohort", None) is not None:
        from tvbo.specify.sources.cohort import read_cohort

        clashing = [w for w in ("experiment", "analysis", "iri") if getattr(ref, w, None) is not None]
        if clashing:
            raise ValueError(f"a reference names cohort {ref.cohort!r} and also `{clashing[0]}`; a reference has one WHERE.")
        sel = sel_dict(ref)
        sel.pop(SUBJECT_DIM, None)  # the members a `sel` names are the ones `read_cohort` reads
        da = select_labeled(read_cohort(ref, datasets, subject=subject, session=session, source_dir=source_dir), sel)
        return _finish(da, ref, node_order, reconcile)

    network = names_a_network(ref, source_dir)
    if network is not None:
        from tvbo.specify.sources.cohort import read_network

        sel = sel_dict(ref)
        sel.pop(SUBJECT_DIM, None)  # the members a `sel` names are the ones `read_network` reads
        da = read_network(
            ref,
            network,
            subject=subject,
            session=session,
            datasets=datasets,
            results_root=results_root,
            source_dir=source_dir,
        )
        return _finish(select_labeled(da, sel), ref, node_order, reconcile)

    where = _where(ref, results_root, fallback_experiment)
    candidates = _exp_candidates(where[1], where[2]) if where[0] == "exp" else None
    shards = _shards_by_subject(*candidates) if candidates and subject is None else None
    whole = getattr(ref, "transform", None) or getattr(ref, "coordinate", None)
    if shards:
        parts, names = _with_own_machines(
            [_read_one(xr, path, ref, stacking=True, skipped=skipped, labels=labels) for path in shards.values()]
        )
        machines = machines_apart([[part] for part in parts])
        da = xr.concat(
            parts, dim=SUBJECT_DIM, coords=names or "minimal", compat="override", join="outer", combine_attrs=joined_attrs
        )
        da = da.assign_coords({SUBJECT_DIM: list(shards)})
        if machines:
            da = with_cell_machines(da, machines, [{SUBJECT_DIM: at} for at in range(len(parts))])
            da = trim_to_cell(da, da.dims if labels else () if whole else cells, skipped, reads_values(ref))
        return _finish(da, ref, node_order, reconcile)

    out = _read_one(
        xr,
        _container_at(where, subject, candidates, session=session, transient=transient),
        ref,
        cells=() if whole else cells,
        skipped=skipped,
        labels=labels,
    )
    if not isinstance(out, xr.DataArray):
        return out
    return _finish(out, ref, node_order, reconcile)


def _finish(da, ref, node_order=None, reconcile=True):
    """TRANSFORM then RECONCILE, the two steps a resolved array takes after it leaves its container, then the ``coordinate`` it hands over in its place where it names one (:func:`_coordinate`). RECONCILE runs when *reconcile* is set (:func:`on_node_order`) and lays out the node axes only, so a stacked cohort keeps its members in their order."""
    da = apply_transform(da, getattr(ref, "transform", None))
    if reconcile:
        da = on_node_order(da, reconcile_mode(ref), node_order, reference_text(ref))
    return _coordinate(da, ref)


def _coordinate(da, ref):
    """*da*, or the coordinate *ref*'s ``coordinate`` names, found as a ``sel`` key is (:func:`resolve_dim`), as a labelled array along the dimensions it runs along; a name *da* carries no coordinate of is refused, naming those it carries, or, for a ``cell_machine__`` name on an array that carries none of those coordinates, saying where a gather keeps them (:data:`CELL_MACHINE`)."""
    name = getattr(ref, "coordinate", None)
    if name is None:
        return da
    found = resolve_dim(da, str(name))
    machines = [c for c in da.coords if str(c).startswith(CELL_MACHINE)]
    if found not in da.coords and str(name).startswith(CELL_MACHINE) and not machines:
        raise ValueError(
            f"{reference_text(ref)}: `coordinate: {name}` names the machine each cell was timed on, which a gather names cell by cell only where its cells name more than one machine class, or some name none; the cells read named one, which the timing record's own attributes name."
        )
    if found not in da.coords:
        raise ValueError(
            f"{reference_text(ref)}: `coordinate: {name}` names no coordinate of the array, which carries {sorted(map(str, da.coords))}."
        )
    return da[found].reset_coords(drop=True)


def reads_values(ref) -> bool:
    """Whether a read of *ref* takes the values of the array it names, and not only a ``coordinate`` of it, which reads no timing and so no machine a timing record was taken on (:func:`trim_to_cell`)."""
    return getattr(ref, "coordinate", None) is None or getattr(ref, "transform", None) is not None


def _read_one(
    xr, path, ref, *, stacking=False, cells: Collection[str] = (), skipped: Collection[str] = (), labels: bool = False
):
    """WHICH and SLICE on one container: the selected array loaded and detached, its padding marks kept along *cells* and taken off along *skipped* (:func:`select_labeled`), kept along every axis for a read of its *labels* alone, the machines of its cells kept unread for a ``coordinate`` alone (:func:`reads_values`), or a whole table.

    A table cannot be stacked into a cohort, so a cohort read that meets one raises rather than returning one subject's table. The `trial` a reference's `sel` names for a ``network.`` output goes to the per-trial check (:func:`output_array`) rather than to the selection, since the network a run froze has no trial axis.
    """
    ds = xr.open_dataset(path, engine="h5netcdf")
    try:
        output = getattr(ref, "output", None)
        trial, sel = network_trial(output, sel_dict(ref))
        try:
            da = output_array(ds, path, output, trial)
        except KeyError:
            table = as_table(ds, output)
            if table is None:
                raise
            if stacking:
                raise ValueError(
                    f"reference to output {output!r} of a per-subject cohort resolves to a whole table in "
                    f"{path.name}, which cannot be stacked across subjects; name a single column in `output:`."
                ) from None
            unapplied = [name for name in ("sel", "transform") if getattr(ref, name, None)]
            if reconcile_mode(ref) == "by_label":
                unapplied.append("reconcile")
            if unapplied:
                raise ValueError(
                    f"reference to output {output!r} resolves to a whole table, and the array "
                    f"pipeline's {', '.join(unapplied)} has no meaning on one — name a single "
                    "column in `output:` to get a sliceable array, or do the slicing in the "
                    "consuming callable."
                ) from None
            return table
        da = select_labeled(da, sel, da.dims if labels else cells, skipped, reads_values(ref))
        return da.load()
    finally:
        ds.close()


def as_table(ds, output=None):
    """A container written from a ``DataFrame`` read back as that table, or ``None``.

    An analysis that returns a ``DataFrame`` is persisted as one variable per column over a single row dimension named ``<analysis>_row``, so ``output:`` naming the analysis itself has no one variable to match. That spelling means "the whole thing", and for this shape the whole thing is a table — returned with the storage prefix stripped and the written index restored, so the consumer sees the frame it wrote.

    The row dimension has to be *this* ``output``'s, which is what keeps a mistyped column name an error: any other container, and any other name, returns ``None`` and the caller's original lookup failure stands.
    """
    import pandas as pd

    dims = {d for v in ds.data_vars.values() for d in v.dims}
    if len(dims) != 1 or not ds.data_vars:
        return None
    dim = str(next(iter(dims)))
    if dim != (f"{output}_row" if output else dim) or not dim.endswith("_row"):
        return None
    if any(v.dims != (dim,) for v in ds.data_vars.values()):
        return None
    index = ds[dim].values if dim in ds.coords else None
    return pd.DataFrame({str(k).split("__", 1)[-1]: v.values for k, v in ds.data_vars.items()}, index=index)


MACHINE = ("cpu_model", "gpu_model")
"""The attributes of a timing record that name the class of machine it was timed on (:func:`tvbo.run.timing.machine`), which timings are comparable within; its ``host`` is kept beside them and never compared, since nodes of one class and a laptop whose host name changed are one machine to compare on."""


def machine_of(value) -> tuple | None:
    """The machine class a timing record names (:data:`MACHINE`), ``None`` for a value that names none, which is no timing record."""
    attrs = getattr(value, "attrs", None) or {}
    return machine_class(attrs) if "cpu_model" in attrs else None


def machine_class(machine: Mapping) -> tuple:
    """The machine class (:data:`MACHINE`) that *machine*, the attributes of a timing record or a machine's fields (:func:`tvbo.run.timing.machine`), names."""
    return tuple(str(machine.get(field, "")) for field in MACHINE)


def machine_attrs(machine: tuple) -> dict:
    """The attributes a timing record of the class *machine* (:func:`machine_class`) carries, the fields it names."""
    return {field: value for field, value in zip(MACHINE, machine, strict=True) if value}


def one_class(where: str, classes: Mapping, remedy: str) -> None:
    """Refuse, naming the first two and *remedy*, different machine classes among *classes*, the class each timing record names (:func:`machine_class`) keyed by what names the record, ``None`` for a value that is no timing record."""
    machines = {}
    for label, machine in classes.items():
        if machine is not None:
            machines.setdefault(machine, label)
    if len(machines) > 1:
        (first, a), (second, b) = list(machines.items())[:2]
        raise ValueError(
            f"{where}: sets side by side timing records of different machines, {a} from {' / '.join(filter(None, first))} and {b} from {' / '.join(filter(None, second))}; {remedy}"
        )
