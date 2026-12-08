"""Resolve a :class:`DataRef` to a labelled array — the one cross-container reference path.

A ``DataRef`` (``schema/common.yaml``) points at one labelled array in another experiment's result, a dataset, or a curated entity: WHERE (``experiment`` id, ``analysis`` name, ``cohort`` id or ``iri``), WHICH (``output``), SLICE (``sel``), and an optional node ``reconcile``.
It is the single primitive behind four authoring surfaces — a figure ``Layer.used``, a sourced ``Argument.used``, a sourced ``Parameter.used``, and (via the same container + label semantics) the ``initial_state.from_experiment`` seed. This module is their shared resolver, so "find the source container, take the array, slice it, reconcile it by label" lives in exactly one place.

The resolver is deliberately backend-independent and free of JAX: it returns a plain ``xarray.DataArray`` and takes its network context (label alias map + model node order) by injection, so both the run-time experiment resolvers and the figure codegen adapter can reuse the same primitives without dragging in each other's dependencies.
Every selection is keyed by label, never positional.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from functools import cache, lru_cache
from pathlib import Path
from typing import NamedTuple

# --------------------------------------------------------------------------- WHERE


def experiment_id(iri) -> str | None:
    """Experiment id of an ``iri`` whose last segment IS an experiment token, else ``None``.

    ``tvbo:exp/<study>/exp-32`` / ``exp-32`` / ``exp32`` / a bare ``32`` -> ``"32"``. A curated / dataset iri whose last segment merely *contains* digits (``rec-avgMatrix_atlas-HCPMMP1``) returns ``None`` — so it is not misread as an experiment (which would silently bind to ``exp-1``); ``locate_container`` then treats it as a path / curated reference instead.
    """
    if not iri:
        return None
    import re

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
    import re

    segments = [s for s in re.split(r"[:/#]", str(iri)) if s]
    for index, segment in enumerate(segments[:-2]):
        if segment in _IRI_KINDS:
            return (segment, segments[index + 1], segments[index + 2])
    return (None, None, None)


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


_SUBJECT_PREFIX = r"^sub-([A-Za-z0-9]+)_"
"""The BIDS ``sub-<label>_`` entity a per-subject shard's file name starts with."""

SUBJECT_DIM = "subject"
"""The dimension a whole cohort is stacked along, its coordinate the members' identifiers."""


def _without_gathered_parts(candidates: list[Path]) -> list[Path]:
    """*candidates* less the inputs of a gathered sweep: every container lying below one that carries its name without the ``split-`` entity and declares itself gathered (``gathered_parts``), as a shard or a pinned cell lies below the container gathered from it. A run archived under the same name below a gathered container is taken for one of its parts too, since the container records how many parts it joined, not which; a run below one that was not gathered, and a shard or a sample nothing was gathered from, stay candidates. Each candidate looks only in the directories above it, and each container is opened once, so a fan of thousands of cells costs one pass."""
    import re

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

    Globs by the ``exp-<id>_`` file stem, skipping the ``*network*`` sidecar; the ``_`` boundary is what keeps ``exp-1`` from matching ``exp-10``. Raises ``FileNotFoundError`` when nothing is found (the actionable "run experiment N first" error every consumer shares) and :class:`AmbiguousContainerError` when the matches are DIFFERENT RUNS of the same experiment, because no rule here can say which one a spec meant — two types, so a reader that treats a missing result as "not run yet" cannot swallow the ambiguity along with it.

    A per-subject COHORT is not that case: the fan-out writes one ``sub-<id>_exp-<N>_…_result.h5`` shard per subject into a single directory, so the glob legitimately matches many files that differ only in their ``sub-`` entity. A cohort is recognised only when EVERY candidate carries a ``sub-`` entity, they collapse to one stem, and no name repeats: an aggregate container beside a shard collapses to that same stem while being a different run, and a repeated name is one shard copied into two directories.
    """
    import re

    results_root = _read_root(results_root, experiment=source_id)
    root = Path(results_root) if results_root else Path.cwd()
    from tvbo.utils.study_layout import is_network_companion

    cands = sorted(p for p in root.glob(f"**/*exp-{source_id}_*.h5") if not is_network_companion(p))
    cands = _without_gathered_parts(cands)
    if not cands:
        raise FileNotFoundError(
            f"cross-experiment sourcing: no saved result for experiment {source_id} "
            f"in {root} (looked for 'exp-{source_id}_*result.h5'). Run experiment "
            f"{source_id} first so its result is available."
        )
    subject_prefix = re.compile(_SUBJECT_PREFIX)
    stems = {subject_prefix.sub("", p.name) for p in cands}
    is_cohort = (
        all(subject_prefix.match(p.name) for p in cands) and len(stems) == 1 and len({p.name for p in cands}) == len(cands)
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


def locate_exp_container(results_root, source_id, subject=None) -> Path:
    """Path to experiment ``source_id``'s saved result container in ``results_root``.

    The candidates and their ambiguity rules are :func:`_exp_candidates`. A single run is returned whatever ``subject`` says: a group source (one container, no ``sub-`` entity) is shared by every subject that reads it, which is how a per-subject fit warm-starts from the group fit.

    A per-subject cohort is answered per subject. With ``subject`` given, the shard carrying that ``sub-`` entity is returned, and its absence raises: a per-subject run reading another subject's shard is a plausible wrong answer that nothing downstream can detect. Without ``subject`` the first shard is returned, the whole-cohort read being :func:`cohort_shards`.
    """
    return _pick(*_exp_candidates(results_root, source_id), source_id, subject)


def _pick(cands, is_cohort, source_id, subject=None) -> Path:
    """The container a reader with *subject* takes out of :func:`_exp_candidates`' answer, by the rules :func:`locate_exp_container` states; a cohort's shards share one directory, which a missing shard's refusal names."""
    if subject is not None and is_cohort:
        wanted = f"sub-{str(subject).removeprefix('sub-')}_"
        own = [p for p in cands if p.name.startswith(wanted)]
        if not own:
            raise FileNotFoundError(
                f"cross-experiment sourcing: experiment {source_id} is a per-subject cohort ({len(cands)} shard(s) under {cands[0].parent}) with no shard for subject {str(subject)!r}. Run experiment {source_id} for this subject first; reading another subject's shard would silently mix subjects."
            )
        return own[0]
    return cands[0]


def cohort_shards(results_root, source_id) -> dict[str, Path] | None:
    """``{subject: shard}`` when experiment ``source_id`` is a per-subject cohort, else ``None``.

    The whole-cohort read behind a DataRef that names a per-subject experiment from a context with no subject of its own (a study analysis): every shard, keyed by the ``sub-`` entity its name carries, in subject order.
    """
    return _shards_by_subject(*_exp_candidates(results_root, source_id))


def _shards_by_subject(cands, is_cohort) -> dict[str, Path] | None:
    """:func:`_exp_candidates`' answer as ``{subject: shard}`` when it is a cohort, else ``None``."""
    import re

    if not is_cohort:
        return None
    subject_prefix = re.compile(_SUBJECT_PREFIX)
    return {subject_prefix.match(p.name).group(1): p for p in cands}


def analysis_container_path(results_root, name) -> Path:
    """``<results_root>/ana-<name>_result.h5`` — the analysis-container name, once.

    Flat and entity-prefixed, like an experiment's own container: ``ana-`` marks a derived result and ``exp-`` a run, so both live in one directory and a cross-reference between them resolves against a single base. The name is built by the same entity machinery the run's own containers use, so ``calcium_c10`` reaches ``ana-calciumc10_result.h5`` from the writer and the reader alike — spelling it as an f-string here is how the two came to disagree.

    Always the flat name, whether or not anything is on disk: this is where an analysis is WRITTEN, and the figure adapter reads that one directory flat, so a write that landed anywhere else would be invisible to every panel. The pre-record layout is a read-side concern only — see :func:`legacy_analysis_container_path`.
    """
    from bids.layout.writing import build_path

    from tvbo.adapters.bids import RESULT_PATTERNS, analysis_entities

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


def network_companion_path(container) -> Path:
    """The frozen connectome a run writes beside its result container: the result's stem with ``_network`` in place of its last suffix (``exp-1_model-M_result.h5`` gives ``exp-1_model-M_network.yaml``), the rule `SimulationExperiment.get_network_stem` names it by."""
    path = Path(container)
    return path.with_name(f"{path.stem.rsplit('_', 1)[0]}_network.yaml")


def source_producers(container) -> list[str]:
    """The algorithms a result container's run declared, last-declared first, read from its sidecar.

    A run with several algorithms records one copy of every observation per algorithm, and the last-declared one is where the run finished. A consumer that declares the same algorithms can name that order itself; one that declares none (a forward run warm-started from a fit) has only the source's own record to read it from. Empty when the sidecar is missing or declares no algorithms.
    """
    import yaml

    side = sidecar_path(container)
    if not side.is_file():
        return []
    try:
        spec = yaml.safe_load(side.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError:
        return []
    algs = spec.get("algorithms") if isinstance(spec, dict) else None
    names = list(algs.keys()) if isinstance(algs, dict) else [a.get("name") for a in algs or [] if isinstance(a, dict)]
    return [str(n) for n in reversed(names) if n]


@lru_cache(maxsize=64)
def run_dynamics(container: str) -> dict:
    """The ``dynamics`` entry of the provenance sidecar beside *container* (:func:`sidecar_path`), the model its run was integrated with; parsed once per container, so a caller that changes it works on a copy.

    Raises:
        ValueError: If the container has no sidecar or the sidecar records no dynamics, which is the case for an analysis result.
    """
    import yaml

    sidecar = sidecar_path(container)
    if not sidecar.is_file():
        raise ValueError(
            f"{Path(container).name} has no provenance sidecar {sidecar.name}, so the model it was run with is unknown."
        )
    record = yaml.safe_load(sidecar.read_text(encoding="utf-8"))
    if not isinstance(record, dict) or not record.get("dynamics"):
        raise ValueError(f"{sidecar.name} records no dynamics: only an experiment's result carries the model it was run with.")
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

    :func:`analysis_container_path` is the one place the convention is spelled, so the writer (:mod:`tvbo.data.analysis_io`), the run-time resolver and the figure adapter cannot disagree about where an analysis result lives, and a container left by the pre-record layout still resolves until the analysis is next written. With ``transient=True``, the call is the in-process ``used:`` resolver's and a transient analysis of this study computed earlier in this process (:func:`register_transient`) resolves first, from outside the study; a figure, report, kit or study reader leaves it unset and is refused such an analysis by name, since it keeps no container. Raises when the container has not been produced, with the command that produces it.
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
    """A ``DataRef`` with no WHERE (no ``experiment``, ``analysis``, ``cohort`` or ``iri``).

    Such a reference names one of *this* experiment's own outputs (the local end of the reference spectrum, subsuming an ``Argument.value: "observations.x"``); it is resolved by the in-run observation machinery, not by opening a sibling container.
    Consumers test this to route a local reference to the right resolver.
    """
    return all(getattr(ref, w, None) is None for w in ("experiment", "analysis", "cohort", "iri"))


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
            from tvbo.utils.study_layout import sibling_study_root, study_path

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
    from tvbo.utils.study_layout import study_path, study_root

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
    if not iri or iri_scope(iri)[0] is not None or experiment_id(iri) is not None:
        return None
    given = Path(str(iri))
    places = [given]
    if source_dir and not given.is_absolute():
        from tvbo.utils.study_layout import study_root

        try:
            places.append(Path(study_root(source_dir)) / given)
        except (StopIteration, LookupError, OSError):
            places.append(Path(source_dir) / given)
    for path in places:
        if path.is_file():
            return path if path.suffix.lower() in NETWORK_SIDECARS else None
    from tvbo.classes.network import Network
    from tvbo.data.registry import local_name

    curated = Network._resolve_network_iri(str(iri))
    return Path(curated) if curated and Path(curated).stem.lower() == local_name(str(iri)).lower() else None


def names_a_network(ref, source_dir=None) -> Path | None:
    """The network a reference reads a layer of (:func:`network_file`), or ``None``: an ``experiment`` or an ``analysis`` beside the ``iri`` is the WHERE, as in :func:`_where`."""
    if any(getattr(ref, where, None) is not None for where in ("experiment", "analysis", "cohort")):
        return None
    return network_file(getattr(ref, "iri", None), source_dir)


def locate_container(ref, *, results_root=None, fallback_experiment=None, subject=None) -> Path:
    """Resolve a ``DataRef``'s WHERE (:func:`_where`) to a result-container path.

    ``subject`` is the reading run's own subject: against a per-subject cohort it selects that subject's shard (:func:`locate_exp_container`), and it is inert for every other kind of container. A transient analysis keeps no container, so a reference to one is refused here (:func:`locate_analysis_container`): a provenance record names only what is left on disk.
    """
    return _container_at(_where(ref, results_root, fallback_experiment), subject)


def _container_at(where, subject=None, candidates=None, *, transient: bool = False) -> Path:
    """The container a resolved WHERE (:func:`_where`) names; *candidates* reuses an experiment's :func:`_exp_candidates` answer already in hand, and *transient* lets an analysis resolve to a transient container of this process (:func:`locate_analysis_container`)."""
    if where[0] == "exp":
        return _pick(*(candidates or _exp_candidates(where[1], where[2])), where[2], subject)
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
    """The trial a selection names for a ``network.`` output, and the selection without it: the trial goes to the per-trial check (:func:`output_array`), since the network a run froze holds one realisation and has no ``trial`` axis to select on. Any other output keeps its whole selection."""
    sel = dict(sel or {})
    trial = sel.pop("trial", None) if str(output).startswith("network.") else None
    return trial, sel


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

    A saved ``ExperimentResult`` renames an axis to ``<variable>__<axis>`` whenever two of its variables carry same-named axes at different sizes, and the axis's coordinate with it. The prefix is a storage detail of the file, so the array a reader is handed says ``time`` where its observation declared ``time``, with the sample times on it. A name whose declared spelling the array already holds is left as stored.
    """
    prefix = f"{key}__"
    held = {str(n) for n in (*da.dims, *da.coords)}
    stored = {n: n.removeprefix(prefix) for n in held if n.startswith(prefix) and n.removeprefix(prefix) not in held}
    return da.rename(stored) if stored else da


def _frozen_network(container):
    """The network the run that wrote *container* froze beside it (:func:`network_companion_path`), loaded where it stands."""
    from tvbo.data.network_io import load_network

    companion = network_companion_path(container)
    if not companion.is_file():
        raise ValueError(
            f"{Path(container).name}: its run wrote no network beside it ({companion.name}), so a `network.` output has nothing to read. A single-node run writes none, an analysis result is no run, and a run written before its network was frozen under that name gains one when it runs again."
        )
    return load_network(companion)


def _run_network(container, name: str, trial=None):
    """``network.<name>`` of the run that wrote *container*: what the network it froze (:func:`_frozen_network`) delivers as *name* (:func:`tvbo.data.cohort.network_array`), such as ``weight``, ``positions``, ``instrength`` or ``nodes.<attribute>``.

    A network that takes a layer or a transform argument through a ``used:`` reference is frozen with the reference, not with what the run read, so it is refused: reading it would read that source as it is now. On a network realised anew for each trial the companion holds trial 0's realisation, so what can differ from trial to trial, the weights, the tract lengths and the in-strength, is served only to a read whose *trial* is the one it holds and refused otherwise (:func:`tvbo.data.param_io.refuse_per_trial_read`); the node data every trial shares is served.
    """
    from tvbo.data.cohort import network_array
    from tvbo.data.param_io import refuse_per_trial_read

    net, companion = _frozen_network(container), network_companion_path(container).name
    references = net.declared_references()
    if references:
        raise ValueError(
            f"{companion}: the network its run froze takes {'; '.join(map(_reference_text, references))} when it is bound to a run, and keeps the reference rather than what the run read, so `network.{name}` is not read from it; read that source where it is kept."
        )
    refuse_per_trial_read(net, name, companion, trial)
    return network_array(net, name, companion)


def _run_parameter(container, ds, name: str):
    """``dynamics.<name>`` of the run that wrote *container*, open as *ds*: the value its recipe declares for parameter *name* (:func:`run_dynamics`), as a 0-d ``DataArray``.

    Only a value the run held is answered. A parameter the run varied is refused, naming where its values are: under a name of its own in *ds* (an axis or coordinate a sweep or a continuation ran along, named ``<Model>.<name>`` or ``<name>``, an ``estimate__`` an algorithm tuned, an optimization's ``__fitted__`` value), a ``distribution`` it is drawn from, or the nodes of the network the run froze (``network.nodes.<name>``).
    """
    import xarray as xr

    from tvbo.data.param_io import resolve_network_node
    from tvbo.utils import normalize_params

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


def select_labeled(da, sel: Mapping[str, object] | None):
    """Apply a label-keyed ``.sel`` to ``da``, never positional.

    Each entry selects along a dimension by coordinate label (``method="nearest"`` for a numeric selection, e.g. the sampled K on a continuous sweep; exact for a label).
    A selection key that is a *non-dimension* coordinate defined along a single dimension is honoured too (the operating-point-out-of-a-branch case: the container is dimmed by ``branch_point`` with ``K`` a coordinate along it) — the nearest index along that coordinate is taken. Returns ``da`` unchanged for an empty sel.
    """
    if not sel:
        return da
    import numpy as np

    da = index_bare_axes(da, sel)
    for dim, value in sel.items():
        dim = resolve_dim(da, dim)
        if dim in da.dims:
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
                # Nearest match along the coordinate — for a scalar (drops the axis) AND for a list (keeps the axis, one nearest index per target), consistent with the dimension path's method="nearest". Exact np.isin would silently miss on a continuous sweep whose sampled values never match exactly.
                cvals = np.asarray(coord.values, dtype=float)
                if isinstance(value, (list, tuple)):
                    da = da.isel({axis: [int(np.abs(cvals - float(t)).argmin()) for t in value]})
                else:
                    da = da.isel({axis: int(np.abs(cvals - float(value)).argmin())})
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
    return da


# --------------------------------------------------------------------------- RECONCILE


def _reference_text(ref) -> str:
    """How an error names a reference: what it reads from and the ``output`` it takes."""
    where = next(
        (
            f"{slot} {str(getattr(ref, slot))!r}"
            for slot in ("experiment", "analysis", "cohort", "iri")
            if getattr(ref, slot, None) is not None
        ),
        None,
    )
    output = getattr(ref, "output", None)
    return f"the reference to {where}" + (f", output {str(output)!r}" if output else "") if where else "a reference"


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

    Each is relabelled source -> canonical through ``alias_map`` (alias-aware, so a divergent nomenclature or a hemisphere-swapped convention still matches) then restricted to ``model_labels`` in the model's order — on *both* axes of a per-edge matrix. Unlabelled axes are left untouched (assumed already in model order). Pass ``node_dims`` to restrict reconciliation to a known set of node axes (so a labelled *non-node* dimension is not mistaken for one); the default reconciles every node axis that shares a label with the model. This is the ``reconcile: by_label`` path; ``none`` skips it.

    A model label a node axis does not carry raises a ``ValueError`` that names the labels, the axis, *what* is being reconciled and the labels the axis offers: all of them on a short axis, the nearest by spelling on a long one (:func:`tvbo.utils.labels_offered`). An empty ``model_labels``, a network with no nodes, raises naming *what*, since there is no order to lay anything out on.
    """
    if len(model_labels) == 0:
        raise ValueError(
            f"`reconcile: by_label` on {what or 'an array'} lays it out on the network's node order by label, and the network has no nodes to lay it out against. "
            "Give the network its `nodes`, or drop `reconcile`."
        )
    model_set = set(str(m) for m in model_labels)
    for d in node_axes(da):
        if node_dims is not None and d not in node_dims:
            continue
        mapped = [alias_map.get(str(v), str(v)) for v in da.coords[d].values]
        offered = set(mapped)
        if node_dims is None and not (model_set & offered):
            continue  # an axis sharing no label with the model is not a node axis, and forcing it through .sel raises
        absent = [str(m) for m in model_labels if str(m) not in offered]
        if absent:
            from tvbo.utils import labels_offered

            raise ValueError(
                f"`reconcile: by_label` on {what or 'an array'}: no entry along {d!r} is labelled {absent[:6]}{', ...' if len(absent) > 6 else ''}. "
                f"The axis carries {len(mapped)} label(s): {labels_offered(absent, mapped)}."
            )
        da = da.assign_coords({d: mapped})
        da = da.sel({d: list(model_labels)})
    return da


# --------------------------------------------------------------------------- sel extraction


def sel_dict(ref) -> dict:
    """``DataRef.sel`` (a collection of ``Argument``) as a plain ``{dim: value}`` mapping.

    The Argument name is the dimension/coordinate; its ``value`` the coordinate label.
    Keyed by name, never positional. Empty when the reference carries no ``sel``.

    Both spellings resolve: the keyed dict a study writes (``sel: {variable: phi}``) and the list of Arguments a dataclass build produces.
    """
    from tvbo.utils import keyed_items

    return {
        str(name): getattr(arg, "value", arg)
        for name, arg in keyed_items(getattr(ref, "sel", None), "sel")
        if name is not None
    }


def reconcile_mode(ref) -> str:
    """The reference's node-reconcile mode as a plain string (``'by_label'`` / ``'none'``)."""
    mode = getattr(ref, "reconcile", None)
    return str(mode) if mode is not None else "none"


# --------------------------------------------------------------------------- full pipeline


def resolve_dataref(
    ref,
    *,
    results_root=None,
    fallback_experiment=None,
    alias_map: Mapping[str, str] | None = None,
    model_labels: Sequence[str] | None = None,
    subject=None,
    datasets=None,
    source_dir=None,
    transient: bool = True,
    reconcile: bool = True,
):
    """Resolve a container-backed ``DataRef`` to a labelled :class:`xarray.DataArray`.

    Runs the four steps in order — WHERE (:func:`locate_container`), WHICH (:func:`match_output`), SLICE (:func:`select_labeled`), RECONCILE (:func:`reconcile_by_label`, only when the reference asks for ``by_label``) — and returns the array detached from the source file. ``alias_map`` / ``model_labels`` are the consuming network's ``region_alias_map()`` and node order, injected so this stays network-agnostic. A ``by_label`` reference resolved without them raises, naming it, since returning it in its source's order would pass for an alignment that never happened; *reconcile* False leaves the step to a caller that lays several references out on one node order itself, as a study analysis does with its ``by_label`` arguments (:mod:`tvbo.data.analysis_io`).

    An ``output`` naming a DataFrame-backed container as a whole returns the frame instead (:func:`as_table`). SLICE and RECONCILE do not apply to a table, so a reference that declares one of them against that shape raises rather than returning something the directive was never applied to.

    A reference to a per-subject COHORT is read per subject. ``subject`` (the reading run's own, e.g. a per-subject experiment sourcing its fitted parameters) selects that subject's shard. Without one (a study analysis) the reference means the whole cohort: the selected array of every shard, stacked along a leading ``subject`` dimension whose coordinate is the ``sub-`` entity of each shard, so the reader never sees one subject posing as the cohort.

    A reference to a dataset ``cohort`` follows the same rule one level down, on the members' own files instead of result shards (:func:`tvbo.data.cohort.read_cohort`): *datasets* are the study's, where the cohort is declared, and *source_dir* resolves a relative ``bids_root``.

    A reference whose ``iri`` names a network (:func:`network_file`) reads ``output`` as that network delivers it, an edge layer with its declared transforms applied or a per-node quantity, and follows the cohort rule when the network itself reads per subject (:func:`tvbo.data.cohort.read_network`).

    An ``output`` under ``network.`` or ``dynamics.`` reads what the run of an experiment used, from what it wrote beside its container (:func:`output_array`), and a per-subject cohort's from beside each shard.

    An analysis reference reads a transient analysis this process computed (:func:`locate_analysis_container`) unless *transient* is False, which a reader of kept results (a report's number) passes to be refused it by name.

    A *local* reference (no WHERE) raises, as it does in :func:`locate_container`; callers test :func:`is_local_ref` first and route those to the in-run resolver.
    """
    import xarray as xr

    if getattr(ref, "cohort", None) is not None:
        from tvbo.data.cohort import read_cohort

        clashing = [w for w in ("experiment", "analysis", "iri") if getattr(ref, w, None) is not None]
        if clashing:
            raise ValueError(f"a reference names cohort {ref.cohort!r} and also `{clashing[0]}`; a reference has one WHERE.")
        sel = sel_dict(ref)
        sel.pop(SUBJECT_DIM, None)  # the members a `sel` names are the ones `read_cohort` reads
        da = select_labeled(read_cohort(ref, datasets, subject=subject, source_dir=source_dir), sel)
        return _finish(da, ref, alias_map, model_labels, reconcile)

    network = names_a_network(ref, source_dir)
    if network is not None:
        from tvbo.data.cohort import read_network

        sel = sel_dict(ref)
        sel.pop(SUBJECT_DIM, None)  # the members a `sel` names are the ones `read_network` reads
        da = read_network(ref, network, subject=subject, datasets=datasets, results_root=results_root, source_dir=source_dir)
        return _finish(select_labeled(da, sel), ref, alias_map, model_labels, reconcile)

    where = _where(ref, results_root, fallback_experiment)
    candidates = _exp_candidates(where[1], where[2]) if where[0] == "exp" else None
    shards = _shards_by_subject(*candidates) if candidates and subject is None else None
    if shards:
        parts = [_read_one(xr, path, ref, stacking=True) for path in shards.values()]
        da = xr.concat(parts, dim=SUBJECT_DIM, coords="minimal", compat="override", join="outer")
        da = da.assign_coords({SUBJECT_DIM: list(shards)})
        return _finish(da, ref, alias_map, model_labels, reconcile)

    out = _read_one(xr, _container_at(where, subject, candidates, transient=transient), ref)
    if not isinstance(out, xr.DataArray):
        return out
    return _finish(out, ref, alias_map, model_labels, reconcile)


def _finish(da, ref, alias_map, model_labels, reconcile=True):
    """TRANSFORM then RECONCILE, the two steps a resolved array takes after it leaves its container. RECONCILE runs when *reconcile* is set and lays out the node axes only, so a stacked cohort keeps its members in their order (:func:`reconcile_by_label`); a ``by_label`` reference given no node order to lay out on is refused by name."""
    da = apply_transform(da, getattr(ref, "transform", None))
    if not reconcile or reconcile_mode(ref) != "by_label":
        return da
    if alias_map is None or model_labels is None:
        raise ValueError(
            f"`reconcile: by_label` on {_reference_text(ref)} lays it out on a node order by label, and nothing gave it one, so it would come back in its source's order. "
            "A network gives one to its layers and transform arguments and to a parameter's, producer's or exploration builder's argument, and a study analysis lays its `by_label` arguments out on one order between them; anywhere else, drop `reconcile`."
        )
    return reconcile_by_label(da, alias_map, model_labels, what=_reference_text(ref))


def _read_one(xr, path, ref, *, stacking=False):
    """WHICH and SLICE on one container: the selected array loaded and detached, or a whole table.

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
        da = select_labeled(da, sel)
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


def apply_transform(da, name: str | None):
    """Apply a named ``fn(da) -> da`` reduction, or return ``da`` unchanged for no transform.

    Resolves the name against the shared ``bsplot`` transform registry — the same one a figure ``Layer.transform`` and a study's ``code_modules`` use — so a sourced array and a figure layer name the same transforms. Imported lazily to keep this module free of an adapter dependency; a miss raises the registry's actionable "not registered" error.
    """
    if not name:
        return da
    from tvbo.adapters.bsplot import TRANSFORMS, registered

    return registered(TRANSFORMS, name, "transform")(da)
