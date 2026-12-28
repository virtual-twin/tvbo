"""Run a `SimulationStudy` end to end: its experiments, its analyses, its figures, and the provenance of every container it writes.

`tvbo run` and [`SimulationStudy.run()`](/api/classes/study.qmd#tvbo.classes.study.SimulationStudy.run) both call this module, so a run from a shell and a run from a notebook take one path and leave one record. A study that declares `studies:` runs as a tree: every nested study first, each in its own directory, then the holder's own content, then the results manifest the manuscript reads.

Nothing here exits the process. A run that refuses its input or cannot finish raises `StudyRunError` with a message written for the person who asked for the run; `tvbo run` prints that message and exits 1, and the Python API lets it propagate.
"""

from __future__ import annotations

import difflib
import functools
import logging
import re
import shlex
from collections.abc import Iterable, Sequence
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tvbo.datamodel.dialect import slot_record, state_nulls
from tvbo.run.backends import effective_backend, resolve_backend
from tvbo.run.workflow import declared_requirements, dynamics_parameter, extract_axes, is_per_node, unmet_requirements
from tvbo.utils import keyed_items

logger = logging.getLogger(__name__)


class StudyRunError(RuntimeError):
    """A run refused its input or could not finish, for the reason its message gives.

    Raised only where that message is the whole story, so it is addressed to the person who asked for the run rather than to a traceback reader.
    """


CELL_ERRORS = (StudyRunError, ValueError, LookupError, OSError)
"""What pinning a cell (:func:`apply_axis_pins`), and building what its pins set, raises where the cell cannot be built."""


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


# Where a run reads and writes


def spec_file(spec: str) -> Path | None:
    """The file a spec names, resolved, or ``None`` when the spec is not a file.

    A spec may also be a CURIE (``study:Deco2014``), a bare database name or a ``file://`` URL; ``Path(spec)`` on any of those names no file, and its ``parent`` silently yields the cwd, which would resolve relative paths against whatever directory the run happened to start in.
    """
    raw = spec[len("file://") :] if spec.startswith("file://") else spec
    path = Path(raw).expanduser()
    return path.resolve() if path.is_file() else None


def spec_dir(spec: str) -> Path | None:
    """The directory a spec's relative paths mean (:func:`spec_file`), or ``None`` when the spec is not a file."""
    found = spec_file(spec)
    return found.parent if found is not None else None


def spec_base(spec: str) -> Path:
    """The study file's own directory — the root ``used:`` references resolve against — or the cwd for a spec that is not a file."""
    return spec_dir(spec) or Path.cwd()


def study_path_for(role: str, base: Path) -> Path:
    """The directory *base* gives *role*, per the study-layout record."""
    from tvbo.utils.study_layout import study_path

    return study_path(role, root=base)


def results_root(spec: str, out_dir: Path | None, *, base: Path | None = None, sample: int | None = None) -> Path:
    """The directory holding THIS run's result containers.

    The results directory of the study root the run writes into (:mod:`tvbo.utils.study_layout`, role ``results``), holding ``exp-<id>_*_result.h5`` for a run and ``ana-<name>_result.h5`` for an analysis, flat. That root is *base*, defaulting to the recipe's own directory. *out_dir* (``-o``) overrides the location and nothing else. Writer and reader ask this one function, because two independent answers disagreeing is invisible: a run would render this run's experiments against a previous run's analyses and report success.

    A run sampled to *sample* cells per sweep (``--limit``) has a directory of its own beside that one, ``<results>-limit-<N>``, holding its containers, its analyses and its figures, so a sample never mixes with a whole run. Beside it, not inside it, because the container lookups glob the results directory recursively.
    """
    root = (
        Path(out_dir).resolve()
        if out_dir is not None
        else study_path_for("results", Path(base).resolve() if base is not None else spec_base(spec))
    )
    return root.with_name(f"{root.name}-limit-{sample}") if sample is not None else root


def sampled_roots(results: Path) -> list[Path]:
    """The directories beside the results directory *results* that runs sampled with ``--limit`` wrote into (:func:`results_root`)."""
    return sorted(Path(results).parent.glob(f"{Path(results).name}-limit-*"))


# Which experiments a run covers


def experiment_ids(exp: Any) -> set[str]:
    """The identifiers an experiment can be selected by.

    Its ``key``, ``name``, ``label``, and stringified ``id`` (dropping the empty ones), plus the bare numeric id those spell — ``exp-3``, ``exp3`` and ``3`` name one experiment, and an experiment carrying only ``key: exp-3`` must still answer to ``3``.
    Normalising HERE and in ``analysis_io.dependencies`` is what lets the two sides of the staleness walk intersect; normalising one side only makes every dotted spelling match nothing, and an empty stale set reads exactly like a clean one.

    Shared by ``tvbo run`` and ``tvbo workflow`` so ``--experiment`` matches the same way in both.
    """
    from tvbo.data.dataref import experiment_id

    spellings = {
        getattr(exp, "key", None),
        getattr(exp, "name", None),
        getattr(exp, "label", None),
        str(getattr(exp, "id", "")),
    } - {None, ""}
    return spellings | {experiment_id(s) for s in spellings} - {None}


def select_experiments(study: Any, ids: str | None = None) -> list:
    """The experiment records of *study*, or the comma-separated *ids* subset of them.

    An id is matched against every spelling :func:`experiment_ids` accepts, so ``--experiment`` selects the same way in every verb; a selector that matches nothing raises `StudyRunError`. The records are datamodel objects — :func:`runtime_experiment` turns each into one that can ``run`` and ``render``, which callers do one at a time so a long study never holds every materialised experiment at once.
    """
    from tvbo.utils import as_list

    records = as_list(getattr(study, "experiments", None))
    if ids is None:
        return records
    wanted = {s.strip() for s in str(ids).split(",") if s.strip()}
    records = [e for e in records if wanted & experiment_ids(e)]
    if not records:
        raise StudyRunError(f"No experiment(s) matching {ids!r} in study.")
    return records


def experiment_owner(records: list):
    """A lookup from an identifier an experiment of *records* answers to (:func:`experiment_ids`) to its position, ``None`` for one none of them answers to. An experiment's own ``id`` wins over another's ``key``, ``name`` or ``label`` spelling the same, and an identifier no experiment spells exactly is read as the bare id it spells (``exp-3`` as ``3``). The lookup raises `ValueError` for one that several experiments answer to and that is no experiment's ``id``, since choosing one of them would be a guess."""
    from tvbo.data.dataref import experiment_id

    ids = [{str(getattr(record, "id", ""))} - {""} for record in records]
    ids = [own | {experiment_id(s) for s in own} - {None} for own in ids]
    owners: dict[str, list[int]] = {}
    for index, record in enumerate(records):
        for spelling in experiment_ids(record) - ids[index]:
            owners.setdefault(spelling, []).append(index)
    for index, own in enumerate(ids):
        owners.update(dict.fromkeys(own, [index]))

    def owner(spelling) -> int | None:
        found = owners.get(str(spelling)) or owners.get(experiment_id(spelling)) or [None]
        if len(found) > 1:
            raise ValueError(
                f"{str(spelling)!r} names several experiments, {[records[i].id for i in found]}; name the one meant by its id."
            )
        return found[0]

    return owner


def in_dependency_order(records: list, source_file=None) -> list:
    """*records* with each after every other one among them whose result it reads (:func:`tvbo.run.workflow.result_dependencies`, the study being the one *source_file* belongs to), and otherwise in declared order: of the experiments free to run next, the one declared first runs.

    Raises:
        StudyRunError: The records read each other's results in a ring, so none can run first.
    """
    import heapq
    from graphlib import CycleError, TopologicalSorter

    from tvbo.run.workflow import result_dependencies

    owner = experiment_owner(records)
    sorter = TopologicalSorter()
    for index, record in enumerate(records):
        sorter.add(index, *{owner(d) for d in result_dependencies(record, source_file)} - {None, index})
    try:
        sorter.prepare()
    except CycleError as exc:
        raise StudyRunError(
            f"Experiments {[getattr(records[i], 'id', i) for i in exc.args[1]]} read each other's results, so none of them can run first."
        ) from exc
    ready: list[int] = []
    order: list[int] = []
    while sorter.is_active():
        for index in sorter.get_ready():
            heapq.heappush(ready, index)
        order.append(heapq.heappop(ready))
        sorter.done(order[-1])
    return [records[i] for i in order]


def _refuse_reads_of_later_analyses(records: list, after: list) -> None:
    """Raise before a whole run where an experiment of *records* reads an analysis that runs after the experiments, one that reads an experiment's result itself: the experiment would read that analysis's container from an earlier run, or none."""
    from tvbo.data.analysis_io import analysis_name

    later = {analysis_name(a) for a in after}
    for record in records:
        read = [name for name in record.referenced_analyses() if name in later]
        if read:
            raise StudyRunError(
                f"Experiment {getattr(record, 'id', None)!r} reads analysis {read[0]!r}, which reads an experiment's result and so runs after the experiments in a whole-study run. Produce it first (`tvbo run <study> --analysis {read[0]}`), then run the experiment with `--experiment`."
            )


def runtime_experiment(study: Any, record: Any) -> Any:
    """*record* materialised through ``study.get_experiment``, which is keyed on its ``id``; a `StudyRunError` names what usually stops one from loading. An experiment that is not one of the study's own records is already materialised and is returned as it is."""
    from tvbo.utils import as_list

    if not hasattr(study, "get_experiment") or not any(record is own for own in as_list(getattr(study, "experiments", None))):
        return record
    record_id = getattr(record, "id", None)
    try:
        return study.get_experiment(record_id)
    except Exception as e:
        raise StudyRunError(
            f"Could not resolve experiment {record_id!r} to a runnable object: {e}\nIf the recipe references custom builder/analysis modules (e.g. `module: my_networks`), make them importable — run from their directory or set PYTHONPATH."
        ) from e


def figure_code_modules(figures: Any) -> list[str]:
    """The ``code_modules`` the *figures* declare, deduplicated in declaration order.

    Importing one registers the custom panels and transforms its figures name, which is why a study run imports them before its experiments and ``tvbo workflow`` bundles them into a kit's ``code/``.
    """
    from tvbo.utils import as_list

    return list(dict.fromkeys(str(m) for fig in as_list(figures) for m in as_list(getattr(fig, "code_modules", None))))


def has_nested(obj: Any) -> bool:
    """Whether *obj* is a study that aggregates others, which is the only thing that changes how a run proceeds."""
    from tvbo.utils import as_list

    return bool(as_list(getattr(obj, "studies", None)))


# Provenance: every container records the run that wrote it


def _spec_kit(spec: str) -> Path | None:
    """The workflow kit *spec* is a document of (:func:`tvbo.data.provenance.kit_of`), or ``None`` for one in no kit or that is no file."""
    from tvbo.data.provenance import kit_of

    document = spec_file(spec)
    return kit_of(document) if document is not None else None


def provenance_root(spec: str, out_dir: Path | None, *, base: Path | None = None) -> Path:
    """The root a recorded ``used:`` edge names its containers relative to.

    The kit a spec of a workflow kit is in (:func:`tvbo.data.provenance.kit_of`), so a kit moved with its results still names its files. Else the STUDY the spec belongs to, even when ``-o`` sends the data elsewhere: both ends of an edge have to spell a container identically, and the study is the frame the reader resolves them in. A spec that is in no study has no such root. Its own directory is the frame of results redirected to a place below it, so the two can be moved together. Of a curated experiment, run by name or straight out of the installed database, the results themselves are: *out_dir* when they were redirected, else *base*, the root the run writes into, which defaults to the spec's own directory. *out_dir* is ``-o`` as the caller gave it, not the directory it resolves to: the question is whether the results were redirected, and a resolved default answers that yes every time.
    """
    from tvbo.utils.study_layout import study_root

    if (kit := _spec_kit(spec)) is not None:
        return kit
    own = spec_base(spec)
    try:
        return study_root(own)
    except FileNotFoundError:
        if out_dir is not None:
            written = Path(out_dir).resolve()
            return own if spec_file(spec) is not None and written.is_relative_to(own) else written
        return Path(base).resolve() if base is not None else own


def study_id(owner: Any, spec: str) -> str:
    """The name *owner*, the study (or lone experiment) at *spec*, records its containers under: for an experiment taken from a study, that study's (:meth:`SimulationStudy.get_experiment`), else its ``citekey``, else its ``key``, else the name the kit it is in states (:data:`tvbo.data.provenance.STUDY_FILE`), else the spec's stem; the ``<study>`` of ``tvbo:ana/<study>/<name>``."""
    from tvbo.data.provenance import STUDY_FILE

    own = getattr(owner, "_study_id", None) or getattr(owner, "citekey", None) or getattr(owner, "key", None)
    if not own and (kit := _spec_kit(spec)) is not None:
        stated = kit / STUDY_FILE
        own = stated.read_text(encoding="utf-8").strip() if stated.is_file() else None
    return str(own or Path(spec).stem)


def experiment_iri(study: str, experiment: Any) -> str:
    """The IRI a run of *experiment* of *study* (:func:`study_id`) is recorded under, ``tvbo:exp/<study>/exp-<id>``."""
    return f"tvbo:exp/{study}/exp-{getattr(experiment, 'id', None) or getattr(experiment, 'name', None)}"


def analysis_iri(study: str, name: str) -> str:
    """The IRI the container of analysis *name* of *study* (:func:`study_id`) is recorded under."""
    return f"tvbo:ana/{study}/{name}"


def require_declared(*owners) -> None:
    """Refuse, before anything runs, a run of *owners* whose environments declare a ``pypi`` package this interpreter lacks or holds at a version they exclude, naming each and the command that installs them. Each owner is an experiment run on its own or a study holding only what the run runs (:func:`_running`), so a package of an experiment, analysis or sub-study the run leaves out is not asked for.

    Raises:
        StudyRunError: A declared package is missing or at an excluded version.
    """
    unmet = unmet_requirements(*owners)
    if unmet:
        listed = ", ".join(f"{spec} ({why})" for spec, why in unmet)
        install = " ".join(shlex.quote(spec) for spec, _ in unmet)
        raise StudyRunError(
            f"this environment lacks packages the spec declares: {listed}. Install them with `pip install {install}`, or pass `--container` an image that holds them."
        )


_DECLARED_CHECKED: ContextVar[bool] = ContextVar("tvbo_declared_checked", default=False)


@contextmanager
def declared_checked(*owners):
    """The scope of a run of *owners*, whose declared packages are checked on entry (:func:`require_declared`) unless a run enclosing it checked its own; nothing run inside asks again, since a study's ``workflow`` may replace the packages one of its experiments declares (:func:`tvbo.run.workflow.required`)."""
    if _DECLARED_CHECKED.get():
        yield
        return
    require_declared(*owners)
    token = _DECLARED_CHECKED.set(True)
    try:
        yield
    finally:
        _DECLARED_CHECKED.reset(token)


def _running(study, experiments: list, analyses: list):
    """*study* holding only what one run of it runs: *experiments*, *analyses*, and none of its sub-studies, each of which runs on its own."""
    return study.model_copy(update={"experiments": experiments, "analyses": analyses, "studies": None})


def provenance_ctx(
    spec: str, owner: Any, out_dir: Path | None = None, *, base: Path | None = None, experiment: Any = None
) -> dict:
    """What a run needs in hand to record itself beside each container it writes; *owner* is the study (or lone experiment) the records name, and *experiment* the experiment the run is about to run whole, if it runs one: a run of part of one (:attr:`RunOptions.as_declared`) records no digest.

    Always built. The record goes into the container's own sidecar, which is a product of the run and never tracked, so remembering what happened costs one key in a file the run was writing anyway — there is nothing for a study to switch off. ``plan`` is the recipe *spec* named as the records name every file (:func:`tvbo.data.provenance.entity_name`), the document each run followed; a spec that is not a file, such as a curated experiment run by name, has none. ``plan_revision`` is its version when the run starts (:func:`followed_revision`). ``experiment_yaml_hash`` is *experiment* with its overrides applied, digested before pinning or running can touch it, a pin its own axis reads from a reference included. A field that cannot be read is left out with a warning (:func:`_for_the_record`).
    """
    from tvbo.data import provenance

    root = provenance_root(spec, out_dir, base=base)
    document = spec_file(spec)
    return {
        "study_root": root,
        "plan": _plan_name(document, root) if document is not None else None,
        "plan_revision": followed_revision(document, root) if document is not None else None,
        "experiment_yaml_hash": _for_the_record(
            f"digest of experiment {getattr(experiment, 'id', '?')}", provenance.experiment_digest, experiment
        )
        if experiment is not None
        else None,
        "study": study_id(owner, spec),
        "started_at": provenance.now(),
        "declared": tuple(r["package"] for r in declared_requirements(owner) if r["package"]),
    }


def _plan_name(document: Path, root: Path) -> str:
    """The recipe *document* as the records of a run framed by *root* name it (:func:`tvbo.data.provenance.entity_name`): one in a workflow kit by its place there, which a job's copy of the kit shares."""
    from tvbo.data.provenance import entity_name, kit_of

    kit = kit_of(document)
    return entity_name(document, root) if kit is None else str(document.relative_to(kit))


_REVISIONS: ContextVar[dict | None] = ContextVar("tvbo_revisions", default=None)


@contextmanager
def _one_revision(places=()):
    """The scope of one run, of a study or of the tree of studies it is part of, in which :func:`followed_revision` reads each document's revision once, that of each ``(spec, root)`` of *places* as it opens, so a commit made while the run computes is not recorded for what follows it."""
    if _REVISIONS.get() is not None:
        yield
        return
    token = _REVISIONS.set({})
    try:
        for spec, root in places:
            if (document := spec_file(spec)) is not None:
                followed_revision(document, provenance_root(spec, None, base=root))
        yield
    finally:
        _REVISIONS.reset(token)


def followed_revision(document: Path, root: Path) -> str | None:
    """The revision of *document* a run of the study at *root* records (:func:`tvbo.data.provenance.plan_revision`), the one its run began with where it is part of one (:func:`_one_revision`)."""
    from tvbo.data.provenance import plan_revision

    held = _REVISIONS.get()
    held = {} if held is None else held
    if document not in held:
        held[document] = _for_the_record(f"revision of {document.name}", plan_revision, document, root)
    return held[document]


def _for_the_record(missing: str, read, *arguments):
    """What *read* gives for the record of a run, or ``None`` with a warning that the record will hold no *missing* when it cannot be read, since bookkeeping never stops a run."""
    try:
        return read(*arguments)
    except Exception as e:  # noqa: BLE001 — the run goes ahead; only its record is less complete
        logger.warning(f"the record of this run will hold no {missing} ({type(e).__name__}: {e})")
        return None


def _emit_provenance(ctx: dict | None, container: Path, produced_by: str, outputs=(), used=()) -> None:
    """Record one container's run, reporting rather than raising if it cannot be written.

    A run that computed its result has succeeded; failing it afterwards over its own bookkeeping would throw away the compute. The warning names what is missing so the gap is visible rather than silent.
    """
    if ctx is None:
        return
    from tvbo.data import provenance

    try:
        provenance.emit(
            container=Path(container),
            produced_by=produced_by,
            outputs=outputs,
            used=used,
            root=ctx.get("study_root"),
            plan=ctx.get("plan"),
            plan_revision=ctx.get("plan_revision"),
            experiment_yaml_hash=ctx.get("experiment_yaml_hash"),
            started_at=ctx.get("started_at"),
            command=ctx.get("command"),
            declared=ctx.get("declared", ()),
            environment=ctx.get("environment"),
        )
    except Exception as e:  # noqa: BLE001 — the result stands; only its record is missing
        logger.warning(f"provenance for {Path(container).name} not written ({type(e).__name__}: {e})")


def _analysis_inputs(analysis, root, ctx: dict | None, targets=None):
    """The containers an analysis's ``used:`` arguments read, a quantity's reading among *targets*, the study's, included (:func:`tvbo.data.analysis_io.analysis_refs`), so its activity records what it consumed and not only what it produced.

    Without these the records describe each run in isolation; with them a study's provenance is the derivation graph its analyses actually form.
    """
    if analysis is None or ctx is None:
        return ()
    from tvbo.data.analysis_io import analysis_refs
    from tvbo.data.provenance import input_containers

    return input_containers(analysis_refs(analysis, targets), results_root=root, study_root=ctx["study_root"])


def _experiment_inputs(experiment, spec: str, root, ctx: dict, options: RunOptions) -> list[str]:
    """The containers *experiment*, a run of *spec* under *options*, reads from *root* for the subject the run is of, else its dataset's own, and the session of that subject, as its record names them: those its ``used:`` references name (:meth:`SimulationExperiment.declared_references`), a network's file left out, and the results of the experiments it starts from or sources (:func:`tvbo.run.workflow.result_dependencies`); none, with a warning, when they cannot be told, since bookkeeping never stops a run."""
    from tvbo.data.dataref import names_a_network
    from tvbo.data.provenance import input_containers
    from tvbo.datamodel import DataRef
    from tvbo.run.workflow import result_dependencies

    try:
        refs = [ref for ref in experiment.declared_references() if not names_a_network(ref, spec_base(spec))]
        refs += [DataRef(experiment=source) for source in result_dependencies(experiment, spec, refs=())]
        subject = options.subject or getattr(getattr(experiment, "dataset", None), "active_subject", None)
        return input_containers(
            refs, results_root=root, study_root=ctx["study_root"], subject=subject, session=options.session
        )
    except Exception as e:  # noqa: BLE001 — the run goes ahead; only its record lacks the inputs
        logger.warning(
            f"the record of experiment {getattr(experiment, 'id', '?')} will name no container it read ({type(e).__name__}: {e})"
        )
        return []


def _container_vars(path: Path) -> list[str]:
    """The data variables a written container actually holds, read back from it."""
    import xarray as xr

    try:
        with xr.open_dataset(path, engine="h5netcdf") as ds:
            return sorted(str(v) for v in ds.data_vars)
    except Exception:  # noqa: BLE001 — an unreadable container is reported by whoever needs its data
        return []


def _record_run(ctx: dict | None, experiment, saved) -> None:
    """Describe the container a run just wrote, in that container's own sidecar.

    The written paths are the authority on which file to describe — a run that shards, fans over subjects, or writes nothing at all is then recorded as what it actually produced rather than as what the stem predicted.
    """
    if ctx is None:
        return
    containers = [
        Path(p) for p in ([saved] if isinstance(saved, (str, Path)) else list(saved or [])) if str(p).endswith(".h5")
    ]
    for container in containers:
        _emit_provenance(
            ctx, container, experiment_iri(ctx["study"], experiment), _container_vars(container), ctx.get("used", ())
        )


def record_gathered(ctx: dict, experiment, parts, container) -> None:
    """Describe the *container* a sweep of *experiment* was gathered into, by what the records of its *parts* say of the run (:func:`tvbo.data.provenance.run_of_parts`); parts that hold no record leave it without one, with a warning, and so do records that cannot be combined, since bookkeeping never fails a gather."""
    from tvbo.data.provenance import run_of_parts

    try:
        run = run_of_parts(parts, ctx["study_root"])
    except Exception as e:  # noqa: BLE001 — the gathered container stands; only its record is missing
        logger.warning(
            f"{Path(container).name} holds no record of a run, since those of its parts cannot be combined ({type(e).__name__}: {e})"
        )
        return
    if not run:
        logger.warning(f"{Path(container).name} holds no record of a run, since none of its {len(parts)} parts holds one")
        return
    _record_run({**ctx, **run}, experiment, container)


# One experiment


def apply_overrides(experiment, overrides: Iterable[tuple[str, Any]]) -> list:
    """Apply ``(dotted.path, value)`` overrides to a resolved experiment in place, and return what they invalidated.

    Traverses attributes and keyed collections (LinkML keyed dicts) so one recipe can stay the single source of truth while a run uses test settings. A key of a mapping may itself hold dots (`explorations.sweep.space.Model.g.domain.n`). A mapping set on a slot that holds one record class is built as that record (:func:`_record_for_slot`), and one set as an entry of a keyed collection as a record of the collection's class named by its key (:func:`set_slot`), as the recipe would have built either. A slot set to none over a value is one the record states as null (:func:`tvbo.datamodel.dialect.state_nulls`), so the record written out, a kit's frozen spec among them, says so instead of taking the curated value back. Mutates the loaded object only — the recipe file is untouched.

    Anything on the path that has already MATERIALISED from its declaration is invalidated before the value is written, and the path is then walked again, so what the invalidation puts back (the nodes and the count a node selection replaced) cannot overwrite the value and the rebuild starts from it. Without this an override of, say, a graph generator's connectome is reported and then ignored — the network resolved at load time and keeps the matrix it built — and the run completes, looks right, and is not the run that was asked for. An override of the experiment's ``execution.random_seed`` invalidates its network when the network drew a random subset of its source's nodes from it (:func:`_invalidate_drawn_network`), so the rebuild draws again. The invalidated objects are returned once each, in the order the overrides reached them, for :func:`rebuild_invalidated` to rebuild after every override has landed, since a declaration several overrides change together is consistent only at the end.
    """
    from tvbo.run.cells import slot_step

    def _step(cur, seg):
        try:
            return slot_step(cur, seg)
        except LookupError as e:
            raise StudyRunError(f"--set: {e}") from e

    def _walk(segs) -> list:
        chain = [experiment]
        for seg in segs:
            chain.append(_step(chain[-1], seg))
        return chain

    def _keys(path: str) -> list[str]:
        """The keys *path* names, a mapping's key taken as the longest run of segments that is one of its keys (an exploration axis is keyed `Model.g`)."""
        parts, keys, cur = [p for p in path.split(".") if p], [], experiment
        while parts:
            take = 1
            if isinstance(cur, dict):
                take = next((n for n in range(len(parts), 1, -1) if ".".join(parts[:n]) in cur), 1)
            keys.append(".".join(parts[:take]))
            parts = parts[take:]
            if parts:
                cur = _step(cur, keys[-1])
        return keys

    invalidated: dict[int, Any] = {}
    for path, value in overrides:
        segs = _keys(path)
        target = _invalidate_on_path(_walk(segs[:-1])) or _invalidate_drawn_network(experiment, segs)
        chain = _walk(segs[:-1])
        try:
            value = _record_for_slot(chain[-1], segs[-1], value)
        except (TypeError, ValueError) as exc:
            raise StudyRunError(f"--set {path}: {exc}") from exc
        set_slot(chain, segs, value)
        if target is not None:
            invalidated.setdefault(id(target), target)
        logger.info(
            f"--set {path} = {value!r}" + (f"  ({type(target).__name__} rebuilds from it)" if target is not None else "")
        )
    return list(invalidated.values())


def set_slot(chain: list, segs: list[str], value) -> None:
    """Set *value* at the last of *segs* on ``chain[-1]``, what the segments before it name from ``chain[0]``: an entry of a keyed collection a record declares as the entry a recipe declaring the value there holds (:func:`keyed_entry`), by assigning the collection anew on that record, ``chain[-2]``, so the datamodel builds the entry, named by its key, and validates it as a recipe's does; a slot of a record by assignment, one set to none over a value stated as null (:func:`tvbo.datamodel.dialect.state_nulls`); a key of any other mapping by item. Every coupling the value set is or holds, a whole network's and a network's ``coupling`` collection's included, is filled from the function it names as a loaded recipe's is (:meth:`tvbo.behaviour.coupling.CouplingBehaviour.filled`)."""
    from tvbo.datamodel import Coupling, Network
    from tvbo.utils import network_couplings

    cur, leaf = chain[-1], segs[-1]
    if isinstance(cur, dict) and len(chain) > 1 and segs[-2] in getattr(type(chain[-2]), "model_fields", {}):
        owner, collection = chain[-2], segs[-2]
        setattr(owner, collection, {**cur, leaf: keyed_entry(owner, collection, leaf, value)})
        held = getattr(owner, collection)[leaf]
    elif isinstance(cur, dict):
        cur[leaf] = held = value
    elif hasattr(cur, leaf):
        before = getattr(cur, leaf)
        setattr(cur, leaf, value)
        held = getattr(cur, leaf)
        if value is None and before is not None and leaf in getattr(type(cur), "model_fields", {}):
            state_nulls(cur, {leaf})
    else:
        try:
            cur[leaf] = held = value
        except Exception:
            setattr(cur, leaf, value)
            held = value
    couplings = network_couplings(held) if isinstance(held, Network) else held if isinstance(held, dict) else {leaf: held}
    for coupling in couplings.values():
        if isinstance(coupling, Coupling):
            coupling.filled()


def keyed_entry(owner, collection: str, key: str, value):
    """*value* as the entry *key* of *owner*'s keyed *collection* holds it where a recipe declares *value* there: its shortcuts lifted as the loader lifts them, and, where it names the record the collection holds there or none (``iri``), merged over that entry as a recipe refining the record states it, a null dropping its key (:func:`tvbo.utils.deep_merge`) and stated as null by the entry, beside the nulls the held one states (:func:`tvbo.datamodel.dialect.restate_nulls`), so ``dynamics.parameters.a: {value: 1.0}`` keeps the domain and description of ``a``, ``domain: null`` leaves it unbounded, and ``algorithm: null`` leaves the slot at its default; a value naming another record, or set where the collection holds none, is a new record, which takes nothing from the held one and is built as a recipe builds it, its ``iri`` expanded before its nulls apply; *value* as given where it is a built record.

    Raises:
        ValueError: *value* states a name other than *key*, naming both.
    """
    from tvbo.behaviour._enrich import _schema_class
    from tvbo.datamodel.dialect import KEYED_COLLECTIONS, STATED_NULLS, fold_aliases, lift_shortcuts, restate_nulls
    from tvbo.utils import deep_merge, record_dict

    schema_class = _schema_class(type(owner))
    identifier = KEYED_COLLECTIONS.get(schema_class, {}).get(collection)
    if isinstance(value, dict) and value.get(identifier, key) != key:
        raise ValueError(
            f"the entry {key!r} of `{collection}` states the {identifier} {value[identifier]!r}, and an entry is named by its key; leave its {identifier} out, or set the entry {value[identifier]!r}"
        )
    if hasattr(value, "model_fields"):
        return value
    stated = lift_shortcuts(schema_class, fold_aliases(schema_class, {collection: {key: value}}))[collection][key]
    held = (getattr(owner, collection, None) or {}).get(key)
    iri = getattr(held, "iri", None)
    if held is None or not isinstance(stated, dict) or stated.get("iri", iri) != iri:
        return stated
    member = _schema_class(type(held))
    merged = restate_nulls(member, deep_merge(restate_nulls(member, record_dict(held)), stated, drop_null=True), stated)
    nulls = merged.pop(STATED_NULLS, ())
    merged.pop("iri", None)  # The held entry is expanded already; a second expansion brings a nulled slot back.
    entry = type(held)(**merged)
    if iri is not None:
        entry.iri = iri
    state_nulls(entry, nulls)
    return entry


def _record_for_slot(holder, leaf: str, value):
    """*value* as the datamodel record the slot *leaf* of *holder* holds, built as a recipe builds it, its ``iri`` expanded before its nulls apply, when *value* is a mapping and the slot holds one record class (:func:`~tvbo.datamodel.dialect.slot_record`), such as ``node_selection`` or ``graph_generator``; any other value unchanged, a keyed collection included."""
    from tvbo.behaviour._enrich import _schema_class

    if not isinstance(value, dict):
        return value
    record, keyed = slot_record(_schema_class(type(holder)), leaf)
    return record(**value) if record is not None and not keyed else value


def _invalidate_on_path(chain: list):
    """Invalidate the innermost object on *chain* that materialises from its declaration.

    Returns the object invalidated, or ``None``. Innermost wins: an override inside one network's generator must not rebuild an unrelated network beside it.
    """
    for obj in reversed(chain):
        invalidate = getattr(obj, "invalidate_resolution", None)
        if callable(invalidate):
            invalidate()
            return obj
    return None


def _seed_redraws_network(experiment, segs: list[str]) -> bool:
    """Whether the override path *segs* sets the ``execution.random_seed`` *experiment*'s network drew a random subset of its source's nodes from."""
    network = getattr(experiment, "network", None)
    return segs in (["execution"], ["execution", "random_seed"]) and network is not None and network._draws_a_subset()


def _invalidate_drawn_network(experiment, segs: list[str]):
    """Invalidate *experiment*'s network where the override path *segs* sets the seed it drew its nodes from (:func:`_seed_redraws_network`), so the rebuild draws again from the seed set. Returns the network invalidated, or ``None``."""
    if not _seed_redraws_network(experiment, segs):
        return None
    experiment.network.invalidate_resolution()
    return experiment.network


def rebuild_invalidated(objects, experiment=None) -> None:
    """Resolve again each object an override invalidated (:func:`apply_overrides`), from the directory of the recipe it was loaded from, so the run receives what the overridden declaration builds. A network that keeps a random subset of its source's nodes draws it from the ``execution.random_seed`` of *experiment*, as its build did."""
    from tvbo.behaviour.experiment import _stated_seed
    from tvbo.behaviour.network import drawing_from

    with drawing_from(_stated_seed(experiment)):
        for obj in objects:
            obj._resolve(source_dir=getattr(obj, "_source_dir", None))


def apply_max_iterations(experiment, n: int | None) -> None:
    """Cap every algorithm's and stage's ``n_iterations`` (and any optimization's ``max_iterations``) to *n* for THIS run — a smoke override, the recipe untouched.

    The post-tuning evaluation of a fit — the memory- and time-critical part of a long-horizon run — is independent of how many tuning iterations preceded it, so a handful of iterations is enough to verify the fit executes and its long-horizon post-tuning observables stream within memory. Mirrors :func:`apply_overrides`: it mutates only the loaded object, so one recipe stays the single source of truth.
    """
    if n is None:
        return
    capped = 0

    def _cap(holder):
        nonlocal capped
        if isinstance(holder, dict):
            cur = holder.get("n_iterations")
            if isinstance(cur, int) and cur > n:
                holder["n_iterations"] = n
                capped += 1
        else:
            cur = getattr(holder, "n_iterations", None)
            if isinstance(cur, int) and cur > n:
                holder.n_iterations = n
                capped += 1

    algos = getattr(experiment, "algorithms", None) or {}
    for algo in algos.values() if hasattr(algos, "values") else algos:
        _cap(algo)
        for stage in getattr(algo, "stages", None) or []:
            _cap(stage)

    opts = getattr(experiment, "optimizations", None) or {}
    for opt in opts.values() if hasattr(opts, "values") else opts:
        cur = getattr(opt, "max_iterations", None)
        if isinstance(cur, int) and cur > n:
            opt.max_iterations = n
            capped += 1

    logger.info(f"--max-iterations {n}: capped {capped} iteration count(s)")


def apply_axis_pins(experiment, pins: Iterable[tuple[str, Any]]) -> None:
    """Pin fanned exploration axes to single values for THIS run — the workflow fan-out's per-cell restriction (the model-scope sibling of ``--subject``).

    For each ``(parameter, value)``: set the axis's parameter on the experiment so the base (representative) run uses it — every DECLARED observation, host or not, is computed on that run, so this is what makes a fanned cell's host observation land at the cell's coordinates — AND drop that axis from every exploration so the sweep does not re-expand it. An exploration left with no axes is removed, collapsing the run to a single point. The run's container records each axis pinned whole as a scalar coordinate at the pinned value, so a cell of a fan-out says which point of the sweep it is and keeps the dimensions of an unpinned run.

    A pin's path names a slot of the experiment, which it means in every cell, or a name, a model, coupling, network or noise parameter or an initial condition, which means something only in the experiment a cell runs (:func:`tvbo.run.cells.pin_scope`). The pins on slots are set first, an outer slot before one inside it, so a model parameter, or the amplitude of the noises a model drives, is set on the model a ``dynamics`` pin sets. Every other pin and every axis still declared, whole-run or swept inside the run, is then read on the experiment as those pins leave it, as the slots it writes (:func:`tvbo.run.cells.slots_written`), and what cannot be set together is refused (:func:`tvbo.run.cells.colliding`) before the other pins are set. A pin drops its own axis, whatever value it sets, and every axis writing exactly its slots, however that axis spells it, and records each as its coordinate under the axis's own parameter at the pin's label. A pin of a whole-run axis names one of the points the axis lists by its label (:func:`tvbo.run.cells.pinned_value`), which is set and recorded as the coordinate, so a cell of a ``dynamics`` axis is pinned and placed by the IRI of its model; a pin of any other axis sets the value it gives. A run whose pins set another model keeps the model the experiment declared before them in its result stem, none where it declared none (:func:`tvbo.adapters.bids.stem_model`), and a run whose pins set no other model names whatever model its dynamics declares when it is saved.

    A parameter written ``<path>[<element>]`` pins one element of a per-node parameter (:func:`_pin_element`): the element is the index its ``element:`` declares or a node label, and the other elements keep sweeping.
    """
    from tvbo.adapters.bids import declared_model, stem_model
    from tvbo.run.cells import (
        ELEMENT_PIN,
        colliding,
        explored_axes,
        pin_scope,
        pinned_value,
        refuse_renumbering,
        run_explorations,
        runs_each_cell,
        slots_written,
    )

    pins = [(str(parameter), label) for parameter, label in pins]
    if not pins:
        return
    declared = stem_model(experiment)
    whole_run = explored_axes(run_explorations(experiment))
    elements = [pin for pin in pins if ELEMENT_PIN.fullmatch(pin[0])]
    pins = [pin for pin in pins if not ELEMENT_PIN.fullmatch(pin[0])]
    axes = [
        (str(name), str(getattr(axis, "parameter", None) or key), runs_each_cell(expl))
        for name, expl in keyed_items(getattr(experiment, "explorations", None), "explorations")
        for key, axis in keyed_items(getattr(expl, "space", None), "space")
    ]

    def value(parameter, label):
        try:
            return pinned_value(whole_run[parameter], label) if parameter in whole_run else label
        except ValueError as exc:
            raise StudyRunError(f"--pin {parameter}={label}: {exc}") from exc

    on_slots = {parameter for parameter, _ in pins if pin_scope(experiment, parameter)[0] == "slot"}
    for parameter, label in sorted((pin for pin in pins if pin[0] in on_slots), key=lambda pin: pin[0].count(".")):
        _set_axis_parameter(experiment, parameter, value(parameter, label))
    slots = {parameter: set(slots_written(experiment, parameter)) for parameter in {*dict(pins), *(q for _, q, _ in axes)}}
    if why := colliding(pins, axes, slots):
        raise StudyRunError(f"--pin: {why}")
    reached = {q for q in slots for p, _ in pins if q == p or slots[q] == slots[p] != set()}
    try:
        refuse_renumbering(experiment, reached)
    except ValueError as exc:
        raise StudyRunError(f"--pin: {exc}") from exc
    for parameter, label in pins:
        if parameter not in on_slots:
            _set_axis_parameter(experiment, parameter, value(parameter, label))
        for dropped in _drop_exploration_axis(
            experiment, lambda q, own=parameter: q == own or slots[q] == slots[own] != set()
        ):
            _record_pin(experiment, dropped, label)
        logger.info(f"--pin {parameter} = {label!r}")
    for parameter, label in elements:
        element = ELEMENT_PIN.fullmatch(parameter)
        _pin_element(experiment, element["path"], element["element"], label)
        logger.info(f"--pin {parameter} = {label!r}")
    if declared_model(experiment) != declared:
        experiment._declared_model = declared


def _record_pin(owner, parameter: str, value) -> None:
    """Keep *value* as the pin of *parameter* in *owner*'s ``_pinned_axes``, which its container records as a scalar coordinate."""
    owner._pinned_axes = {**(getattr(owner, "_pinned_axes", None) or {}), parameter: value}


def pin_analysis_cell(analysis, pins: Iterable[tuple[str, Any]]) -> None:
    """Hold each axis *pins* names at its value for THIS run, so *analysis* computes one cell of its sweep: the swept argument's literal ``value`` is set, in the type a run of the whole sweep hands that cell (:func:`tvbo.data.analysis_io.cell_value`), and the axis dropped (:func:`_drop_exploration_axis`), as :func:`apply_axis_pins` does for an experiment's cell. Each pin is kept in the analysis's ``_pinned_axes`` (:func:`_record_pin`), by parameter, which its container holds as a scalar coordinate (:func:`tvbo.data.analysis_io.run_analysis`), so a gather of the cells places each by what it holds.

    Raises:
        StudyRunError: A pin names no argument the analysis sweeps (:func:`tvbo.data.analysis_io.swept_axes`); its axis over curated functions is no argument and is not pinned.
    """
    from tvbo.data.analysis_io import CURATED_AXIS, analysis_name, cell_value, swept_axes

    swept = {axis.parameter: axis for axis in swept_axes(analysis) if axis.parameter != CURATED_AXIS}
    arguments = dict(keyed_items(analysis.arguments))
    for parameter, value in pins:
        if parameter not in swept:
            raise StudyRunError(
                f"--pin {parameter}: analysis {analysis_name(analysis)!r} sweeps {', '.join(sorted(swept)) or 'no argument'}, and a pin holds one of its swept arguments."
            )
        argument = arguments[parameter.partition(".")[2]]
        argument.value = cell_value(argument.value, value, swept[parameter])
        _drop_exploration_axis(analysis, lambda p, pinned=parameter: p == pinned)
        _record_pin(analysis, parameter, argument.value)
        logger.info(f"--pin {parameter} = {value!r}")


def _pin_element(experiment, path: str, element: str, value) -> None:
    """Pin element *element* of the per-node parameter *path* to *value*, leaving the axis sweeping its other elements.

    The axis's domain for that element is replaced by the one value (each ``element_domains`` entry for it gets ``explored_values: [value]``, one added where the axis declares none), never removed, and the node declares the parameter at *value* (``network.nodes[i].parameters``, the per-node value every backend reads), so the base run and every cell agree on it. A parameter per node only through the values its nodes declare is declared per node (``shape: '(n_nodes,)'``), since a pin at the shared value would leave no node differing and the generated code would sweep it in lockstep. Everything is checked before anything is written, so a refused pin leaves the experiment as it was.

    Raises:
        StudyRunError: *value* is not a number, no exploration axis sweeps *path*, an axis that does takes its values from a ``builder`` or a referenced array (``values``), each point a value for every node, which no element domain overrides, the element is neither a node index of the network nor one of its node labels, *path* binds somewhere other than the dynamics (a coupling, an external input or a reserved scope, as :func:`tvbo.templates.tvboptim.utils.parameter_keypath` resolves it), or the parameter is not a per-node parameter of the dynamics.
    """
    from tvbo import datamodel as dm

    what = f"--pin {path}[{element}]"
    axes = [ax for ax in _exploration_axes(experiment) if str(getattr(ax, "parameter", "")) == path]
    if not axes:
        raise StudyRunError(f"{what}: no exploration axis sweeps {path!r}.")
    if any(getattr(ax, "builder", None) is not None or getattr(ax, "values", None) is not None for ax in axes):
        raise StudyRunError(
            f"{what}: the axis sweeping {path!r} takes its values from a builder or a referenced array, each point a value for every node, so no element of it can be held. Pin the whole axis (--pin {path}=VALUE), or sweep it through `element_domains`."
        )
    index = _node_index(experiment, element, what)
    leaf = path.rsplit(".", 1)[-1]
    try:
        value = float(value)
        binds, param = dynamics_parameter(experiment, path)
    except (TypeError, ValueError) as refusal:
        raise StudyRunError(f"{what}: {refusal}") from None
    if param is None:
        raise StudyRunError(
            f"{what}: {path!r} names no parameter of the dynamics (it binds {binds!r}), so it has no per-node value to pin."
        )
    nodes = list(experiment.network.nodes)
    if not is_per_node(param, leaf, nodes):
        raise StudyRunError(
            f"{what}: {leaf!r} holds one value for every node, so the axis sweeps it in lockstep and has no element to pin; pinning one would split it into an axis per node. Pin the whole axis (--pin {path}=VALUE), or declare the parameter per node (shape: '(n_nodes,)')."
        )
    for ax in axes:
        keyed = [
            d
            for i, d in enumerate(ax.element_domains or [])
            if (d.element if getattr(d, "element", None) is not None else i) == index
        ]
        for d in keyed:
            for slot in ("lo", "hi", "n", "step"):
                setattr(d, slot, None)
            d.explored_values = [value]
        if not keyed:
            ax.element_domains.append(dm.Range(element=index, explored_values=[value]))
    if "n_nodes" not in str(getattr(param, "shape", None) or ""):
        param.shape = "(n_nodes,)"
    if getattr(nodes[index], "parameters", None) is None:
        nodes[index].parameters = {}
    nodes[index].parameters[leaf] = dm.Parameter(name=leaf, value=value)


def _exploration_axes(experiment) -> list:
    """Every exploration axis declared on *experiment*, in declaration order."""
    from tvbo.utils import as_list

    return [ax for expl in as_list(getattr(experiment, "explorations", None)) for ax in as_list(getattr(expl, "space", None))]


def _node_index(experiment, element: str, what: str) -> int:
    """The position *element* names among *experiment*'s network nodes: an integer index, or a node label resolved through the network's region aliases.

    Raises:
        StudyRunError: An index outside the network, a label the network does not carry, or a label given for a network that declares no node labels.
    """
    net = getattr(experiment, "network", None)
    if re.fullmatch(r"\s*-?\d+\s*", element, flags=re.ASCII):
        index, n = int(element), len(getattr(net, "nodes", None) or [])
        if not 0 <= index < n:
            raise StudyRunError(f"{what}: element {index} is outside the network's {n} nodes.")
        return index
    labels = list(getattr(net, "node_labels", None) or [])
    if not labels:
        raise StudyRunError(
            f"{what}: {element!r} names a node by label, but the network declares no node labels; name the element by its index."
        )
    try:
        aliases = net.region_alias_map() if hasattr(net, "region_alias_map") else {}
    except ValueError as ambiguous:
        raise StudyRunError(f"{what}: {ambiguous}") from ambiguous
    canonical = aliases.get(element, element)
    if canonical not in labels:
        near = ", ".join(difflib.get_close_matches(element, labels, n=3)) or "none close"
        raise StudyRunError(f"{what}: the network has no node labelled {element!r} (nearest: {near}).")
    return labels.index(canonical)


def _set_axis_parameter(experiment, parameter: str, value) -> None:
    """Write an exploration axis's value onto the slot its path names, in the scope a rendered sweep binds it in (:func:`tvbo.run.cells.pin_scope`), so a pinned run and the swept grid write the same target.

    A slot path is set as ``tvbo run --set`` sets it (:func:`apply_overrides`), which rebuilds what the value invalidates. A parameter's path sets the value of that parameter of the record it names on the experiment as it stands (:func:`tvbo.run.cells.parameter_holder`), the network, a network coupling, an external input or the dynamics, and a ``noise.`` path the amplitude of every noise that drives a state variable (:func:`_set_noise_amplitude`).

    Raises:
        StudyRunError: The path names nothing the experiment holds, such as a prefix that names none of its couplings, external inputs or dynamics, an initial condition, which no slot holds, or a record the experiment does not declare, or its slot does not take *value*, naming ``--pin`` and why.
    """
    from tvbo.run.cells import parameter_holder, pin_scope, refusal, slot_step

    scope, key, leaf = pin_scope(experiment, parameter)
    where = f"--pin: cannot resolve axis parameter {parameter!r}"
    if scope == "slot":
        try:
            invalidated = apply_overrides(experiment, [(parameter, value)])
        except (StudyRunError, ValueError) as exc:
            raise StudyRunError(f"{where}: {refusal(exc)}") from exc
        rebuild_invalidated(invalidated, experiment)
        return
    if scope == "noise":
        _set_noise_amplitude(experiment, leaf, value, where)
        return
    if scope is None:
        dynamics = getattr(experiment, "dynamics", None)
        model = f"not the dynamics {dynamics.name!r}" if dynamics is not None else "the experiment declares no dynamics"
        raise StudyRunError(f"{where}: {key!r} names no coupling of the network, no external input, and {model}")
    if scope == "initial_conditions":
        raise StudyRunError(
            f"{where}: an initial condition, which a sweep the backend evaluates in one program sets and no slot of the experiment holds"
        )
    holder, path = experiment, parameter_holder(scope, key)
    for segment in path:
        holder = slot_step(holder, segment)
        if holder is None:
            raise StudyRunError(f"{where}: the experiment declares no {segment}")
    parameters = getattr(holder, "parameters", None) or {}
    entry = parameters.get(leaf)
    if entry is None:
        raise StudyRunError(f"{where}: {getattr(holder, 'name', None) or '.'.join(path)!r} has no parameter {leaf!r}")
    entry.value = value


def _set_noise_amplitude(experiment, leaf: str, value, where: str) -> None:
    """Set the parameter *leaf* of every noise a ``noise.<leaf>`` pin writes (:func:`tvbo.run.cells.noise_holders`), the integration's and each state variable's own wherever it drives at an amplitude, to *value*, so every driven state runs at it, as a ``noise.<leaf>`` axis of a rendered sweep drives them.

    Raises:
        StudyRunError: *leaf* names no noise parameter an axis sweeps, the experiment drives no state variable, or it drives them at different amplitudes, which one value would overwrite; each message starts with *where*.
    """
    from tvbo import datamodel as dm
    from tvbo.run.cells import noise_holders, slot_step
    from tvbo.templates.tvboptim.utils import noise_axis_param
    from tvbo.utils import NOISE_SCOPE

    try:
        noise_axis_param(NOISE_SCOPE + leaf)
        driven = experiment.noise_driven
    except ValueError as exc:
        raise StudyRunError(f"{where}: {exc}") from exc
    if not driven:
        raise StudyRunError(f"{where}: the experiment drives no state variable with noise, so it has no amplitude to set")
    if len(set(driven.values())) > 1:
        raise StudyRunError(
            f"{where}: the experiment drives its state variables at the noise amplitudes {driven}, which one value would overwrite"
        )
    for path in noise_holders(experiment):
        noise = functools.reduce(slot_step, path, experiment)
        parameters = noise.parameters if noise.parameters is not None else {}
        if leaf in parameters:
            parameters[leaf].value = value
        else:
            parameters[leaf] = dm.Parameter(name=leaf, value=value)
        noise.parameters = parameters


def _drop_exploration_axis(owner, pinned) -> list[str]:
    """Remove from every exploration of *owner* each axis whose parameter *pinned* accepts, and return their parameters; drop an exploration left with no axes so a fully-pinned run collapses to a single point (no empty sweep)."""
    explorations = getattr(owner, "explorations", None) or {}
    expl_items = list(explorations.items()) if hasattr(explorations, "items") else list(enumerate(list(explorations)))
    emptied, dropped = [], []
    for key, expl in expl_items:
        space = getattr(expl, "space", None)
        if not space:
            continue
        if hasattr(space, "items"):  # keyed by parameter (LinkML keyed collection)
            for axk in list(space.keys()):
                if pinned(parameter := str(getattr(space[axk], "parameter", axk))):
                    del space[axk]
                    dropped.append(parameter)
            if len(space) == 0:
                emptied.append(key)
        else:  # plain list of axes
            dropped += [str(ax.parameter) for ax in space if pinned(str(getattr(ax, "parameter", None)))]
            expl.space = [ax for ax in space if not pinned(str(getattr(ax, "parameter", None)))]
            if len(expl.space) == 0:
                emptied.append(key)
    # Reverse order so deleting by positional index from a list-form explorations does not shift later indices (dict keys are order-independent).
    for key in reversed(emptied):
        try:
            del explorations[key]
        except Exception:
            pass
    return dropped


def run_experiment(
    experiment,
    spec: str,
    out_dir: Path | None = None,
    *,
    options: RunOptions | None = None,
    owner: Any = None,
    base: Path | None = None,
) -> None:
    """Run one experiment under *options*, persist its container, and record the run in the container's sidecar.

    Args:
        experiment: A runnable experiment; the overrides, pins, iteration cap and duration in *options* are applied to it in place, and what an override invalidates is rebuilt before it runs.
        spec: The recipe the run was asked for, which roots its paths and its provenance.
        out_dir: Results directory, in place of *base*'s.
        options: How the experiment executes and saves; the defaults run it as written.
        owner: The study the experiment belongs to, which its provenance record names; the experiment itself when omitted.
        base: The study root the run writes into; defaults to the recipe's own directory.

    Raises:
        StudyRunError: An override or pin names nothing on the experiment, an element pin names no per-node parameter, a shard or limit asks a backend to slice a sweep it does not vectorise, or, run on its own, the experiment declares a package this environment lacks (:func:`require_declared`).
    """
    options = options or RunOptions()
    duration = [("integration.duration", options.duration)] if options.duration is not None else []
    rebuild_invalidated(apply_overrides(experiment, [*options.overrides, *duration]), experiment)
    # A study's run checks its packages and declares what its sample produces once, for every experiment it runs.
    checked = reading = nullcontext()
    if owner is None:
        checked = declared_checked(experiment)
        reading = _reading_sample(spec, out_dir, base, options, experiments=experiment_ids(experiment), analyses=())
    ctx = provenance_ctx(
        spec,
        experiment if owner is None else owner,
        out_dir,
        base=base,
        experiment=experiment if options.as_declared else None,
    )
    root = results_root(spec, out_dir, base=base, sample=options.sample)
    with checked, reading:
        ctx["used"] = _experiment_inputs(experiment, spec, _source_root(options, root), ctx, options)
        _run_one(experiment, root, options, ctx)


def pin_run(experiment, pins, results_root) -> list[tuple[str, Any]]:
    """Pin *experiment* at *pins*, each spelled as the axis whose slots it writes (:func:`tvbo.run.cells.axis_spelling`), and at the point each whole-run axis no pin names reads from a reference (:func:`tvbo.run.cells.referenced_pins`), read against *results_root*, where they pin every whole-run axis it lists (:func:`apply_axis_pins`); where they leave one unpinned, return them instead, the pins every whole-run cell takes besides its own (:func:`tvbo.run.cells.built_cells`), since a name is read only in the cell it is set in. A cell's pins, listed and referenced, are thus set in one call and one order, in ``tvbo run`` and in a kit's job alike."""
    from tvbo.run.cells import axis_spelling, referenced_pins, run_cell_axes

    pins = [(str(parameter), label) for parameter, label in pins]
    listed = [axis.parameter for axis in run_cell_axes(experiment)]
    beside = [parameter for parameter, _ in pins] + listed
    pins = [(axis_spelling(experiment, parameter, beside), label) for parameter, label in pins]
    pinned = {parameter for parameter, _ in pins}
    pins += referenced_pins(experiment, results_root, pinned)
    if any(parameter not in pinned for parameter in listed):
        return pins
    apply_axis_pins(experiment, pins)
    return []


def _run_one(experiment, out_dir: Path, options: RunOptions, prov_ctx: dict | None) -> None:
    """Run *experiment* pinned at ``options.pins`` (:func:`pin_run`), whole, or the slice of its sweep that ``options.shard`` or ``options.limit`` selects, on the backend it resolves once pinned (:func:`tvbo.run.backends.effective_backend`), each run capped at ``options.max_iterations`` iterations once pinned (:func:`_exec_one`).

    The backend that builds the sweep slices it (:func:`tvbo.templates.tvboptim.callbacks.sweep_slice`) and counts its cells, so an axis expanded per element or sized by a builder at run time is counted as what it runs; the counts are logged from the result. A shard past the last cell of a sweep sized at run time runs none of it and writes no container, so every array task of a kit succeeds whatever the sweep's size and the gather job reassembles the shards that hold cells. A backend that does not vectorise a swept axis refuses the slice by name: it runs a sweep only through a workflow kit, whose tasks run one cell each. An experiment with an exploration whose every cell is a whole run, still once pinned, runs its cells through :func:`_run_cells`.

    Raises:
        StudyRunError: ``--duration`` is given beside a pin or a whole-run axis that sets ``integration.duration``, the whole ``integration`` record included (:func:`tvbo.run.cells.axis_setting`), which would replace it.
        ValueError: An exploration whose every cell is a whole run declares what only a sweep evaluated in one program reads (:func:`tvbo.run.cells.refuse_run_cell_slots`), whether its axes are static or read a reference.
    """
    from tvbo.run.cells import axis_setting, refuse_run_cell_slots, run_cell_axes, run_explorations

    refuse_run_cell_slots(experiment)
    if options.duration is not None:
        set_by_cell = [*dict(options.pins), *(axis.parameter for axis in run_cell_axes(experiment))]
        if setting := axis_setting(set_by_cell, ("integration", "duration")):
            raise StudyRunError(
                f"--duration does not apply to experiment {getattr(experiment, 'id', None)!r}, whose pin or whole-run axis {setting!r} sets the duration of each cell; state the duration in the values of {setting!r} instead."
            )
    shared = pin_run(experiment, options.pins, _source_root(options, out_dir))
    if run_explorations(experiment):
        _run_cells(experiment, out_dir, options, prov_ctx, shared)
        return
    backend = effective_backend(experiment, options.backend)
    shard, limit = options.shard, options.limit
    if shard is None and limit is None:
        _exec_one(experiment, backend, out_dir, options, prov_ctx)
        return
    axes = extract_axes(experiment)
    if not axes:
        logger.info("no sweep axes on experiment; running once")
        _exec_one(experiment, backend, out_dir, options, prov_ctx)
        return
    option = "--shard" if shard is not None else "--limit"
    # Sliceable in-process only where the backend vectorises every swept axis (BackendSpec.can_vectorize).
    try:
        capabilities = resolve_backend(backend)
    except ValueError:
        capabilities = None
    fanned = [ax for ax in axes if capabilities is None or not capabilities.can_vectorize(ax.kind)]
    if fanned:
        names = ", ".join(f"{ax.parameter} ({ax.kind})" for ax in fanned)
        why = (
            "does not vectorise"
            if capabilities is not None
            else "is not in the backend capability registry, so it vectorises none of"
        )
        raise StudyRunError(
            f"{option} slices a sweep in the backend's vectorised batch, but backend {backend!r} {why}: {names}. Emit the kit with snakemake/nextflow (which fan these axes into per-cell tasks), or use a backend that vectorises them (e.g. tvboptim)."
        )
    if shard is not None:
        # Names this task's slice `split-<i>`, so N tasks writing one directory cannot overwrite each other.
        experiment._active_split = shard[0]
    _exec_one(experiment, backend, out_dir, options, prov_ctx, shard=shard, limit=None if shard is not None else limit)


def _run_cells(experiment, out_dir: Path, options: RunOptions, prov_ctx: dict | None, shared) -> None:
    """Run each cell of *experiment*'s explorations whose every cell is a whole run as its own run of the experiment pinned at the cell and at the *shared* pins every cell takes (:func:`tvbo.run.cells.built_cells`, :func:`pin_run`), one after another, every cell built once before the first runs and again as it runs, so no two are held at once, and gather the cells' containers into the experiment's one container in *out_dir* by the gather a kit runs (:func:`tvbo.data.types.reassemble_experiment_results`), beside the recipe of the whole experiment and the ``dataset_description.json`` a run writes.

    The cells' own containers are written to a temporary directory and removed once gathered, so the results directory holds the one container a reference to the experiment reads.

    Each cell runs on the backend it resolves once pinned (:func:`tvbo.run.backends.effective_backend`), so an ``execution.backend`` axis runs each of its cells on its own backend.

    Raises:
        StudyRunError: ``--shard`` or ``--limit`` asks for a slice of a sweep a backend vectorises, ``--rendered`` for one script, which every cell would run in place of its own, ``--backend`` for every cell of an axis that sets ``execution.backend``, or an axis sets ``execution.accelerator``, which one process does not change between cells, each whole ``execution`` record included (:func:`tvbo.run.cells.axis_setting`).
        ValueError: A cell cannot be built, naming it, before any cell runs.
    """
    import tempfile

    from tvbo.data.types import reassemble_experiment_results, write_dataset_description
    from tvbo.run.cells import axis_names, axis_setting, built_cells, cell_name, pinned_cell
    from tvbo.run.workflow import gathered_axes

    pinned = {str(parameter) for parameter, _ in shared}
    declared, whole_run = gathered_axes(experiment)
    axes, whole_run = {k: v for k, v in declared.items() if k not in pinned}, whole_run - pinned
    asked = {
        "--shard": options.shard,
        "--limit": options.limit,
        "--rendered": options.rendered_code,
        "--backend": options.backend if axis_setting(whole_run, ("execution", "backend")) else None,
    }
    refused = [flag for flag, value in asked.items() if value is not None]
    if refused:
        raise StudyRunError(
            f"{refused[0]} does not apply to experiment {getattr(experiment, 'id', None)!r}, which runs every cell of its exploration as a whole run (`each_cell: run`), each rendering its own code on the backend it sets: run one cell with --pin, or fan the cells out with `tvbo workflow snakemake`."
        )
    if accelerator := axis_setting(whole_run, ("execution", "accelerator")):
        raise StudyRunError(
            f"experiment {getattr(experiment, 'id', None)!r} sweeps `execution.accelerator` over whole runs on its axis {accelerator!r}, and `tvbo run` runs every cell in one process on the accelerator it started with; fan the cells out with `tvbo workflow snakemake`, whose jobs each start on their own."
        )
    points = [pins for pins, _ in built_cells(experiment, lambda run: None, shared)]
    stem = experiment.get_result_stem()
    with tempfile.TemporaryDirectory(prefix="tvbo-cells-") as tmp:
        parts = []
        for i, pins in enumerate(points):
            run = pinned_cell(experiment, pins)
            logger.info(f"cell {i + 1}: {cell_name(pins)}")
            _exec_one(run, effective_backend(run, options.backend), Path(tmp) / str(i), options, None)
            parts.append(str(Path(tmp) / str(i) / f"{run.get_result_stem()}.h5"))
        written = reassemble_experiment_results(
            parts,
            str(out_dir),
            stem=stem,
            recipe=lambda where: experiment.freeze_yaml(
                where, network_stem=experiment.get_network_stem(), subject_details=options.subject_details
            ),
            compress=options.compress,
            axes=lambda: axes,
            whole_run=whole_run,
            names=axis_names(experiment),
        )
    written += write_dataset_description(str(out_dir), experiment)
    logger.info(f"gathered {len(parts)} cells into {written[0]}")
    _record_run(prov_ctx, experiment, written[:1])


def _source_root(options: RunOptions, out_dir: Path):
    """Where a run reads the results of other experiments from: ``options.results_root``, else *out_dir*, the directory it writes to."""
    return str(options.results_root) if options.results_root is not None else out_dir


def _empty_share(result, shard) -> bool:
    """Whether the shard task that produced *result* holds none of its sweep, its share lying past the last cell of a sweep sized at run time: the backend names each exploration with no cell in the share (``outside_share``) and leaves it out of the result."""
    return shard is not None and bool(getattr(result, "outside_share", None)) and not result.explorations


def _cell_counts(result) -> tuple[int | None, int | None]:
    """How many sweep cells *result* holds and how many its sweeps have, summed over its explorations, from the counts the producer recorded (``ExplorationResult.cell_count``); ``(None, None)`` where none did."""
    counts = [c for e in (getattr(result, "explorations", None) or {}).values() if (c := getattr(e, "cell_count", None))]
    if not counts:
        return None, None
    return sum(r for r, _ in counts), sum(n for _, n in counts)


def _exec_one(
    experiment, backend: str, out_dir: Path, options: RunOptions, prov_ctx: dict | None, shard=None, limit=None
) -> None:
    """Run one experiment, pinned already, with its iterations capped at ``options.max_iterations`` (:func:`apply_max_iterations`), and persist its container into ``out_dir``, *shard* and *limit* handed to the backend that slices its sweep and the cells it ran logged from the counts it recorded; a shard task whose share holds no cell of the sweep persists nothing. Every run of ``tvbo run`` and of a kit's job, a whole-run cell's included, runs through here, so the cap applies after every pin, an axis on an iteration count included.

    ``out_dir`` is the study's results directory, already resolved by :func:`results_root`: a run always persists, so nothing here has to warn that the figures a caller is about to draw came from a previous run. ``options.results_root`` still wins as the place a warm start reads from, for a run whose cross-experiment sources live elsewhere.
    """
    apply_max_iterations(experiment, options.max_iterations)
    kwargs = options.backend_kwargs()
    if shard is not None:
        kwargs["shard"] = shard
    if limit is not None:
        kwargs["limit"] = limit
    result = experiment.run(format=backend, results_root=_source_root(options, out_dir), **kwargs)
    logger.info(f"done: {type(result).__name__}")
    if shard is not None or limit is not None:
        if _empty_share(result, shard):
            logger.info(
                f"--shard {shard[0]}/{shard[1]}: no cell of the sweep falls in this task's share, so it writes no container"
            )
            return
        ran, total = _cell_counts(result)
        if total is None:
            logger.warning(
                f"{'--shard' if shard is not None else '--limit'}: backend {backend!r} reported no sweep cell count, so this run may hold the whole sweep rather than the slice asked for."
            )
        elif shard is not None:
            logger.info(
                f"sharding: task {shard[0]}/{shard[1]} ran {ran} of {total} sweep cells (backend-vectorised, Space[{shard[0]}::{shard[1]}])"
            )
        else:
            logger.info(f"--limit {limit}: ran {ran} of {total} sweep cells, an evenly strided sample")
            if ran < total:
                experiment._active_split = 0  # a sample is named as slice 0 of its sweep, never as the whole sweep
    out_dir.mkdir(parents=True, exist_ok=True)
    if hasattr(result, "save"):
        saved = result.save(
            str(out_dir),
            compress=options.compress,
            record_only=options.record_only,
            subject_details=options.subject_details,
        )
        logger.info(f"wrote {saved}")
        _record_run(prov_ctx, experiment, saved)
    else:
        logger.info(f"(result has no .save(); skipping write to {out_dir})")


# A study's analyses


def _study_analysis_stages(study, source_dir=None) -> tuple[list, list]:
    """A study's ``analyses:`` split into the stages that run before / after its experiments.

    Returns two empty lists when the study declares none, so callers need no guard. A malformed schedule (duplicate name, unknown or circular ``used:``) raises here, before any experiment runs, rather than half way through a long study.
    """
    from tvbo.data.analysis_io import schedule, study_analyses

    analyses = study_analyses(study)
    return schedule(analyses, source_dir, getattr(study, "targets", None)) if analyses else ([], [])


def import_code_modules(names: Iterable[str]) -> None:
    """Import each module in *names*, so the transforms and panels it registers are available to the run; one that does not import is warned about by name and skipped.

    This pass only fills the registries. A module that fails here is reported in full where something it registers is needed: a figure that draws its panel fails to render, and a ``used:`` transform it would have registered fails with the registry's error naming the transform.
    """
    import importlib

    for name in names:
        try:
            importlib.import_module(name)
        except Exception as e:
            logger.warning(
                f"code module {name!r} was not imported ({type(e).__name__}: {e}); what it registers is unavailable to this run."
            )


def _import_figure_code_modules(study) -> None:
    """Import a study's figure ``code_modules`` (:func:`import_code_modules`) so their registered transforms/panels are available before its experiments run.

    A figure ``Layer.transform`` and a builder/parameter ``used:`` transform name the same ``bsplot.register_transform`` registry, but the latter is resolved during the experiment run, before any figure renders. Importing the declared modules up front (the study loader has already put ``code/`` on the path) fires their ``register_*`` decorators once, study-wide.
    """
    import_code_modules(figure_code_modules(getattr(study, "figures", None)))


def warn_stale_analyses(
    analyses, spec: str, out_dir: Path | None, *, experiments=(), recomputed=(), study=None, records=()
) -> None:
    """Name the containers a partial run just invalidated but did not recompute.

    Both partial modes need this and they need it identically. ``--experiment`` re-runs a simulation, ``--analysis`` re-derives a container, and in each case everything downstream keeps the PREVIOUS numbers while the thing it reads is fresh. Nothing raises, so a figure or report built next mixes the two.

    ``recomputed`` names what this run actually produced, which both seeds the walk and drops out of its result. A transient analysis (``persist: false``) among them is recomputed by every run that reads it and seeds nothing: its other consumers go stale only through a persisted change upstream of it, which the walk reaches on its own. It is the CLOSURE, not what was asked for on the command line: a named analysis pulls a never-produced upstream in with it, and seeding on the request would miss every dependent of that upstream. The replication pairs and the scorecard *study* writes from its ``targets:`` are named too when they read anything this run produced or left stale, and so are the experiments of *records* that did not run whose saved result read a result this run re-computed or one of those analyses through a ``used:`` they declare (:meth:`SimulationExperiment.declared_references`), a bound argument or a parameter's value alike.
    """
    from tvbo.analysis.targets import CONTAINERS, reads_any
    from tvbo.data.analysis_io import analysis_name, container_path, dependents_of, is_persisted

    root = results_root(spec, out_dir)
    produced = set(recomputed)
    changed = {analysis_name(a) for a in analyses if analysis_name(a) in produced and is_persisted(a)}
    stale = (
        [
            n
            for n in dependents_of(
                analyses,
                experiments=experiments,
                changed_analyses=changed,
                source_dir=spec_base(spec),
                targets=getattr(study, "targets", None),
            )
            if n not in produced and container_path(n, root).exists()
        ]
        if analyses
        else []
    )
    scored = [n for n in CONTAINERS if container_path(n, root).exists()]
    if study is not None and scored and reads_any(study, experiments=experiments, analyses=produced | set(stale)):
        logger.warning(
            f"{', '.join(scored)} read something this run re-computed or left stale and were NOT re-scored. "
            f"Re-score them with `tvbo run {spec} --targets` once the analyses are fresh."
        )
    _warn_stale_experiments(records, spec, root, set(experiments), set(stale) | produced)
    if not stale:
        return
    logger.warning(
        f"{len(stale)} analysis container(s) read something this run re-computed and were "
        f"NOT recomputed themselves: {', '.join(stale)}. Any figure or report built now "
        f"mixes fresh results with those stale reductions. Refresh them with "
        f"`tvbo run {spec} --analysis {','.join(stale)}`, or a whole-study "
        f"`tvbo run {spec}`, or delete them under {root / 'results'} first."
    )


def _warn_stale_experiments(records, spec: str, root: Path, ran: set[str], analyses: set[str]) -> None:
    """Name the experiments of *records* that did not run, whose saved result under *root* read the result of an experiment that ran (*ran*, in any spelling) or one of *analyses*."""
    from tvbo.data.dataref import AmbiguousContainerError, locate_exp_container
    from tvbo.run.workflow import result_dependencies

    def has_result(record) -> bool:
        try:
            return locate_exp_container(root, record.id) is not None
        except (FileNotFoundError, AmbiguousContainerError):
            return False

    def reads_a_change(record) -> bool:
        refs = record.declared_references()
        return not ran.isdisjoint(result_dependencies(record, spec, refs)) or any(
            getattr(ref, "analysis", None) in analyses for ref in refs
        )

    stale = [str(r.id) for r in records if not experiment_ids(r) & ran and reads_a_change(r) and has_result(r)]
    if stale:
        logger.warning(
            f"{len(stale)} experiment(s) read a result this run re-computed and were NOT re-run: {', '.join(stale)}. "
            f"Their saved results took a value from the earlier one. Re-run them with `tvbo run {spec} --experiment {','.join(stale)}`."
        )


def _run_study_analyses(
    study,
    analyses,
    spec: str,
    root: Path,
    *,
    stage: str,
    out_dir: Path | None = None,
    base: Path | None = None,
    write_root: Path | None = None,
    parts: dict[str, list[Path]] | None = None,
) -> bool:
    """Execute one stage of *study*'s declarative ``analyses:``, reading the results directory *root* and writing into *write_root* (default *root*); True when the stage held. An analysis named in *parts* gathers the containers listed for it (:func:`tvbo.data.analysis_io.run_analyses`).

    Each writes ``<write_root>/ana-<name>_result.h5`` — the container a figure layer or a later analysis binds with ``used: {analysis: <name>}``. Each container's provenance record names *study* as the one it belongs to, rooted by `provenance_root` from *out_dir* (``-o`` as the caller gave it) exactly as the experiments' records are. *base* is the study root the run writes into, which the progress lines name each container relative to.

    A failure is only ever SWALLOWED when there are completed experiments to protect. The ``before`` stage raises — nothing has run yet, and an experiment may source the missing analysis. A ``named`` stage (``--analysis``) raises too: it ran no experiments, the analysis is the whole of what was asked for, and a warning there would exit zero on a job that produced nothing. Only the ``after`` stage reports and returns False, because the experiments already succeeded and must not be lost to a reduction; the figures that would read the missing container are then skipped rather than drawn from absent data.
    """
    from tvbo.data.analysis_io import is_persisted, run_analyses

    if not analyses:
        return True
    shown_from = Path(base).resolve() if base is not None else spec_base(spec)
    ctx = provenance_ctx(spec, study, out_dir, base=base)
    targets = getattr(study, "targets", None)

    by_name = {str(getattr(a, "name", "")): a for a in analyses}

    def _done(name, path):
        if not is_persisted(by_name.get(name)):
            logger.info(f"  computed {name} (transient: read by this run's analyses, not kept)")
            return
        logger.info(f"  wrote {path.relative_to(shown_from) if path.is_relative_to(shown_from) else path}")
        _emit_provenance(
            ctx,
            path,
            analysis_iri(ctx["study"], name),
            _container_vars(path),
            _analysis_inputs(by_name.get(name), root, ctx, targets),
        )

    try:
        run_analyses(
            analyses,
            root,
            write_root=write_root,
            on_start=lambda n: logger.info(f"running analysis: {n}"),
            on_done=_done,
            datasets=getattr(study, "datasets", None),
            source_dir=spec_base(spec),
            targets=targets,
            parts=parts,
        )
    except Exception as e:
        if stage in ("before", "named"):
            raise
        logger.warning(
            f"analysis stage failed after the experiments completed ({type(e).__name__}: {e}). "
            f"The runs are saved under {root}; skipping figures, which would read a "
            f"container that was not written. Re-run to retry the analyses and figures."
        )
        return False
    return True


def _transient_reads(study, before, records, source_dir) -> list:
    """The transient analyses (``persist: false``) of the *before* stage that the experiments of *records* read, with the transient ones those read in turn, in schedule order.

    No earlier run keeps a transient analysis, so a run of some of a study's experiments (``--experiment``, a fan-out cell, a shard) computes these itself before them.
    """
    from tvbo.data.analysis_io import analysis_closure, analysis_name, is_persisted

    transient = {analysis_name(a) for a in before if not is_persisted(a)}
    if not transient:
        return []
    read = {n for record in records for n in runtime_experiment(study, record).referenced_analyses() if n in transient}
    needed = analysis_closure(before, read, exists=lambda n: n not in transient, source_dir=source_dir, targets=study.targets)
    return [a for a in before if analysis_name(a) in needed]


def run_named_analyses(
    study,
    spec: str,
    wanted: str,
    out_dir: Path | None = None,
    *,
    reads: Path | None = None,
    pins: Iterable[tuple[str, Any]] = (),
    parts: Iterable[Path] = (),
) -> None:
    """Run only the named ``analyses:`` (comma-separated *wanted*), plus whatever they read, in dependency order.

    The counterpart to ``--experiment`` on the derivation side. It exists because an analysis container is content-addressed on its INPUTS: editing the callable that produces it changes nothing a cache can see, so the only way to refresh one is to ask for it by name.
    Its own upstream analyses are pulled in — a container that has never been produced cannot be read — while the experiments are left alone, which is the point. The study's ``targets:`` are scored again afterwards, since they read what was refreshed, except by a run given *reads* or *pins*, a step of a workflow, whose directory need not hold everything the targets read.

    *reads* (``--results-root``) is where the containers it reads are, when that is not where it writes: a workflow rule reads what the rules before it wrote. There a persisted upstream is never produced on the side, since it would land where nothing reads it; a transient one is recomputed in this process as always. *pins* (``--pin``) hold axes of the one analysis named (:func:`pin_analysis_cell`), so a rule runs one cell of its sweep; *parts* (``--parts-from``) are the containers its fanned cells wrote, which the one analysis named lays out into its sweep instead of computing it (:func:`tvbo.data.analysis_io.run_analysis`), as the gather rule of a kit does; it reads none of its inputs, so no upstream analysis is produced or recomputed for it.

    Raises:
        StudyRunError: *wanted* names nothing, names an analysis the study does not declare, is pinned or given parts while naming more than one, is both pinned and given parts, reads a persisted upstream *reads* does not hold, with *reads* apart from where it writes names an analysis together with one it reads, or an analysis it runs declares a package this environment lacks (:func:`require_declared`).
    """
    from tvbo.data.analysis_io import analysis_closure, analysis_name, container_path, is_persisted

    _import_figure_code_modules(study)
    before, after = _study_analysis_stages(study, spec_base(spec))
    analyses = before + after
    names = [s.strip() for s in str(wanted).split(",") if s.strip()]
    if not names:
        raise StudyRunError("--analysis was given no names. Pass one or more declared analysis names, comma-separated.")
    # Through `analysis_name`, not `getattr`: the loader may hand these over as Mappings.
    by_name = {analysis_name(a): a for a in analyses}
    missing = [n for n in names if n not in by_name]
    if missing:
        raise StudyRunError(
            f"No analysis named {', '.join(missing)} in {spec}. Declared: {', '.join(sorted(by_name)) or '(none)'}"
        )

    pins, parts = list(pins), list(parts)
    if pins and parts:
        raise StudyRunError(
            f"--pin runs one cell of {names[0]!r} and --parts-from gathers its cells into the sweep; a run does one of the two."
        )
    if (pins or parts) and len(names) != 1:
        raise StudyRunError(
            f"{'--pin' if pins else '--parts-from'} acts on one analysis, and --analysis names {len(names)}; run each by its own name."
        )
    if pins:
        if out_dir is None:
            raise StudyRunError(
                f"--pin runs one cell of {names[0]!r}, whose container takes the name the whole sweep's does; give the cell its own -o, so the sweep's container is not replaced by one cell."
            )
        pin_analysis_cell(by_name[names[0]], pins)

    write = results_root(spec, out_dir)
    read = Path(reads).resolve() if reads is not None else write
    if read != write:
        chained = sorted(
            n
            for n in names
            if (
                analysis_closure(analyses, [n], exists=lambda _: False, source_dir=spec_base(spec), targets=study.targets)
                - {n}
            )
            & set(names)
        )
        if chained:
            raise StudyRunError(
                f"--analysis {', '.join(chained)} reads another analysis this run names, which it writes under -o {write} while reading from --results-root {read}, so it would read an older container or none. Run the upstream first, in a command of its own, or point both at one directory."
            )
    needed = (
        set(names)
        if parts
        else analysis_closure(
            analyses,
            names,
            exists=lambda n: container_path(n, read).exists(),
            source_dir=spec_base(spec),
            targets=study.targets,
        )
    )
    absent = sorted(n for n in needed if n not in names and is_persisted(by_name[n]))
    if reads is not None and absent:
        raise StudyRunError(
            f"--analysis {','.join(names)} reads {', '.join(absent)}, whose container is not under --results-root {read}. Produce it there first (`tvbo run {spec} --analysis {','.join(absent)} -o {read}`)."
        )
    ordered = [a for a in analyses if analysis_name(a) in needed]
    with declared_checked(_running(study, [], ordered)):
        if len(ordered) > len(names):
            logger.info(f"also producing {len(ordered) - len(names)} upstream analysis container(s) that do not exist yet")
        _run_study_analyses(
            study,
            ordered,
            spec,
            read,
            stage="named",
            out_dir=out_dir,
            write_root=write,
            parts={names[0]: parts} if parts else None,
        )
    if reads is None and not pins:
        _rescore(study, spec, out_dir)
    warn_stale_analyses(analyses, spec, write, recomputed=needed, records=select_experiments(study))
    logger.info(
        f"figures were NOT re-rendered; run `tvbo figure render {spec}` to redraw them from the refreshed container(s)."
    )


def write_targets(study, spec: str, out_dir: Path | None = None, *, base: Path | None = None) -> list[Path]:
    """Score *study*'s ``targets:`` from the containers under its results directory and write the replication pairs and the scorecard there (:func:`tvbo.analysis.targets.write`), each recording its run and the containers it read as an analysis container does; nothing for a study that declares none."""
    from tvbo.analysis import targets
    from tvbo.data.provenance import input_containers
    from tvbo.utils import as_list

    if not as_list(getattr(study, "targets", None)):
        return []
    base = Path(base).resolve() if base is not None else spec_base(spec)
    root = results_root(spec, out_dir, base=base)
    ctx = provenance_ctx(spec, study, out_dir, base=base)
    written = targets.write(study, root, source_dir=base)
    inputs = input_containers(targets.references(study), results_root=root, study_root=ctx["study_root"])
    for path, name in zip(written, targets.CONTAINERS, strict=True):
        _emit_provenance(ctx, path, analysis_iri(ctx["study"], name), _container_vars(path), inputs)
        logger.info(f"  wrote {path.relative_to(base) if path.is_relative_to(base) else path}")
    return written


def _rescore(study, spec: str, out_dir: Path | None = None, *, base: Path | None = None) -> bool:
    """:func:`write_targets` within a run, returning whether the targets were scored and reporting rather than raising when they were not: the run's containers stand, the target containers are gone (:func:`tvbo.analysis.targets.write`), and ``tvbo run <spec> --targets`` scores them again."""
    try:
        write_targets(study, spec, out_dir, base=base)
    except Exception as e:  # noqa: BLE001 — a run's results stand whatever keeps its targets from being scored
        logger.warning(
            f"scoring the targets failed ({type(e).__name__}: {e}); the run's containers are saved and the target containers removed. "
            f"Re-score them with `tvbo run {spec} --targets`."
        )
        return False
    return True


# A study's figures


def figure_outputs(figure, out_dir: Path) -> tuple[str, Path, Path]:
    """``(name, image, script)`` for *figure* under *out_dir* — where the render writes, named once.

    The renderer and every consumer that has to find a rendered figure afterwards ask this, so a figure's file name is derived in one place rather than re-spelled wherever it is looked up; :func:`figure_still` names the still an animation writes beside its image.
    """
    from tvbo.adapters import bsplot
    from tvbo.utils import sanitize_name

    name = getattr(figure, "name", None) or "figure"
    return name, out_dir / f"{name}.{bsplot.output_format(figure)}", out_dir / "scripts" / f"plot_{sanitize_name(name)}.py"


def figure_image(figure, out_dir: Path, base_dir: Path):
    """The drawn *figure* under *out_dir* as a :class:`~tvbo.classes.study.FigureImage` with its caption, or ``None`` when its image is not there.

    The one place a rendered figure becomes the object a notebook shows, for a study run and for a figure drawn on its own alike; *base_dir* is the study root the caption's numbers are read from.
    """
    from tvbo.adapters.bsplot import compose_caption
    from tvbo.classes.study import FigureImage

    name, image, script = figure_outputs(figure, out_dir)
    if not image.is_file():
        return None
    try:
        caption = compose_caption(figure, base_dir) or None
    except (OSError, LookupError):  # a caption number whose container or output is absent drops the caption only
        caption = None
    return FigureImage(name=name, path=image, script=script if script.is_file() else None, caption=caption)


def figure_still(figure, image: Path) -> Path | None:
    """The PNG an animated *figure* that declares a ``still`` frame writes beside its movie *image*, or ``None`` when it writes none."""
    from tvbo.adapters import bsplot

    animation = bsplot._animation(figure)
    return image.with_suffix(".png") if animation and animation["still"] is not None else None


def register_figure_code(base: Path) -> None:
    """Put a root's ``code/`` on ``sys.path``, so a figure rendering against it can import the modules its ``code_modules`` names.

    Called for whichever root a figure actually renders against: its own, or — for a record ``!include``d from another study — that study's, which the including spec knows nothing about. Without it a figure resolves against the right root and still cannot find its panels.
    """
    from tvbo.utils import register_recipe_code_paths

    code_dir = study_path_for("code_source", Path(base))
    if code_dir.is_dir():
        register_recipe_code_paths(None, {"path": str(code_dir)})


def render_figures(figures, base_dir: Path, out_dir: Path, origins: dict[str, Path] | None = None) -> list[Path]:
    """Emit + run each figure's render script and return the written images.

    The single home for the per-figure render loop, shared by the ``tvbo figure render`` command and by a study run (which renders a study's figures after its experiments, so one command closes the replication loop). ``base_dir`` is the study root each layer's ``used`` IRI resolves against, whose results directory holds the containers; ``origins`` overrides it per figure, for a record ``!include``d from another study (see :func:`tvbo.cli.figures.figure_origins`).

    Every figure is attempted before anything is raised, so one broken declaration reports itself alongside the others rather than hiding the thirteen behind it; the run still fails, naming all of them. A figure's previous image (and an animation's still) is removed before it renders, so a figure that fails has no image at all rather than the last run's.

    The image lands directly in ``out_dir`` — the one place the report and every other consumer reads a figure from — while its self-contained, editable ``plot_<name>.py`` goes to ``out_dir/scripts/``. Both are regenerable and gitignored together; separating them just keeps a study with many figures from interleaving twice as many files in the directory people actually browse. The subdirectory is deliberately NOT called ``code``: in a study that name means the authored, tracked, importable code the recipe references by bare module name, which this is not.
    """
    import matplotlib.pyplot as plt

    from tvbo.adapters import bsplot

    out_dir.mkdir(parents=True, exist_ok=True)
    script_dir = out_dir / "scripts"
    script_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    failed: list[str] = []
    attempted = 0
    for figure in figures:
        attempted += 1  # counted here, not re-derived: `figures` may be an iterator the loop has consumed
        name, outfile, script_path = figure_outputs(figure, out_dir)
        base = (origins or {}).get(name, base_dir)
        register_figure_code(Path(base))
        for stale in filter(None, (outfile, figure_still(figure, outfile))):
            stale.unlink(missing_ok=True)  # a render that fails must leave no earlier image to be read as this run's
        try:
            drawn = bsplot.render(figure, base_dir=str(base), outfile=str(outfile), script_path=str(script_path))
        except Exception as e:  # noqa: BLE001 — every figure is attempted, then the whole set of failures is raised at once
            failed.append(f"{name}: {type(e).__name__}: {e}")
            logger.info(f"{name} FAILED ({type(e).__name__}: {e})")
            continue
        plt.close(drawn)  # written, so a long-lived kernel holds no drawn figure
        logger.info(f"wrote {outfile}")
        logger.info(f"wrote {script_path}")
        written.append(outfile)
    if failed:
        raise RuntimeError("{} of {} figures did not render:\n  {}".format(len(failed), attempted, "\n  ".join(failed)))
    return written


def render_study_figures(study, spec: str, *, base: Path | None = None, sample: Path | None = None) -> None:
    """Render a study's declarative ``figures:`` after its experiments have run.

    Reuses the exact ``tvbo figure render`` path (:func:`tvbo.cli.figures.render_with_comparisons`), so the images and render scripts a one-command run produces are byte-identical to a follow-up ``tvbo figure render`` — the study run just fuses the two steps. ``base`` is the study root each layer's ``used`` IRI resolves against and whose figures directory the images land in, defaulting to the recipe's own directory; ``-o`` moves the containers and not the figures. *sample* is a ``--limit`` run's own directory (:func:`results_root`): its figures read the sample's containers and land in its ``figures/``, leaving the study's untouched. A study with no ``figures:`` is a silent no-op. A render failure is reported but does not fail the run — the experiments already succeeded and their results are on disk.
    """
    from tvbo.utils import as_list

    figs = as_list(getattr(study, "figures", None))
    if not figs:
        return
    if any(not hasattr(fig, "_study_theme") for fig in figs):
        from tvbo.behaviour.study import hand_down_theme

        hand_down_theme(study)  # a study built in code rather than loaded from a file has not handed its theme down yet

    from tvbo.adapters.bsplot import reading_results
    from tvbo.cli.figures import figure_origins, render_with_comparisons

    base = Path(base).resolve() if base is not None else spec_base(spec)
    out_figs = sample / "figures" if sample is not None else study_path_for("figures", base)
    file = spec_file(spec)
    origins = figure_origins(file) if file else {}
    logger.info(f"rendering {len(figs)} figure(s) -> {out_figs}")
    try:
        with reading_results(sample):
            render_with_comparisons(study, figs, base, out_figs, origins)
    except Exception as e:  # noqa: BLE001 - never lose a completed run over a plotting error
        # At WARNING because the default level suppresses INFO: a failure reported below the threshold is one the run never mentions, and what follows is a reader failing on a figure that was never drawn.
        logger.warning(
            f"figure rendering failed ({type(e).__name__}: {e}); the experiment "
            f"results are saved. Re-run `tvbo figure render {spec}` to retry."
        )


# A whole study, and a study of studies


def run_study(
    study,
    spec: str,
    out_dir: Path | None = None,
    *,
    base: Path | None = None,
    options: RunOptions | None = None,
    experiment: str | None = None,
    figures: bool = True,
    analyses: bool = True,
) -> bool:
    """Run *study*: its before-analyses, its experiments, each after those whose result it reads, its after-analyses, its targets and its figures, each container recording the run that wrote it.

    The one path every study run takes — `tvbo run <recipe>`, each study of a tree, and `SimulationStudy.run()` — so the flags a run honours and the provenance it records cannot depend on how it was launched.

    A run narrowed by *experiment* or by ``options.shard``, or one told to skip its analyses, runs its experiments with only the analyses they read: no analysis stage and no figures, since both would read a half-refreshed set of containers. An unsharded narrowed run then names the analysis containers it left stale.

    Args:
        study: The loaded study.
        spec: The recipe it was loaded from, which roots its relative paths and its provenance.
        out_dir: Results directory, in place of *base*'s.
        base: The study root this run writes into — containers land in its results directory, figures in its figures directory; defaults to the recipe's own directory.
        options: How each experiment executes and saves; the defaults run the recipe as written.
        experiment: Comma-separated ids of the experiments to run, instead of all of them.
        figures: Render the declared ``figures:`` once a whole-study run's analyses hold.
        analyses: Run the study's analysis stages; false runs only the analyses its experiments read, and no figures.

    Returns:
        Whether the after-experiment analysis stage held and the targets were scored; figures are skipped when the stage did not hold, and drawn when only the scoring failed.

    Raises:
        StudyRunError: *experiment* matches nothing, a pre-rendered script is given for several experiments, an experiment of a whole run reads an after-analysis, what the run runs declares a package this environment lacks (:func:`require_declared`), or an experiment cannot be materialised, overridden or sharded as asked.
    """
    from tvbo.data.analysis_io import analysis_name
    from tvbo.utils import as_list

    options = options or RunOptions()
    base = Path(base).resolve() if base is not None else spec_base(spec)
    root = results_root(spec, out_dir, base=base, sample=options.sample)
    _import_figure_code_modules(study)
    before, after = _study_analysis_stages(study, base)
    whole = experiment is None and options.shard is None and analyses
    if whole and as_list(getattr(study, "targets", None)):
        from tvbo.analysis.targets import check

        check(study)
    records = select_experiments(study, experiment)
    # A single frozen script belongs to a single experiment; each experiment renders its own code.
    if options.rendered_code is not None and len(records) > 1:
        raise StudyRunError(
            f"--rendered is a single pre-rendered experiment script but {len(records)} "
            f"experiments matched; pass --experiment to select exactly one."
        )
    records = in_dependency_order(records, spec)
    if whole:
        _refuse_reads_of_later_analyses(records, after)
    staged = before if whole else _transient_reads(study, before, records, base)
    running = staged + (after if whole else [])
    produced = [analysis_name(a) for a in running]
    ran = [i for r in records for i in experiment_ids(r)]
    with (
        _one_revision(),
        declared_checked(_running(study, records, running)),
        _reading_sample(spec, out_dir, base, options, experiments=ran, analyses=produced),
    ):
        _run_study_analyses(study, staged, spec, root, stage="before", out_dir=out_dir, base=base)
        for record in records:
            logger.info(f"running experiment: {getattr(record, 'key', None) or getattr(record, 'label', None)}")
            run_experiment(runtime_experiment(study, record), spec, out_dir, options=options, owner=study, base=base)
        if not whole:
            if options.shard is None:
                # Not per shard: an array task holds one slice of one sweep, so every task would repeat the warning and its "refresh now" remedy would run on a half-done grid.
                warn_stale_analyses(
                    before + after, spec, root, experiments=set(ran), study=study, records=select_experiments(study)
                )
            return True
        ok = _run_study_analyses(study, after, spec, root, stage="after", out_dir=out_dir, base=base)
        scored = _rescore(study, spec, out_dir, base=base) if ok and options.sample is None else True
        if figures and ok:
            render_study_figures(study, spec, base=base, sample=root if options.sample is not None else None)
    return ok and scored


def _reading_sample(spec: str, out_dir: Path | None, base: Path | None, options: RunOptions, *, experiments, analyses):
    """:func:`tvbo.data.dataref.reading_sample` for a ``--limit`` run of *experiments* and *analyses* into its own directory, so what it does not produce is read from the whole run; a run that takes no sample, or is told where to read its sources (``--results-root``), reads as it writes."""
    from tvbo.data.dataref import reading_sample

    if options.sample is None or options.results_root is not None:
        return nullcontext()
    return reading_sample(
        results_root(spec, out_dir, base=base, sample=options.sample),
        results_root(spec, out_dir, base=base),
        experiments=experiments,
        analyses=analyses,
    )


def nested_root(base: Path, recipe_dir: Path, label: str) -> Path | None:
    """Where the study the tree knows as *label* writes, for a tree writing into *base*.

    ``None`` — the study's own directory — whenever the run has not been redirected, which is the CLI's behaviour and keeps a nested study's results in its own layout. A redirected run gives each study a subdirectory named for its label, so a run that must not write into the source tree does not write into a nested study's either. The label rather than the recipe stem, because a sub-study written inline has no recipe of its own and inherits the holding study's: naming the directory after that would land every inline sub-study of one recipe in a single directory, each overwriting the last.
    """
    return None if Path(base) == Path(recipe_dir) else Path(base) / label


def nested_places(inv, spec: str, base: Path | None = None, studies=None) -> list[tuple[str, Any, str, Path | None]]:
    """``(label, study, recipe, root)`` for each nested study a tree run of *inv*, the study at *spec*, runs: *studies* as :func:`_tree_to_run` keeps them, by default every one, depth first. A nested study runs from its own recipe, which a sub-study written inline shares with *inv*, and writes into the root :func:`nested_root` gives it under *base*, the root the tree writes into (by default the directory of the file *inv* was loaded from, which a *spec* naming a curated study is not); ``None`` is the nested study's own directory."""
    recipe_dir = Path(getattr(inv, "_source_file", None) or spec).resolve().parent
    base = Path(base).resolve() if base is not None else recipe_dir
    return [
        (label, nested, str(getattr(nested, "_source_file", None) or spec), nested_root(base, recipe_dir, label))
        for label, nested in (inv.walk_studies(include_self=False) if studies is None else studies)
    ]


def _tree_to_run(inv, skip: tuple) -> tuple[list, list[str]]:
    """The studies a run covers and the labels it drops.

    Walks the whole tree depth first, so a study's own analyses and figures run after everything they may read. A skipped label takes the studies it holds with it: dropping a group without dropping what it holds would run those studies while claiming the group was skipped.
    """
    skip_set = {s.strip() for part in skip for s in str(part).split(",") if s.strip()}
    if not skip_set:
        return list(inv.walk_studies(include_self=False)), []
    kept, dropped = [], []

    def walk(study) -> None:
        for label, nested in study.nested_studies():
            if label in skip_set:
                dropped.append(label)
                continue
            walk(nested)
            kept.append((label, nested))

    walk(inv)
    return kept, dropped


def run_tree(
    inv,
    spec: str,
    out_dir: Path | None = None,
    *,
    backend: str | None = None,
    figures: bool = True,
    skip=(),
    dry_run: bool = False,
    manifest_only: bool = False,
    base: Path | None = None,
) -> None:
    """Run a study-of-studies: every nested study depth first, then this study's own content, then the results manifest the manuscript reads.

    Each study runs through :func:`run_study` with the recipe's own settings and *backend*, in its own directory, so its results land in its own layout rather than the aggregating study's. ``skip`` drops named studies at any depth (and everything they hold); ``dry_run`` lists what would run and emits nothing; ``manifest_only`` runs nothing and emits the manifest from the containers already on disk. The manifest lands at ``<study-dir>/manuscript_results.yml``, and only for a study that declares ``results:`` (one that declares none has an earlier manifest removed) — a committed derived artifact (the seam Quarto reads as ``{{< meta results.* >}}``), so the build never needs the generated run containers.

    ``base`` redirects everything this run WRITES, leaving what it READS alone: nested recipes still resolve against their own directories, while each one's results land in a subdirectory of ``base`` named for its label. Defaults to the recipe's directory, which is the CLI's behaviour. *out_dir* moves this study's own results only.

    Raises:
        StudyRunError: A study the tree runs declares a package this environment lacks (:func:`require_declared`), checked before the first study starts; a study's analysis stage failed, or a result key does not resolve, and the manifest is not written.
    """
    from tvbo.data.analysis_io import analysis_name, study_analyses
    from tvbo.data.study_manifest import MANIFEST_NAME, emit_manifest
    from tvbo.utils import as_list

    recipe_dir = Path(getattr(inv, "_source_file", spec)).resolve().parent
    base = Path(base).resolve() if base is not None else recipe_dir
    to_run, skipped = _tree_to_run(inv, tuple(skip))
    own_analyses = [analysis_name(a) for a in study_analyses(inv)]
    n_results = len(as_list(getattr(inv, "results", None)))

    if dry_run:
        logger.info(f"[dry-run] study of studies: {getattr(inv, 'title', None) or spec}")
        for label, nested in to_run:
            logger.info(f"  study: {label}  ({getattr(nested, '_source_file', '?')})")
        for label in skipped:
            logger.info(f"  study skipped: {label}")
        if own_analyses:
            logger.info(f"  own analyses: {', '.join(own_analyses)}")
        logger.info(f"  own figures: {len(as_list(getattr(inv, 'figures', None)))}")
        logger.info(f"  would emit {MANIFEST_NAME} with {n_results} result key(s)")
        return

    manifest_results = results_root(spec, out_dir, base=base)

    def _emit() -> None:
        if not n_results:
            if (base / MANIFEST_NAME).is_file():
                (base / MANIFEST_NAME).unlink()  # an earlier run's numbers, for keys the recipe no longer declares
                logger.info(f"removed {base / MANIFEST_NAME}: the study declares no results")
            return
        out_path, problems = emit_manifest(inv, manifest_results, base / MANIFEST_NAME)
        if problems:
            raise StudyRunError("results manifest has unresolved key(s):\n  - " + "\n  - ".join(problems))
        logger.info(f"wrote results manifest: {out_path} ({n_results} key(s))")

    if manifest_only:
        _emit()
        return

    require_declared(
        *(
            _running(study, select_experiments(study), study_analyses(study))
            for study in (inv, *(nested for _, nested in to_run))
        )
    )
    options = RunOptions(backend=backend)
    # A failed analysis stage means the containers the manifest reads are stale or absent, so emitting from them would report a number the run did not produce. Every study is attempted first — one broken study should not hide the state of the others.
    failed: list[str] = []
    places = nested_places(inv, spec, base, to_run)
    with _one_revision([(spec, base), *((source, root) for _, _, source, root in places)]):
        for label, nested, source, root in places:
            logger.info(f"=== study: {label} ({source}) ===")
            if not run_study(nested, source, base=root, options=options, figures=figures):
                failed.append(label)

        if not run_study(inv, spec, out_dir, base=base, options=options, figures=figures):
            failed.append(getattr(inv, "title", None) or spec)
    if failed:
        raise StudyRunError(
            "analysis stage failed for: "
            + ", ".join(failed)
            + "\nThe results manifest was NOT written; it would have reported "
            "numbers from stale or missing containers."
        )
    _emit()
