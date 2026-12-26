"""The record a run leaves beside each container it writes."""

from __future__ import annotations

import logging
import os
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any

from tvbo.run.study.options import RunOptions
from tvbo.run.workflow.requirements import declared_requirements
from tvbo.specify.elaboration.analyses import analysis_refs
from tvbo.specify.sources.study_layout import spec_base, spec_file

logger = logging.getLogger(__name__)


def _spec_kit(spec: str) -> Path | None:
    """The workflow kit *spec* is a document of (:func:`tvbo.run.provenance.kit_of`), or ``None`` for one in no kit or that is no file."""
    from tvbo.run.provenance import kit_of

    document = spec_file(spec)
    return kit_of(document) if document is not None else None


def provenance_root(spec: str, out_dir: Path | None, *, base: Path | None = None) -> Path:
    """The root a recorded ``used:`` edge names its containers relative to.

    The kit a spec of a workflow kit is in (:func:`tvbo.run.provenance.kit_of`), the one its files were staged from where a job runs a copy of them (:data:`tvbo.run.provenance.KIT_ROOT`), so a kit moved with its results still names its files. Else the STUDY the spec belongs to, even when ``-o`` sends the data elsewhere: both ends of an edge have to spell a container identically, and the study is the frame the reader resolves them in. A spec that is in no study — a curated experiment run straight out of the installed database — has no such root, so the results themselves are the frame: *out_dir* when the results were redirected, else *base*, the root the run writes into, which defaults to the spec's own directory. *out_dir* is ``-o`` as the caller gave it, not the directory it resolves to: the question is whether the results were redirected, and a resolved default answers that yes every time.
    """
    from tvbo.run.provenance import KIT_ROOT
    from tvbo.specify.sources.study_layout import study_root

    if (kit := _spec_kit(spec)) is not None:
        return Path(os.environ.get(KIT_ROOT) or kit).resolve()
    own = spec_base(spec)
    try:
        return study_root(own)
    except FileNotFoundError:
        if out_dir is not None:
            return Path(out_dir).resolve()
        return Path(base).resolve() if base is not None else own


def study_id(owner: Any, spec: str) -> str:
    """The name *owner*, the study (or lone experiment) at *spec*, records its containers under: for an experiment taken from a study, that study's (:meth:`SimulationStudy.get_experiment`), else its ``citekey``, else its ``key``, else the name the kit it is in states (:data:`tvbo.run.provenance.STUDY_FILE`), else the spec's stem; the ``<study>`` of ``tvbo:ana/<study>/<name>``."""
    from tvbo.run.provenance import STUDY_FILE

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


def provenance_ctx(
    spec: str, owner: Any, out_dir: Path | None = None, *, base: Path | None = None, experiment: Any = None
) -> dict:
    """What a run needs in hand to record itself beside each container it writes; *owner* is the study (or lone experiment) the records name, and *experiment* the experiment the run is about to run whole, if it runs one: a run of part of one (:attr:`RunOptions.as_declared`) records no digest.

    Always built. The record goes into the container's own sidecar, which is a product of the run and never tracked, so remembering what happened costs one key in a file the run was writing anyway — there is nothing for a study to switch off. ``plan`` is the recipe *spec* named as the records name every file (:func:`tvbo.run.provenance.entity_name`), the document each run followed; a spec that is not a file, such as a curated experiment run by name, has none. ``plan_revision`` is its version when the run starts (:func:`followed_revision`). ``experiment_yaml_hash`` is *experiment* with its overrides applied, digested before pinning or running can touch it, a pin its own axis reads from a reference included. A field that cannot be read is left out with a warning (:func:`_for_the_record`).
    """
    from tvbo.run import provenance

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
    """The recipe *document* as the records of a run framed by *root* name it (:func:`tvbo.run.provenance.entity_name`): one in a workflow kit by its place there, which a job's copy of the kit shares."""
    from tvbo.run.provenance import entity_name, kit_of

    kit = kit_of(document)
    return entity_name(document, root) if kit is None else str(document.relative_to(kit))


_REVISIONS: ContextVar[dict | None] = ContextVar("tvbo_revisions", default=None)


@contextmanager
def one_revision(places=()):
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
    """The revision of *document* a run of the study at *root* records (:func:`tvbo.run.provenance.plan_revision`), the one its run began with where it is part of one (:func:`one_revision`)."""
    from tvbo.run.provenance import plan_revision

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


def emit_provenance(ctx: dict | None, container: Path, produced_by: str, outputs=(), used=()) -> None:
    """Record one container's run, reporting rather than raising if it cannot be written.

    A run that computed its result has succeeded; failing it afterwards over its own bookkeeping would throw away the compute. The warning names what is missing so the gap is visible rather than silent.
    """
    if ctx is None:
        return
    from tvbo.run import provenance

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


def analysis_inputs(analysis, root, ctx: dict | None, targets=None):
    """The containers an analysis's ``used:`` arguments read, a quantity's reading among *targets*, the study's, included (:func:`tvbo.specify.elaboration.analyses.analysis_refs`), so its activity records what it consumed and not only what it produced.

    Without these the records describe each run in isolation; with them a study's provenance is the derivation graph its analyses actually form.
    """
    if analysis is None or ctx is None:
        return ()
    from tvbo.run.provenance import input_containers

    return input_containers(analysis_refs(analysis, targets), results_root=root, study_root=ctx["study_root"])


def experiment_inputs(experiment, spec: str, root, ctx: dict, options: RunOptions) -> list[str]:
    """The containers *experiment*, a run of *spec* under *options*, reads from *root* for the subject the run is of, else its dataset's own, and the session of that subject, as its record names them: those its ``used:`` references name (:meth:`SimulationExperiment.declared_references`), a network's file left out, and the results of the experiments it starts from or sources (:func:`tvbo.specify.elaboration.references.result_dependencies`); none, with a warning, when they cannot be told, since bookkeeping never stops a run."""
    from tvbo.run.provenance import input_containers
    from tvbo.specify.datamodel import DataRef
    from tvbo.specify.elaboration.references import result_dependencies
    from tvbo.specify.sources.files import names_a_network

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


def container_vars(path: Path) -> list[str]:
    """The data variables a written container actually holds, read back from it."""
    import xarray as xr

    try:
        with xr.open_dataset(path, engine="h5netcdf") as ds:
            return sorted(str(v) for v in ds.data_vars)
    except Exception:  # noqa: BLE001 — an unreadable container is reported by whoever needs its data
        return []


def record_run(ctx: dict | None, experiment, saved) -> None:
    """Describe the container a run just wrote, in that container's own sidecar.

    The written paths are the authority on which file to describe — a run that shards, fans over subjects, or writes nothing at all is then recorded as what it actually produced rather than as what the stem predicted.
    """
    if ctx is None:
        return
    containers = [
        Path(p) for p in ([saved] if isinstance(saved, (str, Path)) else list(saved or [])) if str(p).endswith(".h5")
    ]
    for container in containers:
        emit_provenance(
            ctx, container, experiment_iri(ctx["study"], experiment), container_vars(container), ctx.get("used", ())
        )


def record_gathered(ctx: dict, experiment, parts, container) -> None:
    """Describe the *container* a sweep of *experiment* was gathered into, by what the records of its *parts* say of the run (:func:`tvbo.run.provenance.run_of_parts`); parts that hold no record leave it without one, with a warning, and so do records that cannot be combined, since bookkeeping never fails a gather."""
    from tvbo.run.provenance import run_of_parts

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
    record_run({**ctx, **run}, experiment, container)
