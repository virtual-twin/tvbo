"""Changes a run makes to the experiment it was asked for: `--set` assignments and the cap on tuning iterations."""

from __future__ import annotations

import logging
from collections.abc import Iterable
from typing import Any

from tvbo.run.study.errors import StudyRunError
from tvbo.specify.datamodel.dialect import slot_record, state_nulls

logger = logging.getLogger(__name__)


def apply_overrides(experiment, overrides: Iterable[tuple[str, Any]]) -> list:
    """Apply ``(dotted.path, value)`` overrides to a resolved experiment in place, and return what they invalidated.

    Traverses attributes and keyed collections (LinkML keyed dicts) so one recipe can stay the single source of truth while a run uses test settings. A key of a mapping may itself hold dots (`explorations.sweep.space.Model.g.domain.n`). A mapping set on a slot that holds one record class is built as that record (:func:`record_for_slot`), and one set as an entry of a keyed collection as a record of the collection's class named by its key (:func:`set_slot`), as the recipe would have built either. A slot set to none over a value is one the record states as null (:func:`tvbo.specify.datamodel.dialect.state_nulls`), so the record written out, a kit's frozen spec among them, says so instead of taking the curated value back. Mutates the loaded object only — the recipe file is untouched.

    Anything on the path that has already MATERIALISED from its declaration is invalidated before the value is written, and the path is then walked again, so what the invalidation puts back (the nodes and the count a node selection replaced) cannot overwrite the value and the rebuild starts from it. Without this an override of, say, a graph generator's connectome is reported and then ignored — the network resolved at load time and keeps the matrix it built — and the run completes, looks right, and is not the run that was asked for. An override of the experiment's ``execution.random_seed`` invalidates its network when the network drew a random subset of its source's nodes from it (:func:`_invalidate_drawn_network`), so the rebuild draws again. The invalidated objects are returned once each, in the order the overrides reached them, for :func:`rebuild_invalidated` to rebuild after every override has landed, since a declaration several overrides change together is consistent only at the end.
    """
    from tvbo.specify.elaboration.exploration import slot_step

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
            value = record_for_slot(chain[-1], segs[-1], value)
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
    """Set *value* at the last of *segs* on ``chain[-1]``, what the segments before it name from ``chain[0]``: an entry of a keyed collection a record declares as the entry a recipe declaring the value there holds (:func:`keyed_entry`), by assigning the collection anew on that record, ``chain[-2]``, so the datamodel builds the entry, named by its key, and validates it as a recipe's does; a slot of a record by assignment, one set to none over a value stated as null (:func:`tvbo.specify.datamodel.dialect.state_nulls`); a key of any other mapping by item."""
    cur, leaf = chain[-1], segs[-1]
    if isinstance(cur, dict) and len(chain) > 1 and segs[-2] in getattr(type(chain[-2]), "model_fields", {}):
        owner, collection = chain[-2], segs[-2]
        setattr(owner, collection, {**cur, leaf: keyed_entry(owner, collection, leaf, value)})
    elif isinstance(cur, dict):
        cur[leaf] = value
    elif hasattr(cur, leaf):
        before = getattr(cur, leaf)
        setattr(cur, leaf, value)
        if value is None and before is not None and leaf in getattr(type(cur), "model_fields", {}):
            state_nulls(cur, {leaf})
    else:
        try:
            cur[leaf] = value
        except Exception:
            setattr(cur, leaf, value)


def keyed_entry(owner, collection: str, key: str, value):
    """*value* as the entry *key* of *owner*'s keyed *collection* holds it where a recipe declares *value* there: its shortcuts lifted as the loader lifts them, and, where it names the record the collection holds there or none (``iri``), merged over that entry as a recipe refining the record states it, a null dropping its key (:func:`tvbo.specify.records.deep_merge`) and stated as null by the entry, beside the nulls the held one states (:func:`tvbo.specify.datamodel.dialect.restate_nulls`), so ``dynamics.parameters.a: {value: 1.0}`` keeps the domain and description of ``a``, ``domain: null`` leaves it unbounded, and ``algorithm: null`` leaves the slot at its default; a value naming another record, or set where the collection holds none, is a new record, which takes nothing from the held one and is built as a recipe builds it, its ``iri`` expanded before its nulls apply; *value* as given where it is a built record.

    Raises:
        ValueError: *value* states a name other than *key*, naming both.
    """
    from tvbo.specify.datamodel.dialect import STATED_NULLS, fold_aliases, lift_shortcuts, restate_nulls
    from tvbo.specify.datamodel.dialect_tables import KEYED_COLLECTIONS
    from tvbo.specify.methods._enrich import schema_class_of
    from tvbo.specify.records import deep_merge, record_dict

    schema_class = schema_class_of(type(owner))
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
    member = schema_class_of(type(held))
    merged = restate_nulls(member, deep_merge(restate_nulls(member, record_dict(held)), stated, drop_null=True), stated)
    nulls = merged.pop(STATED_NULLS, ())
    merged.pop("iri", None)  # The held entry is expanded already; a second expansion brings a nulled slot back.
    entry = type(held)(**merged)
    if iri is not None:
        entry.iri = iri
    state_nulls(entry, nulls)
    return entry


def record_for_slot(holder, leaf: str, value):
    """*value* as the datamodel record the slot *leaf* of *holder* holds, built as a recipe builds it, its ``iri`` expanded before its nulls apply, when *value* is a mapping and the slot holds one record class (:func:`~tvbo.specify.datamodel.dialect.slot_record`), such as ``node_selection`` or ``graph_generator``; any other value unchanged, a keyed collection included."""
    from tvbo.specify.methods._enrich import schema_class_of

    if not isinstance(value, dict):
        return value
    record, keyed = slot_record(schema_class_of(type(holder)), leaf)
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


def seed_redraws_network(experiment, segs: list[str]) -> bool:
    """Whether the override path *segs* sets the ``execution.random_seed`` *experiment*'s network drew a random subset of its source's nodes from."""
    network = getattr(experiment, "network", None)
    return segs in (["execution"], ["execution", "random_seed"]) and network is not None and network._draws_a_subset()


def _invalidate_drawn_network(experiment, segs: list[str]):
    """Invalidate *experiment*'s network where the override path *segs* sets the seed it drew its nodes from (:func:`seed_redraws_network`), so the rebuild draws again from the seed set. Returns the network invalidated, or ``None``."""
    if not seed_redraws_network(experiment, segs):
        return None
    experiment.network.invalidate_resolution()
    return experiment.network


def rebuild_invalidated(objects, experiment=None) -> None:
    """Resolve again each object an override invalidated (:func:`apply_overrides`), from the directory of the recipe it was loaded from, so the run receives what the overridden declaration builds. A network that keeps a random subset of its source's nodes draws it from the ``execution.random_seed`` of *experiment*, as its build did."""
    from tvbo.specify.methods.experiment.written import stated_seed
    from tvbo.specify.methods.network.trials import drawing_from

    with drawing_from(stated_seed(experiment)):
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
