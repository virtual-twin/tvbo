"""What an analysis depends on, and the order a study's analyses run in."""

from __future__ import annotations

from tvbo.run.analysis.digests import networks_read
from tvbo.specify.elaboration.analyses import analysis_name, analysis_refs
from tvbo.specify.records import as_list, slot_of
from tvbo.specify.sources import dataref as _dref


def dependencies(analysis, source_dir=None, targets=None) -> dict:
    """What this analysis consumes, read off its arguments' ``used:`` edges.

    Returns ``{"experiments": {...}, "analyses": {...}}`` — the ids/names that must have run before it. A literal argument contributes nothing, a stacked one every entry it stacks, and one reading a target quantity among *targets*, the study's ``targets:``, what that quantity's published side reads (:func:`analysis_refs`).

    An ``experiment:`` edge contributes BOTH the spelling the recipe used and its bare numeric id, because a recipe may write ``exp-3``, ``exp3`` or ``3`` for the same experiment while the runtime identifies it by ``{key, name, label, id}``. Keeping only the literal string makes every dotted spelling silently match nothing — an empty stale set reads exactly like a clean one.
    """
    exps: set[str] = set()
    anas: set[str] = set()
    for used in analysis_refs(analysis, targets):
        exp = slot_of(used, "experiment")
        if exp is not None:
            exps.add(str(exp))
            eid = _dref.experiment_id(exp)
            if eid is not None:
                exps.add(eid)
        ana = slot_of(used, "analysis")
        if ana is not None:
            anas.add(str(ana))
        iri = slot_of(used, "iri")
        if iri is not None:
            eid = _dref.experiment_id(iri)
            if eid is not None:
                exps.add(str(eid))
    for _, net in networks_read(analysis, source_dir, targets).values():
        anas.update(net.referenced_analyses())
        for exp in net._referenced("experiment"):
            exps.update({exp, _dref.experiment_id(exp) or exp})
    return {"experiments": exps, "analyses": anas}


def reads_outside_study(analysis, targets=None) -> bool:
    """Whether a reference of *analysis* (:func:`analysis_refs`), a quantity's reading among *targets* included, reads what no experiment or analysis of its study makes: a cohort, a query, or an ``iri`` that names no experiment (a network layer, a curated entity, another tree's container); the edges :func:`dependencies` reads are the others."""
    for used in analysis_refs(analysis, targets):
        if slot_of(used, "cohort") is not None or slot_of(used, "query") is not None:
            return True
        iri = slot_of(used, "iri")
        if iri is not None and _dref.experiment_id(iri) is None:
            return True
    return False


def used_cohorts(analysis, datasets, source_dir=None) -> dict:
    """The cohorts this analysis reads, each as its dataset and its members in declared order.

    Membership is part of what the analysis computes: a cohort mean over 93 subjects and over 1065 are different numbers under one declaration. This is what a container's staleness digest and its provenance record take the cohort from, so editing a cohort's members marks every analysis over it as needing a re-run.
    """
    from tvbo.specify.sources.cohort import cohort_members, find_cohort

    out: dict = {}
    for used in analysis_refs(analysis):
        cohort_id = slot_of(used, "cohort")
        if cohort_id is None or str(cohort_id) in out:
            continue
        dataset, cohort = find_cohort(datasets, cohort_id)
        out[str(cohort_id)] = {
            "dataset": str(slot_of(dataset, "dataset_id")),
            "members": cohort_members(dataset, cohort, source_dir),
        }
    for _, net in networks_read(analysis, source_dir).values():
        for cohort_id in net._referenced("cohort"):
            if cohort_id not in out:
                dataset, cohort = find_cohort(datasets, cohort_id)
                out[cohort_id] = {
                    "dataset": str(slot_of(dataset, "dataset_id")),
                    "members": cohort_members(dataset, cohort, source_dir),
                }
    return out


def dependents_of(analyses, *, experiments=(), changed_analyses=(), source_dir=None, targets=None) -> list[str]:
    """Every analysis downstream of the given experiments or analyses, in declaration order.

    An analysis container records no link back to the run it was derived from, so re-running part of a study leaves each downstream container holding the PREVIOUS run's numbers with nothing to raise. This names the set to invalidate, and it must be transitive: the second-order analyses (a landscape built from a per-cell reduction, a correlation built from that) are exactly the ones a hand-written list forgets.

    The seed is either kind of node, because both partial-run modes exist: ``--experiment`` re-runs a simulation, ``--analysis`` re-runs a derivation, and what goes stale downstream is found by the same walk over the study's own ``used:`` edges, those the readings of its *targets* make among them (:func:`dependencies`). Analyses named in ``changed_analyses`` come back in the result — a caller that just ran them drops them.
    """
    wanted = {str(e) for e in experiments}
    stale = {str(a) for a in changed_analyses}
    names = [analysis_name(a) for a in as_list(analyses)]
    deps = {n: dependencies(a, source_dir, targets) for n, a in zip(names, as_list(analyses), strict=True)}
    changed = True
    while changed:
        changed = False
        for name in names:
            if name in stale:
                continue
            if deps[name]["experiments"] & wanted or deps[name]["analyses"] & stale:
                stale.add(name)
                changed = True
    return [n for n in names if n in stale]


def analysis_closure(analyses, names, exists, source_dir=None, targets=None) -> set[str]:
    """The named analyses plus the upstream ones that have no container yet.

    The upstream counterpart of :func:`dependents_of`, and it belongs beside it: both walk the study's ``used:`` edges, and a caller that needs one usually needs the other.

    Asking for an analysis by name means asking for it to be RE-derived, so its own inputs are left alone wherever they already exist — re-running them would be the whole study, which is what asking by name is an alternative to. An input that has never been produced is different: it cannot be read, so it is pulled in, and transitively, because the first missing container's own inputs may be missing too.

    Args:
        analyses: The study's declared analyses.
        names: The names asked for.
        exists: Predicate saying whether an analysis's container is already on disk.
        source_dir: The study's directory, against which a network file an analysis reads through is found.
        targets: The study's ``targets:``, whose quantities' readings are edges too (:func:`dependencies`).
    """
    by_name = {analysis_name(a): a for a in as_list(analyses)}
    needed, queue = set(names), list(names)
    while queue:
        for dep in dependencies(by_name[queue.pop()], source_dir, targets)["analyses"]:
            if dep in by_name and dep not in needed and not exists(dep):
                needed.add(dep)
                queue.append(dep)
    return needed


def _toposort(analyses, source_dir=None, targets=None) -> list:
    """Analyses in dependency order, declaration order breaking every tie.

    Also enforces the two things a name-keyed container makes structural: names are unique (two analyses sharing one would overwrite each other's result), and every ``used: {analysis: …}`` names one that exists. Raises on a cycle, listing the analyses left unresolved.
    """
    items = list(analyses)
    names = [analysis_name(a) for a in items]
    duplicates = sorted({n for n in names if names.count(n) > 1})
    if duplicates:
        raise ValueError(
            f"study `analyses:` reuse the name(s) {duplicates} — a name keys the "
            "analysis's result container, so duplicates would overwrite each other."
        )
    known = set(names)
    reads = {analysis_name(a): dependencies(a, source_dir, targets)["analyses"] for a in items}
    for a in items:
        missing = sorted(reads[analysis_name(a)] - known)
        if missing:
            raise KeyError(
                f"analysis {analysis_name(a)!r} sources {missing} through a `used: {{analysis: …}}`, "
                f"which this study does not declare (have {sorted(known)})."
            )

    pending = list(items)
    done: set[str] = set()
    ordered: list = []
    while pending:
        ready = [a for a in pending if reads[analysis_name(a)] <= done]
        if not ready:
            raise ValueError(
                "study `analyses:` have a circular `used:` dependency among "
                f"{sorted(analysis_name(a) for a in pending)} — an analysis cannot consume its "
                "own result, directly or through a chain."
            )
        for a in ready:
            ordered.append(a)
            done.add(analysis_name(a))
            pending.remove(a)
    return ordered


def schedule(analyses, source_dir=None, targets=None) -> tuple[list, list]:
    """Split the analyses into ``(before_experiments, after_experiments)``.

    An analysis that reads an experiment result runs after the experiments, and so does everything downstream of it, the readings of the study's *targets* its quantity references read among its edges (:func:`dependencies`). The rest run first, so an experiment's own parameter can source one through a ``used:``. Each list is topologically ordered.
    """
    ordered = _toposort(analyses, source_dir, targets)
    deferred: set[str] = set()
    for a in ordered:
        deps = dependencies(a, source_dir, targets)
        if deps["experiments"] or (deps["analyses"] & deferred):
            deferred.add(analysis_name(a))
    before = [a for a in ordered if analysis_name(a) not in deferred]
    after = [a for a in ordered if analysis_name(a) in deferred]
    return before, after
