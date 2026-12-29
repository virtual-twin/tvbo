# Copyright © 2024 Charité Universitätsmedizin Berlin.
# SPDX-License-Identifier: EUPL-1.2

"""What a machine can see of a ``ScientificArgument``: that every identifier it names exists, that nothing follows from itself, that every entry has the backing its role asks for, that every objection has ended, and that its formulas use declared symbols. Whether a premise is true and a step holds is for a reader to say."""

from __future__ import annotations

from collections import Counter
from graphlib import CycleError, TopologicalSorter

from tvbo.specify.equations.logic import formula_scope, is_statement, parse_formula
from tvbo.specify.records import as_list, schema_class_of

BACKING = {
    "thesis": ("follows_from", "inference"),
    "lemma": ("follows_from", "inference"),
    "premise": ("cites",),
    "claim": ("evidence",),
}
"""The slots a proposition of each role states: a conclusion what it follows from and how, a premise its sources, a claim its evidence."""


def argument_problems(argument) -> list[str]:
    """Every breach of *argument*'s own rules, one line each. What its evidence names in a study is checked there (:func:`tvbo.report.checks.study.study_argument_problems`)."""
    return [
        *_identifiers(argument),
        *_unresolved(argument),
        *_circles(argument),
        *(problem for p in as_list(argument.propositions) for problem in _backing(p)),
        *(problem for entry in argument.entries() for problem in _sources(entry)),
        *(problem for e in as_list(argument.evidence_items) for problem in _evidence(e)),
        *(problem for o in as_list(argument.objections) for problem in _ending(o)),
        *_formulas(argument),
    ]


def _identifiers(argument) -> list[str]:
    """The propositions without an identifier, what is declared twice under one name, and an argument that nothing names outside its file."""
    declared = (
        [e.id for e in argument.entries() if e.id],
        [f"symbol {s.name}" for s in as_list(argument.symbols)],
        [f"reply {argument.reply_name(o, reply)}" for o in as_list(argument.objections) for reply in as_list(o.replies)],
    )
    twice = [f"{name}: declared {n} times" for names in declared for name, n in Counter(names).items() if n > 1]
    unnamed = [] if argument.doi or argument.citekey else ["neither `doi` nor `citekey` says which publication argues this"]
    return [*unnamed, *(f"no id: {p.statement[:60]!r}" for p in as_list(argument.propositions) if not p.id), *twice]


def _unresolved(argument) -> list[str]:
    """The identifiers an entry names that the argument does not hold, or that name an entry of the wrong kind."""
    propositions = {str(p.id): str(p.role) for p in as_list(argument.propositions)}
    definitions = {d.id for d in as_list(argument.definitions)}
    entry = ({e.id for e in argument.entries()}, "an entry")
    allowed = {
        "follows_from": (propositions.keys() | definitions, "a proposition or a definition"),
        "evidence": ({e.id for e in as_list(argument.evidence_items)}, "a piece of evidence"),
        "despite": (propositions.keys(), "a proposition"),
        "answers": ({i for i, role in propositions.items() if role == "premise"}, "a premise"),
        "attacks": entry,
        "defined_by": (definitions, "a definition"),
    }
    owners = [*argument.named_entries(), *((f"symbol {s.name}", s) for s in as_list(argument.symbols))]
    problems = []
    for name, owner in owners:
        for slot, held in allowed.items():
            known, kind = entry if slot == "follows_from" and schema_class_of(type(owner)) == "ObjectionReply" else held
            for named in as_list(getattr(owner, slot, None)):
                if named not in known:
                    problems.append(f"{name}: `{slot}` names {named}, which is not {kind} of the argument")
    return problems


def _circles(argument) -> list[str]:
    """The first circle in what follows from what."""
    order = TopologicalSorter({p.id: as_list(p.follows_from) for p in as_list(argument.propositions)})
    try:
        order.prepare()
    except CycleError as error:
        return [f"{' from '.join(error.args[1])}: an entry follows from itself"]
    return []


def _backing(p) -> list[str]:
    """What the proposition *p* lacks for its role."""
    if not p.role:
        return [f"{p.id}: no role"]
    return [f"{p.id}: a {p.role} without `{slot}`" for slot in BACKING[str(p.role)] if not getattr(p, slot)]


def _sources(entry) -> list[str]:
    """The sources *entry* cites without their place or without what is taken from them."""
    return [
        f"{entry.id}: cites {source.citekey} without `{slot}`"
        for source in as_list(getattr(entry, "cites", None))
        for slot in ("locus", "taken")
        if not getattr(source, slot)
    ]


def _evidence(e) -> list[str]:
    """What the piece of evidence *e* lacks."""
    problems = []
    if str(e.status) == "pending" and not e.awaits:
        problems.append(f"{e.id}: pending without `awaits`")
    if str(e.status) == "shown" and not (e.used or e.replication_target or e.comes_from):
        problems.append(f"{e.id}: shown, but nothing says where it is found")
    if any(not (r.experiment or r.analysis or r.cohort or r.quantity or r.iri) for r in as_list(e.used)):
        problems.append(f"{e.id}: `used` names nothing that holds an array")
    return problems


def _ending(o) -> list[str]:
    """What the objection *o* lacks for the way it ends."""
    if str(o.outcome) == "open":
        return [] if o.settled_by else [f"{o.id}: open without `settled_by`"]
    return [] if o.replies else [f"{o.id}: ends as {o.outcome} without `replies`"]


def _formulas(argument) -> list[str]:
    """The formulas that cannot be read in the declared symbols or do not state anything: one side alone is a statement, and of the two sides of a definition both are or neither is."""
    problems = []
    scope = formula_scope(as_list(argument.symbols))
    for entry in argument.entries():
        formula = getattr(entry, "formula", None)
        if formula is None:
            continue
        if not formula.rhs:
            problems.append(f"{entry.id}: a formula without `rhs`")
            continue
        try:
            sides = [is_statement(parse_formula(side, scope)) for side in (formula.lhs, formula.rhs) if side]
        except ValueError as error:
            problems.append(f"{entry.id}: {error}")
            continue
        if sides == [False]:
            problems.append(f"{entry.id}: {formula.rhs!r} is neither true nor false, so it states nothing")
        elif len(set(sides)) > 1:
            problems.append(f"{entry.id}: one of {formula.lhs!r} and {formula.rhs!r} is true or false and the other is not")
    return problems
