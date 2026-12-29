# Copyright © 2024 Charité Universitätsmedizin Berlin.
# SPDX-License-Identifier: EUPL-1.2

"""What the parts of a replication's report state, resolved from a :class:`~tvbo.report.document.replication.ReplicationReport` before the template lays it out: the clauses its sentences are made of and the rows of its tables."""

from __future__ import annotations

from typing import Any

from tvbo.report.document.replication import number
from tvbo.report.document.values import greek_latex, listed, spelled, unit_text
from tvbo.report.plot.divergences import EFFECTS, RINGS, SECTORS
from tvbo.run.analysis.targets import CONFIDENCE, INCONCLUSIVE, NOT_REPLICATED, NOT_TESTED, OPEN, REPLICATED, asked_for
from tvbo.specify.records import as_list
from tvbo.specify.sources.quantities import as_text

LEVEL, BETWEEN = (f"{share:.0%}".replace("%", " %") for share in (CONFIDENCE, 2 * CONFIDENCE - 1))
"""The level of a one-sided bound, and the share of repetitions between a lower and an upper one."""

_FULL = 15
"""The significant digits that give a number typed into a recipe back as it was typed."""

SOURCES = {"axis_read": ", read from the axis", "rederived": ", derived"}
RELATIONS = {"gt": ">", "ge": r"\ge", "lt": "<", "le": r"\le", "eq": "="}


def capital(text: str) -> str:
    """*text* with a capital first letter, unless it starts with a symbol such as ``a_d``, and its Greek letters as formulas."""
    text = greek_latex(text)
    return text if set(text.partition(" ")[0]) & set("_^") else text[:1].upper() + text[1:]


def sentence(text) -> str:
    """*text* as a sentence, with a capital first letter and a stop."""
    text = str(text or "").strip()
    if not text:
        return ""
    return capital(text) if text[-1] in ".!?" else capital(text) + "."


def clause(title: str) -> str:
    """A *title* as it stands inside a sentence; a first word with a capital or a digit after its first letter (EEG, N1) and an abbreviated one (Fig.) keep their capital."""
    first = title.split(" ", 1)[0]
    return title if first.endswith(".") or not (first[1:].islower() or first == "A") else title[:1].lower() + title[1:]


def told(entries, r, lead: str = "") -> str:
    """The titles of *entries* as clauses of one sentence, each after *lead*."""
    return listed(f"{lead}{clause(r.titled(e))}" for e in entries)


def cited(r, entry) -> str:
    """The citation of the paper with the pages and the figures *entry*, a claim or a finding, is read from."""
    return f"[@{r.cited_as(entry)}, {entry.locus}]" if entry.locus else "(no place recorded)"


def sourced(r, claim) -> str:
    """The statement of *claim* as a sentence that ends in its citation."""
    return f"{sentence(claim.statement).rstrip('.')} {cited(r, claim)}."


def criterion(op, bound) -> str:
    """The relation *op* with its *bound*, a number or an expression."""
    return f"${RELATIONS[as_text(op)]}$\N{NO-BREAK SPACE}" + (f"`{bound}`" if isinstance(bound, str) else number(bound))


def required(test, bounds, basis: bool = False) -> str:
    """What *test* asks of its value: each criterion with its bound, read from *bounds* or as declared, and with *basis* where the bound comes from."""
    declared = as_list(test.criteria)
    return listed(
        criterion(c.op, bound) + (f" ({c.basis or 'basis not recorded'})" if basis else "")
        for c, bound in zip(declared, bounds or [c.bound for c in declared], strict=False)
    )


def origin(provenance) -> str:
    """What *provenance* says its entity was taken from."""
    if not provenance or not provenance.derived_from:
        return "not recorded"
    return listed([*as_list(provenance.derived_from), *as_list(provenance.references)])


def judged(r, central: bool) -> tuple[list, list, str, list[tuple[str, str, bool]]]:
    """How the claims with, or without, a place in the title or the abstract were judged: all of them, the replicated ones, up to four main ones of these by name, and for every other verdict its name, its claims by name and whether they are several."""
    claims = [t for t in r.targets if bool(t.claim.central) == central]
    held = r.of(REPLICATED, central=central)
    named = told(held, r, "that ") if central and 0 < len(held) <= 4 else ""
    outcomes = {NOT_REPLICATED: "not replicated", INCONCLUSIVE: "left inconclusive", NOT_TESTED: "not tested"}
    others = [(name, r.of(verdict, central=central)) for verdict, name in outcomes.items()]
    return claims, held, named, [(name, told(group, r, "that "), len(group) > 1) for name, group in others if group]


def why(r, t) -> str:
    """The sentence that says why the claim of *t* is not tested or inconclusive, empty for a decided one."""
    verdict, tests = r.verdict(t), r.scores[str(t.id)]["tests"]
    if verdict == NOT_TESTED:
        failed = [x["detail"] for x in tests if not _finite(x["value"]) and not x.get("missing")]
        unrecorded = "a run it needs is not finished" if tests else "no reason is recorded"
        return sentence(t.reason or "; ".join(failed) or unrecorded)
    if verdict != INCONCLUSIVE:
        return ""
    wide = sum(x["outcome"] == OPEN for x in tests)
    among = f" in {spelled(wide)} of {spelled(len(tests))} tests" if len(tests) > 1 else ""
    reasons = [f"the {LEVEL} bounds include values that pass and values that fail{among}"] if wide else []
    return sentence(", and ".join([*reasons, *(_rests_on(r, d) for d in r.unsettling(t))]))


def _finite(value) -> bool:
    return value - value == 0


def _rests_on(r, divergence) -> str:
    return f"the result depends on an open question, {r.named(divergence)}"


def numbered(r) -> str:
    """The targets, the divergences and the findings of the report by the range of their ids, empty where it has none."""
    kinds = (
        ("target", "targets", [claim for _, claims in r.themes for claim, _ in claims]),
        ("divergence", "divergences", r.divergences),
        ("finding about the original", "findings about the original", r.findings),
    )
    return listed(f"the {one if len(held) == 1 else many} {r.ids(held)}" for one, many, held in kinds if held)


def input_rows(r) -> list[list[str]]:
    """Every input with what it was taken from, its licence and its participants."""

    def participants(p) -> str:
        if not p or p.participants is None:
            return ""
        return f"{p.participants}, {'averaged' if p.averaged else 'individual'}"

    return [[name, origin(p), (p.license if p else None) or "not recorded", participants(p)] for name, p in r.inputs]


def software_rows(r) -> list[list[str]]:
    """Every step with the tools it was made with and their versions."""
    return [[step, ", ".join(f"{tool} {version}" for tool, version in tools)] for step, tools in r.software.items()]


def verdict_rows(r) -> list[list[str]]:
    """Every claim below its theme with its verdict, the number behind it, what the test asks for and how many printed numbers agree."""
    rows = []
    for theme, claims in r.themes:
        rows += [["", f"**{theme}**", "", "", "", ""]] if theme else []
        rows += [_verdict_row(r, t) for claim, details in claims for t in (claim, *details)]
    return rows


def _verdict_row(r, t) -> list[str]:
    head = [f"[{t.id}](#sec-{str(t.id).lower()})", r.titled(t), capital(r.verdict(t))]
    if r.verdict(t) == NOT_TESTED:
        return [*head, why(r, t), "", _agreeing(r, t)]
    test, x = r.deciding(t)
    bounded = _finite(x["lower"]) and x["lower"] != x["upper"]
    spread = f" ({number(x['lower'], 3)} to {number(x['upper'], 3)})" if bounded else ""
    measured = f"{capital(x['label'])}: **{number(x['value'], 3)}**{spread}."
    unsettled = [sentence(_rests_on(r, d)) for d in r.unsettling(t)]
    asked = f"{capital(asked_for(test))}: {required(test, x['bounds'])}"
    return [*head, " ".join([measured, *unsettled]), asked, _agreeing(r, t)]


def _agreeing(r, t) -> str:
    printed = r.printed.get(str(t.id), [])
    known = [p["inside"] for p in printed if p["inside"] is not None]
    if known:
        return f"{sum(known)} of {len(known)}"
    return "no range" if printed else ""


def test_rows(r, t) -> list[list[str]]:
    """Every deciding test of *t* with its value, its bounds, what it asks for and its outcome."""

    def bounds(x) -> str:
        if x["lower"] == x["lower"]:
            return f"{number(x['lower'])} to {number(x['upper'])}"
        return "not known" if x["drawn"] else ""

    return [
        [
            capital(x["label"]),
            number(x["value"]) if x["value"] == x["value"] else "",
            bounds(x),
            required(test, x["bounds"]),
            x["outcome"],
        ]
        for test, x in zip(as_list(t.tests), r.scores[str(t.id)]["tests"], strict=False)
    ]


def printed_rows(r, printed) -> list[list[str]]:
    """Every number of the original in *printed* with its unit and source beside ours and the range it is expected in."""

    def ranged(p, q) -> str:
        if p["inside"] is None:
            return "not known"
        if p["low"] != p["high"]:
            return f"{number(p['low'])} to {number(p['high'])}"
        return "the same in all runs" if q.reproduced.over else "no chance involved"

    rows = []
    for p in printed:
        q = r.quantities[p["quantity"]]
        read = q.published
        rows.append(
            [
                r.quantity_name(p["quantity"]),
                unit_text(q.unit),
                number(p["published"], 4 if read.value is None else _FULL)
                + (f" ± {number(read.uncertainty)}" if read.uncertainty else ""),
                f"{read.locus or 'not recorded'}{SOURCES.get(as_text(read.provenance), '')}",
                number(p["reproduced"]),
                ranged(p, q),
            ]
        )
    return rows


def rangeless(r, printed) -> list[tuple[str, str]]:
    """The numbers in *printed* that no range can be given for, by name, with the reason they share."""
    reasons: dict[str, list[str]] = {}
    for p in printed:
        if p["inside"] is None:
            counted = r.quantities[p["quantity"]].published.runs is not None
            reason = (
                "ours is not a number"
                if not _finite(p["reproduced"])
                else "that of the original is not a number"
                if not _finite(p["published"])
                else "ours is not stored run by run, which would show how far it varies"
                if counted
                else "over how many runs the original took it is not recorded"
            )
            reasons.setdefault(reason, []).append(r.quantity_name(p["quantity"]))
    return [(listed(names), reason) for reason, names in reasons.items()]


def compared(printed) -> tuple[int, list]:
    """How many of the numbers in *printed* have a range, and those that lie outside theirs."""
    return sum(p["inside"] is not None for p in printed), [p for p in printed if p["inside"] is False]


def missed(r, p) -> str:
    """The printed number *p* with how far ours lies above or below it."""
    side = "higher" if p["reproduced"] > p["published"] else "lower"
    return f"{r.quantity_name(p['quantity'])} (ours is {number(abs(p['reproduced'] - p['published']), 2)} {side})"


def divergence_rows(r) -> list[list[Any]]:
    """Every divergence with its sides, its place, what it changes and how it ends."""
    return [
        [
            str(d.id),
            r.titled(d),
            RINGS[as_text(d.between)],
            SECTORS[as_text(d.where)].lower(),
            EFFECTS[as_text(d.effect)],
            as_text(d.outcome),
        ]
        for d in r.divergences
    ]


def described(d) -> str:
    """What each side of the divergence *d* does, and the evidence for what it changes."""
    sides = (("Paper", d.paper), ("Code", d.code), ("Ours", d.ours))
    told_by_side = [f"{side}: {sentence(text)}" for side, text in sides if text]
    return " ".join(filter(None, [*told_by_side, sentence(d.evidence)]))
