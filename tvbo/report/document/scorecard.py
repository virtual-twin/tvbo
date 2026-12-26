"""How far a replication got: its targets, their verdicts and the divergences."""

import re
from collections.abc import Sequence
from pathlib import Path

from tvbo.report.document.figures import figure_targets, is_internal
from tvbo.report.document.tables import md_table, read_md_tables, row_cells
from tvbo.specify.records import as_list
from tvbo.specify.sources.yaml_loader import looks_like_path

DIVERGENCE_CLASSES = {
    "A": "Value drift: same symbol, different number",
    "B": "Algorithm substitution: code computes a different operation",
    "C": "Undocumented configuration: never stated at all",
    "D": "Underdetermined prose: several readings, one correct",
    "E": "Convention traps: same name, different meaning",
    "F": "Unreleased: no code to compare against",
}


_OURS_RE = re.compile(r"\(\s*ours\s*\)", re.IGNORECASE)  # a fault of the replication, not of the published study


_MATERIALITY_RE = re.compile(r"[*_]*(material|changes a number)", re.IGNORECASE)


def divergence_register(source) -> dict:
    """Parse a study's ``methods-vs-code.md`` into per-class counts and rows.

    The register is a skill-mandated artifact of any replication whose study ships code, and its counts are quoted in the report's prose. Parsing it here means the report can never disagree with the register it cites — the drift the register itself documents.

    Rows are recognised by an id cell that STARTS with ``<class><n>``, ignoring emphasis markers and any annotation after it — ``| **A4** *(cross-impl)* |`` is one row of class A. A row is *scored* when the table it sits in ends in a materiality column — headed ``Material`` or ``Changes a number?``, the two spellings the corpus uses — and it counts as material when that final cell opens with "yes" in any case or emphasis. Scoring is tracked per ROW rather than per class, because a register that continues one class into a second table would otherwise count those rows in the total and drop them from the material tally, understating its own headline; ``scored`` says how many rows were eligible, so a caption can state what it actually counted. A class with no scored row at all reports ``material`` as ``None`` rather than zero.

    An id annotated ``(ours)`` marks a fault or standing gap in the *replication* rather than a divergence in the published study, and the two are counted apart: ``paper`` and ``paper_material`` are what a claim about the published work may quote, ``ours`` and ``ours_material`` what the replication owes its reader, and ``total`` remains every row. Summing them into one number is the specific mistake this split exists to prevent -- a portfolio headline that reads "divergences found in published studies" must not be inflated by the replicators' own bugs.

    The tolerance is load-bearing. A pattern that demands a bare id matches nothing on a register that bolds its ids, and the zeros it returns read as "no divergences found".
    """
    text = Path(source).read_text() if looks_like_path(source) else str(source)
    classes: dict[str, dict] = {}
    scores = False
    for line in text.splitlines():
        cells = row_cells(line) if line.startswith("|") else []
        if cells and cells[0].lower() in ("#", "id"):
            scores = bool(cells) and _MATERIALITY_RE.match(cells[-1]) is not None
            continue
        m = re.match(r"^\|\s*[*_`]*([A-Z])(\d+)[*_`]*[^|]*\|", line)
        if not m:
            continue
        entry = classes.setdefault(
            m.group(1), {"ids": [], "material": None, "scored": 0, "rows": [], "ours": 0, "ours_material": 0}
        )
        entry["ids"].append(f"{m.group(1)}{m.group(2)}")
        entry["rows"].append(cells)
        ours = _OURS_RE.search(cells[0]) is not None
        entry["ours"] += ours
        if scores:
            entry["scored"] += 1
            material = bool(re.match(r"[*_]*yes", cells[-1], re.IGNORECASE))
            entry["material"] = (entry["material"] or 0) + material
            entry["ours_material"] += ours and material
    for key, entry in classes.items():
        entry["count"] = len(entry["ids"])
        entry["title"] = DIVERGENCE_CLASSES.get(key, "")
    total = sum(e["count"] for e in classes.values())
    material = sum(e["material"] or 0 for e in classes.values())
    ours = sum(e["ours"] for e in classes.values())
    ours_material = sum(e["ours_material"] for e in classes.values())
    return {
        "classes": dict(sorted(classes.items())),
        "total": total,
        "material": material,
        "scored": sum(e["scored"] for e in classes.values()),
        "ours": ours,
        "ours_material": ours_material,
        "paper": total - ours,
        "paper_material": material - ours_material,
    }


VERDICTS = {
    "met": "met",
    "short": "short of criterion",
    "not attempted": "not attempted",
    "out": "out of scope",
    "blocked": "input unobtainable",
}
"""The five outcomes a replication target can have, each under the label a reader sees.

`short` is the only one that is a failure of the replication: it was run and missed. The other three have no run and differ in what would change them. `not attempted` is in scope and waits only for the study's own work, which is why it alone stops a public build (:func:`require_attempted`). `out` is excluded by a scope decision whose reason is stated, and `blocked` waits for something outside the study that its reason names. Collapsing them lets a scope decision read as a failure, an open commitment read as a closed decision, and a failure hide inside either.
"""


TIERS = ("core", "extended")
"""How central a target is to the paper's claims — independent of whether it was met.

A tier is not an outcome. Reusing an outcome word (`out`) as a tier makes the tally cross itself:
the same targets appear in a scope row and a status column, and the reader cannot tell whether
the table is counting two things or one.
"""


SCORED_VERDICTS = {"met": "met", "short": "short", "not run": "not attempted", "out": "out", "blocked": "blocked"}
"""The outcome of :data:`VERDICTS` each status of a scorecard container (:mod:`tvbo.run.analysis.targets`) reads as: a target not run yet is not attempted."""


def _target_order(target_id: str) -> tuple[str, int]:
    """A target id's sort key: its letters, then its number (``T2`` before ``T12`` before ``V1``)."""
    digits = "".join(c for c in target_id if c.isdigit())
    return "".join(c for c in target_id if not c.isdigit()), int(digits) if digits else 0


class Scorecard:
    """A replication's targets: declared in the study's ``targets:`` and scored from its containers (:meth:`from_study`), or read from a `targets.md`, the legacy form.

    Owns the vocabulary, the tally, the reason register and the figure join, so a report can state a verdict only where the targets support one — the tally, the per-target table, the per-figure callout and the shortfall prose all come from this single reading.

    A `targets.md` has the shape the replicating-studies skill fixes: one or more tables carrying a `Status` column, plus a register table carrying a `Why it falls short` column keyed by `ID`. :meth:`from_study` builds the same rows from the declaration, so every method reads both alike.
    """

    def __init__(self, source, verdicts: dict | None = None, tiers: Sequence[str] = TIERS):
        tables = read_md_tables(source)
        self._adopt(
            [r for t in tables if "Status" in t.headers for r in t.rows],
            {r["ID"]: r[self.WHY] for t in tables if self.WHY in t.headers for r in t.rows},
            verdicts,
            tiers,
        )

    def _adopt(self, rows, reasons, verdicts, tiers) -> None:
        self.verdicts = dict(verdicts or VERDICTS)
        self.tiers = list(tiers)
        self.rows = rows
        self.reasons = reasons
        # Whether a short form names its row alone is a question about the whole table, so the table answers it once.
        self._short_forms = [self._shorten(r["Target"].strip()) for r in self.rows if "Target" in r]

    WHY = "Why it falls short"

    COLUMNS = (
        "ID",
        "Target",
        "Result",
        "Fig(s)",
        "Key params (verbatim)",
        "Validation criterion (pass/fail)",
        "Scope",
        "Fidelity",
        "Kind",
        "Status",
    )
    """Every column :meth:`from_study` fills, the full criteria table a report embeds with ``target_table(Scorecard.COLUMNS)``."""

    @classmethod
    def from_study(
        cls, study, results_root, source_dir=None, verdicts: dict | None = None, tiers: Sequence[str] = TIERS
    ) -> "Scorecard":
        """The scorecard of *study*'s declared ``targets:``, each scored now from the containers under *results_root* (:func:`tvbo.run.analysis.targets.score`), so neither an edited declaration nor a refreshed container leaves an outcome behind.

        A row's `Status` is the scored status as :data:`SCORED_VERDICTS` reads it, its `Kind` the target's kind, and its reason the scored detail, followed by the target's own ``description`` where it states one.
        """
        from tvbo.run.analysis.targets import score
        from tvbo.specify.sources.quantities import as_text

        scored = {r["target"]: r for r in score(study, results_root, source_dir)}
        rows, reasons = [], {}
        for target in as_list(study.targets):
            status, detail = scored[str(target.id)]["status"], scored[str(target.id)]["detail"]
            rows.append(
                {
                    "ID": str(target.id),
                    "Target": str(target.label or ""),
                    "Result": str(target.locus or ""),
                    "Fig(s)": ", ".join(as_list(target.figures)),
                    "Key params (verbatim)": str(target.key_parameters or ""),
                    "Validation criterion (pass/fail)": str(target.pass_criterion or ""),
                    "Scope": as_text(target.tier) or "",
                    "Fidelity": as_text(target.fidelity) or "",
                    "Kind": as_text(target.kind) or "measured",
                    "Status": SCORED_VERDICTS[status],
                }
            )
            reasons[str(target.id)] = " ".join(p for p in (f"{status.capitalize()}: {detail}.", target.description) if p)
        card = cls.__new__(cls)
        card._adopt(rows, reasons, verdicts, tiers)
        return card

    def _key(self, row) -> tuple[str, int]:
        """A target's place in order: the letters of its id, then its number, so T12 and V12 are two places."""
        return _target_order(row["ID"])

    def of(self, *verdicts) -> list[dict]:
        """Every target with one of *verdicts*, in target-number order."""
        return sorted((r for r in self.rows if r["Status"].strip() in verdicts), key=self._key)

    def count(self, *verdicts) -> int:
        """How many targets carry any of *verdicts*."""
        return len(self.of(*verdicts))

    def verdict(self, row) -> str:
        """A row's outcome, spelled the way the reader sees it."""
        status = row["Status"].strip()
        return self.verdicts.get(status, status)

    def _shorten(self, text: str) -> str:
        """*text* up to its first top-level comma, less a trailing parenthetical.

        Brackets are tracked rather than split on, so a target named after an expression keeps the name it was given: splitting at the first comma or bracket of any kind reduced ``Equilibrium manifold `v_30(m_3T0, c_31)` at the AD median Abeta`` to ``Equilibrium manifold `v_30`` and ``The (G, tau_i) parameter space`` to ``The``. A comma followed by a digit continues a list of values rather than opening a clause, so ``Codim-1 diagrams in `m_3T0` at `tau_i` = 14, 22, 50 ms`` keeps all three.
        """
        depth = 0
        for i, ch in enumerate(text):
            if ch in "([":
                depth += 1
            elif ch in ")]":
                depth = max(0, depth - 1)
            elif ch == "," and depth == 0 and not text[i + 1 :].lstrip()[:1].isdigit():
                text = text[:i]
                break
        return re.sub(r"\s*\([^()]*\)$", "", text.strip()).strip()

    def headline(self, row) -> str:
        """The target's headline: its name, shortened only where the short form still names it alone.

        A headline is how a target is referred to in prose, so two targets may not share one. `Group frequency spectra, heterogeneous Abeta` and `Group frequency spectra, homogeneous mean Abeta` differ only after the comma, and shortening both to `Group frequency spectra` would put the same name on the two halves of a controlled comparison.
        """
        full = row["Target"].strip()
        short = self._shorten(full)
        return full if self._short_forms.count(short) > 1 else short

    def reason(self, row) -> str:
        """The recorded reason for a row's outcome, or a note that none was given."""
        return self.reasons.get(row["ID"], "No reason is recorded in `targets.md` — that is a gap.")

    def tally_table(self, tier_column: str = "Scope") -> str:
        """Targets counted by tier against outcome, each target in exactly one cell; the targets of kind ``configured`` (a register of source conflicts settled by twin sets, not a claim of the paper) are counted in a ``register`` row of their own, below the paper's total.

        A target whose tier is none of :attr:`tiers`, which only a ``targets.md`` table can hold since a recipe's ``targets:`` load with a declared tier, is counted in a ``no tier`` row that names it, within the paper's total.
        """
        register, untiered = "register", "no tier"
        counts = {tier: {v: 0 for v in self.verdicts} for tier in (*self.tiers, untiered, register)}
        unknown = []
        for row in self.rows:
            tier = row[tier_column].strip()
            if row.get("Kind") == "configured":
                tier = register
            elif tier not in self.tiers:
                tier = untiered
                unknown.append(row["ID"])
            status = row["Status"].strip()
            if status in counts[tier]:
                counts[tier][status] += 1

        def line(label, cells):
            return [label, *cells, sum(cells)]

        body = [line(t, [counts[t][v] for v in self.verdicts]) for t in self.tiers if sum(counts[t].values())]
        if unknown:
            names = ", ".join(sorted(unknown, key=_target_order))
            body.append(line(f"{untiered} ({names})", [counts[untiered][v] for v in self.verdicts]))
        totals = [sum(counts[t][v] for t in (*self.tiers, untiered)) for v in self.verdicts]
        # Total is the sum of the cells, not the row count: a target whose Status is still blank belongs to no outcome, and a row reading 4 + 1 + 0 + 0 = 37 contradicts itself while a study is part-way scored.
        body.append(line("**all**", totals))
        if sum(counts[register].values()):
            body.append(line(register, [counts[register][v] for v in self.verdicts]))
        return md_table(["Tier", *self.verdicts.values(), "Total"], body, aligns=["l"] + ["r"] * (len(self.verdicts) + 1))

    def target_table(self, columns: Sequence[str] = ("ID", "Target", "Fig(s)", "Scope", "Fidelity", "Status")) -> str:
        """One row per target, with its outcome spelled out."""
        headers = ["Tier" if c == "Scope" else c for c in columns]
        cell = {"Target": self.headline, "Status": self.verdict}
        return md_table(
            headers, [[cell[c](r) if c in cell else r[c] for c in columns] for r in self.rows], aligns=["l"] * len(headers)
        )

    def for_figure(self, figure, column: str = "Fig(s)") -> list[dict]:
        """Every target a figure carries, joined on the targets table's own figure column."""
        return figure_targets(figure, self.rows, column)

    def figure_callout(self, figure, scored_in: str = "@sec-scorecard") -> str:
        """A figure's verdict, assembled from the outcome of every target it carries.

        Red is reserved for a target that was attempted and missed. A target without a run is not a failure of the figure, whichever of the three reasons it has: a figure none of whose targets met is yellow, and a figure whose targets all met is green.
        """

        def names(rows):
            ids = sorted((r["ID"] for r in rows), key=_target_order)
            return ids[0] if len(ids) == 1 else ", ".join(ids[:-1]) + f" and {ids[-1]}"

        by = {}
        for row in self.for_figure(figure):
            by.setdefault(row["Status"].strip(), []).append(row)
        if not by:
            return ""
        wording = {
            "met": "met",
            "short": "attempted and short of its criterion",
            "not attempted": "not attempted",
            "out": "declared out of scope",
            "blocked": "blocked on an unobtainable input",
        }
        said = [f"{names(by[status])} {words}" for status, words in wording.items() if status in by]
        kind = "important" if "short" in by else "note" if "met" in by else "warning"
        tail = f" Each is scored in {scored_in}." if set(by) - {"met"} else ""
        return f"::: {{.callout-{kind}}}\n{'; '.join(said)}.{tail}\n:::\n"

    def shortfall_prose(self) -> str:
        """The shortfall, as one paragraph per outcome — never one undifferentiated list.

        Separate paragraphs are what stop a scope decision reading as a failure. The default wording states what each outcome means before naming its targets; reword it in the report if a study needs to, but keep the four groups apart.
        """

        def sentences(rows):
            return " ".join(f"**{r['ID']}**, {self.headline(r)}. {self.reason(r)}" for r in rows)

        blocks, groups = (
            [],
            [
                (
                    "short",
                    "Attempted and {}",
                    "These were run and did not meet the "
                    "criterion written for them, so they are the replication's own shortfall.",
                ),
                (
                    "not attempted",
                    "In scope and {}",
                    "Nothing was run here and nothing failed. Only this study's own remaining work stands between each of these targets and a run.",
                ),
                (
                    "out",
                    "Declared {}",
                    "Nothing was run here and nothing failed. Each was excluded by a decision made before anything was run, and its row states the reason.",
                ),
                (
                    "blocked",
                    "Blocked: {}",
                    "These are in scope and wait for something outside the study, which each row names.",
                ),
            ],
        )
        groups = [(s, t.format(self.verdicts.get(s, s)), lead) for s, t, lead in groups]
        for status, title, lead in groups:
            rows = self.of(status)
            if rows:
                blocks.append(f"**{title} ({len(rows)}).** {lead} {sentences(rows)}\n")
        return "\n".join(blocks)


def require_attempted(scorecard: Scorecard) -> list[dict]:
    """The targets of *scorecard* that are ``not attempted``; in a public build they stop the render.

    The internal build (:func:`is_internal`) renders at any time and gets the rows back, to name them and hold their panels with placeholders. A public build with one such target raises, naming each, because what reaches a reader is complete. ``out`` and ``blocked`` rows pass, each with its stated reason.
    """
    rows = scorecard.of("not attempted")
    if rows and not is_internal():
        names = ", ".join(f"{r['ID']} ({scorecard.headline(r)})" for r in rows)
        raise RuntimeError(f"the public report is not rendered while a target is not attempted: {names}")
    return rows


def published_values_table(study, results_root, source_dir=None, digits: int = 4) -> str:
    """Every published number the scored targets of *study*'s ``targets:`` declare (:func:`tvbo.specify.sources.quantities.scored`), beside the reproduced one, both read now from the containers under *results_root* (:func:`tvbo.run.analysis.targets.pairs`).

    One row per quantity with a published side, in declaration order: its target, the published value (a literal as printed, a reading as read, ``pending`` while its container is missing), the unit, where it is published, its provenance, and the reproduced value with its relative deviation (:func:`tvbo.run.analysis.replication.pairs_payload`), or ``pending`` while a container either side reads is missing, ``unsourced`` where no reproduced side is declared and ``unreadable`` where a side cannot be read as one number. Numbers keep *digits* significant digits.
    """
    from tvbo.run.analysis.replication import pairs_payload
    from tvbo.run.analysis.targets import pairs
    from tvbo.specify.sources.quantities import as_text, quantities

    rows, pending, unsourced, unreadable = pairs(study, results_root, source_dir)
    deviations = pairs_payload(rows)["deviation"] if rows else []
    joined = {r["quantity"]: (r, d) for r, d in zip(rows, deviations, strict=True)}
    listed = {*joined, *pending, *unsourced, *unreadable}
    body = []
    for name, (target, q) in quantities(study.targets).items():
        if name not in listed:
            continue
        published = q.published
        row, deviation = joined.get(name, (None, None))
        number = row["published"] if row is not None else published.value
        state = "unsourced" if name in unsourced else "unreadable" if name in unreadable else "pending"
        if row is not None:
            state = f"{row['reproduced']:.{digits}g}"
        body.append(
            [
                name,
                str(target.id),
                f"{number:.{digits}g}" if number is not None else "pending",
                q.unit or "",
                published.locus or "",
                as_text(published.provenance),
                state,
                f"{deviation:.{digits}g}" if deviation is not None else "",
            ]
        )
    return md_table(
        ["Quantity", "Target", "Published", "Units", "Where published", "Provenance", "Reproduced", "Deviation"],
        body,
        aligns=["l", "l", "r", "l", "l", "l", "r", "r"],
    )
