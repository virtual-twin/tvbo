# Copyright © 2024 Charité Universitätsmedizin Berlin.
# SPDX-License-Identifier: EUPL-1.2

"""The parts of a replication's report that are written from the study itself.

The outline of the report is one record, ``study_documents/replication_report.yaml`` of the curated database, a :class:`~tvbo.specify.datamodel.StudyDocument`: its ``replication`` blocks name a part of :class:`ReplicationReport`, its ``prose`` blocks a question the author answers. :func:`source` renders the record as the ``report.qmd`` a study starts from, which its author then edits; a text can also stand in the recipe, under ``report_texts``. What a report has to hold is checked while it renders: the report notes each part it shows, and :meth:`ReplicationReport.close` names what a finished one lacks. Headings, sentences and symbols stand in one Mako template (:data:`TEMPLATE`); this module resolves the values they are filled with.
"""

from __future__ import annotations

from functools import cached_property, lru_cache
from math import ceil
from pathlib import Path
from typing import Any

import numpy as np

from tvbo.common import templates
from tvbo.explore.database import DATABASE_ROOT
from tvbo.report.document.equations import section_slug
from tvbo.report.document.figures import (
    embed_path,
    figure_caption,
    figure_label,
    figure_targets,
    figure_title,
    figures_in_paper_order,
    is_internal,
    may_show_original,
    report_figure,
)
from tvbo.report.document.values import clause, greek_latex
from tvbo.run.analysis import targets as T
from tvbo.specify.records import as_list, keyed_items
from tvbo.specify.sources.quantities import as_text

RECORD_PATH = DATABASE_ROOT / "study_documents" / "replication_report.yaml"
"""The outline of the report."""

TEMPLATE = "tvbo-report-replication.md.mako"
"""The template with one def per part of the outline."""

TALLEST, PAGE = 1.2, 1.36
"""The most a figure takes of the height of a page, and that height, in widths of the text."""

CAPTION_LINE, LINE_LETTERS = 0.027, 105
"""The height of a line of a caption in widths of the text, and the letters it holds."""


@lru_cache(maxsize=1)
def outline():
    """The outline record, parsed and cached."""
    from tvbo.specify.datamodel import StudyDocument
    from tvbo.specify.sources import yaml_loader

    return yaml_loader.load(str(RECORD_PATH), StudyDocument)


def source() -> str:
    """The report's Quarto source as a new study starts from it: the outline's headings, and a cell for each generated part and each text the author writes. From then on the file is the author's: a cell may be moved, or replaced by text."""
    return templates.render_def(TEMPLATE, "source", outline=outline())


def texts() -> dict[str, Any]:
    """The outline's ``prose`` blocks by name."""
    return {str(b.anchor): b for s in as_list(outline().sections) for b in as_list(s.blocks) if b.anchor}


def source_key(study, entry) -> str:
    """The citekey of the publication *entry*, a claim or a finding of *study*, is read from: the one it names, else the one the study replicates."""
    return str(getattr(entry, "source", None) or study.study_label())


def written_texts(study) -> dict[str, str]:
    """The author's texts that *study* holds under ``report_texts``, by name, without the empty ones."""
    return {str(t.name): t.text for t in as_list(study.report_texts) if str(t.text or "").strip()}


def recipe_path(root) -> Path:
    """Where the recipe of the study at *root* stands."""
    from tvbo.specify.sources.study_layout import file_relpath

    root = Path(root)
    return root / file_relpath("recipe", root.resolve().name)


def report_path(root) -> Path:
    """Where the report source of the study at *root* stands."""
    from tvbo.specify.sources.study_layout import file_relpath, relpath

    return Path(root) / file_relpath("report", parent=relpath("docs"))


def definitions() -> list[str]:
    """What each term of the framework means, as one sentence that links the term to its class in the ontology: the first sentence of the class's description, from which the ontology's definition is generated as well."""
    from tvbo.explore.database import NAMESPACE
    from tvbo.specify.datamodel import Claim, ClaimTest, Criterion, Divergence, ReplicationTarget
    from tvbo.specify.sources.study_layout import sentence

    terms = {"target": ReplicationTarget, "claim": Claim, "test": ClaimTest, "criterion": Criterion, "divergence": Divergence}
    meanings = {term: sentence(cls.__doc__) for term, cls in terms.items()}
    return [f"A [{term}]({NAMESPACE}{terms[term].__name__}) is {clause(meaning)}." for term, meaning in meanings.items()]


def number(value, digits: int = 4) -> str:
    """A measured *value* as a report prints it, to *digits* significant digits, a whole number below a million in full, in LaTeX where it needs a power of ten."""
    if value is None or not np.isfinite(value):
        return "not a number" if value is not None else ""
    if abs(value) < 1e6 and float(value).is_integer():
        digits = max(digits, 6)
    mantissa, _, exponent = f"{value:.{digits}g}".partition("e")
    return rf"${mantissa} \times 10^{{{int(exponent)}}}$" if exponent else mantissa.replace("-", "−")


def shown_width(image, caption: str = "") -> int:
    """The width of *image* on the page in percent of the text: all of it, less for a tall image, so that its *caption* stays on the page. A vector image takes all of it."""
    from PIL import Image, UnidentifiedImageError

    try:
        with Image.open(image) as opened:
            width, height = opened.size
    except UnidentifiedImageError:
        return 100
    room = PAGE - CAPTION_LINE * ceil(len(caption) / LINE_LETTERS)
    return min(100, round(100 * min(TALLEST, max(room, TALLEST / 3)) * width / height))


def inputs(study, experiments=None) -> list[tuple[str, Any]]:
    """Every input of *study* that can carry a provenance, as ``(what it is, its provenance or None)``: the networks of its *experiments* (all of them, built, unless given) and the datasets, each once, without a single region nothing was read for. A network without a label is named by the first experiment that reads it, and left out where it states no provenance either."""
    if experiments is None:
        experiments = map(study.get_experiment, study.experiment_ids())
    found: dict[str, Any] = {}
    for experiment in experiments:
        network = getattr(experiment, "network", None)
        if network is None or (network.provenance is None and network.number_of_nodes == 1):
            continue
        if network.label:
            found.setdefault(str(network.label), network.provenance)
        elif network.provenance is not None and network.provenance not in found.values():
            found[f"Network of Experiment {experiment.id}"] = network.provenance
    for dataset in as_list(study.datasets):
        found.setdefault(str(dataset.label or dataset.dataset_id), dataset.provenance)
    return list(found.items())


def members(claims) -> list:
    """The targets of one theme in order, each claim before those that elaborate it."""
    return [t for claim, details in claims for t in (claim, *details)]


class ReplicationReport:
    """The generated parts of one study's replication report, each a method named as the outline names it.

    Args:
        study: The loaded study.
        results: Where the run's containers stand; the study's own results directory unless given.
        original: Called with a figure of the study, gives the published figure and its credit line, or ``(None, "")`` where it may not be shown.
        cleared: Whether the study holds documented clearance to show published figures.
    """

    def __init__(self, study, results=None, *, original=None, cleared: bool = False):
        from tvbo.run.study.options import results_root
        from tvbo.specify.sources.study_layout import study_path

        self.study, self.original, self.cleared = study, original or (lambda figure: (None, "")), cleared
        self.root = Path(study._source_file).resolve().parent
        self.results = results_root(study._source_file, results)
        self.figures_dir = study_path("figures", root=self.root)
        self.targets = [t for _, claims in self.themes for t in members(claims)]
        self.divergences = as_list(study.divergences)
        self.findings = as_list(study.original_findings)
        self.shown: set[str] = set()
        self.unwritten: list[str] = []

    @cached_property
    def themes(self) -> list[tuple[str, list[tuple[Any, list]]]]:
        """The targets by theme, as ``(theme, [(target, the targets that elaborate it), …])``, themes and targets in declared order."""
        details: dict[str, list] = {}
        for target in as_list(self.study.targets):
            details.setdefault(str(target.elaborates or ""), []).append(target)
        themes: dict[str, list] = {}
        for target in details.get("", []):
            themes.setdefault(target.theme or "", []).append((target, details.get(str(target.id), [])))
        return list(themes.items())

    @cached_property
    def evaluated(self) -> tuple[list[dict], tuple, list[dict]]:
        """The verdicts, the pairs and the printed numbers beside ours (:func:`tvbo.run.analysis.targets.evaluate`)."""
        return T.evaluate(self.study, self.results, self.root)

    @cached_property
    def built(self) -> dict[str, Any]:
        """Every experiment of the study, built once, by its id."""
        return {str(i): self.study.get_experiment(i) for i in self.study.experiment_ids()}

    def methods(self, ids, *, known=(), **options) -> str:
        """The Methods text of the experiments *ids* (:meth:`~tvbo.SimulationStudy.methods`), those *known* being described elsewhere."""
        chosen, described = ([self.built[str(i)] for i in group] for group in (ids, known))
        return self.study.methods("qmd", part="all", level=3, experiments=chosen, known=described, **options)

    @cached_property
    def scores(self) -> dict[str, dict]:
        """What each target scored, by target id."""
        return {row["target"]: row for row in self.evaluated[0]}

    @cached_property
    def printed(self) -> dict[str, list[dict]]:
        """The printed numbers beside ours, by target id."""
        rows: dict[str, list[dict]] = {}
        for row in self.evaluated[2]:
            rows.setdefault(row["target"], []).append(row)
        return rows

    @cached_property
    def uncompared(self) -> dict[str, list[str]]:
        """The printed numbers that stand beside none of ours, because a result is missing or cannot be read, by target id."""
        _, pending, _, unreadable = self.evaluated[1]
        waiting = {*pending, *unreadable}
        rows: dict[str, list[str]] = {}
        for name, (target, _) in T.quantities(self.study.targets).items():
            if name in waiting:
                rows.setdefault(str(target.id), []).append(name)
        return rows

    @cached_property
    def tested(self) -> dict[str, list[str]]:
        """The experiments behind each target's tests (:func:`tvbo.run.analysis.targets.tested_experiments`)."""
        return T.tested_experiments(self.study)

    @cached_property
    def quantities(self) -> dict[str, Any]:
        """Every declared quantity by name."""
        return {name: q for name, (_, q) in T.quantities(self.study.targets).items()}

    @cached_property
    def carried(self) -> list[tuple[Any, list[str]]]:
        """Each figure of the study, in the order of the paper, with the ids of the targets that name a panel of it."""
        return [(f, [str(t.id) for t in figure_targets(f, self.targets)]) for f in figures_in_paper_order(self.study.figures)]

    @cached_property
    def placed_figures(self) -> dict[str, list]:
        """Each figure of the study once, by the id of the first target that names a panel of it, and under ``""`` the figures no target names."""
        placed: dict[str, list] = {}
        for figure, ids in self.carried:
            placed.setdefault(ids[0] if ids else "", []).append(figure)
        return placed

    def drawn(self, figure) -> Path:
        """Where the drawn *figure* stands, for an animation its still."""
        from tvbo.report.figures.render import figure_outputs, figure_still

        _, image, _ = figure_outputs(figure, self.figures_dir)
        return figure_still(figure, image) or image

    @property
    def redrawn(self) -> tuple[list[str], list[str]]:
        """The figures of the paper this replication has drawn, by number, those outside the main text by their full title: those drawn whole, and those with a panel that only says why it is not drawn. A figure of such panels alone is in neither."""
        from tvbo.report.figures.panels import draws

        panels: dict[str, list[bool]] = {}
        for figure, _ in self.carried:
            kind, number = figure_label(figure)
            if kind != "New" and self.drawn(figure).exists():
                held = [draws(p) or not p.placeholder for _, p in keyed_items(figure.panels, "panels")] or [True]
                panels.setdefault(str(number) if kind == "Fig" else figure_title(figure), []).extend(held)
        return [f for f, held in panels.items() if all(held)], [f for f, held in panels.items() if any(held) and not all(held)]

    def shown_elsewhere(self, target) -> list:
        """The figures *target* names that stand with an earlier target."""
        return [figure for figure, ids in self.carried if str(target.id) in ids[1:]]

    def experiments_of(self, tested: bool) -> list:
        """The experiments a deciding test reads, or with *tested* False the others, in declaration order."""
        read = {i for ids in self.tested.values() for i in ids}
        return [i for i in self.study.experiment_ids() if (str(i) in read) == tested]

    @cached_property
    def tests_of(self) -> dict[str, str]:
        """The claims each experiment serves to test, as text, by its id."""
        served: dict[str, list] = {}
        for target in self.targets:
            for i in self.tested[str(target.id)]:
                served.setdefault(i, []).append(self.named(target))
        return {i: "; ".join(names) for i, names in served.items()}

    def tests(self, target) -> list[tuple[Any, dict]]:
        """The deciding tests of *target*, each as declared and as scored."""
        return list(zip(as_list(target.tests), self.scores[str(target.id)]["tests"], strict=False))

    def anchor(self, target) -> str:
        """The id of *target* as the anchors of its chapter and its tables end in it."""
        return section_slug(target.id)

    def linked(self, target) -> str:
        """The id of *target* as a link to its chapter."""
        return f"[{target.id}](#sec-{self.anchor(target)})"

    def verdict(self, target) -> str:
        """The verdict on *target*'s claim."""
        return self.scores[str(target.id)]["status"]

    def of(self, verdict: str, central: bool | None = None) -> list:
        """The targets with *verdict*, with *central* only those whose claim stands, or does not stand, in the title or the abstract."""
        return [t for t in self.targets if self.verdict(t) == verdict and central in (None, bool(t.claim.central))]

    def titled(self, entry) -> str:
        """The title of a target, divergence or finding, as the Summary names it, which carries no ids, its Greek letters as formulas (:func:`~tvbo.report.document.values.greek_latex`)."""
        return greek_latex(entry.label or getattr(getattr(entry, "claim", None), "statement", ""))

    def ids(self, entries) -> str:
        """The ids of *entries* from the first to the last, ``T1 to T34``, or the one id."""
        ids = [str(e.id) for e in entries]
        return " to ".join(dict.fromkeys([*ids[:1], *ids[-1:]]))

    def named(self, entry) -> str:
        """A target, divergence or finding as the text refers to it: its title with its id behind it, which never stands alone."""
        return f"{self.titled(entry)} ({entry.id})"

    @property
    def details(self) -> list:
        """The targets that elaborate another one."""
        return [t for t in self.targets if t.elaborates]

    @property
    def untestable(self) -> list:
        """The targets in the scope of the study that no test was made for."""
        return [t for t in self.targets if t.status is None and not as_list(t.tests)]

    @property
    def unbounded(self) -> list:
        """The targets with a test of a value that depends on random numbers and has no bounds."""
        return [t for t in self.targets if any(x["drawn"] for _, x in self.tests(t))]

    @property
    def example(self):
        """The first target with a test, which the report explains the terms with, None where no target has one."""
        return next((t for t in self.targets if t.status is None and as_list(t.tests)), None)

    def changing(self, *effects: str) -> list:
        """The divergences that change one of *effects*, in the order of the register."""
        return [d for d in self.divergences if as_text(d.effect) in effects]

    def ending(self, *outcomes: str) -> list:
        """The divergences that end as one of *outcomes*, in the order of the register."""
        return [d for d in self.divergences if as_text(d.outcome) in outcomes]

    def divergences_of(self, target) -> list:
        """The declared divergences *target* names, in the order of the register."""
        wanted = {str(i) for i in as_list(target.divergences)}
        return [d for d in self.divergences if str(d.id) in wanted]

    def unsettling(self, target) -> list:
        """The open divergences that leave the claim of *target* inconclusive (:func:`tvbo.run.analysis.targets.unsettling`)."""
        return T.unsettling(self.study, target)

    def quantity_name(self, name: str) -> str:
        """What a table calls a quantity: its ``description``, its Greek letters as formulas, else its identifier in words."""
        return greek_latex(self.quantities[name].description or name.replace("_", " "))

    def figure_block(self, figure) -> str:
        """The figure as an embedded, captioned and numbered image, beside the original where that may be shown."""
        theirs, credit = self.original(figure)
        shown = report_figure(self.drawn(figure), theirs, credit=credit, cleared=self.cleared)
        if shown is None:
            return f"The figure `{figure.name}` has not been drawn yet."
        caption = figure_caption(figure, self.study)
        return f"![{caption}]({embed_path(shown)}){{#{self.figure_anchor(figure)} width={shown_width(shown, caption)}%}}"

    def figure_anchor(self, figure) -> str:
        """The cross-reference target of *figure*."""
        return f"fig-{section_slug(figure.name)}"

    def outcome_figure(self) -> str:
        """The figure of how the replication turned out (:mod:`tvbo.report.plot.replication`) as an embedded image, drawn into the study's figure directory."""
        from tvbo.report.plot.replication import draw

        return embed_path(draw(self, self.figures_dir / "fig-R1_desc-replication.png"))

    def deciding(self, target) -> tuple[Any, dict]:
        """The test that shows why *target* has its verdict, as declared and as scored: the first that fails where the claim is not replicated, the first that decides nothing, or else fails, where it is inconclusive, else the first."""
        tests = self.tests(target)
        wanted = {T.NOT_REPLICATED: (T.FAILS,), T.INCONCLUSIVE: (T.OPEN, T.FAILS)}.get(self.verdict(target), ())
        n = next((n for outcome in wanted for n, (_, x) in enumerate(tests) if x["outcome"] == outcome), 0)
        return tests[n]

    @cached_property
    def software(self) -> dict[str, list[tuple[str, str]]]:
        """What the study was made with, as ``(tool, version)`` by the step it served: the activities its ``provenance`` records, then what its runs were made with, from their own records (:func:`tvbo.run.provenance.read_records`)."""
        from tvbo.run.provenance import package_versions, read_records

        activities = as_list(self.study.provenance.activities) if self.study.provenance else []
        packages = {str(p.name): p for p in as_list(getattr(self.study.environment, "requirements", None))}
        steps: dict[str, list[tuple[str, str]]] = {}
        for activity in activities:
            for tool in as_list(activity.associated_with):
                name = str(getattr(tool, "name", tool))
                version = str(getattr(packages.get(name, tool), "version", None) or "version not recorded")
                steps.setdefault(str(activity.description or activity.name), []).append((name, version))
        ran: dict[str, set[str]] = {}
        for record in read_records(self.root, self.results).values():
            for name, version in package_versions(record["soft"]).items():
                ran.setdefault(name, set()).add(str(version or "version not recorded"))
        if ran:
            steps["runs and analyses"] = [(name, ", ".join(sorted(found))) for name, found in ran.items()]
        return steps

    @cached_property
    def inputs(self) -> list[tuple[str, Any]]:
        """The inputs of the study with their provenance (:func:`inputs`)."""
        return inputs(self.study, self.built.values())

    @property
    def averages(self) -> list[str]:
        """The inputs that hold averages over participants, by label."""
        return [name for name, provenance in self.inputs if provenance and provenance.averaged]

    def part(self, name: str) -> str:
        """The part *name* of the outline as Quarto Markdown.

        Raises:
            ValueError: The outline has no such part.
        """
        from tvbo.specify.datamodel import ReplicationPart

        if name not in {as_text(p) for p in ReplicationPart}:
            raise ValueError(f"the outline of a replication report has no part {name!r}")
        text = templates.render_def(TEMPLATE, name, r=self)
        return text.strip() + "\n"

    def show(self, name: str) -> None:
        """Print the part *name*, for a cell with ``output: asis``."""
        print(self.part(name))
        self.shown.add(name)

    def text(self, name: str) -> None:
        """Print the author's text *name* from the recipe's ``report_texts``, for a cell with ``output: asis``; while it is not written, the question it answers.

        Raises:
            ValueError: The outline has no such text.
        """
        if name not in texts():
            raise ValueError(f"the outline of a replication report has no text {name!r}; it has {', '.join(texts())}")
        written = written_texts(self.study).get(name, "")
        if written:
            print(written)
            return
        block = texts()[name]
        self.unwritten.append(name)
        print(f"*To be written, {block.length}: {block.prompt}*")

    def close(self) -> None:
        """Check, in the last cell of a report, that it is complete: a claim declared, every part of the outline shown, every text written, every test with its runs, every claim that is not tested with its reason. The internal build prints what is missing.

        Raises:
            RuntimeError: Something is missing in the public build.
        """
        parts = [as_text(b.shows) for s in as_list(outline().sections) for b in as_list(s.blocks) if b.shows]
        missing = [f"the part {p!r} is not shown" for p in parts if p not in self.shown]
        missing += [f"the text {name!r} is not written: {texts()[name].prompt}" for name in self.unwritten]
        missing += [] if self.targets else ["the recipe declares no target"]
        missing += [
            f"{self.named(t)} waits for a run" for t in self.targets if any(x.get("missing") for _, x in self.tests(t))
        ]
        missing += [f"{self.named(t)} is not tested and gives no reason" for t in self.targets if not (t.tests or t.reason)]
        if missing and not is_internal():
            raise RuntimeError("the public report is not complete:\n- " + "\n- ".join(missing))
        if missing:
            print("**Not complete yet.**\n\n- " + "\n- ".join(missing))


def open_report(root, *, cleared: bool = False) -> ReplicationReport:
    """The report of the study at *root*, with the published figures beside ours where they may be shown (:func:`tvbo.report.document.figures.may_show_original`)."""
    from tvbo import SimulationStudy
    from tvbo.report.figures.comparisons import credit, published_originals
    from tvbo.report.figures.origins import figure_origins

    root = Path(root)
    recipe = recipe_path(root)
    study = SimulationStudy.from_file(str(recipe))
    if not may_show_original(cleared):
        return ReplicationReport(study)
    originals = published_originals(as_list(study.figures), root, figure_origins(recipe))
    return ReplicationReport(study, original=lambda f: (originals.get(f.name), credit(f, study)), cleared=cleared)
