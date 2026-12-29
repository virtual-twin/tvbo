"""The figures of a report: their labels, titles and captions, and what of an original may be shown."""

import re
from collections.abc import Sequence
from pathlib import Path

from tvbo.specify.records import slot_of

_FIG_LABEL_RE = re.compile(r"(EDF|Fig)\.?[\s_-]*(S)?0*(\d+)", re.IGNORECASE)


_TARGET_FIG_RE = re.compile(r"^(EDF|S(?:upp\w*)?)?\.?\s*0*(\d+)", re.IGNORECASE)


def _canonical_figure(prefix: str | None, number) -> str:
    """One spelling for a figure reference, so a recipe name and a targets-table cell can be compared.

    Main text is bare (``"4"``), extended data keeps ``EDF``, supplementary collapses to ``S`` — which is what makes ``Supp. 3``, ``S3A`` and a figure named ``figS3_extremes`` the same figure.
    """
    kind = (prefix or "").upper()[:1]
    return f"{'EDF' if kind == 'E' else 'S' if kind == 'S' else ''}{int(number)}"


def is_internal() -> bool:
    """True in the INTERNAL build — the one allowed to open the paper's © figures.

    Quarto exposes the *input filename* as ``QUARTO_DOCUMENT_FILE``, which is why the public/internal split is two entry files rather than two formats in one file.
    """
    import os

    return os.environ.get("QUARTO_DOCUMENT_FILE", "").startswith("report_internal")


def may_show_original(cleared: bool = False) -> bool:
    """Whether this build is permitted to embed the paper's published figure.

    Two grounds, and only two. The **INTERNAL build** is local and git-ignored, so the original never leaves the machine. **Documented copyright clearance** from the publisher and the authors permits it anywhere, including the shareable PDF — that is a real case, not a hypothetical, and a study that has obtained clearance says so by passing ``cleared=True``.

    No study in this repository currently has clearance, so in practice the internal build is the only route. Default to ``False``: clearance is something a study proves it has, never something the code assumes.
    """
    return bool(cleared) or is_internal()


def figure_label(figure) -> tuple[str, int]:
    """The paper's own label for a figure, parsed from the name the recipe declares.

    Returns ``("Fig", 4)``, ``("EDF", 10)`` or ``("Supp", 3)``, and ``("New", 0)`` for a figure the paper has no counterpart for. Case and zero padding are ignored, so ``fig03_transfer`` and ``Pang2023_Fig3_x`` both read as figure 3, and an ``S`` between the marker and the number makes it supplementary. Sorting on it puts the main-text figures in order, the extended data and supplement after them and our own last, so a report never hardcodes a figure list.
    """
    match = _FIG_LABEL_RE.search(slot_of(figure, "name", "") or "")
    if not match:
        return ("New", 0)
    marker, supplementary, number = match.groups()
    kind = "EDF" if marker.upper() == "EDF" else "Supp" if supplementary else "Fig"
    return (kind, int(number))


def item_label(item: str) -> tuple[str, int]:
    """The kind and number of a display item as its publication labels it (``Fig. 3a``, ``Supplementary Fig. 4``, ``S1 Fig``, ``Extended Data Fig. 2``), in the terms of :func:`figure_label`; the kind is read from the words before the number, so ``Figure 2, figure supplement 1`` is main figure 2."""
    before, digits = re.match(r"(\D*)(\d*)", item).groups()
    kind = "EDF" if re.search(r"(?i)extended|EDF", before) else "Supp" if re.search(r"(?i)supp|\bS$", before) else "Fig"
    return kind, int(digits or 0)


def figure_title(figure) -> str:
    """A figure's heading: the paper's number, or its own name where it has none.

    A replication answers questions the paper left open, and those answers are figures with no published counterpart. Titling one with a number would present it as the paper's, so an unnumbered figure is headed by its declared ``label:``, or failing that by its own name — visibly ours, which is the whole point of the distinction.
    """
    kind, number = figure_label(figure)
    if kind == "EDF":
        return f"Extended Data Fig. {number}"
    if kind == "Supp":
        return f"Supplementary Fig. {number}"
    if kind == "Fig":
        return f"Figure {number}"
    declared = slot_of(figure, "label", "") or ""
    if declared:
        return str(declared)
    name = str(slot_of(figure, "name", "") or "figure").split("_", 1)[-1]
    return name.replace("_", " ").strip().capitalize()


def find_figure(name: str, *studies):
    """The declared figure of that name, across one or more loaded studies."""
    for study in studies:
        for figure in getattr(study, "figures", None) or []:
            if slot_of(figure, "name") == name:
                return figure
    return None


def figure_caption(figure, *studies) -> str:
    """A figure's caption as its spec composes it (:func:`~tvbo.report.figures.captions.compose_caption`), without the bold title the numbered float replaces.

    Accepts a figure or its name, with the studies to look it up in, since a study may span more than one spec. A number a caption annotation reads comes from the containers in the folder of the first study. Returns "" for an unknown name, so a caption is missing rather than a crash.
    """
    from tvbo.report.figures.captions import compose_caption

    if isinstance(figure, str):
        figure = find_figure(figure, *studies)
    if figure is None:
        return ""
    source = slot_of(studies[0], "_source_file") if studies else None
    return compose_caption(figure, Path(source).parent if source else None, titled=False)


_FIGURE_ORDER = {"Fig": 0, "EDF": 1, "Supp": 2, "New": 3}


def figures_ordered(figures) -> list:
    """The study's figures in reading order: numbered ones first, then extended data and supplement, then those carrying no number."""
    return sorted(figures, key=lambda f: (_FIGURE_ORDER[figure_label(f)[0]], figure_label(f)[1], slot_of(f, "name", "")))


figures_in_paper_order = figures_ordered
"""Alias: the same ordering, under the name a replication report reads better with, where the numbers are the paper's own."""


def figure_targets(figure, rows: Sequence[dict], column: str = "Fig(s)") -> list[dict]:
    """The declared targets a figure carries, joined on the targets table's own figure column.

    Lets a per-figure status callout be *derived* from the scorecard rather than asserted beside it, so the two cannot disagree.
    """
    kind, number = figure_label(figure)
    if kind == "New":
        return []  # a figure the paper never printed carries none of its targets
    want = _canonical_figure(kind if kind in ("EDF", "Supp") else None, number)
    hits = []
    for row in rows:
        tokens = (_TARGET_FIG_RE.match(t.strip()) for t in re.split(r"[,;]", row.get(column, "")))
        if any(m and _canonical_figure(*m.groups()) == want for m in tokens):
            hits.append(row)
    return hits


def composite_path(ours, stage=None) -> Path:
    """Where the composite of our figure *ours* and its published original stands: under *stage*, else in the layout's restricted figure directory of the study that holds *ours*."""
    from tvbo.specify.sources.study_layout import study_path, study_root

    directory = study_path("figures_restricted", root=study_root(ours)) if stage is None else Path(stage)
    return directory / f"{Path(ours).stem}_ab.png"


def report_figure(
    ours,
    theirs=None,
    stage=None,
    credit: str = "the authors",
    label: str = "",
    missing: str = "",
    width: float = 6.7,
    dpi: int = 300,
    cleared: bool = False,
) -> Path | None:
    """The image a report embeds for one figure.

    This is the A/B helper every replication report used to carry its own copy of. Pass ``theirs=None`` — what the PUBLIC build does — and the copyrighted original is never opened, let alone embedded, and our figure is embedded where the run rendered it. Pass it in the INTERNAL build and the two are composed left-right at a common height, into ``stage``.

    Only the composite is staged, and that is the whole point of the directory: it is the one artifact that embeds someone else's figure, so it lives apart from the study's own and is never published. Our figure needs no copy — the layout already renders it inside the report's own project directory.

    Args:
        ours: Our rendered figure. A missing file returns None rather than a blank slot.
        theirs: The published original — one path, or several stacked vertically when the paper splits one quantity across scans. None embeds ours alone.
        stage: Where to compose the A/B. Defaults to the layout's own place for it, which sits under the original-study directory whose figure it embeds, so a composite is covered by the rule that keeps the original out of the repository.
        credit: Attribution over the original, e.g. ``"Pang et al. 2023 (c)"``.
        label: Qualifier after "TVBO replication", e.g. the parcellation or backend.
        missing: Drawn in the original's pane when it cannot be found, so the A/B still shows which side is absent instead of silently rendering as a single panel.
        width: Composite width in inches — the report's text-block width.
        dpi: Raster resolution of the composite.
        cleared: True only when the study holds documented copyright clearance for the published figure. Without it, composing an original outside the INTERNAL build raises rather than shipping it.

    Returns:
        The staged path to embed, or None when our figure has not been rendered.
    """
    ours = Path(ours)
    if theirs is not None and not may_show_original(cleared):
        raise RuntimeError(
            "refusing to compose a published original into the PUBLIC build. `report.pdf` is "
            "the shareable artifact, so embedding the paper's figure needs one of two grounds: "
            "the INTERNAL build (resolve the reference image behind `if is_internal()`), or "
            "documented copyright clearance from the publisher and authors (`cleared=True`). "
            "See the A/B section of the writing-reports skill."
        )
    if not ours.is_file():
        return None
    if theirs is None:
        return ours
    from tvbo.report.checks.figures import Pane, side_by_side

    return side_by_side(
        [
            Pane(theirs, f"Original — {credit}", missing or "original not available"),
            Pane(ours, f"TVBO replication{f' ({label})' if label else ''}"),
        ],
        composite_path(ours, stage),
        width=width,
        dpi=dpi,
    )


def embed_path(path) -> str:
    """``path`` as a markdown image target, relative to where the render is running.

    LaTeX resolves an image reference against its own working directory and prefixes a bare path with ``./``, so an absolute path arrives as ``./Users/…`` and the build fails on an image that is plainly there. Relative is the only form that works, and the render's own directory is what it can be relative to — which is why this is a separate step from :func:`report_figure`, whose answer has to be a real path a caller can open.
    """
    import os

    return Path(os.path.relpath(Path(path))).as_posix()


def show_report_figure(ours, theirs=None, **kwargs) -> None:
    """`report_figure`, displayed in the current cell.

    For reports that emit figures from a plain python cell. Prefer embedding the path `report_figure` returns as markdown — that gets a figure number, a caption and a cross-reference target; this exists so a report with many inline call sites can share the one implementation without restructuring every cell.
    """
    from IPython.display import Image, display

    staged = report_figure(ours, theirs, **kwargs)
    if staged is None:
        print(f"{Path(ours).name} is not rendered")
        return
    display(Image(str(staged)))
