# Copyright © 2024 Charité Universitätsmedizin Berlin.
# SPDX-License-Identifier: EUPL-1.2

"""How a replication turned out, in one figure: the verdict and the tests of every claim, the numbers of the original beside ours, and the wheel of divergences.

[](`~tvbo.plot.replication.claims`) and [](`~tvbo.plot.replication.values`) draw into given axes, as [](`~tvbo.plot.divergences.wheel`) does; [](`~tvbo.plot.replication.draw`) places the panels a study has something for and writes them as one image. All of them read a [](`~tvbo.utils.replication_report.ReplicationReport`).
"""

from __future__ import annotations

from pathlib import Path
from textwrap import fill

import numpy as np

from tvbo.analysis.replication import _rel_deviation
from tvbo.analysis.targets import (
    FAILS,
    INCONCLUSIVE,
    NOT_REPLICATED,
    NOT_TESTED,
    PASSES,
    REPLICATED,
    TEST_TYPES,
    asked_for,
)
from tvbo.utils import as_list

SHAPES = dict(zip(TEST_TYPES, "^sD*", strict=True))
"""The marker of each type of test."""

_TYPE = 8
_MAIN, _DETAIL, _TEST = 21, 18, 4.6
_STEP, _GAP, _ROW, _THEME = 24, 8, 44, 90
"""Points: the letters, the marks of a main claim, of one that elaborates it and of a test, the distances from claim to claim, before a main claim and from line to line, and the least room for the name of a theme."""


def _look(state: str) -> dict:
    """The fill and the edge of a mark that stands for what holds, what fails, what is undecided or what was not tested."""
    from tvbo.plot import palette

    hues, ink = palette.palette(), palette.ink()
    return {
        "holds": {"mfc": hues[2], "mec": hues[2]},
        "fails": {"mfc": hues[1], "mec": hues[1]},
        "undecided": {"mfc": palette.background(), "mec": ink},
        "untested": {"mfc": palette.muted(), "mec": palette.muted()},
    }[state]


INSIDE = {True: ("in our range", "holds"), False: ("outside", "fails"), None: ("no range", "undecided")}
"""What the key calls a number of the original that lies in the range expected of it, outside it, or has none, and the look of its mark."""

VERDICTS = {REPLICATED: "holds", NOT_REPLICATED: "fails", INCONCLUSIVE: "undecided", NOT_TESTED: "untested"}


def _handle(label: str, marker: str = "o", **look):
    from matplotlib.lines import Line2D

    return Line2D([], [], ls="", marker=marker, label=label, ms=6, mew=0.8, **look)


def _lines(themes, width: float) -> list[tuple[str, list[tuple]]]:
    """The claims of *themes* in lines that fit into *width* points beside the names of the themes: ``(theme, [(target, whether it elaborates another), …])``, with an empty theme where a line continues the one above."""
    room = width - (_THEME if any(theme for theme, _ in themes) else 0)
    lines = []
    for theme, group in themes:
        line, used = [], 0
        for target, detail in ((t, t is not claim) for claim, details in group for t in (claim, *details)):
            step = _STEP if detail else _STEP + _GAP
            if line and used + step > room:
                lines.append((theme, line))
                theme, line, used = "", [], 0
            line.append((target, detail))
            used += step
        lines.append((theme, line))
    return lines


def claims(ax, report) -> None:
    """Draw every claim of *report* into *ax*, a row per theme, or several where they do not fit into one: its verdict as the colour of a mark that carries its number, and below it a small mark for each of its tests, in the shape of the test's type and the colour of its outcome.

    A claim of the title or the abstract has a bold number. A claim that elaborates another follows it, smaller and joined to it by a line. *ax* is taken to be at its final size, whose points are its coordinates.
    """
    from tvbo.plot import palette

    box = ax.get_window_extent()
    width, height = (side * 72 / ax.figure.dpi for side in (box.width, box.height))
    ax.set(xlim=(0, width), ylim=(height, 0))
    ax.set_axis_off()
    lines = _lines(report.themes, width)
    room = width - max(sum(_STEP if detail else _STEP + _GAP for _, detail in line) for _, line in lines)
    left = min(room, 2 * _THEME if any(theme for theme, _ in lines) else 0)
    for row, (theme, line) in enumerate(lines):
        x, y = left, row * _ROW + _MAIN / 2 + 1
        if theme:
            ax.text(0, y + 5, fill(theme, int(left / (0.5 * _TYPE))), va="center", fontsize=_TYPE, linespacing=1.15)
        for n, (target, detail) in enumerate(line):
            if detail and n:
                ax.plot([x - _STEP / 2, x + _STEP / 2], [y, y], color=palette.muted(), lw=1, zorder=1)
            elif not detail:
                x += _GAP
            state = VERDICTS[report.verdict(target)]
            ax.plot(x + _STEP / 2, y, "o", ms=_DETAIL if detail else _MAIN, mew=0.8, **_look(state))
            ax.text(
                x + _STEP / 2,
                y,
                str(target.id).lstrip("T"),
                ha="center",
                va="center_baseline",
                fontsize=_TYPE,
                fontweight="bold" if target.claim.central else "normal",
                color=palette.background() if state in ("holds", "fails") else palette.ink(),
            )
            scored = report.scores[str(target.id)]["tests"]
            for i, (test, result) in enumerate(zip(as_list(target.tests), scored, strict=False)):
                look = _look({PASSES: "holds", FAILS: "fails"}.get(result["outcome"], "undecided"))
                at = x + _STEP / 2 + (i - (len(scored) - 1) / 2) * _TEST * 1.05
                ax.plot(at, y + _MAIN / 2 + 5, SHAPES[asked_for(test)], ms=_TEST - 1, mew=0.6, **look)
            x += _STEP


def claims_key(ax, report) -> None:
    """Write what the colours and the shapes of :func:`claims` mean into *ax*, for the verdicts and the types that occur in *report*."""
    from tvbo.plot import palette

    ax.set_axis_off()
    verdicts = {report.verdict(t) for t in report.targets}
    types = {asked_for(test) for t in report.targets for test in as_list(t.tests)}
    marks = [_handle(verdict, **_look(state)) for verdict, state in VERDICTS.items() if verdict in verdicts]
    shapes = [
        _handle(f"test of a {name}", marker, mfc=palette.base(), mec=palette.base())
        for name, marker in SHAPES.items()
        if name in types
    ]
    ax.legend(
        handles=marks + shapes,
        ncols=len(marks + shapes),
        loc="center",
        frameon=False,
        fontsize=_TYPE,
        handletextpad=0.1,
        columnspacing=1.0,
    )


def values(ax, report) -> None:
    """Draw how far our numbers lie from those of the original into *ax*, in per cent of the original, a row per claim: with the range they are expected in where it is known, in the colour of whether the original lies in it."""
    from tvbo.plot import palette

    rows = [(t, [p for p in report.printed.get(str(t.id), []) if p["published"]]) for t in report.targets]
    rows = [(t, printed) for t, printed in rows if printed]
    ax.axvline(0, color=palette.muted(), lw=1, zorder=0)
    for y, (_, printed) in enumerate(rows):
        for n, p in enumerate(printed):
            at = y + (n - (len(printed) - 1) / 2) * 0.7 / max(len(printed), 4)
            ours, low, high = (100 * _rel_deviation(p["published"], p[side]) for side in ("reproduced", "low", "high"))
            look = _look(INSIDE[p["inside"]][1])
            if np.isfinite(low) and low != high:
                ax.plot([low, high], [at, at], color=look["mec"], lw=1)
            ax.plot(ours, at, "o", ms=3.6, mew=0.7, clip_on=False, **look)
    ax.set_ylim(len(rows) - 0.4, -0.6)
    ax.set_yticks(range(len(rows)), [str(t.id) for t, _ in rows])
    ax.set_xlabel("Ours relative to the original (%)")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_linewidth(0.8)
    ax.tick_params(axis="x", width=0.8, length=3)
    ax.tick_params(axis="y", length=0)
    found = {p["inside"] for _, printed in rows for p in printed}
    ax.legend(
        handles=[_handle(name, **_look(state)) for inside, (name, state) in INSIDE.items() if inside in found],
        loc="lower left",
        bbox_to_anchor=(-0.12, 1.0),
        ncols=3,
        frameon=False,
        borderaxespad=0.2,
        handletextpad=0.1,
        columnspacing=0.8,
    )


def panels(report) -> list[str]:
    """The panels of the figure *report* has something for, in their order: ``claims``, ``values``, ``divergences``."""
    printed = any(p["published"] for rows in report.printed.values() for p in rows)
    return ["claims", *(["values"] if printed else []), *(["divergences"] if report.divergences else [])]


def draw(report, path) -> Path:
    """Draw the figure of *report* to *path*, as wide as the text of a report, and return it."""
    from matplotlib import rc_context, rcParams
    from matplotlib.figure import Figure

    from tvbo.plot import palette
    from tvbo.plot.divergences import key, wheel
    from tvbo.plot.utils import use_tvbo_style

    width, shown = 6.3, panels(report)
    top = (len(_lines(report.themes, (width - 0.25) * 72)) * _ROW - 4) / 72
    below = 3.5 if len(shown) > 1 else 0
    height = 0.05 + top + 0.3 + below
    sizes = ("font.size", "axes.labelsize", "xtick.labelsize", "ytick.labelsize", "legend.fontsize", "legend.title_fontsize")
    with rc_context():
        use_tvbo_style()
        rcParams.update({**dict.fromkeys(sizes, _TYPE), "savefig.bbox": "standard"})
        figure = Figure(figsize=(width, height), facecolor=palette.background())

        def axes(left, bottom, across, up, **options):
            return figure.add_axes((left / width, bottom / height, across / width, up / height), **options)

        letters = [(0, height)]
        claims(axes(0.2, below + 0.3, width - 0.25, top), report)
        claims_key(axes(0.2, below + 0.02, width - 0.25, 0.25), report)
        left = 0.0
        if "values" in shown:
            values(axes(0.5, 0.42, 2.35, below - 0.95), report)
            letters.append((0, below - 0.12))
            left = 3.0
        if "divergences" in shown:
            wheel(axes(left, 0.15, 3.15, 3.15, projection="polar"), report.divergences)
            key(axes(left + 2.55, 0.0, 0.75, 0.73))
            letters.append((left, below - 0.12))
        for letter, (x, y) in zip("abc", letters, strict=False):
            figure.text(x / width, y / height, letter, fontsize=_TYPE + 1, fontweight="bold", va="top")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(path, dpi=300)
    return path
