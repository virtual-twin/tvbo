# Copyright © 2024 Charité Universitätsmedizin Berlin.
# SPDX-License-Identifier: EUPL-1.2

"""How a replication turned out, in one figure: the verdict on every claim, the numbers of the original beside ours, and the wheel of divergences.

[](`~tvbo.report.plot.replication.claims`) and [](`~tvbo.report.plot.replication.values`) draw into given axes, as [](`~tvbo.report.plot.divergences.wheel`) does; [](`~tvbo.report.plot.replication.draw`) places the panels a study has something for and writes them as one image. All of them read a [](`~tvbo.report.document.replication.ReplicationReport`).
"""

from __future__ import annotations

from pathlib import Path
from textwrap import fill

import numpy as np

from tvbo.run.analysis.replication import _rel_deviation
from tvbo.run.analysis.targets import INCONCLUSIVE, NOT_REPLICATED, NOT_TESTED, REPLICATED

_TYPE, _NUMBER = 8, 7
_MAIN, _DETAIL = 18, 15
_STEP, _GAP, _ROW, _NAME, _SPACE = 18, 4, 21, 10, 8
"""Points: the letters of the figure and those on a mark, the marks of a main claim and of one that elaborates it, the distances from claim to claim, before a main claim and from line to line, the height of a line of a theme's name, and the space below a theme."""


def _look(state: str) -> dict:
    """The fill and the edge of a mark that stands for what holds, what fails, what is undecided or what was not tested."""
    from tvbo.report.plot import palette

    hues, ink = palette.palette(), palette.ink()
    return {
        "holds": {"mfc": hues[2], "mec": hues[2]},
        "fails": {"mfc": hues[1], "mec": hues[1]},
        "undecided": {"mfc": palette.background(), "mec": ink},
        "untested": {"mfc": palette.muted(), "mec": palette.muted()},
    }[state]


INSIDE = {True: "holds", False: "fails"}
"""The look of a number of the original that lies in the range expected of it, and of one outside it."""

VERDICTS = {REPLICATED: "holds", NOT_REPLICATED: "fails", INCONCLUSIVE: "undecided", NOT_TESTED: "untested"}


def _lines(group, width: float) -> list[list[tuple]]:
    """The claims of one theme, *group*, in lines that fit into *width* points: ``[(target, whether it elaborates another), …]`` each."""
    lines, used = [[]], 0
    for target, detail in ((t, t is not claim) for claim, details in group for t in (claim, *details)):
        step = _STEP if detail or not lines[-1] else _STEP + _GAP
        if lines[-1] and used + step > width:
            lines.append([])
            step, used = _STEP, 0
        lines[-1].append((target, detail))
        used += step
    return lines


def _blocks(themes, width: float) -> tuple[list[tuple[str, float, list]], float]:
    """The *themes* one below the other in *width* points, as ``(name, top, lines)``, and the height they take."""
    blocks, y = [], 0
    for theme, group in themes:
        name, lines = fill(theme, int(width / (0.5 * _TYPE))), _lines(group, width)
        blocks.append((name, y, lines))
        y += (name.count("\n") + 1) * _NAME * bool(name) + len(lines) * _ROW + _SPACE
    return blocks, y - _SPACE


def claims(ax, report) -> None:
    """Draw every claim of *report* into *ax*, under the name of its theme: its verdict as the colour of a mark that carries its number.

    A claim of the title or the abstract has a bold number. A claim that elaborates another follows it, smaller and joined to it by a line. *ax* is taken to be at its final size, whose points are its coordinates.
    """
    from tvbo.report.plot import palette

    box = ax.get_window_extent()
    width, height = (side * 72 / ax.figure.dpi for side in (box.width, box.height))
    ax.set(xlim=(0, width), ylim=(height, 0))
    ax.set_axis_off()
    for theme, top, lines in _blocks(report.themes, width)[0]:
        ax.text(0, top, theme, va="top", fontsize=_TYPE, linespacing=1.15)
        top += (theme.count("\n") + 1) * _NAME * bool(theme)
        for row, line in enumerate(lines):
            x, y = _STEP / 2, top + (row + 0.5) * _ROW
            for n, (target, detail) in enumerate(line):
                if n:
                    x += _STEP if detail else _STEP + _GAP
                    if detail:
                        ax.plot([x - _STEP, x], [y, y], color=palette.muted(), lw=1, zorder=1)
                state = VERDICTS[report.verdict(target)]
                ax.plot(x, y, "o", ms=_DETAIL if detail else _MAIN, mew=0.8, **_look(state))
                ax.text(
                    x,
                    y,
                    str(target.id).lstrip("T"),
                    ha="center",
                    va="center_baseline",
                    fontsize=_NUMBER,
                    fontweight="bold" if target.claim.central else "normal",
                    color=palette.background() if state in ("holds", "fails") else palette.ink(),
                )


def claims_key(ax, report) -> None:
    """Write what the colours of :func:`claims` mean into *ax*, for the verdicts that occur in *report*."""
    from matplotlib.lines import Line2D

    ax.set_axis_off()
    verdicts = {report.verdict(t) for t in report.targets}
    ax.legend(
        handles=[
            Line2D([], [], ls="", marker="o", label=verdict, ms=6, mew=0.8, **_look(state))
            for verdict, state in VERDICTS.items()
            if verdict in verdicts
        ],
        ncols=2,
        loc="upper left",
        frameon=False,
        borderpad=0,
        borderaxespad=0,
        handlelength=0.8,
        handletextpad=0.4,
        labelspacing=0.25,
        columnspacing=1.0,
    )


def ranged(report) -> list[tuple]:
    """The claims of *report* with the numbers of the original whose expected range is known, ``[(target, rows of its printed values), …]``."""
    rows = [
        (t, [p for p in report.printed.get(str(t.id), []) if p["published"] and p["inside"] is not None])
        for t in report.targets
    ]
    return [(t, printed) for t, printed in rows if printed]


_FARTHEST = 100
"""The distance from the original, in per cent of it, up to which a number is drawn at its place."""


def values(ax, report) -> None:
    """Draw how far our numbers lie from those of the original into *ax*, in per cent of the original, a row per claim, with the range they are expected in and in the colour of whether the original lies in it (:func:`ranged`). A number more than :data:`_FARTHEST` away, as beside an original near zero, stands as an arrow at the edge with its distance, so that it does not press the others together."""
    from tvbo.report.plot import palette

    rows = ranged(report)
    ax.axvline(0, color=palette.muted(), lw=1, zorder=0)
    for y, (_, printed) in enumerate(rows):
        for n, p in enumerate(printed):
            at = y + (n - (len(printed) - 1) / 2) * 0.7 / max(len(printed), 4)
            ours, low, high = (100 * _rel_deviation(p["published"], p[side]) for side in ("reproduced", "low", "high"))
            look = _look(INSIDE[p["inside"]])
            if abs(ours) > _FARTHEST:
                side, marker, align = (1, ">", "right") if ours > 0 else (-1, "<", "left")
                ax.plot(side * _FARTHEST, at, marker, ms=4, mew=0.7, clip_on=False, **look)
                ax.annotate(
                    f"{ours:.0f}", (side * _FARTHEST, at), (-5 * side, 0), textcoords="offset points", ha=align, va="center"
                )
                continue
            ax.plot(np.clip([low, high], -_FARTHEST, _FARTHEST), [at, at], color=look["mec"], lw=1)
            ax.plot(ours, at, "o", ms=3.6, mew=0.7, clip_on=False, **look)
    ax.set_ylim(len(rows) - 0.4, -0.6)
    ax.set_yticks(range(len(rows)), [str(t.id) for t, _ in rows])
    ax.set_xlabel("Ours against the\noriginal (%)")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_linewidth(0.8)
    ax.tick_params(axis="x", width=0.8, length=3)
    ax.tick_params(axis="y", length=0)


def panels(report) -> list[str]:
    """The panels of the figure *report* has something for, in their order: ``claims``, ``values``, ``divergences``."""
    return ["claims", *(["values"] if ranged(report) else []), *(["divergences"] if report.divergences else [])]


def draw(report, path) -> Path:
    """Draw the figure of *report* to *path*, as wide as the text of a report, and return it."""
    from matplotlib import rc_context, rcParams
    from matplotlib.figure import Figure

    from tvbo.report.plot import palette
    from tvbo.report.plot.divergences import key, wheel
    from tvbo.report.plot.utils import use_tvbo_style

    width, wheel_side, shown = 6.3, 3.15, panels(report)
    across = 2.75 if "values" not in shown else 1.75
    top, foot = _blocks(report.themes, across * 72)[1] / 72, 0.4
    height = max(top + foot + 0.15, wheel_side + 0.15)
    sizes = ("font.size", "axes.labelsize", "xtick.labelsize", "ytick.labelsize", "legend.fontsize", "legend.title_fontsize")
    with rc_context():
        use_tvbo_style()
        rcParams.update({**dict.fromkeys(sizes, _TYPE), "savefig.bbox": "standard"})
        figure = Figure(figsize=(width, height), facecolor=palette.background())

        def axes(left, bottom, across, up, **options):
            return figure.add_axes((left / width, bottom / height, across / width, up / height), **options)

        lefts = {"claims": 0.0, "values": 1.95, "divergences": width - wheel_side}
        claims(axes(0.2, height - 0.02 - top, across, top), report)
        claims_key(axes(0.2, height - 0.12 - top - foot, across, foot), report)
        if "values" in shown:
            values(axes(lefts["values"] + 0.38, 0.5, 0.8, height - 0.6), report)
        if "divergences" in shown:
            wheel(
                axes(lefts["divergences"], height - wheel_side, wheel_side, wheel_side, projection="polar"), report.divergences
            )
            key(axes(width - 0.7, 0.0, 0.7, 0.68))
        for letter, panel in zip("abc", shown, strict=False):
            figure.text(lefts[panel] / width, 1, letter, fontsize=_TYPE + 1, fontweight="bold", va="top")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(path, dpi=300)
    return path
