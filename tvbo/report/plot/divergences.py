# Copyright © 2024 Charité Universitätsmedizin Berlin.
# SPDX-License-Identifier: EUPL-1.2

"""The wheel of a replication's divergences: a sector for each place in the setup, a ring for the two sides that differ, a mark for each divergence in the colour of what it changes.

[](`~tvbo.report.plot.divergences.wheel`) draws into given polar axes and [](`~tvbo.report.plot.divergences.key`) the meaning of the colours into others, so a figure places them as panels ([](`~tvbo.report.plot.replication.draw`)). Type sizes are those of the rcParams in force.
"""

from __future__ import annotations

import numpy as np

from tvbo.specify.datamodel import DivergenceBetween, DivergencePlace
from tvbo.specify.sources.quantities import as_text

SECTORS = {as_text(place): as_text(place).capitalize() for place in DivergencePlace}
RINGS = {as_text(sides): as_text(sides).replace("_", " ") for sides in DivergenceBetween}
EFFECTS = {"verdict": "a verdict", "number": "a number", "none": "nothing", "unknown": "not known"}
"""The values of ``where``, ``between`` and ``effect`` of a divergence, each with the words the wheel writes."""

_INNER, _RING, _GAP = 0.8, 0.55, 0.03
_WIDTH = 2 * np.pi / len(SECTORS)


def _colours() -> dict[str, str]:
    """The colour of each effect in the palette in use (:mod:`tvbo.report.plot.palette`)."""
    from tvbo.report.plot import palette

    return {
        "verdict": palette.highlight(),
        "number": palette.palette()[0],
        "none": palette.muted(),
        "unknown": palette.ink(),
    }


def _points(size) -> float:
    """The font size *size* of the rcParams in points."""
    from matplotlib.font_manager import FontProperties

    return FontProperties(size=size).get_size_in_points()


def _arc_text(ax, text: str, middle: float, radius: float, size: float, unit: float) -> None:
    """Write *text* along the circle of *radius*, centred on the angle *middle* and on the circle, upright in both halves; *size* is in points and *unit* the points of one radius unit."""
    from matplotlib.patches import PathPatch
    from matplotlib.path import Path
    from matplotlib.textpath import TextPath

    from tvbo.report.plot import palette

    path = TextPath((0, 0), text, size=size)
    box = path.get_extents()
    turn = -1 if np.cos(middle) < 0 else 1
    across = (path.vertices[:, 0] - (box.x0 + box.x1) / 2) / unit
    up = (path.vertices[:, 1] - 0.36 * size) / unit
    bent = Path(np.column_stack([middle + turn * across / radius, radius + turn * up]), path.codes)
    ax.add_patch(PathPatch(bent, color=palette.ink(), lw=0))


def _places(count: int, low: float, high: float, pitch: float) -> list[tuple[float, float]] | None:
    """The angle, from the start of the sector, and the radius of *count* marks *pitch* apart between the radii *low* and *high*, in a block about four times as wide as high where there is room, or None if they do not fit."""
    rows = int((high - low) / pitch)
    for used in range(min(rows, max(1, round((count / 4) ** 0.5))), rows + 1):
        radii = (low + high) / 2 + pitch * (np.arange(used) - (used - 1) / 2)
        room = ((_WIDTH - 2 * _GAP / radii) * radii / pitch).astype(int)
        if room.sum() >= count:
            break
    else:
        return None
    ends = np.round(np.cumsum(room) * count / room.sum()).astype(int)
    return [
        (_WIDTH / 2 + (i - (n - 1) / 2) * pitch / radius, radius)
        for radius, n in zip(radii, np.diff(ends, prepend=0), strict=True)
        for i in range(n)
    ]


def wheel(ax, divergences, numbers: bool = True) -> None:
    """Draw the wheel of *divergences* into the polar axes *ax*.

    The marks have one size, the largest at which the fullest cell holds its own, and stand in a cell by what they change.

    Args:
        ax: Polar axes at their final size, from which the sizes of the marks and the letters follow.
        divergences: The `divergences` of one study or of several.
        numbers: Write the number of its id on each mark. Ids are unique within one study only.

    Raises:
        ValueError: The axes are too small for the type of the labels, so that no mark has room.
    """
    from matplotlib import rcParams

    from tvbo.report.plot import palette

    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.set_axis_off()
    box = ax.get_window_extent()
    points = min(box.width, box.height) * 72 / ax.figure.dpi / 2
    names, rings = _points(rcParams["axes.labelsize"]), _points(rcParams["xtick.labelsize"])
    outer = _INNER + _RING * len(RINGS)
    unit = (points - 1.5 * names) / outer
    ax.set_ylim(0, points / unit)
    band = 1.3 * rings / unit
    colours, order = _colours(), list(EFFECTS)
    cells = {}
    for s, where in enumerate(SECTORS):
        _arc_text(ax, SECTORS[where], (s + 0.5) * _WIDTH, outer + 0.8 * names / unit, names, unit)
        for r, between in enumerate(RINGS):
            low, high = _INNER + _RING * r, _INNER + _RING * (r + 1) - _GAP
            turn = np.linspace(s * _WIDTH, (s + 1) * _WIDTH, 60)
            ax.fill_between(
                np.clip(turn, turn[0] + _GAP / 2 / low, turn[-1] - _GAP / 2 / low),
                low,
                high,
                color=palette.muted(),
                alpha=0.16,
                lw=0,
            )
            here = [d for d in divergences if as_text(d.where) == where and as_text(d.between) == between]
            cells[s, low, high if s else high - band] = sorted(here, key=lambda d: order.index(as_text(d.effect)))
    for r, name in enumerate(RINGS.values()):
        _arc_text(ax, name, _WIDTH / 2, _INNER + _RING * (r + 1) - _GAP - band / 2, rings, unit)
    pitch = min(1.4 * rings / unit, _RING - _GAP - band)
    if pitch <= 0:
        raise ValueError(
            f"a wheel {2 * points:.0f} points wide has no room for marks beside labels of {names:g} and {rings:g} points"
        )
    while any(_places(len(here), low, high, pitch) is None for (_, low, high), here in cells.items()):
        pitch *= 0.97
    size = 0.88 * pitch * unit
    for (s, low, high), here in cells.items():
        for d, (angle, radius) in zip(here, _places(len(here), low, high, pitch), strict=True):
            effect = as_text(d.effect)
            ax.plot(s * _WIDTH + angle, radius, "o", ms=size, color=colours[effect], mew=0)
            if numbers:
                ax.text(
                    s * _WIDTH + angle,
                    radius,
                    str(d.id).lstrip("D"),
                    ha="center",
                    va="center_baseline",
                    fontsize=0.6 * size,
                    color=palette.ink() if effect == "none" else palette.background(),
                )


def dot_legend(ax, handles, **options) -> None:
    """A legend of dots, *handles*, from the upper left corner of the axes *ax*, which hold nothing else, with further *options* of ``Axes.legend``."""
    ax.set_axis_off()
    settings = {"frameon": False, "borderpad": 0, "borderaxespad": 0, "handlelength": 0.8, "handletextpad": 0.4}
    ax.legend(handles=handles, loc="upper left", **settings, **options)


def key(ax) -> None:
    """Write what the colours of the wheel mean into the axes *ax*, as a legend that starts at their upper left corner."""
    from matplotlib import rcParams
    from matplotlib.lines import Line2D

    marks = [
        Line2D(
            [],
            [],
            ls="",
            marker="o",
            ms=0.8 * _points(rcParams["legend.fontsize"]),
            mew=0,
            color=colour,
            label=EFFECTS[effect],
        )
        for effect, colour in _colours().items()
    ]
    dot_legend(ax, marks, title="It changes", labelspacing=0.25, alignment="left")
