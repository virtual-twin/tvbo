# Copyright © 2024 Charité Universitätsmedizin Berlin.
# SPDX-License-Identifier: EUPL-1.2

"""The wheel of divergences draws one mark per divergence, inside its cell and clear of the others, in one study as in many."""

from types import SimpleNamespace

import numpy as np
import pytest
from matplotlib import rc_context
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import to_hex
from matplotlib.figure import Figure

from tvbo.report.plot import divergences as wheel_of


def _divergences(count: int, where: str, between: str, effect: str) -> list:
    return [SimpleNamespace(id=f"D{i + 1}", where=where, between=between, effect=effect) for i in range(count)]


def _drawn(divergences, side: float, type_size: float = 6, **options):
    """The polar axes of a wheel of *divergences*, *side* inches wide, its labels in *type_size* points."""
    figure = Figure(figsize=(side, side))
    FigureCanvasAgg(figure)
    ax = figure.add_axes((0, 0, 1, 1), projection="polar")
    with rc_context({"axes.labelsize": type_size, "xtick.labelsize": type_size}):
        wheel_of.wheel(ax, divergences, **options)
    return ax


@pytest.mark.parametrize("count", [1, 7, 60, 160])
def test_the_marks_of_a_full_cell_stay_in_it_and_do_not_overlap(count):
    ax = _drawn(_divergences(count, "analysis", "paper_unclear", "number"), 2.0, numbers=False)
    angle, radius = np.array([line.get_xydata()[0] for line in ax.lines]).T
    assert len(angle) == count and not ax.texts
    sector = list(wheel_of.SECTORS).index("analysis")
    assert ((angle > sector * wheel_of._WIDTH) & (angle < (sector + 1) * wheel_of._WIDTH)).all()
    assert ((radius > wheel_of._INNER + wheel_of._RING) & (radius < wheel_of._INNER + 2 * wheel_of._RING)).all()
    at = ax.transData.transform(np.column_stack([angle, radius]))
    apart = np.linalg.norm(at[:, None] - at[None], axis=-1)[np.triu_indices(count, 1)]
    assert (apart > ax.lines[0].get_markersize() * ax.figure.dpi / 72).all()


def test_a_mark_has_the_colour_of_its_effect_and_the_number_of_its_id():
    entries = [d for effect in wheel_of.EFFECTS for d in _divergences(1, "data", "paper_and_code", effect)]
    ax = _drawn(entries, 4.0)
    assert [to_hex(line.get_color()) for line in ax.lines] == [to_hex(c) for c in wheel_of._colours().values()]
    assert [text.get_text() for text in ax.texts] == ["1"] * len(entries)


def test_a_wheel_too_small_for_its_labels_is_refused():
    with pytest.raises(ValueError, match="no room for marks"):
        _drawn(_divergences(1, "data", "paper_and_code", "number"), 2.0, type_size=12)
