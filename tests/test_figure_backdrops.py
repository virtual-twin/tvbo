"""A figure's ``backdrops`` are tinted rectangles printed on the page behind its panels, as Koller2024 Fig. 3a sets each stage of its schematic on a grey that fades into the page to its right.

Self-contained: one empty panel, rendered under Agg.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from matplotlib.colors import to_rgb, to_rgba  # noqa: E402
from matplotlib.image import BboxImage  # noqa: E402
from PIL import Image  # noqa: E402

import tvbo.specify.datamodel.pydantic as P  # noqa: E402
from tvbo.report.figures.script import render, render_code
from tvbo.report.figures.theme import resolve_color  # noqa: E402

TINT = "#808080"
BOUNDS = [0.5, 0.1, 0.9, 0.4]
"""Clear of the one panel, which stands in the left half."""


@pytest.fixture(autouse=True)
def _close_figures():
    """Each render leaves its figure open for the assertions; close them all after the test."""
    yield
    plt.close("all")


def _figure(trim=False, **backdrop):
    """The page printed whole unless *trim*, so a pixel of the file stands at the figure fraction it is read at."""
    panel = P.Panel(panel_key="a", kind="legend", legend={"labels": ["one"]})
    return P.Figure(
        name="b",
        layout="a.",
        width=80.0,
        height=40.0,
        trim_margins=trim,
        panel_numbers=False,
        panels={"a": panel},
        backdrops=[P.Backdrop(**{"bounds": BOUNDS, **backdrop})],
    )


def _render(tmp_path, figure):
    """The rendered figure and the pixels it saved, the bottom row first."""
    fig = render(figure, str(tmp_path), str(tmp_path / "b.png"))
    with Image.open(tmp_path / "b.png") as saved:
        return fig, np.asarray(saved.convert("RGB"), dtype=float)[::-1] / 255.0


def _at(pixels, x, y):
    """The colour saved at figure fractions (*x*, *y*)."""
    rows, cols = pixels.shape[:2]
    return pixels[int(y * (rows - 1)), int(x * (cols - 1))]


def test_a_backdrop_stands_at_its_bounds_behind_every_panel(tmp_path):
    fig, _ = _render(tmp_path, _figure(color=TINT))
    (backdrop,) = [a for a in fig.artists if isinstance(a, BboxImage)]
    extent = backdrop.get_window_extent(fig.canvas.get_renderer()).transformed(fig.transFigure.inverted())
    assert [extent.x0, extent.y0, extent.x1, extent.y1] == pytest.approx(BOUNDS)
    assert backdrop.get_zorder() < min(ax.get_zorder() for ax in fig.axes)


def test_a_backdrop_moves_no_panel(tmp_path):
    """The layout places the axes alone, so each panel stands where it does on the same page without the backdrop."""
    figure = _figure(color=TINT)
    shaded = _render(tmp_path, figure)[0].axes[0].get_position().bounds
    bare = _render(tmp_path, figure.model_copy(update={"backdrops": None}))[0].axes[0].get_position().bounds
    assert shaded == pytest.approx(bare)


def test_a_backdrop_fading_right_runs_from_its_tint_to_the_page(tmp_path):
    fig, pixels = _render(tmp_path, _figure(color=TINT, fade="right"))
    assert _at(pixels, 0.505, 0.25) == pytest.approx(to_rgb(TINT), abs=0.03)
    assert _at(pixels, 0.895, 0.25) == pytest.approx(to_rgb(fig.get_facecolor()), abs=0.03)
    assert _at(pixels, 0.7, 0.25)[0] == pytest.approx((to_rgb(TINT)[0] + to_rgb(fig.get_facecolor())[0]) / 2, abs=0.04)


def test_a_fade_ends_transparent_so_any_page_shows_through(tmp_path):
    """The tint fades out rather than into one page colour, so a transparent page stays transparent at the faded edge."""
    fig, _ = _render(tmp_path, _figure(color=TINT, fade="right"))
    (backdrop,) = [a for a in fig.artists if isinstance(a, BboxImage)]
    assert backdrop.cmap(0.0) == pytest.approx(to_rgba(TINT))
    assert backdrop.cmap(1.0)[3] == 0.0


def test_a_backdrop_fading_up_runs_from_its_tint_at_the_bottom(tmp_path):
    fig, pixels = _render(tmp_path, _figure(color=TINT, fade="top"))
    assert _at(pixels, 0.7, 0.11) == pytest.approx(to_rgb(TINT), abs=0.03)
    assert _at(pixels, 0.7, 0.39) == pytest.approx(to_rgb(fig.get_facecolor()), abs=0.03)


def test_a_backdrop_without_a_fade_is_flat(tmp_path):
    _, pixels = _render(tmp_path, _figure(color=TINT))
    assert _at(pixels, 0.505, 0.25) == pytest.approx(_at(pixels, 0.895, 0.25), abs=0.01)


def test_a_backdrop_without_a_colour_takes_the_palette_surface(tmp_path):
    _, pixels = _render(tmp_path, _figure())
    assert _at(pixels, 0.7, 0.25) == pytest.approx(to_rgb(resolve_color("surface")), abs=0.02)


def test_a_trimmed_save_keeps_the_whole_backdrop(tmp_path):
    """The page is trimmed to what it prints, and the backdrop is printed whole, inside the trimmed margin."""

    def tinted(pixels):
        tint = np.abs(pixels - to_rgb(TINT)).max(axis=2) < 0.03
        return tint.shape, np.flatnonzero(tint.any(axis=1)), np.flatnonzero(tint.any(axis=0))

    (page, page_rows, page_columns), (shape, rows, columns) = (
        tinted(_render(tmp_path, _figure(trim=trim, color=TINT))[1]) for trim in (False, True)
    )
    assert shape[1] < page[1]
    assert (rows.size, columns.size) == (page_rows.size, page_columns.size)
    assert 0 < columns[0] and columns[-1] < shape[1] - 1 and 0 < rows[0] and rows[-1] < shape[0] - 1


@pytest.mark.parametrize(
    "bounds",
    [[0.5, 0.1, 0.9], [0.9, 0.1, 0.5, 0.4], [0.5, 0.4, 0.9, 0.1], [0.5, 0.1, float("inf"), 0.4], [0.5, -0.5, 1.5, 0.4]],
    ids=["three", "x-reversed", "y-reversed", "infinite", "off-the-page"],
)
def test_bounds_that_are_no_rectangle_on_the_page_are_refused(tmp_path, bounds):
    with pytest.raises(ValueError, match="backdrop 0: `bounds`"):
        render_code(_figure(bounds=bounds), str(tmp_path), "b.png")


def test_a_colour_matplotlib_does_not_read_is_refused(tmp_path):
    with pytest.raises(ValueError, match="backdrop 0: `color` 'not-a-colour'"):
        render_code(_figure(color="not-a-colour"), str(tmp_path), "b.png")
