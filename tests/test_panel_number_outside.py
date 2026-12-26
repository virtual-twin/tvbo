"""A panel letter declared ``outside upper left`` stands where most journals print it: outside the axes at the panel's top-left, its left edge on the y axis's label and its baseline on the panel's title line.

An inside letter sits on the axes' corner, where a long y label or the top tick label of a small panel reaches it; the outside letter is the axes' left title, so the layout keeps room for it and nothing the panel prints can overlap it.
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import pytest  # noqa: E402

import tvbo.specify.datamodel.pydantic as P  # noqa: E402
from tvbo.report.figures import bsplot  # noqa: E402

OUTSIDE = {"option": "numbers", "fontsize": 12, "fontweight": "bold", "outside": True}


def _figure(**slots):
    return P.Figure(
        name="fig",
        layout="a",
        panels={
            "a": P.Panel(
                panel_key="a",
                kind="cartesian",
                layers=[P.Layer(used=P.DataRef(iri="tvbo:exp/None/exp-999", output="y"), encoding=P.Encoding(x="x", y="y"))],
            )
        },
        **slots,
    )


@pytest.fixture(scope="module")
def helpers():
    namespace: dict = {}
    exec(
        compile(bsplot.render_code(_figure(panel_number_loc="outside upper left"), ".", "out.png"), "<figure>", "exec"),
        namespace,
    )
    return namespace


@pytest.fixture()
def drawn(helpers):
    """One row of two laid-out panels with letters outside: a titled one whose y label runs past its axes' top, and an untitled one, set in a pinned font so the label's length does not hang on what earlier tests left in the rcParams."""
    with plt.rc_context({"font.family": ["DejaVu Sans"], "font.size": 9.0}):
        fig, (titled, bare) = plt.subplots(1, 2, figsize=(4.0, 2.0), dpi=100, layout="constrained")
        for ax in (titled, bare):
            ax.plot([0.0, 1.0], [0.0, 1.0])
        titled.set_ylabel("a y label longer than its axes")
        titled.set_title("Easy problem")
        bare.set_ylabel("y")
        helpers["_panel_number"](titled, "a", OUTSIDE)
        helpers["_panel_number"](bare, "b", OUTSIDE)
        helpers["_align_outside_letters"](fig)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        assert titled.bbox.height < titled.yaxis.label.get_window_extent(renderer).height < fig.bbox.height, (
            "the label must run past its axes and fit the figure"
        )
        yield fig, titled, bare, renderer
        plt.close(fig)


def _letter(ax):
    return next(t for t in ax.findobj(lambda a: a.get_gid() == "tvbo-outside-letter"))


def test_the_letter_starts_where_the_y_label_does(drawn):
    _, titled, bare, renderer = drawn
    for ax in (titled, bare):
        assert _letter(ax).get_window_extent(renderer).x0 == pytest.approx(ax.yaxis.get_tightbbox(renderer).x0, abs=1.5)


def test_the_letter_overlaps_nothing_its_panel_prints(drawn):
    _, titled, bare, renderer = drawn
    for ax in (titled, bare):
        letter = _letter(ax).get_window_extent(renderer).padded(-1.0)  # the half-pixel the alignment stops at
        for other in (
            ax.yaxis.get_tightbbox(renderer),
            ax.xaxis.get_tightbbox(renderer),
            ax.bbox,
            ax.title.get_window_extent(renderer),
        ):
            assert not letter.overlaps(other) or other.width == 0


def _baseline(text):
    return text.get_transform().transform(text.get_position())[1]


def test_a_rows_letters_share_one_baseline_clear_of_its_y_labels(drawn):
    _, titled, bare, renderer = drawn
    assert _baseline(_letter(bare)) == pytest.approx(_baseline(_letter(titled)))
    assert _letter(titled).get_window_extent(renderer).y0 == pytest.approx(titled.yaxis.get_tightbbox(renderer).y1, abs=1.5)


def test_a_letter_stands_on_the_title_line_when_no_y_label_runs_higher(helpers):
    fig, ax = plt.subplots(figsize=(2.0, 2.0), dpi=100, layout="constrained")
    ax.plot([0.0, 1.0], [0.0, 1.0])
    ax.set_ylabel("y")
    ax.set_title("Easy problem")
    helpers["_panel_number"](ax, "a", OUTSIDE)
    helpers["_align_outside_letters"](fig)
    fig.canvas.draw()
    assert _baseline(_letter(ax)) == pytest.approx(_baseline(ax.title), abs=0.5)
    plt.close(fig)


def test_the_letter_stands_above_its_axes_and_inside_the_figure(drawn):
    fig, titled, bare, renderer = drawn
    for ax in (titled, bare):
        letter = _letter(ax).get_window_extent(renderer)
        assert letter.y0 >= ax.bbox.y1
        assert fig.bbox.contains(letter.x0, letter.y1 - 1.0)


def test_the_declared_corner_reaches_the_emitted_letter():
    code = bsplot.render_code(_figure(panel_number_loc="outside upper left"), ".", "out.png")
    assert "'outside': True" in code


def test_an_outside_letter_takes_no_offset():
    code = bsplot.render_code(_figure(panel_number_loc="outside upper left", panel_number_offset=[-0.1, 0.0]), ".", "out.png")
    assert "'outside': True" in code
    assert "'x_shift'" not in code


def test_a_later_frame_sets_the_measured_offsets_without_measuring_again(helpers):
    """A movie's later frames share the first frame's limits and ticks, so they set the offsets it measured without a layout pass of their own. Compared in inches, since a layout pass may leave a figure at the save resolution."""

    def lettered():
        fig, ax = plt.subplots(figsize=(3.0, 2.0), dpi=100)
        ax.plot([0.0, 1.0], [0.0, 1.0])
        ax.set_ylabel("y")
        helpers["_panel_number"](ax, "a", OUTSIDE)
        return fig, helpers["_outside_letters"](fig)

    first, (letter,) = lettered()
    offsets = helpers["_align_outside_letters"](first)
    first.canvas.draw()
    later, (again,) = lettered()
    later.draw_without_rendering = lambda: pytest.fail("a later frame measured its letters again")
    helpers["_place_letters"](later, [again], offsets)
    del later.draw_without_rendering
    later.canvas.draw()
    assert again.get_window_extent().p0 / later.dpi == pytest.approx(letter.get_window_extent().p0 / first.dpi, abs=0.01)
