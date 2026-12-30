"""The population schematic: the hub layout, palette colours, strokes that scale with the drawing, input and output arrows."""

import pickle
import shutil

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.colors import to_hex, to_rgb
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Circle
from matplotlib.textpath import TextPath

from tvbo.report.plot import palette
from tvbo.report.plot.schematic import STROKES, Connection, Population, PopulationSchematic, _fitted, _synapse_colors

needs_dot = pytest.mark.skipif(shutil.which("dot") is None, reason="graphviz's dot lays the circuit out")


@pytest.fixture
def jansen_rit():
    """Jansen-Rit's three populations, the pyramidal cells listed last though they carry every link, with the extrinsic input and the recorded signal."""
    return PopulationSchematic(
        [Population("E"), Population("I", sign="inhibitory"), Population("P", label="PC")],
        [
            Connection("P", "E"),
            Connection("E", "P"),
            Connection("P", "I"),
            Connection("I", "P", sign="inhibitory"),
            Connection("p", "P", scope="input"),
            Connection("P", "v", scope="output", label="EEG"),
        ],
    )


def drawn(schematic, size, **kwargs):
    fig, ax = plt.subplots(figsize=size, dpi=500)
    schematic.plot(ax=ax, layout="hub", legend=False, **kwargs)
    fig.canvas.draw()
    return fig, ax


def nodes(ax):
    return sorted((p for p in ax.patches if isinstance(p, Circle) and p.get_zorder() == 5), key=lambda p: p.center[0])


@needs_dot
def test_hub_puts_the_population_with_the_most_links_between_the_others(jansen_rit):
    assert jansen_rit._ranks("hub") == [["E0", "P0", "I0"]]
    fig, ax = drawn(jansen_rit, (3, 1.5))
    left, middle, right = nodes(ax)
    assert left.center[1] == middle.center[1] == right.center[1]
    plt.close(fig)


@needs_dot
def test_nodes_and_links_take_the_palette_colours(jansen_rit):
    ink, ground = np.array(to_rgb(palette.ink())), np.array(to_rgb(palette.background()))
    assert _synapse_colors()["AMPA"] == to_hex(ground + 0.45 * (ink - ground))
    assert _synapse_colors({"AMPA": "#ff0000"})["AMPA"] == "#ff0000"
    fig, ax = drawn(jansen_rit, (3, 1.5))
    assert {to_hex(p.get_edgecolor()) for p in nodes(ax)} == {to_hex(palette.ink())}
    assert [to_hex(p.get_facecolor()) for p in nodes(ax)] == [to_hex(palette.background())] * 2 + [to_hex(palette.muted())]
    plt.close(fig)


@needs_dot
def test_strokes_are_fractions_of_a_node_on_the_page(jansen_rit):
    rings = []
    for size in ((3, 1.5), (6, 3)):
        fig, ax = drawn(jansen_rit, size)
        node = nodes(ax)[0]
        radius = node.radius * ax.bbox.width / np.ptp(ax.get_xlim()) * 72 / fig.dpi
        assert node.get_linewidth() == pytest.approx(STROKES["ring"] * radius)
        rings.append(node.get_linewidth())
        plt.close(fig)
    assert rings[1] == pytest.approx(2 * rings[0], rel=0.05)


@needs_dot
def test_inputs_and_outputs_are_labelled_beyond_their_population_and_inside_the_axes(jansen_rit):
    fig, ax = drawn(jansen_rit, (3, 1.5))
    box, renderer = ax.get_window_extent(), fig.canvas.get_renderer()
    for text in ("p", "EEG"):
        label = next(t for t in ax.texts if t.get_text() == text)
        extent = label.get_window_extent(renderer)
        spill = max(box.x0 - extent.x0, extent.x1 - box.x1, box.y0 - extent.y0, extent.y1 - box.y1)
        assert spill < 1e-6
        at = np.array(label.get_position())
        assert min(np.hypot(*(at - p.center)) for p in nodes(ax)) > nodes(ax)[0].radius
    plt.close(fig)


def test_the_central_population_takes_its_input_from_above_and_gives_its_output_below(jansen_rit):
    real = {"E0": (0, 0, 1), "P0": (3, 0, 1), "I0": (6, 0, 1)}
    outward = {c.scope: tuple(d) for c, _, _, d, _ in jansen_rit._ends(real, jansen_rit.connections)}
    assert outward == {"input": pytest.approx((0, 1)), "output": pytest.approx((0, -1))}


def test_a_label_is_set_smaller_rather_than_spill_out_of_its_node():
    assert _fitted("E", 7, 10) == 7
    size = _fitted("PC", 20, 5)
    assert size < 20
    assert 7.0 < TextPath((0, 0), "PC", prop=FontProperties(size=size, weight="bold")).get_extents().width <= 7.5


def direction(schematic, layout="hub", looped=None):
    names = [name for row in schematic._ranks(layout) for name in row]
    real = {name: (3.0 * i, 0.0, 1.0) for i, name in enumerate(names)}
    return [tuple(d) for _, _, _, d, _ in schematic._ends(real, schematic.connections, looped)]


def test_a_population_inside_an_even_row_takes_its_input_from_above():
    links = [Connection(other, "H") for other in "EIJ"]
    assert direction(PopulationSchematic([Population(n) for n in "EIJH"], [*links, Connection("p", "H", scope="input")])) == [
        pytest.approx((0, 1))
    ]


def test_inputs_keep_clear_of_the_self_loop_they_would_cross():
    lone = PopulationSchematic([Population("E")], [Connection("E", "E"), Connection("p", "E", scope="input")])
    assert direction(lone, looped={"E0": True}) == [pytest.approx((0, -1))]
    inputs = [Connection(f"in{i}", "E", scope="input") for i in range(3)]
    stacked = PopulationSchematic([Population("E"), Population("I", sign="inhibitory")], [Connection("E", "E"), *inputs])
    real = {"E0": (0.0, 3.0, 1.0), "I0": (0.0, 0.0, 1.0)}
    steepest = max(d[1] for _, _, _, d, _ in stacked._ends(real, stacked.connections, {"E0": True}))
    assert steepest == pytest.approx(np.sqrt(0.5))


def test_a_transparent_background_keeps_the_grey_of_ampa_links():
    before = palette.current()
    try:
        palette.use({**before, "background": "none"})
        assert sum(to_rgb(_synapse_colors()["AMPA"])) > sum(to_rgb(_synapse_colors()["NMDA"]))
    finally:
        palette.use(before)


@needs_dot
def test_a_hidden_input_is_neither_drawn_nor_labelled(jansen_rit):
    fig, ax = drawn(jansen_rit, (3, 1.5), hide=lambda c: c.scope == "input")
    assert [t.get_text() for t in ax.texts if t.get_text() in ("p", "EEG")] == ["EEG"]
    plt.close(fig)


@needs_dot
def test_links_labels_and_blank_names_stay_inside_the_axes():
    schematic = PopulationSchematic(
        [Population("E", label=""), Population("I"), Population("H")],
        [
            *(Connection(*pair) for pair in ("HE", "EH", "HI", "IH", "EI")),
            Connection("E", "a long signal", scope="output"),
            Connection("p", "H", scope="input"),
            Connection("second", "H", scope="input"),
        ],
    )
    fig, ax = drawn(schematic, (2, 1))
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    points = np.vstack([p.get_path().vertices for p in ax.patches if type(p).__name__ == "PathPatch"])
    assert points[:, 0].min() >= x0 and points[:, 0].max() <= x1 and points[:, 1].min() >= y0 and points[:, 1].max() <= y1
    box = ax.get_window_extent()
    extents = {t.get_text(): t.get_window_extent() for t in ax.texts if t.get_text()}
    assert min(e.x0 for e in extents.values()) > box.x0 - 1 and max(e.x1 for e in extents.values()) < box.x1 + 1
    assert not extents["p"].overlaps(extents["second"])
    plt.close(fig)


def radius_on_page(ax):
    node = nodes(ax)[0]
    return node.radius * ax.bbox.width / np.ptp(ax.get_xlim()) * 72 / ax.figure.dpi


def assert_inside(ax):
    """Every label and node lies in the axes to within half a point."""
    box = ax.get_window_extent()
    for extent in [t.get_window_extent() for t in ax.texts if t.get_text()] + [n.get_window_extent() for n in nodes(ax)]:
        assert max(box.x0 - extent.x0, extent.x1 - box.x1, box.y0 - extent.y0, extent.y1 - box.y1) < 0.5 * ax.figure.dpi / 72


def labelled(name, output="EEG"):
    links = [Connection(*pair) for pair in ("PE", "EP", "PI", "IP")]
    ends = [Connection(name, "E", scope="input"), Connection("P", output, scope="output")]
    return PopulationSchematic([Population("E"), Population("I"), Population("P", label="PC")], [*links, *ends])


@needs_dot
@pytest.mark.parametrize("fit", ["width", "tight"])
def test_the_circuit_fits_again_when_a_layout_engine_resizes_the_axes(fit):
    fig, axes = plt.subplots(1, 3, figsize=(7, 2), dpi=500, layout="constrained")
    labelled("extrinsic input").plot(ax=axes[0], layout="hub", legend=False, fit=fit)
    for ax in axes[1:]:
        ax.set_ylabel("a tall\nlabel\nof lines")
    fig.canvas.draw()
    assert nodes(axes[0])[0].get_linewidth() == pytest.approx(STROKES["ring"] * radius_on_page(axes[0]))
    assert_inside(axes[0])
    plt.close(fig)


@needs_dot
@pytest.mark.parametrize("size", [(0.9, 0.9), (1.2, 1), (5, 1.2)])
@pytest.mark.parametrize("fit", ["width", "tight", 1.0, 3.0])
@pytest.mark.parametrize("name", ["extrinsic input", "mean\nfiring\nrate"])
def test_a_long_label_shrinks_with_the_circuit_and_stays_inside(size, fit, name):
    fig, ax = drawn(labelled(name, "membrane potential"), size, fit=fit)
    assert_inside(ax)
    assert radius_on_page(ax) > 0.02 * 72 * min(size)
    output = next(t for t in ax.texts if t.get_text() == "membrane potential").get_window_extent()
    assert not any(output.y1 > n.get_window_extent().y0 + 1 for n in nodes(ax))
    plt.close(fig)


@needs_dot
def test_three_inputs_from_one_side_keep_their_labels_apart():
    names = ("alpha", "beta", "gamma")
    circuit = PopulationSchematic(
        [Population("E"), Population("I", sign="inhibitory")],
        [Connection("E", "I"), Connection("I", "E"), *(Connection(name, "I", scope="input") for name in names)],
    )
    fig, ax = plt.subplots(figsize=(4, 2.5))
    circuit.plot(ax=ax, legend=False)
    fig.canvas.draw()
    boxes = {t.get_text(): t.get_window_extent() for t in ax.texts}
    assert not any(boxes[a].overlaps(boxes[b]) for a, b in zip(names, names[1:], strict=False))
    plt.close(fig)


@needs_dot
def test_a_figure_with_a_schematic_can_be_pickled(jansen_rit):
    fig, _ = drawn(jansen_rit, (3, 1.5))
    assert pickle.loads(pickle.dumps(fig)).axes
    plt.close(fig)


@needs_dot
def test_a_schematic_keeps_the_place_of_an_inset(jansen_rit):
    fig, ax = plt.subplots()
    inset = ax.inset_axes([0.5, 0.5, 0.4, 0.4])
    jansen_rit.plot(ax=inset, layout="hub", legend=False, fit="width")
    fig.canvas.draw()
    assert inset.get_position().bounds == pytest.approx(
        fig.transFigure.inverted()
        .transform_bbox(ax.transAxes.transform_bbox(matplotlib.transforms.Bbox.from_bounds(0.5, 0.5, 0.4, 0.4)))
        .bounds
    )
    plt.close(fig)


def test_inputs_are_refused_across_areas(jansen_rit):
    pair = PopulationSchematic(jansen_rit.populations, jansen_rit.connections, n_areas=2)
    with pytest.raises(ValueError, match="one area only"):
        pair.plot()
    plt.close("all")


@needs_dot
@pytest.mark.parametrize("blank", ["", " ", r"$\ $", "\u200b"])
def test_a_label_that_draws_nothing_is_allowed(blank):
    circuit = PopulationSchematic(
        [Population("E", label=blank), Population("I")], [Connection("E", "I"), Connection(blank, "E", scope="input")]
    )
    fig, ax = drawn(circuit, (3, 1.5))
    assert len(nodes(ax)) == 2
    plt.close(fig)


@needs_dot
def test_a_labelled_connection_carries_its_label_on_the_middle_of_its_arrow():
    schematic = PopulationSchematic([Population("E"), Population("I", sign="inhibitory")], [Connection("E", "I", label="$w$")])
    fig, ax = drawn(schematic, (3, 1.5))
    (label,) = [text for text in ax.texts if text.get_text() == "$w$"]
    left, right = nodes(ax)
    assert left.center[0] + left.radius < label.get_position()[0] < right.center[0] - right.radius
    assert label.get_fontsize() <= plt.rcParams["font.size"]
    plt.close(fig)


@needs_dot
def test_a_population_is_filled_in_its_declared_colour():
    from matplotlib.colors import to_hex

    schematic = PopulationSchematic(
        [Population("E", color="#70aabf"), Population("I", sign="inhibitory")], [Connection("E", "I")]
    )
    fig, ax = drawn(schematic, (3, 1.5))
    left, right = nodes(ax)
    assert to_hex(left.get_facecolor()) == "#70aabf" and to_hex(right.get_facecolor()) != "#70aabf"
    plt.close(fig)
