"""A clustered matrix carries its tree and its groups, and a gallery of maps lays itself out from the same groups.

Koller2024 Fig. 9f is a seaborn ``clustermap`` of 14 components: the Ward tree to the left of the correlation matrix, a coloured bracket per cluster beside its tick labels, and beside the matrix each component's map, one cluster to a box of its colour. The tree is a linkage matrix and the clusters an integer array a result holds, so the figure states where they are read, never which row goes where: a ``heatmap`` panel's ``row_tree`` draws the dendrogram at the rows its leaves name and refuses a matrix drawn in another order, its ``row_groups`` mark each group's rows, and a ``grid`` whose ``facet`` names a dimension draws one cell per label along it, in the order of its ``groups`` array, each group starting a row on a band of its colour.

Self-contained: synthetic containers in ``tmp_path``, rendered under Agg.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
import xarray as xr
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgba
from scipy.cluster.hierarchy import dendrogram, linkage

import tvbo.specify.datamodel.pydantic as P
from tvbo.report.figures.containers import reading_containers
from tvbo.report.figures.panels import resolve_drawable
from tvbo.report.figures.script import render, render_code
from tvbo.run.workflow.kit.figures import _panel_bindings

POINTS = np.array([[0.0, 0.0], [10.0, 0.0], [0.1, 0.0], [10.0, 0.5], [5.0, 5.0]])
"""Five units whose Ward tree joins 0 with 2 and 1 with 3 first, so its leaf order is not their numbering."""

TREE = linkage(POINTS, method="ward")
LEAVES = dendrogram(TREE, no_plot=True)["leaves"]

GROUP_OF_LEAF = [1, 2, 2, 3, 3]
"""Each row's group, rows in the tree's leaf order: three runs, in that order of first appearance."""

GALLERY_GROUP_OF_LEAF = [1, 1, 2, 2, 2]


@pytest.fixture(autouse=True)
def _close_figures():
    """Each render leaves its figure open for the assertions; close them all after the test."""
    yield
    plt.close("all")


@pytest.fixture
def study(tmp_path):
    """A study holding ``clustering`` (the matrix in leaf order, its tree, and the gallery's groups in leaf order), ``unordered`` (the matrix in the units' own order), ``groups`` (each unit's group in the units' own order), ``split`` (a group whose rows are apart), ``partial`` (groups for three units of five) and ``maps`` (one trace per unit, the unit axis bare)."""
    from tvbo.specify.sources.containers import analysis_container_path
    from tvbo.specify.sources.study_layout import study_path

    results = study_path("results", root=tmp_path)
    results.mkdir(parents=True)
    corr = np.corrcoef(POINTS + np.arange(10.0).reshape(5, 2))
    by_unit = dict(zip(LEAVES, GROUP_OF_LEAF, strict=True))
    write = {
        "clustering": xr.Dataset(
            {
                "correlation": (("unit", "unit_j"), corr[np.ix_(LEAVES, LEAVES)]),
                "linkage": (("merge", "field"), TREE),
                "gallery": (("unit",), GALLERY_GROUP_OF_LEAF),
            },
            coords={"unit": LEAVES, "unit_j": LEAVES, "field": ["first", "second", "height", "size"]},
        ),
        "unordered": xr.Dataset({"correlation": (("unit", "unit_j"), corr)}, coords={"unit": range(5), "unit_j": range(5)}),
        "groups": xr.Dataset({"cluster": (("unit",), [by_unit[u] for u in range(5)])}, coords={"unit": range(5)}),
        "split": xr.Dataset({"cluster": (("unit",), [1, 2, 1, 3, 3])}, coords={"unit": LEAVES}),
        "partial": xr.Dataset({"cluster": (("unit",), [1, 1, 2])}, coords={"unit": [0, 1, 2]}),
        "maps": xr.Dataset({"v": (("unit", "t"), np.arange(20.0).reshape(5, 4))}, coords={"t": np.arange(4.0)}),
    }
    for name, ds in write.items():
        ds.to_netcdf(analysis_container_path(results, name), engine="h5netcdf")
    return tmp_path


def _matrix(analysis="clustering", **slots):
    """Panel `f`: the correlation matrix of *analysis*, rows top-down, its tick labels on the right as clustermap prints them."""
    return P.Panel(
        panel_key="f",
        kind="heatmap",
        invert_y=True,
        ytick_side="right",
        colorbar={"show": False},
        layers=[P.Layer(used=P.DataRef(analysis=analysis, output="correlation"), encoding=P.Encoding(x="unit_j", y="unit"))],
        **slots,
    )


def _tree(**declared):
    return {"used": {"analysis": "clustering", "output": "linkage"}, **declared}


def _groups(analysis="groups", output="cluster", **declared):
    return {"used": {"analysis": analysis, "output": output}, **declared}


def _gallery_groups(**declared):
    return _groups("clustering", "gallery", **declared)


def _gallery(groups=None, placeholder=None, layers=None, **grid):
    """Panel `g`: one trace cell per unit of `maps`, two cells to a row."""
    return P.Panel(
        panel_key="g",
        kind="grid",
        grid={"ncols": 2, "facet": "unit", **({"groups": groups} if groups else {}), **grid},
        cell={"kind": "cartesian"},
        layers=layers or [P.Layer(used=P.DataRef(analysis="maps", output="v"), encoding=P.Encoding(x="t"))],
        **({"placeholder": placeholder} if placeholder else {}),
    )


def _render(study, *panels):
    """Render *panels* side by side and return the figure's mosaic axes by key."""
    figure = P.Figure(name="cluster", layout="".join(p.panel_key for p in panels), panel_numbers=False, panels=list(panels))
    fig = render(figure, str(study), str(study / "out.png"))
    return dict(zip((p.panel_key for p in panels), fig.axes, strict=False))


def _tree_lines(ax):
    """The segments of the tree drawn on *ax*, in its blended frame: x in axes fractions, y in data."""
    (tree,) = [c for c in ax.collections if isinstance(c, LineCollection)]
    return tree, [np.asarray(s) for s in tree.get_segments()]


# ------------------------------------------------------------------ the tree


def test_each_leaf_of_the_tree_stands_at_the_row_it_names(study):
    """The lowest merge of the tree joins units 0 and 2; its two leaves are drawn at the rows labelled 0 and 2, wherever the leaf order put them."""
    ax = _render(study, _matrix(row_tree=_tree(pad=0.02, fraction=0.3)))["f"]
    _, segments = _tree_lines(ax)
    lowest = max(segments, key=lambda s: s[:, 0].min())  # the merge nearest the leaves
    leaves = sorted(lowest[np.isclose(lowest[:, 0], -0.02)][:, 1])
    assert leaves == pytest.approx(sorted([LEAVES.index(0), LEAVES.index(2)]))


def test_the_highest_merge_stands_a_fraction_of_the_panel_beyond_the_leaves(study):
    """The leaves stand `pad` left of the panel and the highest merge `pad + fraction` left of it, one leaf per row."""
    ax = _render(study, _matrix(row_tree=_tree(pad=0.02, fraction=0.3)))["f"]
    _, segments = _tree_lines(ax)
    xs = np.concatenate([s[:, 0] for s in segments])
    assert xs.max() == pytest.approx(-0.02) and xs.min() == pytest.approx(-0.32)
    assert sorted({float(y) for s in segments for x, y in s if x == pytest.approx(-0.02)}) == pytest.approx(list(range(5)))


def test_a_tree_on_the_right_grows_away_from_the_panel_on_that_side(study):
    """On the right the leaves stand `pad` beyond the panel's right edge and the merges further out."""
    ax = _render(study, _matrix(row_tree=_tree(side="right", pad=0.05, fraction=0.2)))["f"]
    xs = np.concatenate([s[:, 0] for s in _tree_lines(ax)[1]])
    assert xs.min() == pytest.approx(1.05) and xs.max() == pytest.approx(1.25)


def test_the_tree_is_drawn_in_its_declared_colour_and_weight(study):
    """Every merge is one line of the declared colour and weight."""
    ax = _render(study, _matrix(row_tree=_tree(color="#333333", width=1.5)))["f"]
    tree, _ = _tree_lines(ax)
    assert tuple(tree.get_colors()[0]) == pytest.approx(to_rgba("#333333"))
    assert tree.get_linewidths()[0] == pytest.approx(1.5)


def test_a_matrix_drawn_in_another_order_than_the_leaves_is_refused_naming_the_panel(study):
    """Rows in the units' own order beside a tree whose leaves run otherwise would be joined wrongly, so the panel is refused."""
    with pytest.raises(ValueError, match=r"panel f: `row_tree`.*leaves"):
        _render(study, _matrix("unordered", row_tree=_tree()))


def test_a_tree_above_the_rows_is_refused(study):
    """A tree on the `top` side would stand across the columns rather than beside the rows."""
    with pytest.raises(ValueError, match=r"panel f: .*`left` or `right`"):
        render_code(P.Figure(name="x", layout="f", panels=[_matrix(row_tree=_tree(side="top"))]), str(study))


def test_a_tree_beside_a_panel_that_is_no_heatmap_is_refused(study):
    """A line panel has no rows for a tree to stand beside."""
    panel = P.Panel(
        panel_key="d",
        kind="cartesian",
        row_tree=_tree(),
        layers=[P.Layer(used=P.DataRef(analysis="maps", output="v"), encoding=P.Encoding(x="t"))],
    )
    with pytest.raises(ValueError, match=r"panel d: `row_tree`.*heatmap"):
        render_code(P.Figure(name="x", layout="d", panels=[panel]), str(study))


# ------------------------------------------------------------------ the brackets


def _bracket_lines(ax):
    return [line for line in ax.lines if line.get_transform() is not ax.transData]


def test_each_group_is_marked_by_a_line_across_its_rows_beside_the_tick_labels(study):
    """The groups are held in the units' own order and placed by label: the rows in leaf order fall into runs of 1, 2 and 2."""
    groups = _groups(labels=["A", "B", "C"], colors=["#ff0000", "#00ff00", "#0000ff"], pad=0.15, width=2.0)
    ax = _render(study, _matrix(row_groups=groups))["f"]
    lines = _bracket_lines(ax)
    assert [tuple(line.get_ydata()) for line in lines] == [
        pytest.approx((-0.25, 0.25)),
        pytest.approx((0.75, 2.25)),
        pytest.approx((2.75, 4.25)),
    ]
    assert all(tuple(line.get_xdata()) == pytest.approx((1.15, 1.15)) for line in lines)
    assert [to_rgba(line.get_color()) for line in lines] == [to_rgba(c) for c in ("#ff0000", "#00ff00", "#0000ff")]
    assert all(line.get_linewidth() == pytest.approx(2.0) for line in lines)


def test_each_group_is_named_upright_and_bold_in_its_colour(study):
    """Each name is turned to read upwards, set bold at the declared size and centred on its group's line."""
    groups = _groups(labels=["A", "B", "C"], colors=["#ff0000", "#00ff00", "#0000ff"], label_size=7.0)
    ax = _render(study, _matrix(row_groups=groups))["f"]
    names = {t.get_text(): t for t in ax.texts if t.get_text() in ("A", "B", "C")}
    assert sorted(names) == ["A", "B", "C"]
    assert names["B"].get_position()[1] == pytest.approx(1.5)
    assert all(t.get_rotation() == 90 and t.get_fontweight() == "bold" and t.get_fontsize() == 7.0 for t in names.values())
    assert to_rgba(names["C"].get_color()) == to_rgba("#0000ff")


def test_the_lines_stand_on_the_side_the_tick_labels_are_on(study):
    """With the tick labels on the left the lines stand `pad` left of the panel."""
    panel = _matrix(row_groups=_groups(pad=0.1))
    panel.ytick_side = "left"
    ax = _render(study, panel)["f"]
    assert all(tuple(line.get_xdata()) == pytest.approx((-0.1, -0.1)) for line in _bracket_lines(ax))


def test_a_group_whose_rows_are_apart_is_refused(study):
    """Group 1 holds the first and third row, so one line for it would cross group 2's row."""
    with pytest.raises(ValueError, match=r"panel f: `row_groups`.*group 1"):
        _render(study, _matrix(row_groups=_groups("split")))


def test_names_of_another_number_than_the_groups_are_refused(study):
    """Two names for three groups would leave one unnamed or name the wrong one."""
    with pytest.raises(ValueError, match=r"panel f: `row_groups`.*2 `labels` for 3 groups"):
        _render(study, _matrix(row_groups=_groups(labels=["A", "B"])))


def test_a_row_the_groups_hold_no_group_for_is_refused(study):
    """Groups for three of five units leave two rows without a group."""
    with pytest.raises(ValueError, match=r"panel f: `row_groups`.*no group"):
        _render(study, _matrix("unordered", row_groups=_groups("partial")))


# ------------------------------------------------------------------ the gallery


def test_a_faceted_grid_draws_one_cell_per_label_each_selecting_and_titled_by_it(study):
    """Without groups the cells follow the bare axis's positions, each selecting one and titled by it."""
    cells = resolve_drawable(_gallery(), "g", study)["insets"]
    assert [c["layers"][0]["sel"] for c in cells] == [{"unit": u} for u in range(5)]
    assert [c["axopts"]["title"] for c in cells] == ["0", "1", "2", "3", "4"]


def test_the_cells_follow_the_groups_and_each_group_starts_a_row(study):
    """Groups of 2 and 3 cells at two to a row: the first group fills row 0, the second wraps from row 1 into row 2."""
    cells = resolve_drawable(_gallery(_gallery_groups()), "g", study)["insets"]
    assert [c["layers"][0]["sel"]["unit"] for c in cells] == LEAVES
    tops = sorted({round(c["bounds"][1], 9) for c in cells}, reverse=True)
    rows = [tops.index(round(c["bounds"][1], 9)) for c in cells]
    columns = [round(c["bounds"][0], 9) for c in cells]
    assert rows == [0, 0, 1, 1, 2]
    assert columns[0] == columns[2] == columns[4] and columns[1] == columns[3] != columns[0]


def test_each_group_is_drawn_on_a_band_of_its_colour_and_named_in_the_left_strip(study):
    """Each group gets a tinted band across the panel and its name, bold and in its colour, left of the cells."""
    groups = _gallery_groups(labels=["Alpha", "Beta"], colors=["#64807c", "#d88854"], opacity=0.2)
    host = _render(study, _gallery(groups))["g"]
    bands = [p for p in host.patches if p.get_alpha() == pytest.approx(0.2)]
    assert [to_rgba(b.get_facecolor(), 1.0) for b in bands] == [to_rgba("#64807c"), to_rgba("#d88854")]
    cells = sorted(host.child_axes, key=lambda a: -a.get_position().y1)
    first, second = (b.get_bbox() for b in bands)
    assert first.x0 == pytest.approx(0.0) and first.x1 == pytest.approx(1.0)
    assert first.y1 > second.y1 and first.y0 > second.y1
    assert [c.get_title() for c in cells[:2]] == [str(u) for u in LEAVES[:2]]
    names = {t.get_text(): t for t in host.texts}
    assert names["Alpha"].get_fontweight() == "bold" and to_rgba(names["Beta"].get_color()) == to_rgba("#d88854")
    alpha_x = host.figure.transFigure.inverted().transform(host.transAxes.transform(names["Alpha"].get_position()))[0]
    assert alpha_x < min(c.get_position().x0 for c in cells)  # in the strip left of the cells


def test_the_bands_of_two_groups_stand_the_declared_gap_apart(study):
    """The second group's band stops `gap` below the first group's cells."""
    host = _render(study, _gallery(_gallery_groups(opacity=0.2, gap=0.05)))["g"]
    first, second = (p.get_bbox() for p in host.patches if p.get_alpha() == pytest.approx(0.2))
    assert first.y0 - second.y1 == pytest.approx(0.05)


def test_a_gallery_whose_groups_miss_a_label_of_the_layer_is_refused(study):
    """Groups for three of five units would drop two cells."""
    with pytest.raises(ValueError, match=r"grid panel 'g'.*`groups`"):
        resolve_drawable(_gallery(_groups("partial")), "g", study)


def test_a_facet_beside_two_layers_is_refused(study):
    """A facet splits one layer; with two, which one it splits is not said."""
    layer = P.Layer(used=P.DataRef(analysis="maps", output="v"), encoding=P.Encoding(x="t"))
    with pytest.raises(ValueError, match=r"grid panel 'g'.*`facet`.*one layer"):
        resolve_drawable(_gallery(layers=[layer, layer]), "g", study)


def test_a_layer_selecting_along_the_facet_already_is_refused(study):
    """A layer that already picks one unit has no units left to split into cells."""
    layer = P.Layer(used=P.DataRef(analysis="maps", output="v", sel={"unit": 1}), encoding=P.Encoding(x="t"))
    with pytest.raises(ValueError, match=r"grid panel 'g'.*selects"):
        resolve_drawable(_gallery(layers=[layer]), "g", study)


def test_a_title_on_the_cell_template_of_a_faceted_grid_is_refused(study):
    """Each faceted cell is titled by its label, which a template title would replace."""
    panel = _gallery()
    panel.cell.title = "unit"
    with pytest.raises(ValueError, match=r"grid panel 'g'.*`title`"):
        resolve_drawable(panel, "g", study)


def test_groups_without_a_facet_are_refused(study):
    """Groups order a facet's cells; without a facet there are none to order."""
    panel = _gallery(_gallery_groups())
    panel.grid.facet = None
    with pytest.raises(ValueError, match=r"grid panel 'g'.*`groups`.*`facet`"):
        resolve_drawable(panel, "g", study)


def test_a_gallery_whose_container_is_missing_draws_its_placeholder(study):
    """The labels cannot be read before the analysis has run, so the placeholder is the panel."""
    layer = P.Layer(used=P.DataRef(analysis="not_run", output="v"), encoding=P.Encoding(x="t"))
    host = _render(study, _gallery(layers=[layer], placeholder="maps not run"))["g"]
    assert not host.child_axes
    assert any("maps not run" in t.get_text() for t in host.texts)


def test_a_gallery_whose_container_is_missing_without_a_placeholder_says_so(study):
    """Without a placeholder the missing container is named in the refusal."""
    layer = P.Layer(used=P.DataRef(analysis="not_run", output="v"), encoding=P.Encoding(x="t"))
    with pytest.raises(ValueError, match=r"grid panel 'g'.*not on disk"):
        resolve_drawable(_gallery(layers=[layer]), "g", study)


# ------------------------------------------------------------------ the workflow


def test_the_tree_the_groups_and_the_gallery_groups_are_inputs_of_the_render():
    """A workflow kit's render rule waits for every container the tree and both groupings read."""
    panels = [_matrix(row_tree=_tree(), row_groups=_groups()), _gallery(_gallery_groups())]
    outputs = sorted(str(ref.output) for panel in panels for ref in _panel_bindings(panel))
    assert outputs == ["cluster", "correlation", "gallery", "linkage", "v"]


# ------------------------------------------------------------------ labels that are no positions


def _write(study, name, ds):
    """Write *ds* as the container of the analysis *name* of *study*."""
    from tvbo.specify.sources.containers import analysis_container_path
    from tvbo.specify.sources.study_layout import study_path

    ds.to_netcdf(analysis_container_path(study_path("results", root=study), name), engine="h5netcdf")


@pytest.mark.parametrize("labels", [list("pqrst"), [1, 2, 3, 4, 5]], ids=["names", "numbers from one"])
def test_the_tree_of_the_curated_clustering_is_drawn_whatever_labels_its_units_carry(study, labels):
    """`HierarchicalClustering` numbers the leaves of its tree by the sorted labels, so its own matrix and tree draw together for units named by anything."""
    from tvbo.run.analysis.statistics.clusters import hierarchical_clustering

    features = xr.DataArray(np.random.default_rng(0).random((5, 8)), dims=["unit", "f"], coords={"unit": labels})
    _write(study, "named", xr.Dataset(hierarchical_clustering(features, "unit", 0.7)))
    ax = _render(study, _matrix("named", row_tree={"used": {"analysis": "named", "output": "linkage"}}))["f"]
    assert len(_tree_lines(ax)[1]) == 4


def test_the_groups_beside_a_triangle_are_its_rows_labels_not_their_positions(study):
    """A triangle is drawn at positions, slid by its gap; its groups are still placed by the units' labels, at the rows those units are drawn on."""
    panel = _matrix(row_groups=_groups(colors=["#ff0000", "#00ff00", "#0000ff"]))
    panel.layers[0].triangle = "lower"
    panel.triangle_gap = 1
    lines = _bracket_lines(_render(study, panel)["f"])
    assert [tuple(line.get_ydata()) for line in lines] == [
        pytest.approx((0.75, 1.25)),
        pytest.approx((1.75, 3.25)),
        pytest.approx((3.75, 5.25)),
    ]


def test_a_label_that_names_two_entries_is_refused(study):
    """Groups and facets are placed by label, so two entries of one label would silently take one group or one cell's data."""
    twice = [0, 1, 0, 3, 4]
    data = {"cluster": (("unit",), [1, 2, 3, 4, 5]), "v": (("unit", "t"), np.zeros((5, 4)))}
    _write(study, "twice", xr.Dataset(data, coords={"unit": twice}))
    with pytest.raises(ValueError, match=r"panel f: `row_groups`.*\[0\].*more than one"):
        _render(study, _matrix(row_groups=_groups("twice")))
    layer = P.Layer(used=P.DataRef(analysis="twice", output="v"), encoding=P.Encoding(x="t"))
    with pytest.raises(ValueError, match=r"grid panel 'g': `facet`.*\[0\].*more than one"):
        _render(study, _gallery(layers=[layer]))


def test_a_kit_reads_the_facet_labels_from_the_study_and_draws_from_its_own_container(study):
    """A kit's script is generated before the kit's rules have written anything, so the cells are counted on the study's result and each reads the kit's."""
    figure = P.Figure(name="kit", layout="g", panels=[_gallery()])
    with reading_containers({"ana-maps": "results/ana-maps_result.h5", "maps": "results/ana-maps_result.h5"}):
        code = render_code(figure, str(study))
    assert code.count("ax.inset_axes(") == 5
    assert "'results/ana-maps_result.h5'" in code and str(study / "derivatives") not in code
