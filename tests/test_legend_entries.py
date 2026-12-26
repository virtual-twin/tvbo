"""What a key and a label print: an entry keyed by its marker alone, a legend label and an annotation formatted from the outputs of a result, and one framed box holding several numbers.

Self-contained: a synthetic container in ``tmp_path``, rendered under Agg.
"""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr
from matplotlib.colors import to_rgba

import tvbo.specify.datamodel.pydantic as P
from tvbo.report.figures.captions import compose_caption
from tvbo.report.figures.script import render, render_code


@pytest.fixture
def study(tmp_path):
    """A loss trajectory, and an analysis holding three correlations by score."""
    from tvbo.specify.sources.containers import analysis_container_path
    from tvbo.specify.sources.study_layout import study_path

    results = study_path("results", root=tmp_path)
    results.mkdir(parents=True)
    t = np.linspace(0.0, 15.0, 20)
    xr.Dataset({"loss": ("time", 0.3 * np.exp(-t / 3) + 0.07)}, coords={"time": t}).to_netcdf(
        analysis_container_path(results, "trajectory"), engine="h5netcdf"
    )
    xr.Dataset(
        {"spearman": ("row", [0.5, 0.91, 0.983]), "rho_p": 0.6012, "rho_s": 0.5488}, coords={"row": [0, 1, 2]}
    ).to_netcdf(analysis_container_path(results, "scores"), engine="h5netcdf")
    return tmp_path


def _line(**slots):
    style = P.Style(
        color="#4169e1",
        opts={"marker": P.Argument(name="marker", value="o"), "linestyle": P.Argument(name="linestyle", value="--")},
    )
    return P.Layer(
        used=P.DataRef(analysis="trajectory", output="loss"), mark="line", encoding={"x": "time"}, style=style, **slots
    )


def _figure(layers, **panel):
    return P.Figure(name="l", layout="a", panels={"a": P.Panel(panel_key="a", kind="cartesian", layers=layers, **panel)})


def _axes(study, layers, **panel):
    return render(_figure(layers, **panel), str(study), str(study / "out.png")).axes[0]


def test_a_marker_only_entry_keys_the_layer_by_its_marker(study):
    """The key draws the layer's marker in its colour without the dashed line the data is joined by."""
    ax = _axes(study, [_line(label="Median", legend_marker=True)], legend=True)
    (handle,) = ax.get_legend().legend_handles
    assert handle.get_linestyle() == "None"
    assert handle.get_marker() == "o"
    assert to_rgba(handle.get_markerfacecolor()) == pytest.approx(to_rgba("#4169e1"))
    assert ax.lines[0].get_linestyle() == "--"


def test_a_label_reads_its_numbers_from_the_bound_result(study):
    """The named field is the bound container's output, read at the reference's selection."""
    used = P.DataRef(analysis="scores", sel={"row": P.Argument(name="row", value=2)})
    ax = _axes(study, [_line(label="$r_S$ = {spearman:.2f}", label_used=used)], legend=True)
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["$r_S$ = 0.98"]


def test_one_framed_annotation_prints_several_outputs(study):
    """Named fields print several outputs of one result in one label, framed in the ink and weight of the axes it stands on."""
    note = P.Annotation(
        text="$\\rho_P = {rho_p:.2f}$ $\\rho_S = {rho_s:.2f}$", used=P.DataRef(analysis="scores"), x=0.3, y=0.8, frame=True
    )
    ax = _axes(study, [_line()], annotations=[note])
    (text,) = [t for t in ax.texts if "rho" in t.get_text()]
    assert text.get_text() == "$\\rho_P = 0.60$ $\\rho_S = 0.55$"
    box, spine = text.get_bbox_patch(), ax.spines["left"]
    assert to_rgba(box.get_edgecolor()) == pytest.approx(to_rgba(spine.get_edgecolor()))
    assert box.get_linewidth() == pytest.approx(spine.get_linewidth())


def test_a_caption_reads_named_fields_as_the_panel_does(study):
    """The composed caption fills the same named fields from the same result."""
    note = P.Annotation(
        text="Correlations {rho_p:.2f} and {rho_s:.2f}.", used=P.DataRef(analysis="scores"), placement="caption"
    )
    caption = compose_caption(_figure([_line()], annotations=[note]), base_dir=str(study))
    assert "Correlations 0.60 and 0.55." in caption


def _unmarked():
    return P.Layer(
        used=P.DataRef(analysis="trajectory", output="loss"),
        mark="line",
        encoding={"x": "time"},
        label="Median",
        legend_marker=True,
    )


@pytest.mark.parametrize(
    ("layers", "panel", "match"),
    [
        (lambda: [_line(legend_marker=True)], {"legend": True}, "`legend_marker`"),
        (lambda: [_line(label_used=P.DataRef(analysis="scores"))], {"legend": True}, "`label_used`"),
        (lambda: [_unmarked()], {"legend": True}, "no `marker`"),
        (lambda: [_line(label="Median", legend_marker=True)], {}, "declares no `legend`"),
        (
            lambda: [_line()],
            {
                "annotations": lambda: [
                    P.Annotation(text="{rho_p:.2f}", used=P.DataRef(analysis="scores"), arrow=[0.1, 0.1], frame=True)
                ]
            },
            "`frame`",
        ),
    ],
)
def test_a_key_or_label_slot_with_nothing_to_shape_is_refused(study, layers, panel, match):
    """A marker-only entry or a label's binding on a layer without a label, without a marker or in a panel without a key, and a frame on a label drawn with an arrow, would each be accepted and not drawn."""
    figure = _figure(layers(), **{k: v() if callable(v) else v for k, v in panel.items()})
    with pytest.raises(ValueError, match=match):
        render_code(figure, str(study))


def test_an_order_on_a_free_standing_key_is_refused(study):
    """A `kind: legend` panel lists its labels in the order written, so an `order` would reorder nothing."""
    legend = {"labels": ["a", "b"], "order": ["b"]}
    figure = P.Figure(name="l", layout="a", panels={"a": P.Panel(panel_key="a", kind="legend", legend=legend)})
    with pytest.raises(ValueError, match="`order`"):
        render_code(figure, str(study))


def test_a_label_binding_is_a_dependency_of_the_figure():
    """The workflow waits for the result a key entry prints, as it waits for the result a layer plots."""
    from tvbo.run.workflow.kit.figures import _panel_bindings

    used = P.DataRef(analysis="scores")
    panel = _figure([_line(label="{spearman:.2f}", label_used=used)], legend=True).panels["a"]
    assert used in _panel_bindings(panel)


@pytest.fixture
def variants(study):
    """Two curves of one analysis, stored under text labels, beside the question a third result was selected at."""
    from tvbo.specify.sources.containers import analysis_container_path
    from tvbo.specify.sources.study_layout import study_path

    results = study_path("results", root=study)
    xr.Dataset(
        {"fit": (("variant", "x"), np.array([[1.0, 2.0], [2.0, 3.0]])), "dose": (("level", "x"), np.ones((2, 2)))},
        coords={"variant": ["EI-tuning", "E-tuning"], "level": [0.001, 0.05], "x": [0.0, 1.0]},
    ).to_netcdf(analysis_container_path(results, "variants"), engine="h5netcdf")
    xr.Dataset({"r": 0.78, "question": 18}).to_netcdf(analysis_container_path(results, "hard"), engine="h5netcdf")
    return study


def _selected(output="fit", **sel):
    return P.DataRef(analysis="variants", output=output, sel={k: P.Argument(name=k, value=v) for k, v in sel.items()})


def _variant(name, color, **slots):
    used = _selected(variant=name)
    return P.Layer(
        used=used, label="{variant}", label_used=used, mark="line", encoding={"x": "x"}, style=P.Style(color=color), **slots
    )


def _with_key(legend, **curves):
    layers = [_variant("EI-tuning", "#87ceeb"), _variant("E-tuning", "#ff0000")]
    panels = {
        "K": P.Panel(panel_key="K", kind="legend", legend=legend),
        "a": P.Panel(panel_key="a", kind="cartesian", layers=layers, **curves),
    }
    return P.Figure(name="k", layout="Ka", panels=panels)


def test_a_title_reads_its_fields_from_the_bound_result(variants):
    """A heading names the entry the result was computed at, so it cannot say another."""
    ax = _axes(variants, [_line()], title="Hard problem (Q#{question:.0f})", title_used=P.DataRef(analysis="hard"))
    assert ax.get_title() == "Hard problem (Q#18)"


def test_a_title_binding_without_a_title_is_refused(variants):
    """The binding fills fields, so it has nothing to say alone."""
    with pytest.raises(ValueError, match="`title_used`"):
        _axes(variants, [_line()], title_used=P.DataRef(analysis="hard"))


def test_a_label_prints_the_label_it_selects(variants):
    """A field naming a selected dimension prints the text the container holds there, and for a number the sampled value the selection found."""
    near = _selected("dose", level=0.04)
    layers = [
        _variant("E-tuning", "#ff0000"),
        P.Layer(used=near, label="{level:g}", label_used=near, mark="line", encoding={"x": "x"}),
    ]
    ax = _axes(variants, layers, legend=True)
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["E-tuning", "0.05"]


def test_a_free_standing_key_takes_its_entries_from_the_marks(variants):
    """The key's labels and colours are those of the marks in the panel it names, in the order asked for."""
    fig = render(
        _with_key(P.Legend(panels=["a"], order=["E-tuning"], title="variant")), str(variants), str(variants / "k.png")
    )
    key, panel = (next(a for a in fig.axes if a.get_label() == k) for k in "Ka")
    legend = key.get_legend()
    assert [t.get_text() for t in legend.get_texts()] == ["E-tuning", "EI-tuning"]
    assert [to_rgba(h.get_color()) for h in legend.legend_handles] == [to_rgba("#ff0000"), to_rgba("#87ceeb")]
    assert legend.get_title().get_text() == "variant"
    assert panel.get_legend() is None


def _key_texts(figure, root):
    """The entries of the free-standing key *figure* draws in its slot ``K``."""
    fig = render(figure, str(root), str(root / "k.png"))
    legend = next(a for a in fig.axes if a.get_label() == "K").get_legend()
    return legend and [t.get_text() for t in legend.get_texts()]


def test_a_free_standing_key_is_ordered_by_a_label_as_written(variants):
    """`order` names a label as the spec writes it, in a key of its own as in a panel's own key."""
    figure = _with_key(P.Legend(panels=["a"], order=["{variant}"]))
    figure.panels["a"].layers.insert(0, _line(label="loss"))
    assert _key_texts(figure, variants) == ["EI-tuning", "E-tuning", "loss"]


def test_a_free_standing_key_holds_the_marks_of_a_second_axis(variants):
    """A panel's own key holds the marks of both its axes, and so does a key standing apart."""
    figure = _with_key(P.Legend(panels=["a"]))
    figure.panels["a"].layers[1].twin = True
    assert _key_texts(figure, variants) == ["EI-tuning", "E-tuning"]


def test_a_free_standing_key_of_a_panel_not_computed_yet_leaves_the_figure_standing(variants):
    """The panel draws its placeholder and has no marks to key, which a partly run study must survive."""
    figure = _with_key(P.Legend(panels=["a"]), placeholder="pending")
    absent = P.DataRef(analysis="absent", output="fit")
    figure.panels["a"].layers = [P.Layer(used=absent, label="fit", mark="line", encoding={"x": "x"})]
    assert _key_texts(figure, variants) is None


def test_two_marks_printing_one_label_are_keyed_once_each_under_an_order(variants):
    used = _selected(variant="E-tuning")
    layers = [
        _variant("E-tuning", "#ff0000"),
        P.Layer(used=used, label="{variant}", label_used=used, mark="scatter", encoding={"x": "x"}),
    ]
    ax = _axes(variants, layers, legend=P.Legend(order=["{variant}"]))
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["E-tuning", "E-tuning"]


@pytest.mark.parametrize(
    ("legend", "match"),
    [
        (P.Legend(panels=["a"], labels=["EI-tuning", "E-tuning"]), "`labels` beside it"),
        (P.Legend(panels=["a"], colors=["red"]), "`colors` beside it"),
        (P.Legend(panels=["b"]), "not panels that draw marks"),
        (P.Legend(panels=["K"]), "not panels that draw marks"),
    ],
)
def test_a_key_naming_panels_is_refused_beside_typed_entries_or_an_unknown_panel(variants, legend, match):
    """What the marks do not decide would be ignored or guessed."""
    with pytest.raises(ValueError, match=match):
        render(_with_key(legend), str(variants), str(variants / "k.png"))


def test_the_bindings_of_a_title_and_of_keyed_labels_are_inputs_of_the_figure(variants):
    """A workflow stages what a title and a label read, as it does what a layer draws."""
    from tvbo.run.workflow.kit.figures import _figure_bindings

    figure = _with_key(P.Legend(panels=["a"]), title="Q#{question:.0f}", title_used=P.DataRef(analysis="hard"))
    assert {str(ref.analysis) for ref in _figure_bindings(figure)} == {"variants", "hard"}
