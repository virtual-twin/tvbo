"""What a key and a label print: an entry keyed by its marker alone, a legend label and an annotation formatted from the outputs of a result, and one framed box holding several numbers.

Self-contained: a synthetic container in ``tmp_path``, rendered under Agg.
"""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr
from matplotlib.colors import to_rgba

import tvbo.datamodel.pydantic as P
from tvbo.adapters import bsplot


@pytest.fixture
def study(tmp_path):
    """A loss trajectory, and an analysis holding three correlations by score."""
    from tvbo.data.dataref import analysis_container_path
    from tvbo.utils.study_layout import study_path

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
    return bsplot.render(_figure(layers, **panel), str(study), str(study / "out.png")).axes[0]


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
    """Named fields print several outputs of one result in one label, framed in the ink as a key is."""
    import matplotlib.pyplot as plt

    note = P.Annotation(
        text="$\\rho_P = {rho_p:.2f}$ $\\rho_S = {rho_s:.2f}$", used=P.DataRef(analysis="scores"), x=0.3, y=0.8, frame=True
    )
    ax = _axes(study, [_line()], annotations=[note])
    (text,) = [t for t in ax.texts if "rho" in t.get_text()]
    assert text.get_text() == "$\\rho_P = 0.60$ $\\rho_S = 0.55$"
    box = text.get_bbox_patch()
    assert to_rgba(box.get_edgecolor()) == pytest.approx(to_rgba(plt.rcParams["axes.edgecolor"]))
    assert box.get_linewidth() == pytest.approx(plt.rcParams["axes.linewidth"])


def test_a_caption_reads_named_fields_as_the_panel_does(study):
    """The composed caption fills the same named fields from the same result."""
    note = P.Annotation(
        text="Correlations {rho_p:.2f} and {rho_s:.2f}.", used=P.DataRef(analysis="scores"), placement="caption"
    )
    caption = bsplot.compose_caption(_figure([_line()], annotations=[note]), base_dir=str(study))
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
        bsplot.render_code(figure, str(study))


def test_an_order_on_a_free_standing_key_is_refused(study):
    """A `kind: legend` panel lists its labels in the order written, so an `order` would reorder nothing."""
    legend = {"labels": ["a", "b"], "order": ["b"]}
    figure = P.Figure(name="l", layout="a", panels={"a": P.Panel(panel_key="a", kind="legend", legend=legend)})
    with pytest.raises(ValueError, match="`order`"):
        bsplot.render_code(figure, str(study))


def test_a_label_binding_is_a_dependency_of_the_figure():
    """The workflow waits for the result a key entry prints, as it waits for the result a layer plots."""
    from tvbo.adapters.figure_workflow import _panel_bindings

    used = P.DataRef(analysis="scores")
    panel = _figure([_line(label="{spearman:.2f}", label_used=used)], legend=True).panels["a"]
    assert used in _panel_bindings(panel)
