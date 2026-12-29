"""A heatmap of a sweep on one node paints the swept plane: the length-1 axes no channel names are dropped, as they are for a line, and a third axis that carries values is still refused."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
import xarray as xr

import tvbo.specify.datamodel.pydantic as P
from tvbo.report.figures.script import render


def _draw(root, nodes):
    """The colours of a heatmap of ``v`` over `p` and `C`, stored with a state axis of length 1 and *nodes* nodes."""
    from tvbo.specify.sources.containers import analysis_container_path
    from tvbo.specify.sources.study_layout import study_path

    values = np.arange(6.0 * nodes).reshape(2, 3, 1, nodes)
    results = study_path("results", root=root)
    results.mkdir(parents=True)
    ds = xr.Dataset({"v": (("p", "C", "variable", "node"), values)}, coords={"p": [0.0, 1.0], "C": [1.0, 2.0, 3.0]})
    ds.to_netcdf(analysis_container_path(results, "sweep"), engine="h5netcdf")
    layer = P.Layer(used=P.DataRef(analysis="sweep", output="v"), encoding=P.Encoding(x="p", y="C"))
    figure = P.Figure(
        name="m", layout="a", panel_numbers=False, panels={"a": P.Panel(panel_key="a", kind="heatmap", layers=[layer])}
    )
    fig = render(figure, str(root), str(root / "out.png"))
    return np.asarray(fig.axes[0].collections[0].get_array()).reshape(3, 2)


def test_length_one_axes_are_dropped(tmp_path):
    np.testing.assert_array_equal(_draw(tmp_path, 1), np.arange(6.0).reshape(2, 3).T)
    plt.close("all")


def test_an_axis_that_carries_values_is_not(tmp_path):
    with pytest.raises((TypeError, ValueError)):
        _draw(tmp_path, 2)
    plt.close("all")
