# Copyright © 2026 Charité Universitätsmedizin Berlin — Brain Simulation Section.
# SPDX-License-Identifier: EUPL-1.2

"""The `detail` encoding: one line per entry of a dimension, in one colour and under one legend entry."""

from __future__ import annotations

import ast

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
import xarray as xr

import tvbo.datamodel.pydantic as P
from tvbo.adapters import bsplot
from tvbo.data.dataref import resolve_dim


@pytest.fixture
def container(tmp_path):
    """Three regions' traces over time, as a run writes them."""
    t = np.linspace(0.0, 100.0, 51)
    values = np.sin(t[:, None] / 10.0 + np.arange(3))
    ds = xr.Dataset({"eeg": (("time", "node"), values)}, coords={"time": t, "node": ["a", "b", "c"]})
    path = tmp_path / "exp-1_result.h5"
    ds.to_netcdf(path, engine="h5netcdf")
    return path


def _figure(container, mark="line", **encoding):
    layer = P.Layer(
        used=P.DataRef(iri=str(container), output="eeg"), mark=mark, label="regions", encoding=P.Encoding(**encoding)
    )
    return P.Figure(name="detail", layout="a", panels={"a": P.Panel(panel_key="a", kind="cartesian", layers=[layer])})


def _defined(code: str, *names: str) -> dict:
    """The emitted functions *names*, executed into one namespace beside the readers they call."""
    namespace = {"np": np, "_resolve_dim": resolve_dim, "_channel": lambda ds, da, name, axis=0: np.asarray(da[name].values)}
    for name in names:
        source = code[code.index(f"def {name}(") :]
        exec(source[: source.index("\n\n\n")], namespace)
    return namespace


def test_a_detail_layer_draws_one_line_per_entry_in_one_colour_under_one_entry(container):
    code = bsplot.render_code(_figure(container, x="time", detail="node"), container.parent, "out.png")
    ast.parse(code)
    assert "'node'" in code[code.index("def _panel_a(") :]
    lines = _defined(code, "_along", "_lines")["_lines"]
    fig, ax = plt.subplots()
    da = xr.open_dataset(container)["eeg"]
    lines(ax, None, da, "time", "node", label="regions")
    assert len(ax.lines) == 3
    assert len({line.get_color() for line in ax.lines}) == 1, "the group shares the first line's colour"
    assert [h.get_label() for h in ax.get_legend_handles_labels()[0]] == ["regions"]
    plt.close(fig)


def test_a_detail_layer_renders(container):
    out = container.parent / "out.png"
    bsplot.render(_figure(container, x="time", detail="node"), container.parent, str(out))
    assert out.is_file()


def test_detail_is_refused_on_a_mark_that_draws_no_lines(container):
    with pytest.raises(ValueError, match="only a `line` layer of a 2-D panel"):
        bsplot.build_context(_figure(container, mark="scatter", x="time", detail="node"), container.parent, "out.png")
