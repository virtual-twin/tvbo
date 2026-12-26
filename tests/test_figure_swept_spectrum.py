"""A line layer drawn against a coordinate that varies along several axes, such as the `frequency` of spectra swept over their sampling rate, which lies on (`fs`, `frequency_index`): each line takes its own abscissa where a channel or a selection leaves the coordinate one axis, and is refused where it would leave several, which matplotlib would pair column by column.

Self-contained: a synthetic container in ``tmp_path``, rendered under Agg.
"""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

import tvbo.specify.datamodel.pydantic as P
from tvbo.report.figures import bsplot

RATES, NFFT = [100.0, 200.0, 300.0], 16


@pytest.fixture
def study(tmp_path):
    """Spectra of two nodes at three sampling rates and one FFT length, laid out by bin with each rate's frequencies as the coordinate `frequency`, and the last rate's last bin padded."""
    from tvbo.specify.sources.dataref import analysis_container_path
    from tvbo.specify.sources.study_layout import study_path

    bins = NFFT // 2 + 1
    frequency = np.array([np.arange(bins) * fs / NFFT for fs in RATES])
    frequency[-1, -1] = np.nan
    power = np.ones((len(RATES), bins, 2)) * np.arange(1, len(RATES) + 1)[:, None, None]
    power[-1, -1] = np.nan
    ds = xr.Dataset(
        {"spectrum": (("fs", "frequency_index", "node"), power)},
        coords={"fs": RATES, "node": ["L", "R"], "frequency": (("fs", "frequency_index"), frequency)},
    )
    results = study_path("results", root=tmp_path)
    results.mkdir(parents=True)
    ds.to_netcdf(analysis_container_path(results, "spectra"), engine="h5netcdf")
    return tmp_path


def _figure(encoding, sel):
    layer = P.Layer(used=P.DataRef(analysis="spectra", output="spectrum", sel=sel), mark="line", encoding=encoding)
    return P.Figure(name="s", layout="a", panels={"a": P.Panel(panel_key="a", kind="cartesian", layers=[layer])})


def test_one_line_per_rate_against_its_own_frequencies(study):
    """Coloured by rate, each line is drawn against the frequencies of its own rate."""
    ax = bsplot.render(_figure({"x": "frequency", "color": "fs"}, {"node": "L"}), str(study), str(study / "out.png")).axes[0]
    assert len(ax.lines) == len(RATES)
    for line, fs in zip(ax.lines, RATES, strict=True):
        np.testing.assert_allclose(line.get_xdata()[:-1], np.arange(NFFT // 2) * fs / NFFT)


def test_a_rate_selected_draws_its_spectrum_against_its_frequencies(study):
    """Selected at one rate, the coordinate lies on one axis and the layer draws that rate's spectrum in Hz."""
    ax = bsplot.render(_figure({"x": "frequency"}, {"node": "L", "fs": 200.0}), str(study), str(study / "out.png")).axes[0]
    assert len(ax.lines) == 1
    np.testing.assert_allclose(ax.lines[0].get_xdata(), np.arange(NFFT // 2 + 1) * 200.0 / NFFT)


@pytest.mark.parametrize(
    ("encoding", "sel"),
    [({"x": "frequency"}, {"node": "L"}), ({"x": "frequency", "color": "node"}, None)],
    ids=["plain", "colour-other-axis"],
)
def test_an_abscissa_left_on_several_axes_is_refused(study, encoding, sel):
    """Neither selected nor split by rate, each line's abscissa would run across the rates, so the layer is refused naming the coordinate and its axes."""
    with pytest.raises(ValueError, match=r"'frequency' varies along \('fs', 'frequency_index'\)"):
        bsplot.render(_figure(encoding, sel), str(study), str(study / "out.png"))
