"""`color: atlas` paints each parcel in the colour its atlas states, also from a GIFTI label file, and never leaves a face undrawn."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pytest

pytest.importorskip("bsplot")

from tvbo.report.figures import surfaces
from tvbo.report.figures.surfaces import _NO_PARCEL, surface_panel

VERTICES = np.array([[0.0, y, z] for z in range(3) for y in range(4)])
FACES = np.array(
    [[a, b, c] for z in range(2) for y in range(3) for i in [4 * z + y] for a, b, c in ((i, i + 5, i + 1), (i, i + 4, i + 5))]
)
LABELS = np.array([0, 0, 3, 3] * 3)
"""The region of each vertex: none in the first two columns, region 3 in the others."""
RED = (0.8, 0.1, 0.2, 1.0)


def _write(folder, labels=LABELS, rgba=RED):
    """A label file of the test mesh whose table names label 0 and region 3, and no region 1 or 2."""
    table = nib.gifti.GiftiLabelTable()
    for key, name, colour in ((0, "???", (1.0, 1.0, 1.0, 0.0)), (3, "L_V1_ROI", rgba)):
        label = nib.gifti.GiftiLabel(key, *colour)
        label.label = name
        table.labels.append(label)
    data = nib.gifti.GiftiDataArray(labels.astype(np.int32), intent="NIFTI_INTENT_LABEL")
    nib.save(nib.gifti.GiftiImage(labeltable=table, darrays=[data]), folder / "areas.label.gii")
    return folder


def _drawn(monkeypatch, base, **opts):
    """The arguments `bsplot.plot_surf` gets and the collection it draws, for the test mesh seen from the left."""
    import bsplot

    real, seen = bsplot.plot_surf, {}
    monkeypatch.setattr(surfaces, "_surface_mesh", lambda ctx: (VERTICES, FACES))
    monkeypatch.setattr(
        bsplot, "plot_surf", lambda **kwargs: seen.update(kwargs, drawn=real(**kwargs, show_back=True, shade_intensity=0.0))
    )
    fig, ax = plt.subplots()
    surface_panel(
        fig, ax, {"opts": {"color": "atlas", "surface_atlas": "areas.label.gii", **opts}, "layers": [], "base_dir": str(base)}
    )
    plt.close(fig)
    return seen


def test_a_label_file_supplies_the_colours_of_its_own_table(monkeypatch, tmp_path):
    seen = _drawn(monkeypatch, _write(tmp_path))
    colour_of = {label: seen["parcel_cmap"][parcel] for label, parcel in zip(LABELS, seen["parcel"], strict=True)}
    np.testing.assert_allclose(colour_of[3], RED, atol=1e-6)
    assert colour_of[0] == _NO_PARCEL


@pytest.mark.parametrize("without_region", [0, -1, 2], ids=["label 0", "negative label", "label the table skips"])
def test_every_face_is_drawn_in_one_of_the_two_colours(monkeypatch, tmp_path, without_region):
    seen = _drawn(monkeypatch, _write(tmp_path, np.where(LABELS == 3, 3, without_region)))
    colours, corners = np.asarray(seen["drawn"].get_facecolor()), 3
    assert len(colours) in (len(FACES), corners * len(FACES)), "a face without a region is drawn too"
    expected = np.array([RED, _NO_PARCEL])
    assert (np.abs(colours[:, None] - expected).max(-1).min(1) < 1e-6).all(), "no face takes a colour between two parcels"


@pytest.mark.parametrize(
    ("rgba", "drawn"), [((0.8, 0.1, 0.2, None), RED), ((None, None, None, None), _NO_PARCEL)], ids=["no alpha", "no colour"]
)
def test_a_colour_the_table_states_in_part(monkeypatch, tmp_path, rgba, drawn):
    path = str(_write(tmp_path) / "areas.label.gii")
    image = nib.load(path)
    region = image.labeltable.labels[1]
    region.red, region.green, region.blue, region.alpha = rgba
    monkeypatch.setattr(nib, "load", lambda _path: image)
    seen = _drawn(monkeypatch, tmp_path)
    np.testing.assert_allclose(seen["parcel_cmap"][seen["parcel"][LABELS == 3][0]], drawn, atol=1e-6)


def test_a_label_file_of_one_hemisphere_is_refused_for_both(monkeypatch, tmp_path):
    with pytest.raises(ValueError, match="one hemisphere"):
        _drawn(monkeypatch, _write(tmp_path), hemi="both")
