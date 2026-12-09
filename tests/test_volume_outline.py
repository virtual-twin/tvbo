"""A glass brain drawn in a paper's outline ink and weight, and the regions below its scale set apart in their own colour.

Self-contained: a two-region synthetic atlas and container in ``tmp_path``, rendered under Agg.
"""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr
from matplotlib.colors import to_rgba
from matplotlib.patches import PathPatch

import tvbo.datamodel.pydantic as P
from tvbo.adapters import bsplot


@pytest.fixture
def study(tmp_path):
    """A two-region atlas in MNI millimetres and a value per region, `seed` far below `target`."""
    import nibabel as nib
    import yaml

    from tvbo.data.dataref import analysis_container_path
    from tvbo.utils.study_layout import study_path

    seg = np.zeros((20, 24, 20), dtype=np.int16)
    seg[3:9, 6:18, 6:14] = 1
    seg[11:17, 6:18, 6:14] = 2
    affine = np.diag([8.0, 8.0, 8.0, 1.0])
    affine[:3, 3] = [-80.0, -110.0, -60.0]
    nib.save(nib.Nifti1Image(seg, affine), str(tmp_path / "atlas-two_dseg.nii.gz"))
    entities = {"seed": {"originalLookupLabel": 1}, "target": {"originalLookupLabel": 2}}
    (tmp_path / "atlas-two_dseg.yaml").write_text(yaml.safe_dump({"terminology": {"entities": entities}}))

    results = study_path("results", root=tmp_path)
    results.mkdir(parents=True)
    xr.Dataset({"distance": ("region", [0.5, 2.0])}, coords={"region": ["seed", "target"]}).to_netcdf(
        analysis_container_path(results, "distances"), engine="h5netcdf"
    )
    return tmp_path


def _axes(study, **volume):
    layer = P.Layer(used=P.DataRef(analysis="distances", output="distance"))
    panel = P.Panel(
        panel_key="a",
        kind="volume",
        layers=[layer],
        volume=P.Volume(atlas="atlas-two_dseg.yaml", view="coronal", vmin=1.0, vmax=2.0, **volume),
    )
    return bsplot.render(P.Figure(name="v", layout="a", panels={"a": panel}), str(study), str(study / "out.png")).axes[0]


def _outline(ax):
    return [p for p in ax.patches if isinstance(p, PathPatch)]


def test_the_outline_takes_its_declared_ink_and_weight(study):
    """Every stroke of the brain outline is drawn in the declared colour at the declared weight."""
    strokes = _outline(_axes(study, outline_color="#000000", outline_width=0.4))
    assert strokes
    assert {to_rgba(p.get_edgecolor()) for p in strokes} == {to_rgba("#000000")}
    assert [p.get_linewidth() for p in strokes] == pytest.approx([0.4] * len(strokes))


def test_an_undeclared_outline_keeps_the_backend_weights(study):
    """Unset, the rim and the sulci keep their own weights."""
    assert len({p.get_linewidth() for p in _outline(_axes(study))}) > 1


def test_a_region_below_the_scale_takes_the_under_colour(study):
    """The colour map paints values under `vmin` in the declared colour; unset it paints them in its lowest colour."""
    (image,) = _axes(study, under_color="#c0c0c0").images
    assert image.cmap.get_under() == pytest.approx(to_rgba("#c0c0c0"))
    (plain,) = _axes(study).images
    assert plain.cmap.get_under() == pytest.approx(plain.cmap(0.0))
