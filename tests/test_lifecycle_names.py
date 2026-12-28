"""The lifecycle wheel's stage names bent along the ring: ``wheel(names="arc")``."""

import re

import pytest

from tvbo.report.plot import lifecycle


def view(svg: str) -> tuple[float, ...]:
    return tuple(float(v) for v in re.search(r'viewBox="([^"]+)"', svg).group(1).split())


def test_arc_names_run_on_the_ring_and_the_canvas_fits_their_circle():
    svg = lifecycle.wheel(names="arc")
    r = lifecycle.R_NAME + lifecycle.NAME_PX
    assert view(svg) == pytest.approx(
        (lifecycle.C - r, lifecycle.C - lifecycle.R_RIM - lifecycle.NAME_PX, 2 * r, lifecycle.R_RIM + lifecycle.NAME_PX + r),
        abs=0.5,
    )
    for number, (stage, entry) in enumerate(lifecycle.stages().items(), start=1):
        assert (
            f'<textPath href="#name-{stage}" startOffset="50%" text-anchor="middle">{number} {entry["name"]}</textPath>' in svg
        )
    assert not re.search(r'class="name lbl-\w+" x=', svg)


def test_lower_names_hang_from_the_ring_by_their_capitals():
    svg = lifecycle.wheel(names="arc")
    _, _, mids = lifecycle._layout([{"stage": s} for s in lifecycle.stages()])
    for stage, mid in mids.items():
        track = re.search(rf'<path id="name-{stage}" fill="none" d="M ([\d.]+) ([\d.]+) A ([\d.]+)', svg)
        lower = 90 < mid % 360 < 270
        assert float(track.group(3)) == pytest.approx(lifecycle.R_NAME + lower * lifecycle.CAP * lifecycle.NAME_PX)


def test_the_title_runs_on_a_circle_outside_the_names_at_their_size():
    svg = lifecycle.wheel(names="arc")
    size = {cls: re.search(rf"\.{cls}\{{[^}}]*font-size:(\d+)px", svg).group(1) for cls in ("name", "title")}
    assert size["name"] == size["title"] == str(lifecycle.NAME_PX)
    track = re.search(r'<path id="title-track" fill="none" d="M ([\d.]+) ([\d.]+) A ([\d.]+)', svg)
    assert float(track.group(3)) == pytest.approx(lifecycle.R_RIM) and lifecycle.R_RIM > lifecycle.R_NAME + lifecycle.NAME_PX


@pytest.mark.parametrize("kwargs", [{"band": "numbers"}, {"briefs": True}, {"bands": ["initial"]}, {"names": "spiral"}])
def test_arc_names_refuse_what_they_cannot_draw(kwargs):
    with pytest.raises(ValueError, match="names"):
        lifecycle.wheel(**{"names": "arc", **kwargs})
