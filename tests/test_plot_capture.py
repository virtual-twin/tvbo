# Copyright © 2024 Charité Universitätsmedizin Berlin.
# SPDX-License-Identifier: EUPL-1.2

"""The headless-capture recipe behind an ``image`` panel, tested without launching a browser."""

import os

import pytest

from tvbo.report.figures.bsplot import _recipe_dict
from tvbo.report.plot.capture import PROGRAMS, _recipe, _url, capture, is_stale


class _Spec:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


def test_recipe_keeps_only_the_options_a_spec_sets():
    assert _recipe(_Spec(width=800, height=None, warmup=1.5)) == {"width": 800, "warmup": 1.5}
    assert _recipe({"device_scale_factor": 4.0, "clip": None}) == {"device_scale_factor": 4.0}
    assert _recipe(None) == {}


def test_recipe_dict_reports_an_unset_recipe_as_none():
    """The panel context carries None rather than an empty dict, so a spec without a recipe cannot look like one with an empty one."""
    assert _recipe_dict(None) is None
    assert _recipe_dict(_Spec(width=None)) is None
    assert _recipe_dict({"width": 800}) == {"width": 800}


def test_a_local_source_resolves_against_the_spec_directory(tmp_path):
    page = tmp_path / "page.html"
    page.write_text("<p>hi</p>")
    url, local = _url("page.html", base_dir=tmp_path)
    assert url.startswith("file://") and url.endswith("/page.html")
    assert local == tmp_path / "page.html"
    assert _url("https://example.org/a", base_dir=tmp_path) == ("https://example.org/a", None)


def test_a_local_source_keeps_its_query_on_the_url_and_off_the_file(tmp_path):
    """One page captured in two states: the query reaches the page, and staleness still follows the one file."""
    (tmp_path / "page.html").write_text("<p>hi</p>")
    url, local = _url("page.html?join=0", base_dir=tmp_path)
    assert url.startswith("file://") and url.endswith("/page.html?join=0")
    assert local == tmp_path / "page.html"


def test_staleness_follows_the_source(tmp_path):
    """Staleness compares modification times, so the test states them rather than racing the filesystem clock, whose tick can give a capture and a page edited right after it the same mtime."""
    source, out = tmp_path / "page.html", tmp_path / "shot.png"
    source.write_text("<p>hi</p>")
    assert is_stale(out, source), "a capture that was never taken is stale"
    out.write_bytes(b"png")
    os.utime(source, (1000, 1000))
    os.utime(out, (2000, 2000))
    assert not is_stale(out, source)
    os.utime(source, (3000, 3000))
    assert is_stale(out, source), "editing the page must re-render the capture"


def test_capture_skips_a_fresh_output_without_needing_a_browser(tmp_path):
    """The staleness check runs before playwright is imported, so a build over unchanged pages launches nothing."""
    from tvbo.report.plot.capture import recipe_sidecar

    source, out = tmp_path / "page.html", tmp_path / "shot.png"
    source.write_text("<p>hi</p>")
    out.write_bytes(b"png")
    recipe_sidecar(out).write_text("{}")
    assert capture("page.html", out, base_dir=tmp_path) == out


def test_a_script_source_is_run_with_the_path_to_write(tmp_path):
    """A panel drawn by the study's own code names its script as the source: the script writes the file, and runs again only once it is newer than what it wrote."""
    script, out = tmp_path / "draw.py", tmp_path / "panels" / "drawn.png"
    script.write_text("import sys, pathlib\npathlib.Path(sys.argv[1]).write_text(pathlib.Path.cwd().name)\n")
    assert capture("draw.py", out, base_dir=tmp_path) == out
    assert out.read_text() == tmp_path.name, "the script runs in its own directory and writes the path it is given"
    out.write_text("kept")
    os.utime(script, (1000, 1000))
    capture("draw.py", out, base_dir=tmp_path)
    assert out.read_text() == "kept", "an output newer than its script is not drawn again"


def test_a_script_that_writes_nothing_fails_rather_than_leave_the_last_drawing(tmp_path):
    """A rerun script that exits cleanly without writing its path is an error, and the drawing it should have replaced is gone."""
    (tmp_path / "draw.py").write_text("pass\n")
    out = tmp_path / "drawn.png"
    out.write_text("old")
    with pytest.raises(FileNotFoundError, match="did not write"):
        capture("draw.py", out, base_dir=tmp_path, force=True)
    assert not out.exists()


def test_a_missing_script_fails_even_when_its_drawing_exists(tmp_path):
    """A misspelled script source is an error, not a reason to keep placing the drawing it can no longer redraw."""
    out = tmp_path / "drawn.png"
    out.write_text("old")
    with pytest.raises(FileNotFoundError, match="does not exist"):
        capture("drw.py", out, base_dir=tmp_path)


@pytest.mark.parametrize(
    ("name", "body", "mode"),
    [
        ("draw.sh", 'printf drawn > "$1"\n', 0o644),
        ("draw", '#!/bin/sh\nprintf drawn > "$1"\n', 0o755),
    ],
    ids=["by-suffix", "executable"],
)
def test_a_script_in_another_language_is_run_with_the_path_to_write(tmp_path, name, body, mode):
    """A script that is not Python runs under the program its suffix names, or on its own when it is executable, so its shebang picks the language."""
    script, out = tmp_path / name, tmp_path / "drawn.png"
    script.write_text(body)
    script.chmod(mode)
    assert capture(name, out, base_dir=tmp_path) == out
    assert out.read_text() == "drawn"


def test_a_script_that_fails_or_cannot_run_says_why(tmp_path, monkeypatch):
    """A failing script is refused with the end of what it printed, and a script whose program is not on this machine with that program's name."""
    (tmp_path / "draw.py").write_text("print('no data for panel b')\nraise SystemExit(3)\n")
    with pytest.raises(RuntimeError, match="no data for panel b"):
        capture("draw.py", tmp_path / "drawn.png", base_dir=tmp_path)
    (tmp_path / "draw.r").write_text("")
    monkeypatch.setitem(PROGRAMS, ".r", "no-such-program")
    with pytest.raises(FileNotFoundError, match="no-such-program is not on this machine"):
        capture("draw.r", tmp_path / "drawn.png", base_dir=tmp_path)


def test_a_source_that_is_neither_a_page_nor_a_runnable_script_is_refused(tmp_path):
    """A local file with no known program and no executable bit is an error naming both ways out, not a page screenshotted as text."""
    (tmp_path / "draw.txt").write_text("nothing to run\n")
    with pytest.raises(ValueError, match="neither a page"):
        capture("draw.txt", tmp_path / "drawn.png", base_dir=tmp_path)


def test_svg_is_refused_rather_than_silently_rasterised(tmp_path):
    (tmp_path / "page.html").write_text("<p>hi</p>")
    with pytest.raises(ValueError, match="cannot emit SVG"):
        capture("page.html", tmp_path / "out.svg", {"format": "svg"}, base_dir=tmp_path, force=True)


def test_an_authored_description_replaces_the_image_panels_filename():
    """A caption says what the panel shows; the file it was rendered from is provenance and only stands in when nothing was written."""
    from tvbo.report.figures.bsplot import compose_caption
    from tvbo.specify.datamodel import Figure

    def caption(**said):
        return compose_caption(
            Figure(name="f", layout="a", panels={"a": {"kind": "image", "source": "full-graph.html", **said}})
        )

    assert caption() == "**(a)** rendered from full-graph.html."
    assert caption(description="Both resources at full size.") == "**(a)** Both resources at full size."


def test_changing_the_recipe_restales_an_untouched_page(tmp_path):
    """The recipe decides what the file is: a new device_scale_factor or viewport must re-render, or the spec and the committed raster disagree."""
    from tvbo.report.plot.capture import recipe_sidecar

    source, out = tmp_path / "page.html", tmp_path / "shot.png"
    source.write_text("<p>hi</p>")
    out.write_bytes(b"png")
    recipe_sidecar(out).write_text('{"width": 1000, "height": 1000}')
    assert not is_stale(out, source, {"width": 1000, "height": 1000})
    assert is_stale(out, source, {"width": 1000, "height": 1180})
    assert is_stale(out, source, {}), "a capture with no recorded recipe cannot be shown to match one"
