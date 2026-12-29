"""``tvbo figure ab``: one A/B composite per figure that names its published original, the original on the left."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from typer.testing import CliRunner

from tvbo.cli import app
from tvbo.report.figures.comparisons import credit

RECIPE = """\
tvbo_class: tvbo:SimulationStudy
citekey: Toy2000
title: A study with one figure of a published one and one of its own
authors: [Ada Lovelace, Charles Babbage]
year: 2000
figures:
  - name: fig-1_desc-reproduced
    reference_image: sourcedata/original_study/img/fig_01.png
    layout: a
    panels: {a: {kind: cartesian}}
  - name: fig-X1_desc-ours
    layout: a
    panels: {a: {kind: cartesian}}
"""


def _image(path: Path, size: tuple[int, int], colour: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, colour).save(path)


@pytest.fixture
def study(tmp_path):
    """A study root whose reproduced figure is rendered (red) beside its published original (blue)."""
    root = tmp_path / "Toy2000"
    root.mkdir()
    (root / "dataset_description.json").write_text(json.dumps({"Name": "Toy2000", "DatasetType": "study"}))
    (root / "Toy2000.yaml").write_text(RECIPE)
    _image(root / "sourcedata/original_study/img/fig_01.png", (400, 200), "blue")
    _image(root / "docs/figures/fig-1_desc-reproduced.png", (300, 150), "red")
    return root


def test_the_composite_puts_the_original_left_and_ours_right_in_the_restricted_directory(study):
    result = CliRunner().invoke(app, ["figure", "ab", str(study / "Toy2000.yaml")])
    assert result.exit_code == 0, result.output
    composite = study / "sourcedata/original_study/fig_comparisons/fig-1_desc-reproduced_ab.png"
    assert composite.is_file()
    pixels = np.asarray(Image.open(composite).convert("RGB")).astype(int)
    middle = pixels[pixels.shape[0] // 2]
    left, right = middle[: len(middle) // 2], middle[len(middle) // 2 :]
    assert ((left[:, 2] > 200) & (left[:, 0] < 50)).any() and not ((left[:, 0] > 200) & (left[:, 2] < 50)).any()
    assert ((right[:, 0] > 200) & (right[:, 2] < 50)).any()
    assert "no published counterpart: fig-X1_desc-ours" in result.output
    assert "QUARTO_DOCUMENT_FILE" not in os.environ  # the internal-build marker never outlives the command


def test_the_composite_does_not_depend_on_the_styles_the_process_has_loaded(study):
    """A figure render loads bsplot's style sheet into the process; the composite is drawn on matplotlib's defaults either way."""
    import matplotlib

    composite = study / "sourcedata/original_study/fig_comparisons/fig-1_desc-reproduced_ab.png"
    assert CliRunner().invoke(app, ["figure", "ab", str(study / "Toy2000.yaml")]).exit_code == 0
    plain = composite.read_bytes()
    with matplotlib.rc_context({"font.size": 30.0, "savefig.bbox": "tight", "figure.dpi": 300.0}):
        assert CliRunner().invoke(app, ["figure", "ab", str(study / "Toy2000.yaml")]).exit_code == 0
    assert composite.read_bytes() == plain


def test_naming_a_figure_without_a_reference_image_is_refused(study):
    result = CliRunner().invoke(app, ["figure", "ab", str(study / "Toy2000.yaml"), "--figure", "fig-X1_desc-ours"])
    assert result.exit_code != 0
    assert "fig-X1_desc-ours declares no `reference_image:`" in result.output


def test_a_study_with_no_reference_image_is_refused(study):
    (study / "Toy2000.yaml").write_text(RECIPE.replace("    reference_image: sourcedata/original_study/img/fig_01.png\n", ""))
    result = CliRunner().invoke(app, ["figure", "ab", str(study / "Toy2000.yaml")])
    assert result.exit_code != 0
    assert "no figure declares a `reference_image:`" in result.output


def test_an_unrendered_figure_or_a_missing_original_fails(study):
    (study / "docs/figures/fig-1_desc-reproduced.png").unlink()
    result = CliRunner().invoke(app, ["figure", "ab", str(study / "Toy2000.yaml")])
    assert result.exit_code == 1
    assert "fig-1_desc-reproduced: not rendered" in result.output
    (study / "sourcedata/original_study/img/fig_01.png").unlink()
    result = CliRunner().invoke(app, ["figure", "ab", str(study / "Toy2000.yaml")])
    assert result.exit_code == 1
    assert "reference_image" in result.output and "does not exist" in result.output


def test_the_credit_is_the_figures_acknowledgement_else_the_studys_authors():
    from tvbo.specify import datamodel as dm

    study = dm.SimulationStudy(citekey="Toy2000", authors=["Ada Lovelace", "Charles Babbage"], year=2000)
    figure = dm.Figure(name="fig-1_desc-x")
    assert credit(figure, study) == "Ada Lovelace et al. 2000 (c)"
    figure = dm.Figure(
        name="fig-1_desc-x",
        provenance=dm.Provenance(how_to_acknowledge=["Reproduced from Lovelace 2000"], license="CC BY 4.0"),
    )
    assert credit(figure, study) == "Reproduced from Lovelace 2000, CC BY 4.0"
    assert credit(dm.Figure(name="fig-1_desc-x"), dm.SimulationStudy(citekey="Toy2000")) == "Toy2000 (c)"
    assert credit(dm.Figure(name="fig-1_desc-x"), dm.SimulationStudy(key="Toy2000")) == "Toy2000 (c)"


def test_a_misspelled_figure_name_is_refused(study):
    result = CliRunner().invoke(
        app, ["figure", "ab", str(study / "Toy2000.yaml"), "--figure", "fig-1_desc-reproduced,fig-1_desc-reprodcued"]
    )
    assert result.exit_code != 0
    assert "fig-1_desc-reprodcued" in result.output


def test_an_animated_figure_is_composed_from_its_still(study):
    recipe = study / "Toy2000.yaml"
    recipe.write_text(
        RECIPE.replace("    layout: a\n", "    animation: {over: time, format: mp4, still: 0}\n    layout: a\n", 1)
    )
    (study / "docs/figures/fig-1_desc-reproduced.mp4").write_bytes(b"not a movie")
    result = CliRunner().invoke(app, ["figure", "ab", str(recipe)])
    assert result.exit_code == 0, result.output
    assert (study / "sourcedata/original_study/fig_comparisons/fig-1_desc-reproduced_ab.png").is_file()


def test_a_figure_that_cannot_be_composed_fails_its_own_line_and_the_summary_still_prints(study):
    recipe = study / "Toy2000.yaml"
    recipe.write_text(RECIPE.replace("    layout: a\n", "    theme: {format: pdf}\n    layout: a\n", 1))
    (study / "docs/figures/fig-1_desc-reproduced.pdf").write_bytes(b"%PDF-1.4 not drawn")
    result = CliRunner().invoke(app, ["figure", "ab", str(recipe)])
    assert result.exit_code == 1
    assert "FAILED fig-1_desc-reproduced: fig-1_desc-reproduced.pdf cannot be composed" in result.output
    assert "0 composite(s) staged, 1 without a published counterpart, 1 failed." in result.output


def test_a_render_composes_the_comparison_anew_and_a_failed_one_leaves_none(study, monkeypatch):
    """The comparison shows the figure on disk after every render: the new one, or none where the figure failed to draw."""
    from tvbo.report.figures import script

    composite = study / "sourcedata/original_study/fig_comparisons/fig-1_desc-reproduced_ab.png"
    render = ["figure", "render", str(study / "Toy2000.yaml"), "--name", "fig-1_desc-reproduced"]
    _image(composite, (10, 10), "red")
    assert CliRunner().invoke(app, render).exit_code == 0
    assert Image.open(composite).width > 10

    before = composite.read_bytes()
    assert CliRunner().invoke(app, [*render, "--out", str(study / "elsewhere")]).exit_code == 0
    assert composite.read_bytes() == before

    def broken(*args, **kwargs):
        raise ValueError("cannot draw")

    monkeypatch.setattr(script, "render", broken)
    assert CliRunner().invoke(app, render).exit_code != 0
    assert not composite.exists()


def test_a_study_run_composes_the_comparison_of_a_figure_included_from_another_study(study, tmp_path):
    """The included figure's published original is a path of the study it was written in, for a run as for a render."""
    import tvbo
    from tvbo.report.figures.render import render_study_figures

    (study / "spec").mkdir()
    (study / "spec/fig-1_figure.yaml").write_text(
        "name: fig-1_desc-included\nreference_image: sourcedata/original_study/img/fig_01.png\nlayout: a\npanels: {a: {kind: cartesian}}\n"
    )
    holder = tmp_path / "Holder"
    holder.mkdir()
    recipe = holder / "Holder.yaml"
    recipe.write_text(
        "tvbo_class: tvbo:SimulationStudy\nkey: Holder\nfigures:\n  - !include ../Toy2000/spec/fig-1_figure.yaml\n"
    )
    render_study_figures(tvbo.SimulationStudy.from_file(str(recipe)), str(recipe))
    assert (holder / "sourcedata/original_study/fig_comparisons/fig-1_desc-included_ab.png").is_file()


def test_a_render_in_a_plain_folder_composes_too(study):
    """A recipe beside its figures is enough: the comparison needs no dataset description."""
    (study / "dataset_description.json").unlink()
    result = CliRunner().invoke(app, ["figure", "render", str(study / "Toy2000.yaml")])
    assert result.exit_code == 0, result.output
    assert (study / "sourcedata/original_study/fig_comparisons/fig-1_desc-reproduced_ab.png").is_file()


def test_a_comparison_that_cannot_be_composed_again_is_kept(study):
    """Neither a refused request nor a published original missing on this machine removes a composite."""
    composite = study / "sourcedata/original_study/fig_comparisons/fig-1_desc-reproduced_ab.png"
    _image(composite, (10, 10), "red")
    ab = ["figure", "ab", str(study / "Toy2000.yaml")]
    assert CliRunner().invoke(app, [*ab, "--figure", "fig-1_desc-reproduced,fig-X1_desc-ours"]).exit_code != 0
    assert Image.open(composite).size == (10, 10)
    (study / "sourcedata/original_study/img/fig_01.png").unlink()
    assert CliRunner().invoke(app, ab).exit_code == 1
    assert composite.is_file()


@pytest.mark.parametrize("heading", ["Original", "Original\nReproduced from Lovelace 2000"])
def test_the_headings_of_a_wide_pair_are_not_cut(tmp_path, heading):
    """The strip above two very wide panes holds the whole heading, with white left above the letters."""
    from tvbo.report.checks.figures import Pane, side_by_side

    _image(tmp_path / "wide.png", (1600, 100), "white")
    row = side_by_side([Pane(tmp_path / "wide.png", heading), Pane(tmp_path / "wide.png", "Ours")], tmp_path / "ab.png")
    pixels = np.asarray(Image.open(row).convert("L"))
    assert (pixels < 128).any()
    assert (pixels[:2] > 250).all()
