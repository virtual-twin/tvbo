"""The comparison of a study's figures with the published originals they reproduce: each original beside ours in one image, composed anew whenever the figure is drawn."""

from __future__ import annotations

import logging
from pathlib import Path

from tvbo.report.figures.origins import reference_image_for
from tvbo.report.figures.render import figure_outputs, figure_still, render_figures
from tvbo.specify.sources.study_layout import study_path

logger = logging.getLogger(__name__)


def published_originals(figures, base: Path, origins: dict[str, Path] | None = None) -> dict[str, Path]:
    """``{figure name: published original}`` for every one of *figures* that names one, on disk or not."""
    named = {fig.name: reference_image_for(fig, (origins or {}).get(fig.name, base)) for fig in figures}
    return {name: image for name, image in named.items() if image is not None}


def compose_comparisons(
    study, figures, originals: dict[str, Path], base: Path, rendered: Path, stage: Path | None = None
) -> tuple[list[Path], list[str]]:
    """Set every one of *figures* that has an entry in *originals* beside it, and return the composites and a line per failure.

    The one composition behind ``tvbo figure ab``, ``tvbo figure render`` and a study run, so a composite always shows the figure on disk: each is removed before it is composed anew, and one whose figure is missing stays removed. One whose published original is not on this machine is kept, since nothing here can compose it again. A *stage* of ``None`` is the restricted figure directory of the study at *base*.
    """
    import os
    from unittest import mock

    import matplotlib

    from tvbo.report.document.figures import composite_path, report_figure

    stage = stage or study_path("figures_restricted", root=base)
    staged, failed, pairs = [], [], []
    for fig in figures:
        if fig.name not in originals:
            continue
        try:
            image = figure_outputs(fig, rendered)[1]
            pairs.append((fig, originals[fig.name], figure_still(fig, image) or image))
        except Exception as error:  # noqa: BLE001 — one figure's fault is its line in the summary
            failed.append(f"{fig.name}: {type(error).__name__}: {error}")
    with mock.patch.dict(os.environ, {"QUARTO_DOCUMENT_FILE": "report_internal.qmd"}), matplotlib.rc_context():
        matplotlib.rcdefaults()  # after the lookups above, which load bsplot's style sheet into the process
        for fig, theirs, ours in pairs:
            if not theirs.is_file():
                failed.append(f"{fig.name}: reference_image {theirs} does not exist")
                continue
            composite_path(ours, stage).unlink(missing_ok=True)
            if not ours.is_file():
                failed.append(f"{fig.name}: not rendered ({ours}); run `tvbo figure render` first")
                continue
            try:
                staged.append(report_figure(ours, theirs, stage=stage, credit=credit(fig, study)))
            except Exception as error:  # noqa: BLE001 — one figure's fault is its line in the summary
                failed.append(f"{fig.name}: {ours.name} cannot be composed ({type(error).__name__}: {error})")
    return staged, failed


def render_with_comparisons(study, figures, base: Path, out_dir: Path, origins: dict[str, Path] | None = None) -> None:
    """Render *figures* and compose their comparisons anew, also when some fail to draw, so none shows an earlier figure than the one on disk.

    Only a study's own figures directory has comparisons, so a standalone figure (*study* ``None``) and a render into another *out_dir* leave them alone, and so does a figure whose published original is not on this machine.
    """
    try:
        render_figures(figures, base, out_dir, origins)
    finally:
        if study is not None:
            _refresh_comparisons(study, figures, base, out_dir, origins)


def _refresh_comparisons(study, figures, base: Path, out_dir: Path, origins: dict[str, Path] | None) -> None:
    """Compose the comparisons of the *figures* just drawn into *out_dir* and report each one written or failed."""
    if out_dir != study_path("figures", root=base):
        return
    here = {name: image for name, image in published_originals(figures, base, origins).items() if image.is_file()}
    staged, failed = compose_comparisons(study, figures, here, base, out_dir)
    for path in staged:
        logger.info(f"wrote {path}")
    for line in failed:
        logger.warning(f"no comparison of {line}")


def credit(figure, study) -> str:
    """The attribution printed over a published original: the figure's own ``provenance.how_to_acknowledge`` and ``license`` where it states them, else the reproduced study's first author (``et al.`` for several) and year, else its citation key."""
    provenance = getattr(figure, "provenance", None)
    stated = [str(text).strip() for text in getattr(provenance, "how_to_acknowledge", None) or []]
    if stated:
        license = getattr(provenance, "license", None)
        return "; ".join(stated) + (f", {license}" if license else "")
    authors = [str(a) for a in study.authors or []]
    who = authors[0] + (" et al." if len(authors) > 1 else "") if authors else study.key or study.citekey or "the authors"
    return f"{who} {study.year} (c)" if authors and study.year else f"{who} (c)"
