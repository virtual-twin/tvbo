# Copyright © 2026 Charité Universitätsmedizin Berlin — Brain Simulation Section.
# SPDX-License-Identifier: EUPL-1.2

"""What a ``Figure`` record does: draw itself."""

from __future__ import annotations

import os
from pathlib import Path

from tvbo.specify.methods._runtime import YamlDocument


class FigureMethods(YamlDocument):
    """A figure spec that draws itself through the bsplot adapter, however it was built: loaded with :meth:`from_file` or :meth:`from_string`, or constructed in Python.

    Example:
        >>> from tvbo import Figure
        >>> figure = Figure.from_file("fig-activity.yaml")  # doctest: +SKIP
        >>> figure.render(base_dir="MyStudy")  # doctest: +SKIP
    """

    def render(self, out_dir: str | os.PathLike | None = None, base_dir: str | os.PathLike = "."):
        """Draw this figure into *out_dir* and return it.

        Writes ``<name>.<format>`` into *out_dir* and the self-contained, editable script that drew it into ``out_dir/scripts/``, exactly as a study run renders its figures, and through the same function.

        Args:
            out_dir: Where the image is written; by default the figures directory of the study at *base_dir*, where a study run and ``tvbo figure render`` write it.
            base_dir: The study root every layer's ``used:`` resolves against; its results directory holds the containers an ``experiment:`` or ``analysis:`` reference reads. An ``iri:`` naming a curated entity or a file needs none.

        Returns:
            A [`FigureImage`](#tvbo.run.results.study.FigureImage): the image's path, its script's and its caption, shown inline by a notebook or a Quarto cell, as a study run returns it.
        """
        from tvbo.report.figures.render import figure_image, render_figures
        from tvbo.specify.sources.study_layout import study_path

        base_dir = Path(base_dir)
        out_dir = Path(out_dir) if out_dir is not None else study_path("figures", base_dir)
        render_figures([self], base_dir, out_dir)
        return figure_image(self, out_dir, base_dir)
