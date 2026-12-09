# Copyright © 2026 Charité Universitätsmedizin Berlin — Brain Simulation Section.
# SPDX-License-Identifier: EUPL-1.2

"""What a ``Figure`` record does: draw itself."""

from __future__ import annotations

import os
from pathlib import Path

from tvbo.behaviour._runtime import YamlDocument


class FigureBehaviour(YamlDocument):
    """A figure spec that draws itself through the bsplot adapter, however it was built: loaded with :meth:`from_file` or :meth:`from_string`, or constructed in Python.

    Example:
        >>> from tvbo import Figure
        >>> figure = Figure.from_file("fig-activity.yaml")  # doctest: +SKIP
        >>> figure.render("figures", base_dir="MyStudy")  # doctest: +SKIP
    """

    def render(self, out_dir: str | os.PathLike = ".", base_dir: str | os.PathLike = "."):
        """Draw this figure into *out_dir* and return it.

        Writes ``<name>.<format>`` into *out_dir* and the self-contained, editable script that drew it into ``out_dir/scripts/``, exactly as a study run renders its figures, and through the same function.

        Args:
            out_dir: Where the image is written.
            base_dir: The study root every layer's ``used:`` resolves against; its results directory holds the containers an ``experiment:`` or ``analysis:`` reference reads. An ``iri:`` naming a curated entity or a file needs none.

        Returns:
            A [`FigureImage`](#tvbo.classes.study.FigureImage): the image's path, its script's and its caption, shown inline by a notebook or a Quarto cell, as a study run returns it.
        """
        from tvbo.run.study import figure_image, render_figures

        out_dir, base_dir = Path(out_dir), Path(base_dir)
        render_figures([self], base_dir, out_dir)
        return figure_image(self, out_dir, base_dir)
