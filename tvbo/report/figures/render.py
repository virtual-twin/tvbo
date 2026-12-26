"""The declared figures of a study drawn to files: where each is written, its image with its caption, and the loop that renders them."""

from __future__ import annotations

import logging
from pathlib import Path

from tvbo.specify.sources.study_layout import spec_base, spec_file, study_path

logger = logging.getLogger(__name__)


def figure_outputs(figure, out_dir: Path) -> tuple[str, Path, Path]:
    """``(name, image, script)`` for *figure* under *out_dir* — where the render writes, named once.

    The renderer and every consumer that has to find a rendered figure afterwards ask this, so a figure's file name is derived in one place rather than re-spelled wherever it is looked up; :func:`figure_still` names the still an animation writes beside its image.
    """
    from tvbo.report.figures.script import output_format
    from tvbo.specify.records import sanitize_name

    name = getattr(figure, "name", None) or "figure"
    return name, out_dir / f"{name}.{output_format(figure)}", out_dir / "scripts" / f"plot_{sanitize_name(name)}.py"


def figure_image(figure, out_dir: Path, base_dir: Path):
    """The drawn *figure* under *out_dir* as a :class:`~tvbo.run.results.study.FigureImage` with its caption, or ``None`` when its image is not there.

    The one place a rendered figure becomes the object a notebook shows, for a study run and for a figure drawn on its own alike; *base_dir* is the study root the caption's numbers are read from.
    """
    from tvbo.report.figures.captions import compose_caption
    from tvbo.run.results.study import FigureImage

    name, image, script = figure_outputs(figure, out_dir)
    if not image.is_file():
        return None
    try:
        caption = compose_caption(figure, base_dir) or None
    except (OSError, LookupError):  # a caption number whose container or output is absent drops the caption only
        caption = None
    return FigureImage(name=name, path=image, script=script if script.is_file() else None, caption=caption)


def figure_still(figure, image: Path) -> Path | None:
    """The PNG an animated *figure* that declares a ``still`` frame writes beside its movie *image*, or ``None`` when it writes none."""
    from tvbo.report.figures.script import animation_slots

    animation = animation_slots(figure)
    return image.with_suffix(".png") if animation and animation["still"] is not None else None


def register_figure_code(base: Path) -> None:
    """Put a root's ``code/`` on ``sys.path``, so a figure rendering against it can import the modules its ``code_modules`` names.

    Called for whichever root a figure actually renders against: its own, or — for a record ``!include``d from another study — that study's, which the including spec knows nothing about. Without it a figure resolves against the right root and still cannot find its panels.
    """
    from tvbo.specify.sources.code_source import register_recipe_code_paths

    code_dir = study_path("code_source", Path(base))
    if code_dir.is_dir():
        register_recipe_code_paths(None, {"path": str(code_dir)})


def render_figures(figures, base_dir: Path, out_dir: Path, origins: dict[str, Path] | None = None) -> list[Path]:
    """Emit + run each figure's render script and return the written images.

    The single home for the per-figure render loop, shared by the ``tvbo figure render`` command and by a study run (which renders a study's figures after its experiments, so one command closes the replication loop). ``base_dir`` is the study root each layer's ``used`` IRI resolves against, whose results directory holds the containers; ``origins`` overrides it per figure, for a record ``!include``d from another study (see :func:`tvbo.report.figures.origins.figure_origins`).

    Every figure is attempted before anything is raised, so one broken declaration reports itself alongside the others rather than hiding the thirteen behind it; the run still fails, naming all of them. A figure's previous image (and an animation's still) is removed before it renders, so a figure that fails has no image at all rather than the last run's.

    The image lands directly in ``out_dir`` — the one place the report and every other consumer reads a figure from — while its self-contained, editable ``plot_<name>.py`` goes to ``out_dir/scripts/``. Both are regenerable and gitignored together; separating them just keeps a study with many figures from interleaving twice as many files in the directory people actually browse. The subdirectory is deliberately NOT called ``code``: in a study that name means the authored, tracked, importable code the recipe references by bare module name, which this is not.
    """
    import matplotlib.pyplot as plt

    from tvbo.report.figures.script import render

    out_dir.mkdir(parents=True, exist_ok=True)
    script_dir = out_dir / "scripts"
    script_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    failed: list[str] = []
    attempted = 0
    for figure in figures:
        attempted += 1  # counted here, not re-derived: `figures` may be an iterator the loop has consumed
        name, outfile, script_path = figure_outputs(figure, out_dir)
        base = (origins or {}).get(name, base_dir)
        register_figure_code(Path(base))
        for stale in filter(None, (outfile, figure_still(figure, outfile))):
            stale.unlink(missing_ok=True)  # a render that fails must leave no earlier image to be read as this run's
        try:
            drawn = render(figure, base_dir=str(base), outfile=str(outfile), script_path=str(script_path))
        except Exception as e:  # noqa: BLE001 — every figure is attempted, then the whole set of failures is raised at once
            failed.append(f"{name}: {type(e).__name__}: {e}")
            logger.info(f"{name} FAILED ({type(e).__name__}: {e})")
            continue
        plt.close(drawn)  # written, so a long-lived kernel holds no drawn figure
        logger.info(f"wrote {outfile}")
        logger.info(f"wrote {script_path}")
        written.append(outfile)
    if failed:
        raise RuntimeError("{} of {} figures did not render:\n  {}".format(len(failed), attempted, "\n  ".join(failed)))
    return written


def render_study_figures(study, spec: str, *, base: Path | None = None, sample: Path | None = None) -> None:
    """Render a study's declarative ``figures:`` after its experiments have run.

    Reuses the exact ``tvbo figure render`` path (:func:`tvbo.report.figures.comparisons.render_with_comparisons`), so the images and render scripts a one-command run produces are byte-identical to a follow-up ``tvbo figure render`` — the study run just fuses the two steps. ``base`` is the study root each layer's ``used`` IRI resolves against and whose figures directory the images land in, defaulting to the recipe's own directory; ``-o`` moves the containers and not the figures. *sample* is a ``--limit`` run's own directory (:func:`results_root`): its figures read the sample's containers and land in its ``figures/``, leaving the study's untouched. A study with no ``figures:`` is a silent no-op. A render failure is reported but does not fail the run — the experiments already succeeded and their results are on disk.
    """
    from tvbo.specify.records import as_list

    figs = as_list(getattr(study, "figures", None))
    if not figs:
        return
    if any(not hasattr(fig, "_study_theme") for fig in figs):
        from tvbo.specify.methods.study import hand_down_theme

        hand_down_theme(study)  # a study built in code rather than loaded from a file has not handed its theme down yet

    from tvbo.report.figures.comparisons import render_with_comparisons
    from tvbo.report.figures.containers import reading_results
    from tvbo.report.figures.origins import figure_origins

    base = Path(base).resolve() if base is not None else spec_base(spec)
    out_figs = sample / "figures" if sample is not None else study_path("figures", base)
    file = spec_file(spec)
    origins = figure_origins(file) if file else {}
    logger.info(f"rendering {len(figs)} figure(s) -> {out_figs}")
    try:
        with reading_results(sample):
            render_with_comparisons(study, figs, base, out_figs, origins)
    except Exception as e:  # noqa: BLE001 - never lose a completed run over a plotting error
        # At WARNING because the default level suppresses INFO: a failure reported below the threshold is one the run never mentions, and what follows is a reader failing on a figure that was never drawn.
        logger.warning(
            f"figure rendering failed ({type(e).__name__}: {e}); the experiment "
            f"results are saved. Re-run `tvbo figure render {spec}` to retry."
        )
