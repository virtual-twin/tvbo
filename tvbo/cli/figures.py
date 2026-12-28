"""``tvbo figure`` — render declarative figures from a Figure or Study YAML.

A :class:`~tvbo.datamodel.Figure` is TVBO's backend-independent spec of a publication figure: a mosaic of panels whose layers bind experiment result containers to visual channels (see ``schema/figure.yaml``). This verb resolves such a spec and drives :mod:`tvbo.adapters.bsplot` to emit a self-contained ``plot.py`` and run it, mirroring how ``tvbo run`` drives the simulation adapters.

The spec may be a standalone ``Figure`` (top-level ``panels:``) or a ``SimulationStudy`` carrying a ``figures:`` list — the latter closes the replication loop (a study is its experiments plus the figures that read them).
"""

from __future__ import annotations

from pathlib import Path

import typer

from tvbo.run import study as _study_run
from tvbo.utils.template_home import use_writable_template_home

from . import _common

app = typer.Typer(name="figure", no_args_is_help=True)


def _load_figures(spec_path: Path) -> tuple[list, object | None]:
    """Resolve *spec_path* to its figures and the study that holds them.

    A spec with a top-level ``panels:`` (and no study markers) is a standalone ``Figure``; otherwise it is loaded as a ``SimulationStudy`` and its ``figures`` slot is returned. The study is ``None`` for a standalone figure.
    """
    from tvbo.utils import as_list, yaml_loader

    data = yaml_loader.load_as_dict(str(spec_path))
    if not isinstance(data, dict):
        _common.die(f"{spec_path} is not a Figure or SimulationStudy spec (got {type(data).__name__}).")

    study_markers = ("experiments", "simulation_experiments", "figures", "studies")
    if "panels" in data and not any(k in data for k in study_markers):
        from tvbo import datamodel as dm

        figure = yaml_loader.load(str(spec_path), dm.Figure)
        return [figure], None

    import tvbo

    loader = tvbo.SimulationStudy
    study = loader.from_file(str(spec_path))
    return as_list(getattr(study, "figures", None)), study


def figure_origins(spec_path: Path) -> dict[str, Path]:
    """``{figure name: study root}`` for every figure the spec pulled in with ``!include``.

    A figure record included from another study names its ``code_modules``, its captured ``source`` and the ``path`` it draws relative to *that* study, and including it somewhere else must not change what those mean. So an included figure renders against the study its fragment lives in, and one written inline renders against the spec, which is what each already says. A fragment that belongs to no study — a spec kept beside the manuscript that includes it — is left out, so it renders against the including spec exactly as if it had been written there.
    """
    from tvbo.utils import as_list, yaml_loader
    from tvbo.utils.study_layout import study_root

    try:
        document = yaml_loader.load_as_dict(str(spec_path))
    except Exception:  # noqa: BLE001 — the model loader below reports a malformed spec far better than this can
        return {}
    origins: dict[str, Path] = {}
    for entry in as_list((document or {}).get("figures")):
        origin = yaml_loader.include_origin(entry)
        name = entry.get("name") if isinstance(entry, dict) else None
        if not origin or not name:
            continue
        try:
            origins[str(name)] = study_root(origin)
        except FileNotFoundError:
            continue  # no study of its own, so the includer's root is the only one its paths can mean
    return origins


@app.command("render", help="Render declarative figures from a Figure or SimulationStudy YAML.")
def render(
    spec: str = typer.Argument(
        ..., help="Path to a Figure YAML (top-level panels:) or a SimulationStudy YAML with a figures: list."
    ),
    out: Path = typer.Option(
        None,
        "-o",
        "--out",
        help="Directory for the rendered figures + plot scripts (default: the study's figures directory from the layout record).",
    ),
    base_dir: Path = typer.Option(
        None,
        "--base-dir",
        help="Study root the result containers are resolved against. Defaults to the spec file's directory.",
    ),
    name: str = typer.Option(
        None,
        "-n",
        "--name",
        help="Render only the figure(s) with this name (comma-separated for several). "
        "Default: render every figure in the spec. Iterating one panel? "
        "`tvbo figure render <Study>.yaml -n Fig3_<study>` re-renders just that figure.",
    ),
) -> None:
    """Render figures in *spec* via bsplot codegen (all of them, or the ``--name`` subset).

    Each figure's ``<name>.<format>`` image lands in ``<out-dir>`` and its self-contained, editable ``plot_<name>.py`` in ``<out-dir>/scripts/``, so the directory the report reads holds images only. ``<base-dir>`` is the study root each layer's ``used`` IRI resolves against; the containers are read from its results directory.
    """
    spec_path = Path(spec).expanduser()
    if not spec_path.is_file():
        _common.die(f"No such spec file: {spec_path}")

    from tvbo.utils.study_layout import study_path

    use_writable_template_home()
    base = base_dir.expanduser().resolve() if base_dir else _study_run.spec_dir(spec)
    # The record's figures directory, so this command and `tvbo run` write where the report reads.
    out_dir = out.expanduser().resolve() if out else study_path("figures", root=base)

    figures, study = _load_figures(spec_path)
    if not figures:
        detail = "study has an empty `figures:` list" if study is not None else "spec has no panels"
        _common.info(f"{spec_path.name}: no figures to render ({detail}).")
        return

    figures = _select(figures, name, spec_path)
    origins = None if base_dir else figure_origins(spec_path)
    render_with_comparisons(study, figures, base, out_dir, origins)


def _select(figures, name: str | None, spec_path: Path) -> list:
    """The ``--name`` subset of *figures*, or all of them; a name no figure has is refused rather than dropped."""
    if not name:
        return figures
    wanted = [n.strip() for n in name.split(",") if n.strip()]
    available = [n for n in (getattr(f, "name", None) for f in figures) if n]
    unknown = [n for n in wanted if n not in available]
    if unknown:
        _common.die(f"{spec_path.name}: no figure named {unknown!r} (available: {available}).")
    return [f for f in figures if getattr(f, "name", None) in wanted]


@app.command("caption", help="Print the caption of each figure, composed from the spec, as one JSON object by figure name.")
def caption(
    spec: str = typer.Argument(..., help="Path to a Figure or SimulationStudy YAML."),
    name: str = typer.Option(
        None,
        "-n",
        "--name",
        help="Caption only the figure(s) with this name (comma-separated). Default: all.",
    ),
) -> None:
    """Print ``{figure name: caption}``, composed from the spec without rendering anything.

    A document build reads the captions from here (a Quarto filter, a template), so a caption exists only in the spec and in the document built from it.
    """
    import json

    from tvbo.adapters import bsplot

    spec_path = Path(spec).expanduser()
    if not spec_path.is_file():
        _common.die(f"No such spec file: {spec_path}")
    figures, _ = _load_figures(spec_path)
    base, origins = _study_run.spec_dir(spec), figure_origins(spec_path)
    captions = {f.name: bsplot.compose_caption(f, origins.get(f.name, base)) for f in _select(figures, name, spec_path)}
    typer.echo(json.dumps(captions, ensure_ascii=False, indent=1))


@app.command("compare", help="Measure how a rendered figure's LAYOUT differs from a reference image.")
def compare(
    spec: str = typer.Argument(..., help="Path to a Figure YAML or a SimulationStudy YAML with a figures: list."),
    reference: Path = typer.Option(
        None,
        "-r",
        "--reference",
        help="Reference image, or a directory of them. Optional: by default each figure's "
        "declared `reference_image:` is used, resolved against the study root.",
    ),
    figures_dir: Path = typer.Option(
        None,
        "-f",
        "--figures",
        help="Directory holding the rendered figures (default: the study's figures directory from the layout record).",
    ),
    out: Path = typer.Option(
        None,
        "-o",
        "--out",
        help="Directory for the side-by-side overlays and the markdown summary (default: figure-compare/ under the study's notes directory).",
    ),
    base_dir: Path = typer.Option(None, "--base-dir", help="Study root. Defaults to the spec file's directory."),
    name: str = typer.Option(None, "-n", "--name", help="Compare only the figure(s) with this name (comma-separated)."),
) -> None:
    """Compare each rendered figure against its published counterpart, by panel geometry.

    Replication asks a figure to land on the original's layout — same aspect, same panel grid, panels the same relative size in the same places. This decomposes both images into panel boxes and reports the offsets, so "not well aligned" becomes a number per panel rather than an impression. Writes one overlay PNG per figure plus a markdown summary; the summary is what a report reads.
    """
    from tvbo.utils import figure_compare as fc
    from tvbo.utils.study_layout import study_path

    spec_path = Path(spec).expanduser()
    if not spec_path.is_file():
        _common.die(f"No such spec file: {spec_path}")
    base = base_dir.expanduser().resolve() if base_dir else _study_run.spec_dir(spec)
    fig_dir = figures_dir.expanduser().resolve() if figures_dir else study_path("figures", root=base)
    # The audit lands in the study's local notes, which nothing tracks or publishes.
    out_dir = out.expanduser().resolve() if out else study_path("notes", root=base) / "figure-compare"
    ref = reference.expanduser().resolve() if reference else None

    figures = _select(_load_figures(spec_path)[0], name, spec_path)
    if not figures:
        _common.info(f"{spec_path.name}: no figures to compare.")
        return

    sections, summary_rows = [], []
    for figure in figures:
        fname, ours, _ = _study_run.figure_outputs(figure, fig_dir)
        theirs = ref if (ref and ref.is_file()) else reference_image_for(figure, ref or base)
        if not ours.exists():
            _common.info(f"skip {fname}: not rendered ({ours})")
            continue
        if theirs is None or not theirs.exists():
            _common.info(f"skip {fname}: no reference image (declare `reference_image:`, or pass --reference)")
            continue

        result = fc.compare(ours, theirs)
        image = fc.overlay(result, out_dir / f"{fname}_compare.png", titles=(fname, theirs.name))
        _common.info(f"wrote {image}")
        summary_rows.append(
            [
                fname,
                f"{result['ours']['aspect']:.3f}",
                f"{result['theirs']['aspect']:.3f}",
                f"{result['ours']['n_panels']}/{result['theirs']['n_panels']}",
                f"{result['mean_iou']:.3f}",
                f"{result['mean_offset']:.1f}",
                f"{result['max_offset']:.1f}",
            ]
        )
        sections.append(f"### {fname}\n\nReference: `{theirs.name}`\n\n{fc.report_table(result)}\n\n![]({image.name})\n")

    if not sections:
        _common.info("nothing compared.")
        return

    from tvbo.utils.report import md_table

    out_dir.mkdir(parents=True, exist_ok=True)
    summary = md_table(
        ["Figure", "Our aspect", "Ref aspect", "Panels (ours/ref)", "Mean IoU", "Mean offset %", "Max offset %"],
        summary_rows,
        aligns=["l", "r", "r", "r", "r", "r", "r"],
    )
    doc = out_dir / "figure-compare.md"
    doc.write_text(
        "# Figure A/B — layout against the published figures\n\n"
        "Panel boxes are found by recursive XY-cut on each image and matched by overlap. "
        "Offsets are in percent of page; IoU is 1.0 for a panel that coincides exactly.\n\n"
        f"{summary}\n\n" + "\n".join(sections),
        encoding="utf-8",
    )
    _common.info(f"wrote {doc}")


@app.command("ab", help="Compose every figure that names a published original beside it: published left, ours right.")
def ab(
    spec: str = typer.Argument(..., help="Path to a SimulationStudy YAML with a figures: list."),
    figure: str = typer.Option(
        None, "--figure", "-n", help="Compose only the figure(s) with this name (comma-separated). Default: every figure."
    ),
    figures_dir: Path = typer.Option(
        None,
        "-f",
        "--figures",
        help="Directory holding the rendered figures (default: the study's figures directory from the layout record).",
    ),
    out: Path = typer.Option(
        None,
        "-o",
        "--out",
        help="Directory for the composites (default: the layout's restricted figure directory, inside the original-study material it embeds).",
    ),
) -> None:
    """Stage one A/B composite per figure whose ``reference_image:`` names the published figure it reproduces.

    Each composite is :func:`tvbo.utils.report.report_figure`'s, the one the internal report embeds, written as ``<figure>_ab.png`` into the layout's ``figures_restricted`` directory. That directory sits inside the original-study material, so the rule that keeps the publisher's figures out of the repository covers every composite made from them; it is the ground the internal build stands on too. The composites are drawn on matplotlib's own defaults, so the style sheets a figure render loads into the process never change them. The credit over the original is the figure's ``provenance.how_to_acknowledge`` (with its ``license``), else the study's own authors and year.

    An animated figure is composed from the still it declares. A figure without a reference image is listed as having no published counterpart, and naming one with ``--figure``, or naming a figure the study does not have, is refused. A declared reference image that is not on disk, a figure that has not been rendered, and a render that cannot be composed (a vector format, a movie without a still) are each reported on their own line and fail the command after the summary.
    """
    import tvbo
    from tvbo.utils.study_layout import study_path

    spec_path = Path(spec).expanduser()
    if not spec_path.is_file():
        _common.die(f"No such spec file: {spec_path}")
    study = tvbo.SimulationStudy.from_file(str(spec_path))
    base = _study_run.spec_dir(spec)
    figures = _select(list(study.figures or []), figure, spec_path)
    origins = figure_origins(spec_path)
    rendered = figures_dir.expanduser().resolve() if figures_dir else study_path("figures", root=base)
    originals = _published_originals(figures, base, origins)
    own = [fig for fig in figures if fig.name not in originals]
    if figure and own:
        _common.die(
            f"{', '.join(f.name for f in own)} declares no `reference_image:`: there is no published figure to compose it with."
        )
    if not originals:
        _common.die(f"{spec_path.name}: no figure declares a `reference_image:`; there is nothing to compose.")
    staged, failed = compose_comparisons(
        study, figures, originals, base, rendered, out.expanduser().resolve() if out else None
    )
    for path in staged:
        _common.info(f"wrote {path}")
    for fig in own:
        _common.info(f"no published counterpart: {fig.name}")
    for line in failed:
        typer.echo(f"FAILED {line}", err=True)
    _common.info(f"{len(staged)} composite(s) staged, {len(own)} without a published counterpart, {len(failed)} failed.")
    if failed:
        raise typer.Exit(code=1)


def _published_originals(figures, base: Path, origins: dict[str, Path] | None = None) -> dict[str, Path]:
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

    from tvbo.utils.report import composite_path, report_figure
    from tvbo.utils.study_layout import study_path

    stage = stage or study_path("figures_restricted", root=base)
    staged, failed, pairs = [], [], []
    for fig in figures:
        if fig.name not in originals:
            continue
        try:
            image = _study_run.figure_outputs(fig, rendered)[1]
            pairs.append((fig, originals[fig.name], _study_run.figure_still(fig, image) or image))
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
                staged.append(report_figure(ours, theirs, stage=stage, credit=_credit(fig, study)))
            except Exception as error:  # noqa: BLE001 — one figure's fault is its line in the summary
                failed.append(f"{fig.name}: {ours.name} cannot be composed ({type(error).__name__}: {error})")
    return staged, failed


def render_with_comparisons(study, figures, base: Path, out_dir: Path, origins: dict[str, Path] | None = None) -> None:
    """Render *figures* and compose their comparisons anew, also when some fail to draw, so none shows an earlier figure than the one on disk.

    Only a study's own figures directory has comparisons, so a standalone figure (*study* ``None``) and a render into another *out_dir* leave them alone, and so does a figure whose published original is not on this machine.
    """
    try:
        _study_run.render_figures(figures, base, out_dir, origins)
    finally:
        if study is not None:
            _refresh_comparisons(study, figures, base, out_dir, origins)


def _refresh_comparisons(study, figures, base: Path, out_dir: Path, origins: dict[str, Path] | None) -> None:
    """Compose the comparisons of the *figures* just drawn into *out_dir* and report each one written or failed."""
    from tvbo.utils.study_layout import study_path

    if out_dir != study_path("figures", root=base):
        return
    here = {name: image for name, image in _published_originals(figures, base, origins).items() if image.is_file()}
    staged, failed = compose_comparisons(study, figures, here, base, out_dir)
    for path in staged:
        _common.info(f"wrote {path}")
    for line in failed:
        typer.echo(f"no comparison of {line}", err=True)


def _credit(figure, study) -> str:
    """The attribution printed over a published original: the figure's own ``provenance.how_to_acknowledge`` and ``license`` where it states them, else the reproduced study's first author (``et al.`` for several) and year, else its citation key."""
    provenance = getattr(figure, "provenance", None)
    stated = [str(text).strip() for text in getattr(provenance, "how_to_acknowledge", None) or []]
    if stated:
        license = getattr(provenance, "license", None)
        return "; ".join(stated) + (f", {license}" if license else "")
    authors = [str(a) for a in study.authors or []]
    who = authors[0] + (" et al." if len(authors) > 1 else "") if authors else study.key or study.citekey or "the authors"
    return f"{who} {study.year} (c)" if authors and study.year else f"{who} (c)"


def reference_image_for(figure, root: Path) -> Path | None:
    """The published image *figure* reproduces, resolved against *root*.

    Prefers the figure's declared `reference_image:`; otherwise falls back to a file named after the figure. Returns None when neither exists.
    """
    declared = getattr(figure, "reference_image", None)
    if declared:
        candidate = Path(declared)
        return candidate if candidate.is_absolute() else root / candidate
    name = getattr(figure, "name", None) or "figure"
    for suffix in (".png", ".jpg", ".jpeg", ".tif", ".tiff"):
        candidate = root / f"{name}{suffix}"
        if candidate.exists():
            return candidate
    return None
