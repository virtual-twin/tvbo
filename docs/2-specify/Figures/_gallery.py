"""The study the Figures pages draw from, run in a scratch copy, each of its figures shown as YAML, as the Python that builds it, and as what it draws, and the hub's gallery of all of them."""

import atexit
import base64
import contextlib
import io
import re
import shutil
import tempfile
from pathlib import Path

from IPython.display import display
from mako.template import Template
from PIL import Image

from tvbo import Figure, SimulationStudy, log_level
from tvbo.codegen.python_source import python_source
from tvbo.run.study import figure_still

HERE = Path(__file__).resolve().parent
TABS = Template(filename=str(HERE / "_tabs.md.mako"))
CARDS = Template(filename=str(HERE / "_gallery.md.mako"))
SHOW = re.compile(r'show\("([^"]+)", root\)')
ATTRIBUTES = re.compile(r"\s*\{[^}]*\}\s*$")


def run() -> Path:
    """Copy the study into a new scratch directory, run its experiments and analyses there, and return that study root, so a page build never writes into the docs tree; the directory is removed when the kernel exits."""
    scratch = Path(tempfile.mkdtemp(prefix="FigureGallery-"))
    atexit.register(shutil.rmtree, scratch, ignore_errors=True)
    root = scratch / "study"
    shutil.copytree(HERE / "study", root)
    SimulationStudy.from_file(root / "FigureGallery.yaml").run(figures=False)
    return root


def _spec(name: str, root: Path) -> Path:
    """The spec file of the figure *name* in the study at *root*."""
    (spec,) = (root / "spec").glob(f"fig-*_desc-{name}_figure.yaml")
    return spec


def _draw(figure: Figure, root: Path):
    """Draw *figure* from the run in *root* and return its image, with the log of the drawing and the script's report of the file it wrote kept off the page."""
    with log_level("OFF"), contextlib.redirect_stdout(io.StringIO()):
        return figure.render(root / "docs" / "figures", base_dir=root)


def show(name: str, root: Path):
    """Print the figure *name* as a YAML tab and a Python tab, the Python generated from the YAML, then display the figure it draws from the run in *root*; the cell calling it declares ``output: asis``."""
    spec = _spec(name, root)
    image = _draw(Figure.from_file(spec), root)
    print(TABS.render(yaml=spec.read_text().strip(), python=python_source(spec, Figure).strip()))
    display(image)


def _figures(page: Path):
    """Each figure *page* shows, in order, as its name with the page's title and the heading and anchor of the section that shows it."""
    text = page.read_text()
    title = re.search(r'^title: "(.+)"$', text, re.M).group(1)
    heading, fenced = None, False
    for line in text.splitlines():
        if line.startswith("```"):
            fenced = not fenced
        elif not fenced and line.startswith("#"):
            heading = line.lstrip("#").strip()
        elif fenced and (match := SHOW.match(line)):
            if heading is None:
                raise ValueError(
                    f"{page.name} shows {match.group(1)!r} before any heading, so its card has no section to link to."
                )
            yield match.group(1), title, ATTRIBUTES.sub("", heading), _anchor(heading)


def _anchor(heading: str) -> str:
    """The identifier of the section headed *heading*: the ``{#id}`` its attributes declare, else the one pandoc derives from its text, which starts at its first letter."""
    declared = re.search(r"\{#([^\s}]+)[^}]*\}\s*$", heading)
    if declared:
        return declared.group(1)
    text = ATTRIBUTES.sub("", heading)
    return re.sub(r"^[\W\d_]+", "", re.sub(r"\s", "-", re.sub(r"[^\w\s.-]", "", text).lower())) or "section"


def _one_frame(figure: Figure) -> Figure:
    """*figure* with its animation cut to the one frame it saves as a still: near the position the full movie's still frame holds in its declared window, or the first frame when it declares no still, no window or no frame count."""
    animation = figure.animation
    if animation.window and animation.still and (animation.frames or 0) > 1:
        start, end = animation.window
        animation.window = [start + (end - start) * animation.still / (animation.frames - 1), end]
    animation.frames, animation.still = 1, 0
    return figure


def _thumbnail(path: Path) -> str:
    """The image at *path*, at most 720 px on its longer side and in 256 colours, as a PNG data URI, so the page carries the thumbnail rather than a link into a scratch directory."""
    with Image.open(path) as image:
        image.thumbnail((720, 720))
        buffer = io.BytesIO()
        image.convert("RGB").quantize(256).save(buffer, "PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def gallery(root: Path, pages: list[str]):
    """Print a grid of every figure *pages* show, in their order, drawn from the run in *root*: each card is the figure's thumbnail and the heading of the section that shows it, both linking there, over the page's title. An animated figure is drawn as its still. The cell calling it declares ``output: asis``."""
    cards = []
    for page in pages:
        for name, title, heading, anchor in _figures(HERE / page):
            figure = Figure.from_file(_spec(name, root))
            path = figure_still(figure, _draw(_one_frame(figure), root).path) if figure.animation else _draw(figure, root).path
            cards.append({"src": _thumbnail(path), "href": f"{page}#{anchor}", "heading": heading, "page": title})
    print(CARDS.render(cards=cards))
