"""The study the Figures pages draw from, run once in a scratch directory every page's kernel shares, each of its figures shown as YAML, as the Python that builds it, and as what it draws, and the hub's gallery of all of them."""

import base64
import contextlib
import hashlib
import importlib.util
import io
import re
import shutil
import tempfile
from pathlib import Path

import yaml
from IPython.display import display
from mako.template import Template
from PIL import Image

from tvbo import Figure, SimulationStudy, log_level
from tvbo.codegen.python_source import python_source
from tvbo.datamodel import Theme
from tvbo.run.study import figure_image, figure_still, study_path_for

HERE = Path(__file__).resolve().parent
TABS = Template(filename=str(HERE / "_tabs.md.mako"))
CARDS = Template(filename=str(HERE / "_gallery.md.mako"))
SHOW = re.compile(r'show\("([^"]+)", root\)')
ATTRIBUTES = re.compile(r"\s*\{[^}]*\}\s*$")
DRAWN_BY = ("tvbo", "bsplot")
"""The packages whose code a run and its figures depend on beside the study's own files."""


def _digest() -> str:
    """A digest of what a run of the study depends on: its files by content, and the files of :data:`DRAWN_BY` by size and modification time."""
    digest = hashlib.sha256()
    for path in sorted((HERE / "study").rglob("*")):
        if path.is_file():
            digest.update(str(path.relative_to(HERE)).encode() + path.read_bytes())
    for package in DRAWN_BY:
        for path in sorted(Path(importlib.util.find_spec(package).origin).parent.rglob("*")):
            if path.is_file() and "__pycache__" not in path.parts:
                stat = path.stat()
                digest.update(f"{path}:{stat.st_size}:{stat.st_mtime_ns}".encode())
    return digest.hexdigest()[:16]


def run() -> Path:
    """The root of the study, run in a scratch directory outside the docs tree that every page's kernel shares: the first page to need a run of the current study and code runs it, and every later one, in this build or the next, reads that run. A run missing the container of any analysis is refused, naming it, and not kept."""
    done = Path(tempfile.gettempdir()) / f"tvbo-FigureGallery-{_digest()}"
    if not done.is_dir():
        scratch = Path(tempfile.mkdtemp(prefix="tvbo-FigureGallery-running-"))
        shutil.copytree(HERE / "study", scratch / "study")
        study = SimulationStudy.from_file(scratch / "study" / "FigureGallery.yaml")
        result = study.run(figures=False)
        for analysis in study.analyses:  # a run keeps its experiments when an analysis fails, and only warns
            result.analysis(analysis.name)
        try:
            scratch.rename(done)
        except OSError:  # another kernel finished the same run first
            shutil.rmtree(scratch, ignore_errors=True)
    return done / "study"


def _spec(name: str, root: Path) -> Path:
    """The spec file of the figure *name* in the study at *root*."""
    (spec,) = (root / "spec").glob(f"fig-*_desc-{name}_figure.yaml")
    return spec


def _draw(figure: Figure, root: Path):
    """*figure* drawn from the run in *root*: the image a page or the hub drew from this run already, else one drawn now, with the log of the drawing and the script's report of the file it wrote kept off the page."""
    with log_level("OFF"), contextlib.redirect_stdout(io.StringIO()):
        return figure_image(figure, study_path_for("figures", root), root) or figure.render(base_dir=root)


def show(name: str, root: Path):
    """Print the figure *name* as a YAML tab and a Python tab, the Python generated from the YAML, then display the figure it draws from the run in *root*; the cell calling it declares ``output: asis``."""
    spec = _spec(name, root)
    print(TABS.render(name=name, yaml=spec.read_text().strip(), python=python_source(spec, Figure).strip()))
    display(_draw(Figure.from_file(spec), root))


def _merged(base, change):
    """*base* with *change* written over it: a mapping key by key, so a panel states only the slots it changes, and anything else, a list of layers say, replaced whole."""
    if isinstance(base, dict) and isinstance(change, dict):
        return {**base, **{key: _merged(base.get(key), value) for key, value in change.items()}}
    return change


def example(name: str, root: Path, excerpt: str, theme: bool = False):
    """Print *excerpt*, a part of a figure spec, as a YAML tab and a Python tab, then display the figure *name* drawn from the run in *root* with the excerpt written over its spec, or with *theme* set, as its theme. The drawing is named after the excerpt, so an edited excerpt is drawn anew rather than read from an earlier drawing; the cell calling it declares ``output: asis``."""
    text = excerpt.strip()
    change = {key: value for key, value in yaml.safe_load(text).items() if key != "tvbo_class"}
    record = _merged(yaml.safe_load(_spec(name, root).read_text()), {"theme": change} if theme else change)
    record["name"] = f"{name}-{hashlib.sha256(text.encode()).hexdigest()[:8]}"
    print(TABS.render(name=record["name"], yaml=text, python=python_source(text, Theme if theme else Figure).strip()))
    display(_draw(Figure.from_string(yaml.safe_dump(record, sort_keys=False, allow_unicode=True)), root))


def _figures(page: Path):
    """Each figure *page* shows, in order, as its name with the page's title and the heading of the section that shows it."""
    text = page.read_text()
    title = yaml.safe_load(text.split("---", 2)[1])["title"]
    heading, fenced = None, False
    for line in text.splitlines():
        if line.startswith("```"):
            fenced = not fenced
        elif not fenced and line.startswith("#"):
            heading = ATTRIBUTES.sub("", line.lstrip("#").strip())
        elif fenced and (match := SHOW.match(line)):
            if heading is None:
                raise ValueError(f"{page.name} shows {match.group(1)!r} before any heading, so its card has no title.")
            yield match.group(1), title, heading


def _thumbnail(path: Path) -> str:
    """The image at *path*, at most 480 px on its longer side and in 256 colours, as a PNG data URI, so the page carries the thumbnail rather than a link into a scratch directory."""
    with Image.open(path) as image:
        image.thumbnail((480, 480))
        buffer = io.BytesIO()
        image.convert("RGB").quantize(256).save(buffer, "PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def gallery(root: Path, pages: list[str]):
    """Print a card for every figure *pages* show, in their order, drawn from the run in *root*: the figure's thumbnail and the heading of the section that shows it, linking to the figure there, over the page's title. An animated figure shows its still. The cell calling it declares ``output: asis``."""
    cards = []
    for page in pages:
        for name, title, heading in _figures(HERE / page):
            figure = Figure.from_file(_spec(name, root))
            path = _draw(figure, root).path
            cards.append(
                {
                    "src": _thumbnail(figure_still(figure, path) or path),
                    "href": f"{page}#figure-{name}",
                    "heading": heading,
                    "page": title,
                }
            )
    print(CARDS.render(cards=cards))
