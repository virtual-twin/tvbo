"""The study the Figures pages draw from, run in a scratch copy, and each of its figures shown as YAML, as the Python that builds it, and as what it draws."""

import atexit
import contextlib
import io
import shutil
import tempfile
from pathlib import Path

from IPython.display import display
from mako.template import Template

from tvbo import Figure, SimulationStudy, log_level
from tvbo.codegen.python_source import python_source

HERE = Path(__file__).resolve().parent
TABS = Template(filename=str(HERE / "_tabs.md.mako"))


def run() -> Path:
    """Copy the study into a new scratch directory, run its experiments and analyses there, and return that study root, so a page build never writes into the docs tree; the directory is removed when the kernel exits."""
    scratch = Path(tempfile.mkdtemp(prefix="FigureGallery-"))
    atexit.register(shutil.rmtree, scratch, ignore_errors=True)
    root = scratch / "study"
    shutil.copytree(HERE / "study", root)
    SimulationStudy.from_file(root / "FigureGallery.yaml").run(figures=False)
    return root


def show(name: str, root: Path):
    """Print the figure *name* as a YAML tab and a Python tab, the Python generated from the YAML, then display the figure it draws from the run in *root*; the cell calling it declares ``output: asis``.

    The log of the drawing and the script's report of the file it wrote are kept off the page, which shows the file itself.
    """
    (spec,) = (root / "spec").glob(f"fig-*_desc-{name}_figure.yaml")
    with log_level("OFF"), contextlib.redirect_stdout(io.StringIO()):
        image = Figure.from_file(spec).render(root / "docs" / "figures", base_dir=root)
    print(TABS.render(yaml=spec.read_text().strip(), python=python_source(spec, Figure).strip()))
    display(image)
