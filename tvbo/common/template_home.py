"""Where TemplateFlow keeps its templates in an install tvbo cannot write to."""

from __future__ import annotations

import atexit
import logging
import os
import shutil
import tempfile
from pathlib import Path

logger = logging.getLogger(__name__)


def use_writable_template_home() -> None:
    """Point ``TEMPLATEFLOW_HOME`` at a writable copy of itself where it cannot be written, as in an apptainer image, so that a template the image lacks can still be downloaded; nothing changes where the variable is unset or its folder can be written.

    TemplateFlow lists every template it knows as an empty file and downloads one into its place when it is first read. The copy repeats that listing and links the templates already there; a link that leads nowhere, as DataLad leaves for a file it has not fetched, is listed as empty too. It belongs to this process and is removed as the process ends: TemplateFlow writes a download in place, so jobs sharing one copy could read each other's half-written files.

    TemplateFlow reads the variable once, as it is imported, so this has to run before, and only in a command that computes itself: a job or container a command launches would inherit a copy that is gone or that it cannot see. Where the copy cannot be made, the variable stays as it is and a warning says so, since most runs read no template.
    """
    home = os.environ.get("TEMPLATEFLOW_HOME")
    if not home or not os.path.isdir(home) or os.access(home, os.W_OK):
        return
    try:
        copy = Path(tempfile.mkdtemp(prefix="tvbo-templateflow-"))
        atexit.register(shutil.rmtree, copy, ignore_errors=True)
        _link_templates(Path(home).resolve(), copy)
    except OSError as error:
        logger.warning(
            "No writable copy of TEMPLATEFLOW_HOME=%s could be made, so no template can be downloaded: %s", home, error
        )
        return
    os.environ["TEMPLATEFLOW_HOME"] = str(copy)


def _link_templates(source: Path, copy: Path) -> None:
    """Repeat the tree of *source* in *copy*, each file that holds data as a link to it and any other as an empty file."""
    for folder, _, files in os.walk(source, followlinks=True):
        target = copy / Path(folder).relative_to(source)
        target.mkdir(exist_ok=True)
        for name in files:
            original = Path(folder, name)
            if original.exists() and original.stat().st_size:
                (target / name).symlink_to(original)
            else:
                (target / name).touch()
