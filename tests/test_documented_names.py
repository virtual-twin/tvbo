"""Every dotted ``tvbo`` name that a skill or a documentation page gives a reader is one Python finds, so a module that moves takes the texts naming it along."""

import importlib
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
TEXTS = [
    ROOT / "README.md",
    *sorted((ROOT / "tvbo/skills/canonical").rglob("*.md")),
    *sorted((ROOT / "skills").rglob("*.md")),
    *sorted(path for path in (ROOT / "docs").rglob("*.qmd") if not {"_site", "_build", "api"} & set(path.parts)),
]
"""The texts written by hand; ``docs/api`` is generated from the docstrings."""
NAME = re.compile(r"(?<![\w./@-])tvbo(?:\.[A-Za-z_]\w*)+(?![\w/-])")
NO_PYTHON_NAME = ("tvbo.charite", "tvbo.owl")
"""The host of the platform and the file of the ontology."""


def exists(name: str) -> bool:
    """Whether *name* is a module, or an attribute reached from the longest part of it that is one."""
    parts = name.split(".")
    for end in range(len(parts), 0, -1):
        try:
            found = importlib.import_module(".".join(parts[:end]))
        except ModuleNotFoundError as error:
            if not str(error.name).startswith("tvbo"):
                return True
            continue
        for part in parts[end:]:
            if not hasattr(found, part):
                return False
            found = getattr(found, part)
        return True
    return False


@pytest.mark.parametrize("text", TEXTS, ids=lambda path: str(path.relative_to(ROOT)))
def test_every_tvbo_name_in_the_text_exists(text):
    named = {name for name in NAME.findall(text.read_text(encoding="utf-8")) if not name.startswith(NO_PYTHON_NAME)}
    assert sorted(name for name in named if not exists(name)) == []
