"""Nothing turns Quarto's Jupyter cache on, because the docs write inline ``{python}`` expressions.

Quarto refuses an inline expression under the Jupyter cache ("Inline expressions cannot be used with Jupyter Cache"). ``tests/test_docs.py`` runs each page through Jupyter, not Quarto, so it passes while the release's docs publish fails. Unchanged pages are skipped by ``freeze: auto`` instead, so no Quarto configuration and no page that writes an inline expression sets ``execute: cache``, top-level or under a format, and no render command passes ``--cache`` or ``--cache-refresh``. A page without one may still cache its own execution.
"""

import re
from pathlib import Path

import yaml

ROOT = Path(__file__).parent.parent
DOCS = ROOT / "docs"
FORCED_CACHE = re.compile(r"quarto render\b.*--cache\b")
FRONT_MATTER = re.compile(r"\A---\r?\n(.*?)\r?\n---\r?\n", re.S)
FENCED = re.compile(r"^```.*?^```", re.S | re.M)
INLINE = re.compile(r"(?<!`)`\{python\} ")


def _sources(pattern: str) -> list[Path]:
    """Files under ``docs/`` matching *pattern*, outside the build and cache directories Quarto marks with a leading ``_`` or ``.``."""
    return [
        path
        for path in DOCS.rglob(pattern)
        if not any(part.startswith(("_", ".")) for part in path.relative_to(DOCS).parts[:-1])
    ]


def _turns_cache_on(metadata: dict) -> bool:
    """Whether Quarto *metadata* sets ``execute: cache``, at the top level or under any format."""
    blocks = [
        metadata.get("execute"),
        *((options or {}).get("execute") for options in (metadata.get("format") or {}).values() if isinstance(options, dict)),
    ]
    return any((block or {}).get("cache") for block in blocks)


def test_no_quarto_configuration_or_inline_expression_page_turns_the_jupyter_cache_on():
    configs = {path: path.read_text(encoding="utf-8") for path in [*DOCS.glob("_quarto*.yml"), *_sources("_metadata.yml")]}
    pages = {
        path: match.group(1)
        for path in _sources("*.qmd")
        if (match := FRONT_MATTER.match(text := path.read_text(encoding="utf-8"))) and INLINE.search(FENCED.sub("", text))
    }
    cached = [
        str(path.relative_to(ROOT))
        for path, text in {**configs, **pages}.items()
        if _turns_cache_on(yaml.safe_load(text) or {})
    ]
    assert not cached, f"{cached} turn the Jupyter cache on, which refuses the docs' inline {{python}} expressions."


def test_no_render_command_forces_the_jupyter_cache_on():
    sources = [*(ROOT / ".github" / "workflows").glob("*.y*ml"), ROOT / "Makefile"]
    forcing = [
        str(path.relative_to(ROOT))
        for path in sources
        if FORCED_CACHE.search(path.read_text(encoding="utf-8").replace("\\\n", " "))
    ]
    assert not forcing, f"{forcing} render with a cache flag, which turns the Jupyter cache on for every page."
