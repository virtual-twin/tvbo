"""`parse_eq` is the one parser: an expression a backend reads is parsed there once, against the scope `tvbo.specify.equations` builds.

The calls to `sympify` and `parse_expr` that remain outside `tvbo/specify/equations` are counted per file in `PARSED_ELSEWHERE`. A file that adds one fails, and so does one that drops one without lowering its count, so the table only shrinks as each reader moves to `parse_eq`.
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CALL = re.compile(r"\b(?:sympify|parse_expr)\(")

PARSED_ELSEWHERE = {
    "tvbo/run/analysis/first_order.py": 1,
    "tvbo/run/runtimes/pyrates.py": 1,
    "tvbo/generate/readers/python.py": 1,
    "tvbo/specify/units/check.py": 1,
    "tvbo/specify/elaboration/axis_pairing.py": 1,
    "tvbo/specify/elaboration/axis_rules.py": 2,
    "tvbo/generate/backends/pyrates/circuit.py": 2,
    "tvbo/specify/methods/network/generators/procedural.py": 1,
    "tvbo/specify/sources/ontology_text.py": 1,
    "tvbo/generate/backends/pde/tvbo-pde-fem.py.mako": 1,
    "tvbo/specify/elaboration/observation_axes.py": 1,
}
"""The calls to `sympify` and `parse_expr` each file outside `tvbo/specify/equations` still makes."""


def test_no_file_outside_the_parser_parses_more_or_less_than_it_is_counted_for():
    found = Counter()
    for path in (ROOT / "tvbo").rglob("*"):
        relative = path.relative_to(ROOT).as_posix()
        if path.suffix in (".py", ".mako") and not relative.startswith(("tvbo/specify/datamodel/", "tvbo/specify/equations/")):
            calls = len(CALL.findall(path.read_text(encoding="utf-8")))
            if calls:
                found[relative] = calls
    assert dict(found) == PARSED_ELSEWHERE, (
        "parse through `parse_eq` (tvbo.specify.equations.expression) instead of `sympify` or `parse_expr`, and lower a file's count in PARSED_ELSEWHERE when it parses less"
    )
