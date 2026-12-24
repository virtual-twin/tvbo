"""`parse_eq` is the one parser: an expression a backend reads is parsed there once, against the scope `tvbo.parse` builds, and reaches the backend through the plan (`tvbo.semantics.plan`).

The calls to `sympify` and `parse_expr` that remain outside `tvbo/parse` are counted per file in `PARSED_ELSEWHERE`. A file that adds one fails, and so does one that drops one without lowering its count, so the table only shrinks as each backend moves to the plan.
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CALL = re.compile(r"\b(?:sympify|parse_expr)\(")

PARSED_ELSEWHERE = {
    "tvbo/adapters/base.py": 2,
    "tvbo/adapters/brian2.py": 1,
    "tvbo/adapters/gillespie.py": 2,
    "tvbo/adapters/modelingtoolkit.py": 1,
    "tvbo/adapters/pyrates.py": 1,
    "tvbo/analysis/backend_check.py": 1,
    "tvbo/analysis/units.py": 1,
    "tvbo/classes/dynamics.py": 2,
    "tvbo/classes/equation.py": 1,
    "tvbo/codegen/dims.py": 3,
    "tvbo/codegen/pyrates.py": 2,
    "tvbo/codegen/reducers.py": 1,
    "tvbo/data/analysis_io.py": 1,
    "tvbo/data/types.py": 1,
    "tvbo/graph_generators/procedural.py": 1,
    "tvbo/ontology/owl.py": 1,
    "tvbo/plot/dynamics.py": 4,
    "tvbo/plot/phase.py": 2,
    "tvbo/plot/schematic.py": 1,
    "tvbo/run/compgraph.py": 2,
    "tvbo/templates/pde/tvbo-pde-fem.py.mako": 1,
    "tvbo/templates/pde/utils.py": 1,
    "tvbo/templates/tvboptim/utils.py": 5,
}
"""The calls to `sympify` and `parse_expr` each file outside `tvbo/parse` still makes."""


def test_no_file_outside_the_parser_parses_more_or_less_than_it_is_counted_for():
    found = Counter()
    for path in (ROOT / "tvbo").rglob("*"):
        relative = path.relative_to(ROOT).as_posix()
        if path.suffix in (".py", ".mako") and not relative.startswith(("tvbo/datamodel/", "tvbo/parse/")):
            calls = len(CALL.findall(path.read_text(encoding="utf-8")))
            if calls:
                found[relative] = calls
    assert dict(found) == PARSED_ELSEWHERE, (
        "parse through `parse_eq` (tvbo.parse.expression) instead of `sympify` or `parse_expr`, and lower a file's count in PARSED_ELSEWHERE when it parses less"
    )
