"""An expression is mathematics or it is refused: nothing a record's author writes in one is run as Python (`tvbo.specify.equations.text`)."""

import ast
import copy
import re
from pathlib import Path

import pytest
import sympy
import yaml

import tvbo
from tvbo.explore.database import DATABASE_ROOT
from tvbo.generate import formats as registry
from tvbo.specify.datamodel import SimulationExperiment
from tvbo.specify.equations.array_functions import ARRAY_FUNCTIONS
from tvbo.specify.equations.expression import parse_eq
from tvbo.specify.equations.text import NotMathematicsError, parse_expr, require_mathematics, sympify

PACKAGE = Path(tvbo.__file__).parent

HOSTILE = [
    "open('mark', 'w')",
    "x + 0*len(str(open(chr(109), chr(119))))",
    "eval(x)",
    "__import__(os)",
    "x.__class__",
    "x.func(y)",
    "lambdify(x, y)",
    "S(srepr(x))",
    "sympify(ccode(x))",
    "f'{x}'",
    "S('op' + 'en')('mark', 'w')",
    "S('open')('mark', 'w')",
    "S(('op') + ('en'))('mark', 'w')",
    "S((x, 'op')[1] + (x, 'en')[1])('mark', 'w')",
    "S([x, 'op'][1])",
    "f(x)('open')",
    "S('op' 'en')('mark', 'w')",
    "max('ev' + 'al', x)",
    "Symbol('open(x)')",
    "get_window('hann').func(x)",
    "get_window(f'{x}', 16)",
    "ｅｘｅｃ(x)",
    "[(Symbol:=S), Symbol('chr')(111)]",
    "[Symbol('chr')(111) for Symbol in [S]]",
    "(lambda Symbol: Symbol('chr')(111))(S)",
]


@pytest.mark.parametrize("text", HOSTILE)
@pytest.mark.parametrize("parse", [sympify, parse_expr, parse_eq])
def test_text_that_is_more_than_mathematics_is_refused(parse, text, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(NotMathematicsError):
        parse(text)
    assert not list(tmp_path.iterdir())


def test_a_function_in_parentheses_is_refused_or_read_as_a_factor():
    with pytest.raises(NotMathematicsError):
        sympify("(eval)(x)")
    assert parse_eq("(eval)(x)") == sympy.Symbol("eval") * sympy.Symbol("x")


def test_a_name_broken_over_lines_is_read_as_sympy_joins_it():
    with pytest.raises(NotMathematicsError):
        sympify("ev\nal(x)")


@pytest.mark.parametrize("parse", [parse_expr, parse_eq])
@pytest.mark.parametrize("text", ["(x.\n__class__)", "(x. # c\n__class__)", "(x.\nname)"])
def test_an_attribute_on_the_next_line_is_refused(parse, text):
    declared = {name: sympy.Symbol(name) for name in ("x", "name", "__class__")}
    with pytest.raises(NotMathematicsError):
        parse(text, local_dict=declared)


@pytest.mark.parametrize("value", [["open('mark', 'w')"], {"a": ("eval(x)",)}])
def test_text_in_a_collection_is_refused(value, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(NotMathematicsError):
        sympify(value)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "text",
    [
        "w*S + Q*exp(-t/tau)",
        "Piecewise((1, x > 0), (0, True))",
        "Heaviside(x) + besselj(0, r)",
        "sqrt(abs(x)) + max(x, 1.5e-3)",
        "R*(E1*cos(z))",
        "gcd(x**2 - 1, x - 1)",
        "type + id_1*2**x",
        "f(x) + μ",
        "Sum(x, (i, 0, N))",
    ],
)
def test_mathematics_is_read_as_sympy_reads_it(text):
    declared = {name: sympy.Symbol(name) for name in ("S", "Q", "E1", "N")}
    assert sympify(text, locals=dict(declared)) == sympy.sympify(text, locals=dict(declared))


@pytest.mark.parametrize("text", ["9**9**9**9", "9^9^9", "x**(9**9**9)", "2**(10*1000*1000)", "10**-(10**9)"])
def test_a_whole_number_too_large_to_compute_is_refused(text):
    """SymPy computes a power of whole numbers exactly before it returns, however long that takes."""
    with pytest.raises(NotMathematicsError, match="digits"):
        sympify(text)


@pytest.mark.parametrize(
    "text", ["2**64 + x", "10**6 * x", "x**(3/2)", "2.0**(10**9)", "602214076000000000000000*x", "10**(2*n)"]
)
def test_the_large_numbers_an_equation_states_are_read(text):
    assert sympify(text) == sympy.sympify(text)


def test_a_function_that_takes_a_word_reads_it():
    assert sympify("Symbol('bin') + 1") == sympy.Symbol("bin") + 1
    assert str(parse_eq("get_window('hann', 16)")) == "get_window(hann, 16)"
    assert str(parse_eq("welch(x, w, fs, 16, 128, 1, 'density')")).endswith("density)")


def test_a_word_that_names_a_python_function_is_refused_by_a_declared_function_too():
    with pytest.raises(NotMathematicsError):
        sympify("f('eval')", locals={"f": sympy.Function("f")})


def test_a_declared_name_means_what_the_caller_says():
    assert parse_expr("open + 1", local_dict={"open": sympy.Symbol("open")}) == sympy.Symbol("open") + 1


def _strings(record, key=None):
    if isinstance(record, dict):
        for name, value in record.items():
            yield from _strings(value, name)
    elif isinstance(record, list):
        for value in record:
            yield from _strings(value, key)
    elif isinstance(record, str) and key in ("rhs", "condition"):
        yield record


def test_every_curated_equation_is_mathematics():
    equations = {
        text
        for path in DATABASE_ROOT.rglob("*.yaml")
        if path.stat().st_size < 400_000
        for text in _strings(yaml.load(path.read_text(encoding="utf-8"), Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader)))
    }
    assert len(equations) > 500
    for text in equations:
        if re.search(r"\.(gt|lt|geq|leq|eq|neq|and|or)\.", text):  # LEMS notation, which SymPy cannot read
            continue
        require_mathematics(text, ARRAY_FUNCTIONS)


def _planted(record, trap):
    """Copies of `record`, each with `trap` in place of one of its strings or numbers."""

    def places(value, path=()):
        if isinstance(value, dict | list):
            for key, item in value.items() if isinstance(value, dict) else enumerate(value):
                yield from places(item, (*path, key))
        elif not isinstance(value, bool):
            yield path

    for path in places(record):
        copied = copy.deepcopy(record)
        holder = copied
        for key in path[:-1]:
            holder = holder[key]
        holder[path[-1]] = trap
        yield path, copied


EXPERIMENT = {
    "label": "planted",
    "dynamics": {
        "name": "Planted",
        "parameters": {"a": {"value": 1.0, "domain": {"lo": 0, "hi": 2}}},
        "derived_parameters": {"b": {"equation": {"rhs": "2*a"}}},
        "derived_variables": {
            "r": {"equation": {"rhs": "tanh(x)", "conditionals": [{"condition": "x > 0", "expression": "x"}]}}
        },
        "functions": {"g": {"arguments": {"u": {}}, "equation": {"rhs": "u**2"}}},
        "state_variables": {
            "x": {"equation": {"rhs": "-a*x + r + g(b)"}, "initial_value": 0.1, "domain": {"lo": -1, "hi": 1}}
        },
    },
    "integration": {"method": "Heun", "step_size": 0.1, "duration": 1.0, "noise": {"parameters": {"sigma": {"value": 0.1}}}},
}


@pytest.mark.parametrize(
    "format",
    [f.key for f in registry.list_formats() if f.renderer and f.media_type.startswith(("text/", "application/yaml"))],
)
def test_no_format_runs_what_is_planted_in_a_record(format, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    mark = tmp_path / "mark"
    for path, record in _planted(EXPERIMENT, f"1 + 0*len(str(open('{mark}', 'w')))"):
        try:
            registry.render(SimulationExperiment.from_dict(record), format)
        except Exception:
            pass
        assert not mark.exists(), f"writing {format} ran the text at {'/'.join(map(str, path))}"


def test_no_module_hands_text_to_sympys_own_parsers():
    direct = []
    for path in PACKAGE.rglob("*.py"):
        if path == PACKAGE / "specify" / "equations" / "text.py" or "modules" in path.parts:
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if (
                isinstance(node, ast.ImportFrom)
                and (node.module or "").startswith("sympy")
                and {a.name for a in node.names} & {"sympify", "parse_expr"}
            ):
                direct.append(f"{path}:{node.lineno}")
            if (
                isinstance(node, ast.Attribute)
                and node.attr in ("sympify", "parse_expr")
                and isinstance(node.value, ast.Name)
                and node.value.id in ("sp", "sympy", "sympy_parser")
            ):
                direct.append(f"{path}:{node.lineno}")
    assert not direct
