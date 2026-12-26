"""A template lays text out: what it states is resolved in Python before it is rendered."""

import ast
import builtins
import inspect
import re
import textwrap
from collections import Counter
from pathlib import Path

import pytest
from mako.lexer import Lexer
from mako.parsetree import Code

import tvbo
from tvbo import SimulationExperiment
from tvbo.common import templates

PACKAGE = Path(tvbo.__file__).parent
TEMPLATES = {path.name: path for path in sorted(PACKAGE.rglob("*.mako"))}
LOGIC = (
    ast.FunctionDef,
    ast.Lambda,
    ast.If,
    ast.For,
    ast.While,
    ast.Try,
    ast.With,
    ast.Raise,
    ast.comprehension,
)
STILL_RESOLVE = {
    "dfun.mako",
    "function-def.mako",
    "jax-function.py.mako",
    "jax-observation.py.mako",
    "jax-utils.py.mako",
    "model-events.mako",
    "run.sbatch.mako",
    "study.smk.mako",
    "tvbo-auto7p.f90.mako",
    "tvbo-brian2-experiment.py.mako",
    "tvbo-bsplot-figure.py.mako",
    "tvbo-figure-rule.smk.mako",
    "tvbo-jax-coupling.py.mako",
    "tvbo-jax-integrate.py.mako",
    "tvbo-jax-sim.py.mako",
    "tvbo-julia-BifurcationKit.jl.mako",
    "tvbo-mtk-experiment.jl.mako",
    "tvbo-nd-edge.jl.mako",
    "tvbo-nd-experiment.jl.mako",
    "tvbo-nd-vertex.jl.mako",
    "tvbo-pyrates-experiment.yaml.mako",
    "tvbo-rateml-cuda.c.mako",
    "tvbo-rateml-driver.py.mako",
    "tvbo-rateml-python.py.mako",
    "tvbo-report-coupling.md.mako",
    "tvbo-report-experiment.md.mako",
    "tvbo-report-model.md.mako",
    "tvbo-report-study.md.mako",
    "tvbo-tvb-SimulationExperiment.py.mako",
    "tvbo-tvb-coupling.py.mako",
    "tvbo-tvb-integration.py.mako",
    "tvbo-tvb-model.py.mako",
    "tvbo-tvb-noise.py.mako",
    "tvbo-tvb-observation.py.mako",
    "tvbo-tvb-stimulus_equation.py.mako",
}
"""The templates that still work out what they state. One leaves this list once its Python has moved beside the code that renders it; none is added."""


def _python(path: Path) -> list[Code]:
    nodes, blocks = [Lexer(path.read_text()).parse()], []
    while nodes:
        node = nodes.pop()
        nodes += getattr(node, "nodes", None) or []
        blocks += [node] if isinstance(node, Code) else []
    return blocks


def _resolves(path: Path) -> bool:
    """Whether a Python block of the template at *path* decides, loops or defines, or imports anywhere but at the head of the module. Expressions between `${` and `}` are left to the reviewer."""
    for block in _python(path):
        found = {type(node) for node in ast.walk(ast.parse(textwrap.dedent(block.text)))}
        if found & set(LOGIC) or (not block.ismodule and found & {ast.Import, ast.ImportFrom}):
            return True
    return False


def test_every_template_has_a_name_of_its_own():
    assert [name for name, count in Counter(path.name for path in PACKAGE.rglob("*.mako")).items() if count > 1] == []


@pytest.mark.parametrize("name", TEMPLATES)
def test_a_template_lays_out_what_it_is_given(name):
    assert _resolves(TEMPLATES[name]) == (name in STILL_RESOLVE)


def _names_read(name: str, read: dict[str, set[str]]) -> dict[str, set[str]]:
    """The names each branch of the template *name*, and of every template it reaches, reads from its context, builtins aside."""
    if name not in read:
        template = templates.lookup.get_template(name)
        read[name] = set(re.findall(r"context\['(\w+)'\]", template.code)) - set(dir(builtins))
        for reached in re.findall(r'file="/?([\w.-]+)"', TEMPLATES[name].read_text()):
            _names_read(reached, read)
    return read


def test_a_tvboptim_program_is_given_what_its_templates_read_and_no_more(monkeypatch):
    """Over every branch of every template, rendered or not: a misspelt name shows in the first list, a name nothing uses in the second."""
    pytest.importorskip("tvboptim")
    from tvbo.generate.backends.tvboptim import program

    contexts = []
    resolve = program.program_context
    monkeypatch.setattr(program, "program_context", lambda **given: contexts.append(resolve(**given)) or contexts[-1])
    SimulationExperiment(
        dynamics={"name": "Decay", "state_variables": {"x": {"equation": {"rhs": "-x"}}}},
        integration={"method": "Heun", "step_size": 0.1, "duration": 1.0},
    ).render("tvboptim")
    given = set(contexts[0])
    read = _names_read("tvbo-tvboptim-experiment.py.mako", {})
    assert {name: sorted(names - given) for name, names in read.items() if names - given} == {}
    folder = Path(program.__file__).parent
    by_topics = {name for topic in program._TOPICS for name in inspect.signature(topic).parameters}
    by_topics |= {name for path in folder.glob("*.py") for name in re.findall(r"known\.(\w+)", path.read_text())}
    assert sorted(given - by_topics - set().union(*read.values())) == []
    assert sorted(given & set(dir(builtins))) == []


def test_a_name_nobody_gives_is_an_error(tmp_path):
    (tmp_path / "reads_a_name.mako").write_text("% if misspelt:\nyes\n% endif\n")
    lookup = templates.TemplateLookup(
        directories=[str(tmp_path)], strict_undefined=templates.lookup.template_args["strict_undefined"]
    )
    with pytest.raises(NameError, match="misspelt"):
        lookup.get_template("reads_a_name.mako").render()
