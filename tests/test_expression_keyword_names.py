"""A name a language reserves is refused by that name, at the earliest point that knows the language.

The parser refuses an expression reading a Python keyword as a name, a printer a symbol it would write as a name its language reserves, and code generation a model or a function declaring one, since the code generated from either declares every name as it is written. The keywords a Python expression holds as syntax keep their meaning, and an axis named like a reserved word is written as its position by a printer that writes axes so.
"""

import keyword

import pytest
import sympy as sp
import xarray as xr

from tvbo.classes.dynamics import Dynamics
from tvbo.generate.printing import functions as function_code
from tvbo.generate.printing.code import get_printer, render_expression
from tvbo.run.analysis import analysis_io
from tvbo.specify.datamodel import Analysis, Function, SimulationExperiment
from tvbo.specify.equations.expression import array_syntax, parse_eq

KEYWORDS_AS_NAMES = sorted(set(keyword.kwlist) - {"True", "False", "None"})
"""Every Python keyword but the three constants, each of which `x + <keyword>` reads as a name."""


def _refused_by_python(word):
    """Expect the parser's refusal of *word*."""
    return pytest.raises(ValueError, match=f"'{word}' is a reserved word of Python, which an expression cannot read as a name")


@pytest.mark.parametrize("word", KEYWORDS_AS_NAMES)
def test_the_parser_refuses_every_python_keyword_standing_as_a_name(word):
    with _refused_by_python(word):
        parse_eq(f"x + {word}")


@pytest.mark.parametrize(
    ("expression", "word"),
    [
        ("nanmean(x, pass)", "pass"),
        ("2pass + x", "pass"),
        ("y[return] + 1", "return"),
        ("lambda * x", "lambda"),
        ("x if lambda > 0 else y", "lambda"),
        ("f(in) + 1", "in"),
    ],
)
def test_the_parser_refuses_a_python_keyword_wherever_it_stands_as_a_name(expression, word):
    """As an axis, beside a number, as an index, beside the keywords a conditional holds, and as an argument."""
    with _refused_by_python(word):
        parse_eq(expression, parameters=[word])


def test_an_analysis_equation_reading_a_python_keyword_is_refused_by_name():
    analysis = Analysis(name="mean_time", execution={"backend": "tvboptim"}, equation={"rhs": "nanmean(time, pass)"})
    with _refused_by_python("pass"):
        analysis_io._render(analysis, {"time": xr.DataArray([1.0, 2.0], dims=["evaluation"])})


def test_the_keywords_a_python_expression_holds_are_read_as_syntax():
    x = sp.Symbol("x")
    assert parse_eq("Piecewise((1, x > 0), (0, True))") == sp.Piecewise((1, x > 0), (0, True))
    assert (
        array_syntax("x == 1 if y is not None and not z or w else 0")
        == "Piecewise((Eq(x, 1), Or(And(y is not None, Not(z)), w)), (0, True))"
    )
    assert array_syntax("sum(x[i] for i in range(3)) @ y") == "matmul(sum((x[i] for i in range(3))), y)"


def test_an_equation_defines_no_function_of_its_own():
    """A `lambda` would give the names it binds another meaning than the record's."""
    with pytest.raises(ValueError, match="'lambda' gives a name another meaning"):
        parse_eq("lambda x: x + 1")


@pytest.mark.parametrize(
    ("fmt", "expression", "dims", "written"),
    [
        ("numpy", "sum(x, 1)", {}, "sum(x, 1)"),
        ("numpy", "sum(x, node)", {"x": ("model", "node")}, "sum(x, 1)"),
        ("jax", "nanmean(x, node)", {"x": ("model", "node")}, "nanmean(x, 1)"),
        ("julia", "slice_axis(x, end, 0, 2)", {"x": ("model", "end")}, "selectdim(x, 2, 0 + 1:2)"),
    ],
)
def test_a_printer_writes_an_axis_by_its_position(fmt, expression, dims, written):
    """Julia's `end` among the names, which the printer never writes there."""
    assert render_expression(expression, format=fmt, dims=dims).endswith(written)


@pytest.mark.parametrize("fmt", ["julia", "mtk"])
def test_julia_refuses_end_standing_as_a_value(fmt):
    """The code around a printed expression declares the names it reads as written, so the printer refuses where it would write a name that code cannot declare, an axis it writes by name included."""
    for expression in ("x + end", "sum(x, end)"):
        with pytest.raises(ValueError, match="'end' is a reserved word of Julia, and the code generated around an expression"):
            render_expression(expression, format=fmt, dims={"x": ("model", "end")})


@pytest.mark.parametrize("word", ["begin", "function", "local", "using"])
def test_julia_refuses_each_of_its_reserved_words_standing_as_a_value(word):
    with pytest.raises(ValueError, match=f"'{word}' is a reserved word of Julia"):
        render_expression(f"x + {word}", format="julia")


def test_julia_refuses_end_standing_as_an_index():
    """`x[end]` is Julia's last entry, so a symbol `end` written there would read another value rather than fail."""
    with pytest.raises(ValueError, match="'end' is a reserved word of Julia"):
        get_printer("julia").doprint(sp.IndexedBase("x")[sp.Symbol("end")])


@pytest.mark.parametrize("fmt", ["jax", "numpy", "python"])
@pytest.mark.parametrize(
    "expr",
    [sp.Symbol("pass") + sp.Symbol("x"), (sp.Symbol("pass"),), sp.Matrix([sp.Symbol("pass")]), sp.IndexedBase("pass")[1]],
)
def test_a_python_printer_refuses_a_python_keyword_symbol_wherever_it_stands(fmt, expr):
    """A symbol built in code, which no parser read: in a sum, a sequence, a matrix and as an indexed name."""
    with pytest.raises(ValueError, match="'pass' is a reserved word of Python, and the code generated around an expression"):
        get_printer(fmt).doprint(expr)


def test_public_is_a_name_in_julia():
    """A keyword only at the start of a top-level statement, since Julia 1.11."""
    assert render_expression("public + 1", format="julia") == "1 .+ public"


@pytest.mark.parametrize("fmt", ["fortran", "lems"])
def test_fortran_and_lems_write_julia_reserved_words_as_names(fmt):
    """Neither language reserves them: Fortran has no reserved words, and LEMS's expressions none of Julia's."""
    assert render_expression("x + begin + end", format=fmt).split(" + ") == ["begin", "end", "x"]


KEYWORD_NAMES_MODEL = {
    "name": "KeywordNames",
    "parameters": {"global": {"name": "global", "value": 0.5}, "a": {"name": "a", "value": 1.0}},
    "derived_variables": {"end": {"name": "end", "equation": {"lhs": "end", "rhs": "2*v"}}},
    "state_variables": {"v": {"name": "v", "initial_value": 0.0, "equation": {"lhs": "dv/dt", "rhs": "-a * v"}}},
}
"""A model declaring a parameter named like a keyword of Python and of Julia and a derived variable named like a reserved word of Julia, neither of which any equation reads."""

END_ARGUMENT_MODEL = {
    "name": "EndArgument",
    "parameters": {"a": {"name": "a", "value": 1.0}},
    "functions": {"decay": {"name": "decay", "equation": {"rhs": "-a * x"}, "arguments": {"x": {}, "end": {}}}},
    "state_variables": {"v": {"name": "v", "initial_value": 0.0, "equation": {"lhs": "dv/dt", "rhs": "decay(v, v)"}}},
}
"""A model whose function declares an argument `end` it never reads."""


@pytest.mark.backend_core
@pytest.mark.parametrize(
    ("model", "fmt", "word", "language"),
    [
        (KEYWORD_NAMES_MODEL, "jax", "global", "Python"),
        (KEYWORD_NAMES_MODEL, "tvb", "global", "Python"),
        (KEYWORD_NAMES_MODEL, "tvboptim", "global", "Python"),
        (KEYWORD_NAMES_MODEL, "julia", "end", "Julia"),
        (END_ARGUMENT_MODEL, "julia", "end", "Julia"),
    ],
)
def test_code_generation_refuses_a_model_declaring_a_reserved_word_no_equation_reads(model, fmt, word, language):
    with pytest.raises(ValueError, match=f"'{model['name']}' declares '{word}', a reserved word of {language}"):
        Dynamics(**model).render_code(format=fmt)


@pytest.mark.backend_core
@pytest.mark.parametrize(("fmt", "word", "language"), [("tvboptim", "global", "Python"), ("networkdynamics", "end", "Julia")])
def test_an_experiment_s_code_generation_refuses_its_model_declaring_a_reserved_word(fmt, word, language):
    experiment = SimulationExperiment(
        dynamics=Dynamics(**KEYWORD_NAMES_MODEL), integration={"method": "Euler", "duration": 1.0, "step_size": 0.1}
    )
    with pytest.raises(ValueError, match=f"'KeywordNames' declares '{word}', a reserved word of {language}"):
        experiment.render_code(fmt)


@pytest.mark.backend_core
@pytest.mark.parametrize(
    ("word", "meaning"),
    [
        ("float", "a reserved word of C"),
        *((name, "a name the CUDA kernel defines itself") for name in ("id", "global_coupling", "dv")),
    ],
)
def test_the_cuda_kernel_refuses_a_model_declaring_a_name_it_cannot_declare_too(word, meaning):
    experiment = _experiment()
    experiment.dynamics.add_parameter(word, value=3.0)
    with pytest.raises(ValueError, match=f"'Decay' declares '{word}', {meaning}"):
        experiment.render_code("rateml-cuda")


@pytest.mark.backend_core
@pytest.mark.parametrize("argument", ["size", "short"])
def test_the_cuda_kernel_takes_any_argument_name_of_a_function_it_writes_in_place(argument):
    model = Dynamics.from_string(
        "{name: Decay, coupling_inputs: {c: {}}, functions: {square: {arguments: {ARG: {}}, equation: {rhs: ARG**2}}}, state_variables: {v: {initial_value: 1.0, coupling_variable: true, equation: {rhs: -square(v)}}}}".replace(
            "ARG", argument
        )
    )
    assert "dv = dt * (-(v * v))" in SimulationExperiment(dynamics=model).render_code("rateml-cuda")


def _experiment(**sections):
    """A two-node experiment of a decaying model coupled linearly, with *sections* added."""
    return SimulationExperiment(
        dynamics={
            "name": "Decay",
            "parameters": {"a": {"value": 1.0}},
            "coupling_inputs": {"c_in": {}},
            "state_variables": {
                "v": {"initial_value": 0.0, "coupling_variable": True, "equation": {"lhs": "dv/dt", "rhs": "-a * v + c_in"}}
            },
        },
        integration={"method": "Euler", "duration": 1.0, "step_size": 0.1},
        network={
            "number_of_nodes": 2,
            "nodes": [{"id": 0, "label": "a"}, {"id": 1, "label": "b"}],
            "edges": [{"source": 0, "target": 1, "parameters": {"weight": {"value": 1.0}}}],
        }
        | sections.pop("network", {}),
        **sections,
    )


@pytest.mark.backend_core
def test_an_experiment_s_code_generation_refuses_a_coupling_declaring_a_reserved_word():
    """A coupling's parameter is declared by name in the code generated for its network."""
    experiment = _experiment(
        network={
            "coupling": {
                "c_in": {
                    "parameters": {"begin": {"value": 0.1}},
                    "pre_expression": {"rhs": "x_j"},
                    "post_expression": {"rhs": "begin * gx"},
                }
            }
        }
    )
    with pytest.raises(ValueError, match="'c_in' declares 'begin', a reserved word of Julia"):
        experiment.render_code("networkdynamics")


@pytest.mark.backend_core
@pytest.mark.parametrize(("fmt", "word", "language"), [("tvboptim", "pass", "Python"), ("networkdynamics", "end", "Julia")])
def test_an_experiment_s_code_generation_refuses_its_own_function_declaring_a_reserved_word(fmt, word, language):
    experiment = _experiment(
        label="scaled decay", functions={"scaled": {"equation": {"rhs": "2 * x"}, "arguments": {"x": {}, word: {}}}}
    )
    with pytest.raises(ValueError, match=f"'scaled decay' declares '{word}', a reserved word of {language}"):
        experiment.render_code(fmt)


def test_a_language_reserving_none_of_them_takes_the_model():
    assert "global" in Dynamics(**KEYWORD_NAMES_MODEL).render_code(format="neuroml")


@pytest.mark.parametrize(
    "generator", ["function", "loss_function", "indexed_function", "callable_function", "inline_function"]
)
def test_every_generator_of_a_function_s_code_refuses_an_argument_named_like_a_python_keyword(generator):
    function = Function(name="per_evaluation", equation={"rhs": "2 * x"}, arguments={"x": {}, "pass": {}})
    with pytest.raises(ValueError, match="'per_evaluation' declares 'pass', a reserved word of Python"):
        getattr(function_code, f"generate_{generator}")(function)
