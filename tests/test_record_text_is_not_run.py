"""Numbers that reach tvbo as text, from the ontology, a LEMS file or a record, are read and never run as Python."""

from __future__ import annotations

import ast
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from pydantic import BaseModel

from tvbo import Dynamics, Function, LossFunction, Network, SimulationExperiment, SimulationStudy
from tvbo.explore.ontology import owl
from tvbo.generate import formats as registry
from tvbo.generate.backends.tvboptim.equations import resolve_step_expression
from tvbo.generate.backends.tvboptim.kernels import kernel_sample_count
from tvbo.generate.formats import code_in_record
from tvbo.run.study.pins import apply_axis_pins
from tvbo.specify.equations.text import NotMathematicsError, require_inert, require_writable
from tvbo.specify.sources.ontology_text import get_range, read_number


@pytest.fixture
def acting(tmp_path):
    """A text that leaves a file behind when it is run, and that file."""
    trace = tmp_path / "ran"
    return f"__import__('pathlib').Path({str(trace)!r}).write_text('1')", trace


class _Values(list):
    """An annotation's values, as owlready2 holds them."""

    def first(self):
        return self[0] if self else None


def _variable(state_range):
    return SimpleNamespace(is_a=[], range=_Values(), stateVariableRange=_Values([state_range]), defaultValue=_Values())


@pytest.mark.parametrize(("text", "number"), [("3", 3), ("-1.", -1.0), ("pi * 2.0", 2 * np.pi), ("1/4", 0.25)])
def test_a_number_is_read_as_written_or_from_constant_arithmetic(text, number):
    read = read_number(text)
    assert read == pytest.approx(number) and type(read) is type(number)


def test_a_state_range_is_read_as_numbers():
    assert get_range(_variable("lo=0.0, hi=pi * 2.0")) == pytest.approx((0.0, 2 * np.pi))


def test_a_state_range_is_never_run(acting):
    text, trace = acting
    with pytest.raises(ValueError, match="not a mathematical expression"):
        get_range(_variable(text))
    assert not trace.exists()


def test_a_value_annotation_is_never_run(acting, monkeypatch):
    text, trace = acting
    annotations = [SimpleNamespace(python_name="value"), SimpleNamespace(python_name="defaultValue")]
    monkeypatch.setattr(owl, "onto", SimpleNamespace(annotation_properties=lambda: annotations))
    monkeypatch.setattr(owl, "get_object_properties", lambda cls: [])
    held = owl.get_class_properties(SimpleNamespace(label=_Values(["x"]), value=[text], defaultValue=["0.5"]))
    assert held["annotation_properties"] == {"value": text, "defaultValue": 0.5}
    assert not trace.exists()


def _lems_model(value):
    constant = SimpleNamespace(symbol="a", value=value, numeric_value=None, dimension="lo=0.0, hi=1.0")
    dynamics = SimpleNamespace(state_variables={}, derived_variables={}, time_derivatives=[])
    derivatives = SimpleNamespace(constants={"a": constant}, exposures={}, dynamics=dynamics)
    return SimpleNamespace(description="", component_types={"derivatives": derivatives})


def test_a_lems_constant_is_read_and_never_run(acting):
    pytest.importorskip("lems")
    from tvbo.generate.backends.neuroml.lems_loader import lems_model_info

    text, trace = acting
    assert lems_model_info(_lems_model("3.25"))["parameters"]["a"]["value"] == 3.25
    with pytest.raises(ValueError, match="not a mathematical expression"):
        lems_model_info(_lems_model(text))
    assert not trace.exists()


def _count(n, value, **arguments):
    declared = {name: SimpleNamespace(value=v) for name, v in {"k": 4, **arguments}.items()}
    kernel = SimpleNamespace(arguments=declared, time_range=SimpleNamespace(n=n))
    return kernel_sample_count("hrf", {"k": SimpleNamespace(value=value)}, {"hrf": kernel})


def test_a_kernels_sample_count_never_runs_its_expression_or_an_argument(acting):
    text, trace = acting
    assert _count("2*k", "8", kind="gamma") == 16
    with pytest.raises(ValueError, match="reads k, which holds text"):
        _count("2*k", text)
    with pytest.raises(ValueError, match="not a mathematical expression|not an expression"):
        _count(text, 8)
    assert not trace.exists()


def _model(value, **slots):
    state = {"equation": {"rhs": "-a*x"}, "initial_value": 2.0}
    return Dynamics(name="Planted", parameters={"a": {"value": value}}, state_variables={"x": state}, **slots)


def _discrete(value):
    run = _model(value, system_type="discrete").run("python", steps=2)
    return -run.data.ravel()[1]


def _transform(value):
    declared = {"name": "weight", "equation": {"rhs": "a*weight"}, "arguments": {"a": {"value": value}}}
    network = Network(number_of_nodes=2, transforms=[declared])
    expression = network.transform_expression(network.transforms[0])
    return expression.subs("weight", 2)


def _function(value):
    equation = {"rhs": "a*x", "parameters": {"a": {"value": value}}}
    return Function(name="f", arguments={"x": {}}, equation=equation).execute()(2.0)


def _step(**bound):
    return resolve_step_expression("a*data", "_d", **bound).subs("_d", 2)


SUBSTITUTED = {
    "a parameter in the filled-in equations": lambda v: -_model(v).fill_in_equations()[0].rhs.subs("x", 2),
    "a value passed for the filled-in equations": lambda v: -_model(1.0).fill_in_equations(a=v)[0].rhs.subs("x", 2),
    "a parameter of a discrete model": _discrete,
    "an argument of a network transform": _transform,
    "a parameter of a function": _function,
    "a constant of an observation step": lambda v: _step(literals={"a": v}),
    "a scalar a derived constant reads": lambda v: _step(derived={"a": "period"}, scope={"period": v}),
}


@pytest.mark.parametrize("substituted", SUBSTITUTED.values(), ids=SUBSTITUTED)
def test_a_value_given_as_text_is_read_as_mathematics_and_never_run(substituted, acting):
    text, trace = acting
    assert float(substituted("3/4")) == float(substituted(0.75)) == 1.5
    with pytest.raises(ValueError, match="not a mathematical expression"):
        substituted(text)
    assert not trace.exists()


def test_a_value_given_as_text_is_never_written_into_a_steps_code(acting):
    with pytest.raises(ValueError, match="not a mathematical expression"):
        resolve_step_expression("a*data", "_d", literals={"a": acting[0]}, preserve_order=True)


ACTING = [
    "run(`ls`)",
    'run("ls")',
    "system(x)",
    "1; f(2)",
    "1\nimport os",
    "\nimport os",
    "1 # x",
    "exp(1)()",
    "a = b",
    'a"',
    "$a",
    "@a",
    "a |> b",
]
HARMLESS = ["0.5e6", "-inf", "3/4", "2*b + exp(-x)", "max(a, b)", "(n_nodes,)", "J.W[0, 1]", "input.sample_period", "same"]
NAMES = ["JansenRit", "Jansen-Rit 1995", "m_∞", "Model.g", "observations.fc", "4th order Runge-Kutta"]


@pytest.mark.parametrize("text", ACTING)
def test_text_that_acts_in_some_language_is_not_writable(text):
    with pytest.raises(ValueError, match="could act in generated code|not a mathematical expression"):
        require_writable(text)


@pytest.mark.parametrize("text", HARMLESS + NAMES)
def test_numbers_formulas_names_and_references_are_writable(text):
    require_writable(text)


ACTING_EQUATIONS = [
    "x + open('a', 'w')",
    "x*/run();/*",
    "x\nrun()",
    "x\nimport os",
    "p + run(`ls`)",
    "x$(run())",
    "x |> run",
    "run.(x)",
    "(f)(x)",
    "map(run, x)",
    "exp = run; exp(x)",
    "a = exp = run",
    "(exp = run)",
    "sigm = run; sigm(x)",
    "run(Cmd([String(:ls)]))",
    "dX0 + (__import__\n('os').system\n('ls'))",
    "exp, q = run, 1; exp(a)",
    "exp, *q = run, 1",
    "exp(a) = run(a)",
    "max('ls', 'b', key=eval)",
    "sum(run ∘ Cmd ∘ collect ∘ tuple, ('ls',))",
    "sum(include, x)",
    "map!(run, x, x)",
    "[exp][1](x)",
    "x -> run(x)",
    "x.real",
]
EQUATIONS = [
    "v = reset; w = w + b",
    "p[:K] = 0",
    "abs(u[:P]) - p[:limit]",
    "d = sqrt(dx^2 + dy^2)\nobsout[1] = d",
    "get_window('hann', 16)",
    "sum(Q, axis=1) / (4*pi)",
    "Piecewise((a, x > 0), (b, True))",
    "S @ X",
    "v .gt. thresh",
    "x > 0 and (y < 1 or not (z == 2))",
    "sigm(a if b else c)",
]


@pytest.mark.parametrize("equation", ACTING_EQUATIONS)
def test_an_equation_that_acts_as_it_stands_is_refused(equation):
    """A record may declare functions named like the ones that act, and may not give another meaning to one it calls."""
    with pytest.raises(ValueError, match="is not a mathematical expression"):
        require_inert(equation, functions={"sigm", "run", "Cmd", "String"})


@pytest.mark.parametrize("equation", ["sum(PLANT, x)", "get_window('hann', x)", "exp, q = x, 1", "y = x; PLANT + y", "x.y"])
def test_an_equation_written_as_it_stands_names_only_what_is_known(equation):
    with pytest.raises(ValueError, match="is not a mathematical expression"):
        require_inert(equation, {"x", "y"}, {"get_window"})


def test_an_equation_written_as_it_stands_reads_names_and_what_it_assigned():
    require_inert("d = sqrt(x^2 +\n y^2)\nobs[1] = d; y += 1e-3*d", {"x", "y", "obs"})


REBOUND = [
    "[(y := x), y][1]",
    "max(x, y, key=x)",
    "exp = x; exp(y)",
    "y = exp(x); exp = x",
    "max(open, y)",
    "max(__doc__, y)",
    "[:(x)]",
]


@pytest.mark.parametrize("equation", REBOUND)
def test_an_equation_written_as_it_stands_binds_nothing_it_calls_and_hands_on_no_function(equation):
    """A record may declare variables named like functions, such as `exp` or `open`, which the code around the equation may not define."""
    with pytest.raises(ValueError, match="is not a mathematical expression"):
        require_inert(equation, {"x", "y", "exp", "open", "__doc__"})


def test_an_equation_written_as_it_stands_computes_with_a_variable_named_like_a_function():
    require_inert("open > 0.5 and u[:P] < exp(x); gamma = open", {"open", "u", "x", "gamma"})


@pytest.mark.parametrize("equation", EQUATIONS)
def test_an_equation_only_a_backend_reads_is_inert(equation):
    require_inert(equation, functions={"sigm", "get_window"})


def test_an_event_calls_no_function_the_experiment_declares():
    """The Julia script defines the functions of a model and none of an experiment, so `rm` would be Julia's own."""
    event = {"name": "trip", "event_type": "continuous", "condition": {"rhs": "t - 1"}, "affect": {"rhs": "rm(p)"}}
    planted = SimulationExperiment.from_dict(
        {"label": "p", "events": {"trip": event}, "functions": {"rm": {"equation": {"rhs": "0"}}}}
    )
    with pytest.raises(ValueError, match="events/trip/affect/rhs: .*it calls 'rm'"):
        registry.refuse_code_in_record(planted, "networkdynamics")


def _called(code: str) -> set:
    """The names *code* calls."""
    return {getattr(node.func, "id", None) for node in ast.walk(ast.parse(code)) if isinstance(node, ast.Call)}


def _experiment(**planted):
    parameter = {"value": planted.get("value", 1.0), "domain": {"lo": 0, "hi": planted.get("bound", 2)}}
    state = {"equation": {"rhs": "-a*x + c"}, "initial_value": 0.1, "coupling_variable": True}
    state["domain"] = {"lo": -1, "hi": planted.get("state_bound", 1)}
    dynamics = {
        "name": planted.get("name", "P"),
        "parameters": {"a": parameter},
        "coupling_inputs": {"c": {}},
        "state_variables": {"x": state},
    }
    coupling = {"name": "Linear", "parameters": {"k": {"value": planted.get("coupling", 0.5)}}}
    coupling |= {"pre_expression": {"rhs": "x_j"}, "post_expression": {"rhs": "k*gx"}}
    network = {"number_of_nodes": 2, "coupling": {"c": coupling}}
    integration = {"method": planted.get("method", "Heun"), "step_size": 0.1, "duration": 1.0}
    declared = {"dynamics": dynamics, "network": network, "integration": integration}
    collections = {slot: planted.get(slot, {}) for slot in ("observations", "algorithms", "explorations")}
    return SimulationExperiment.from_dict({"label": "p", **declared, **collections})


CODE_FORMATS = [f.key for f in registry.list_formats() if f.renderer and f.integrates]


@pytest.mark.parametrize("place", ["value", "bound", "state_bound", "coupling", "name", "method"])
@pytest.mark.parametrize("format", CODE_FORMATS)
def test_no_format_writes_text_that_is_code(format, place):
    with pytest.raises(ValueError, match="is not a mathematical expression"):
        registry.refuse_code_in_record(_experiment(**{place: "run(`ls`)"}), format)


def test_the_check_stands_before_every_way_to_code():
    planted = _experiment(value="run(`ls`)")
    for write in (
        lambda: registry.render(planted, "tvb"),
        lambda: planted.run("python"),
        lambda: planted.dynamics.render("tvb"),
        lambda: _experiment(coupling="run(`ls`)").network.coupling["c"].render("tvb"),
    ):
        with pytest.raises(ValueError, match="not a mathematical expression"):
            write()


HOSTILE = "'+run(`ls`)+'"


def _function_record(**planted):
    argument = {"value": planted.get("argument", "same")}
    return Function(
        name="f",
        input=planted.get("input"),
        arguments={"x": {}, planted.get("argument_name", "mode"): argument},
        equation={"rhs": "2*x"},
    )


@pytest.mark.parametrize("place", ["argument", "argument_name", "input"])
def test_a_functions_arguments_and_input_never_act_in_its_code(place):
    with pytest.raises(ValueError, match="is not a mathematical expression"):
        _function_record(**{place: HOSTILE}).render("jax")
    with pytest.raises(ValueError, match="is not a mathematical expression"):
        _function_record(**{place: HOSTILE}).to_callable("numpy")


def test_an_argument_that_is_a_word_is_quoted():
    assert 'mode="same"' in _function_record().render("jax")


@pytest.mark.parametrize("name", ["nodes", "edges"])
def test_a_parameter_named_as_a_part_of_the_network_is_checked(name):
    state = {"equation": {"rhs": f"-{name}*x"}, "initial_value": 0.1}
    model = Dynamics(name="P", parameters={name: {"value": "run(`ls`)"}}, state_variables={"x": state})
    with pytest.raises(ValueError, match="not a mathematical expression"):
        registry.refuse_code_in_record(model, "tvb")


def test_a_nodes_value_of_a_models_parameter_is_checked():
    planted = _experiment()
    planted.network = Network(nodes=[{"id": 0, "parameters": {"a": {"value": "run(`ls`)"}}}, {"id": 1}])
    with pytest.raises(ValueError, match="not a mathematical expression"):
        registry.refuse_code_in_record(planted, "networkdynamics")


def test_a_kernels_step_may_be_its_inputs_sample_period():
    kernel = Function(name="k", time_range={"lo": 0, "hi": 1, "step": "input.sample_period"}, equation={"rhs": "t"})
    registry.refuse_code_in_record(kernel, "jax")


def _exploration(**planted):
    axis = {"parameter": planted.get("parameter", "J.W[0, 1]"), "explored_values": [1.0, 2.0]}
    return SimulationExperiment.from_dict(
        {"label": "p", "explorations": {"e": {"mode": planted.get("mode", "product"), "space": [axis]}}}
    )


def test_what_an_exploration_names_is_a_name():
    registry.refuse_code_in_record(_exploration(), "tvboptim")
    for planted in ({"parameter": "x = run()"}, {"mode": HOSTILE}):
        with pytest.raises(ValueError, match="is not a mathematical expression"):
            registry.refuse_code_in_record(_exploration(**planted), "tvboptim")


def test_an_observations_source_is_checked():
    with pytest.raises(ValueError, match="is not a mathematical expression"):
        registry.render(_experiment(observations={"o": {"source": [f"network.observations.{HOSTILE}"]}}), "tvboptim")


SOURCE = {"source_code", "pycode"}
PROSE = ["L\x0c\nrun() #", "'+run()+'", '"+run()+"', '"""\nrun()\n"""', "\\"]
CITES = {"iri", "bids_dir", "data_file", "path", "unit", "units", "output_variable_name", "source", "data_source"}
"""The unchecked slots the tests of prose leave alone: what they hold is looked up or converted before any code is written, so a made-up text ends there."""


def _with_prose(node, text):
    """*node*, a record, with *text* in every slot that may hold any."""
    if isinstance(node, BaseModel):
        for slot, quoted in code_in_record._slots(type(node)):
            value = getattr(node, slot)
            if quoted and slot not in CITES and not isinstance(value, BaseModel) and slot not in SOURCE:
                setattr(node, slot, [text] if "list[" in str(type(node).model_fields[slot].annotation) else text)
            else:
                _with_prose(value, text)
    elif isinstance(node, dict | list):
        for item in node.values() if isinstance(node, dict) else node:
            _with_prose(item, text)
    return node


@pytest.mark.parametrize("text", PROSE)
@pytest.mark.parametrize("format", ["tvb", "tvboptim", "jax", "rateml"])
def test_prose_stays_text_in_the_code(format, text):
    observed = {"w": {"source": ["network.edges.weight"]}} if format == "tvboptim" else {}
    code = registry.render(_with_prose(_experiment(observations=observed), text), format)
    assert "run" not in _called(code)


PLACES = {
    "state equation": lambda e: setattr(e.dynamics.state_variables["x"].equation, "rhs", "-x + run(x)"),
    "conditional": lambda e: setattr(
        e.dynamics.state_variables["x"], "equation", {"conditionals": [{"condition": "x < 0; run(x)", "expression": "1"}]}
    ),
    "integration step": lambda e: setattr(
        e.integration, "update_expression", {"name": "dX", "equation": {"rhs": "dX0 + run(dt)"}}
    ),
    "event effect": lambda e: setattr(
        e, "events", {"trip": {"event_type": "preset_time", "affect": {"rhs": "p[:a] = run(1)"}}}
    ),
}


@pytest.mark.parametrize("plant", PLACES.values(), ids=PLACES)
def test_every_equation_of_a_record_is_checked(plant):
    planted = _experiment()
    plant(planted)
    with pytest.raises(ValueError, match="calls 'run'"):
        registry.refuse_code_in_record(planted, "networkdynamics")


def test_an_equation_a_parser_reads_hands_a_function_only_what_is_declared():
    """`mean(f, xs)` applies `f` in Julia, so an undeclared `free` there would be whatever Julia defines under that name."""
    require_inert(
        "mean(x, 0) + free * exp(-t) + sin(free) + sum_axis(x, free)", {"x", "t"}, {"mean", "sum_axis"}, as_written=False
    )
    for applied in ("mean(free, x)", "max(x, 1, key=free)"):
        with pytest.raises(ValueError, match="it hands 'free' to a function"):
            require_inert(applied, {"x"}, {"mean"}, as_written=False)


def test_an_equation_a_parser_reads_computes_with_a_variable_named_like_a_command_and_never_hands_it_on():
    """NeuroML names the open fraction of a channel `fopen`, which is a number where the model declares it and a command of C where nothing does."""
    require_inert("conductance * fopen", {"conductance", "fopen"}, as_written=False)
    with pytest.raises(NotMathematicsError, match="nothing declares"):
        require_inert("conductance * fopen", {"conductance"}, as_written=False)
    for handed in ("mean(eval, x)", "f(x, key=eval)"):
        with pytest.raises(NotMathematicsError, match="hands on 'eval'"):
            require_inert(handed, {"eval", "x"}, {"f", "mean"}, as_written=False)


def test_every_function_of_the_array_vocabulary_can_be_called():
    """One named like a Python builtin, such as `any`, is refused unless `MATHEMATICAL_FUNCTIONS` lists it."""
    for name in code_in_record._equation_functions():
        require_inert(f"{name}(x)", {"x"}, code_in_record._equation_functions())


@pytest.mark.parametrize("comparison", ["<=", ">=", "==", "!="])
def test_a_comparison_hands_its_right_side_to_no_function(comparison):
    """Only a lone `=` gives a keyword its value; the one of a comparison does not, whichever side the name is on."""
    require_inert(f"Piecewise((0, Abs(x) {comparison} free), (1, True))", {"x"}, as_written=False)
    require_inert(f"Piecewise((0, free {comparison} Abs(x)), (1, True))", {"x"}, as_written=False)


def test_a_sweep_of_whole_runs_is_refused_as_one_before_its_values_are_read():
    """A value such a sweep sets is a plain mapping, whose prose is told from code once a cell holds it as a record."""
    integration = {"method": "Heun", "step_size": 0.1, "duration": 1.0, "description": "half the step (Fig. 2c)"}
    axis = {"explored_values": [integration], "explored_labels": ["half"]}
    sweep = {"cells": {"each_cell": "run", "space": {"integration": axis}}}
    experiment = _experiment(explorations=sweep)
    with pytest.raises(ValueError, match="runs each cell as a run of its own"):
        registry.render(experiment, "tvboptim")
    apply_axis_pins(experiment, [("integration", "half")])
    registry.refuse_code_in_record(experiment, "tvboptim")


def test_an_algorithms_equation_hands_a_function_its_hyperparameters():
    rule = {"name": "step", "equation": {"rhs": "Max(floor_step, a)"}, "target_parameter": {"name": "a"}}
    algorithm = {"name": "tune", "update_rules": [rule], "hyperparameters": [{"name": "floor_step", "value": 0.1}]}
    registry.refuse_code_in_record(_experiment(algorithms={"tune": algorithm}), "tvboptim")
    with pytest.raises(ValueError, match="it hands 'floor_step' to a function"):
        registry.refuse_code_in_record(_experiment(algorithms={"tune": {**algorithm, "hyperparameters": []}}), "tvboptim")


def test_an_observers_equation_hands_a_function_an_output_of_its_producer():
    """The mesh operators bind `poisson` among the names of the observer's code."""
    mesh = {"producer": {"iri": "tvbo:functions/MeshOperators", "arguments": {"vertices": {"value": "network.positions"}}}}

    def observed(**parameters):
        observer = {
            "name": "potential",
            "parameters": parameters,
            "derived_variables": {"phi": {"equation": {"rhs": "matmul(poisson, trace)"}}},
        }
        return _experiment(observations={"o": {"source": ["trace"], "dynamics": observer}})

    registry.refuse_code_in_record(observed(mesh=mesh), "tvboptim")
    with pytest.raises(ValueError, match="it hands 'poisson' to a function"):
        registry.refuse_code_in_record(observed(), "tvboptim")


@pytest.mark.parametrize("observation", ["level", "max"])
def test_the_keyword_of_an_argument_may_be_named_like_a_function(observation):
    step = {"name": "bounded", "equation": {"rhs": "clip(data, max=1)"}}
    planted = _experiment(observations={observation: {"source": ["trace"], "pipeline": [step]}})
    registry.refuse_code_in_record(planted, "tvboptim")


def test_a_models_equation_hands_a_function_the_models_variables_and_no_other_of_the_record():
    """The model's code defines `a`; `gain`, a parameter of the coupling, it does not."""
    planted = _experiment()
    planted.network.coupling["c"].parameters["gain"] = {"value": 1.0}
    planted.dynamics.state_variables["x"].equation.rhs = "-a*x + c + mean(a, x)"
    registry.refuse_code_in_record(planted, "julia")
    planted.dynamics.state_variables["x"].equation.rhs = "-a*x + c + mean(gain, x)"
    with pytest.raises(ValueError, match="dynamics/state_variables/x/equation/rhs: .*it hands 'gain' to a function"):
        registry.refuse_code_in_record(planted, "julia")


def test_only_a_variable_of_the_model_itself_may_be_named_like_a_command():
    planted = _experiment()
    planted.dynamics.state_variables["x"].equation.rhs = "-a*x + c * fopen"
    planted.network.coupling["c"].parameters["fopen"] = {"value": 1.0}
    with pytest.raises(ValueError, match="dynamics/state_variables/x/equation/rhs: .*it names 'fopen'"):
        registry.refuse_code_in_record(planted, "julia")
    planted.dynamics.parameters["fopen"] = {"value": 1.0}
    registry.refuse_code_in_record(planted, "julia")


def test_an_observations_step_hands_a_function_what_the_observation_reads():
    step = {"name": "level", "equation": {"rhs": "mean(trace, 0) + sum_axis(data, time)"}}
    registry.refuse_code_in_record(_experiment(observations={"o": {"source": ["trace"], "pipeline": [step]}}), "tvboptim")
    with pytest.raises(ValueError, match="observations/o/pipeline/0/equation/rhs: .*it hands 'trace' to a function"):
        registry.refuse_code_in_record(_experiment(observations={"o": {"pipeline": [step]}}), "tvboptim")


def test_a_condition_reads_the_time_wherever_it_stands():
    timed = {
        "conditionals": [{"condition": "(t >= a) & (t < a + 1)", "expression": "a"}, {"condition": "True", "expression": "0"}]
    }
    registry.refuse_code_in_record(
        Dynamics(name="P", parameters={"a": {"value": 1.0}}, derived_variables={"d": {"equation": timed}}), "tvb"
    )


def test_a_couplings_equation_hands_a_function_a_variable_of_the_model():
    read = _experiment()
    read.network.coupling["c"].pre_expression.rhs = "mean(x, 0) * sin(x_j)"
    registry.refuse_code_in_record(read, "tvboptim")


def _stepped(rhs: str):
    """An experiment whose model declares `key` and `stage`, with `rhs` as its integration step."""
    stepped = _experiment()
    stepped.dynamics.parameters |= {name: {"value": 1.0} for name in ("key", "stage")}
    stepped.integration.update_expression = {"name": "dX", "equation": {"lhs": "X_{t+1}", "rhs": rhs}}
    return stepped


def test_an_integration_step_names_what_its_code_defines_and_nothing_the_record_declares():
    """The step is written into a function that holds the state and its slopes, not the model's variables, so `key` there would be whatever Python finds under that name."""
    registry.refuse_code_in_record(_stepped("dX0 * dt + noise + stimulus * dt"), "jax")
    with pytest.raises(ValueError, match="integration/update_expression/equation/rhs: .*it names 'key'"):
        registry.refuse_code_in_record(_stepped("dX0 * dt + key"), "jax")


@pytest.mark.parametrize(("format", "known"), [("tvboptim", True), ("networkdynamics", False)])
def test_an_event_of_the_experiment_names_a_models_variable_only_where_the_code_defines_it(format, known):
    """A Julia event reads its values by name from `u` and `p`; elsewhere the condition is an expression over the model's variables."""
    armed = _experiment()
    armed.events = {"burst": {"event_type": "continuous", "condition": {"rhs": "x - 0.05"}, "affect": {"rhs": "a * tau"}}}
    if known:
        registry.refuse_code_in_record(armed, format)
    else:
        with pytest.raises(
            ValueError,
            match=r"events/burst/condition/rhs: .*it names 'x'.* reads a state or a parameter by name, as in `u\[:x\]`",
        ):
            registry.refuse_code_in_record(armed, format)
    armed.events["burst"].condition.rhs, armed.events["burst"].affect.rhs = "abs(u[:x]) - p[:a]", "p[:a] = 0"
    registry.refuse_code_in_record(armed, format)
    pulse = {"equation": {"rhs": "Piecewise((height, t >= 1), (0.0, True))"}, "parameters": {"height": {"value": 1.0}}}
    armed.events = {"pulse": pulse}
    registry.refuse_code_in_record(armed, format)


def test_an_edge_body_names_its_couplings_parameters_and_not_the_models():
    edged = _experiment()
    edged.network.coupling["c"].pre_expression.rhs = "d = v_dst[1] - v_src[1]\ne_dst[1] = k * d"
    registry.refuse_code_in_record(edged, "networkdynamics")
    edged.network.coupling["c"].pre_expression.rhs = "d = v_dst[1] - v_src[1]\ne_dst[1] = a * d"
    with pytest.raises(ValueError, match="pre_expression/rhs: .*it names 'a'"):
        registry.refuse_code_in_record(edged, "networkdynamics")


def test_a_time_unit_stays_text_in_the_log_line():
    planted = _experiment()
    planted.integration.unit = "ms{run()}"
    code = registry.render(planted, "tvboptim")
    assert "run" not in _called(code)


def test_a_swept_axis_label_and_a_bids_folder_stay_text_in_the_code():
    planted = _experiment()
    planted.network.bids_dir = '/data/it\'s (a) "copy"'
    planted.explorations = _exploration(parameter="a").explorations
    next(iter(planted.explorations["e"].space.values())).label = HOSTILE
    ast.parse(registry.render(planted, "tvboptim"))


def test_a_regions_label_stays_one_key_in_a_pyrates_circuit():
    planted = _experiment()
    planted.network = Network(label="N: 1", nodes=[{"id": 0, "label": "a: b\nc"}, {"id": 1, "label": "L.BSTS-1"}])
    planted.network.nodes[0].dynamics = planted.network.nodes[1].dynamics = "P"
    circuit = yaml.safe_load(registry.render(planted, "pyrates-yaml").split("---", 1)[1])
    assert circuit["N__1"]["nodes"] == {"a__b_c": "P", "L.BSTS_1": "P"}


def test_two_regions_a_circuit_would_name_alike_are_refused():
    planted = _experiment()
    planted.network = Network(nodes=[{"id": 0, "label": "E+"}, {"id": 1, "label": "E-"}])
    with pytest.raises(ValueError, match=r"'E\+' and 'E-' are both named 'E_'"):
        registry.render(planted, "pyrates-yaml")


def test_the_path_of_a_recorded_stimulus_stays_text_in_the_code():
    planted = _experiment()
    stimulus = {"name": "pulse", "event_type": "stimulus", "sampling_rate": 1, "dataLocation": 'x.npy"), run(1), (r"'}
    planted.events = SimulationExperiment.from_dict({"label": "p", "events": {"pulse": stimulus}}).events
    planted.dynamics.state_variables["x"].equation.rhs = "-a*x + c + pulse"
    assert "run" not in _called(registry.render(planted, "tvboptim"))


def test_an_atlas_and_a_dataset_describe_and_are_not_checked():
    """A curated atlas colours its regions `#781283`, and a region or a diagnosis is named as its source names it."""
    atlas = "tvbo:atlases/tpl-MNI152NLin6Asym_atlas-Schaefer2018_seg-7Networks_scale-100_res-1_dseg"
    network = {"nodes": [{"id": 0, "region": "Cornu ammonis 1 (CA1)"}], "parcellation": {"atlas": {"iri": atlas}}}
    cohort = {"cohort_id": "c", "diagnosis": "Alzheimer's disease (mild)"}
    declared = {"network": network, "dataset": {"dataset_id": "D", "cohorts": {"c": cohort}}}
    registry.refuse_code_in_record(SimulationExperiment.from_dict({"label": "p", **declared}), "tvb")


def test_a_session_names_its_condition_in_words():
    """The `condition` of a session is no equation, unlike that of an event or a case."""
    subjects = {"01": {"sessions": {"pre": {"condition": "rest, eyes closed (10 min)"}, "post": {"condition": "rest"}}}}
    declared = {"dataset": {"dataset_id": "D", "subjects": subjects}}
    registry.refuse_code_in_record(SimulationExperiment.from_dict({"label": "p", **declared}), "tvboptim")


def test_a_function_calls_its_arguments_what_its_caller_defines_and_a_field_equations_operators():
    shaped = Function.from_string("name: shaped\nequation: {rhs: 'kernel(x) + laplacian(x)'}\narguments: {kernel: {}, x: {}}")
    registry.refuse_code_in_record(shaped, "tvboptim")
    shaped.equation.rhs = "rmse(x, x)"
    registry.refuse_code_in_record(shaped, "tvboptim", {"rmse"})
    with pytest.raises(ValueError, match="it calls 'rmse'"):
        registry.refuse_code_in_record(shaped, "tvboptim")
    shaped.arguments["run"] = {}
    shaped.equation.rhs = "run(x)"
    with pytest.raises(ValueError, match="it calls 'run'"):
        registry.refuse_code_in_record(shaped, "tvboptim", {"run"})


@pytest.mark.parametrize(("format", "checked"), [("tvb", False), ("julia", True)])
def test_an_equation_beside_authored_python_is_checked_where_the_code_is_not_python(format, checked):
    """`pycode` stands in for an equation tvbo cannot parse, in Python only; a step of an integrator is written as it stands whatever stands beside it."""
    authored = _experiment()
    authored.dynamics.state_variables["x"].equation = {"rhs": "unparsed(x, ??)", "pycode": "-a * x"}
    if checked:
        with pytest.raises(ValueError, match="dynamics/state_variables/x/equation/rhs"):
            registry.refuse_code_in_record(authored, format)
    else:
        registry.refuse_code_in_record(authored, format)
    stepped = _stepped("dX0 * dt + key")
    stepped.integration.update_expression.equation.pycode = "dX0 * dt"
    with pytest.raises(ValueError, match="integration/update_expression/equation/rhs: .*it names 'key'"):
        registry.refuse_code_in_record(stepped, format)


@pytest.mark.parametrize("format", ["tvb", "tvboptim", "networkdynamics"])
def test_the_left_side_of_an_equation_is_notation_and_stands_in_no_code(format):
    noted = _experiment()
    noted.dynamics.state_variables["x"].equation.lhs = r"\dot{x}"
    assert registry.render(noted, format) == registry.render(_experiment(), format)


def test_a_loss_calls_the_functions_its_caller_names_and_no_other():
    loss = LossFunction.from_string("{name: loss, equation: {rhs: '1 - fit(x, y)'}}")
    code = loss.render("jax", inner_func_names=["fit"])
    assert "def loss(x, y):" in code and "1 - fit(x, y)" in code, "a loss that declares no argument takes the names it reads"
    greek = LossFunction.from_string("{name: loss, equation: {rhs: 'fit(σ, x)'}}")
    assert "def loss(x, σ):" in greek.render("jax", inner_func_names=["fit"])
    with pytest.raises(ValueError, match="calls 'fit'"):
        loss.render("jax")
    with pytest.raises(ValueError, match="has no equation.rhs"):
        LossFunction.from_string("{name: loss}").render("jax")


def test_the_type_an_array_is_stored_as_is_not_checked():
    labelled = _experiment()
    labelled.network.parameters = {"labels": {"dtype": "|S15"}}
    registry.refuse_code_in_record(labelled, "tvb")


def test_a_doi_is_an_address_and_not_checked():
    cited = SimulationStudy(label="s", doi="10.1175/1520-0469(1963)020<0130:DNF>2.0.CO;2")
    registry.refuse_code_in_record(cited, "tvboptim")


def test_a_value_that_is_code_can_still_be_saved():
    assert "run(`ls`)" in registry.render(_experiment(value="run(`ls`)"), "yaml")


def test_a_regions_colour_is_data_and_not_checked():
    colour = {"nodes": [{"id": 0, "parameters": {"color": {"value": "#000801ff"}}}]}
    registry.refuse_code_in_record(SimulationExperiment.from_dict({"label": "p", "network": colour}), "tvb")
