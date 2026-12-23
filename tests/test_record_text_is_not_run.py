"""Numbers that reach tvbo as text, from the ontology, a LEMS file or a record, are read and never run as Python."""

from __future__ import annotations

import ast
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from pydantic import BaseModel

from tvbo import Dynamics, Function, Network, SimulationExperiment
from tvbo.export import registry
from tvbo.ontology import owl
from tvbo.parse.text import require_inert, require_writable
from tvbo.templates.tvboptim.utils import kernel_sample_count, resolve_step_expression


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
    read = owl.read_number(text)
    assert read == pytest.approx(number) and type(read) is type(number)


def test_a_state_range_is_read_as_numbers():
    assert owl.get_range(_variable("lo=0.0, hi=pi * 2.0")) == pytest.approx((0.0, 2 * np.pi))


def test_a_state_range_is_never_run(acting):
    text, trace = acting
    with pytest.raises(ValueError, match="not a mathematical expression"):
        owl.get_range(_variable(text))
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
    from tvbo.parse.lems_loader import lems_model_info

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
    expression, _ = network.transform_expression(network.transforms[0])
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
    return SimulationExperiment.from_dict({"label": "p", **declared, "observations": planted.get("observations", {})})


CODE_FORMATS = [f.key for f in registry.list_formats() if f.renderer and f.parameter_starts is not None]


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
        lambda: planted.dynamics.render_code("tvb"),
        lambda: _experiment(coupling="run(`ls`)").network.coupling["c"].render_code("tvb"),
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
        _function_record(**{place: HOSTILE}).render_code("jax")
    with pytest.raises(ValueError, match="is not a mathematical expression"):
        _function_record(**{place: HOSTILE}).to_callable("numpy")


def test_an_argument_that_is_a_word_is_quoted():
    assert "mode='same'" in _function_record().render_code("jax")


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
        for slot, quoted in registry._slots(type(node)):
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


def test_a_value_that_is_code_can_still_be_saved():
    assert "run(`ls`)" in registry.render(_experiment(value="run(`ls`)"), "yaml")


def test_a_regions_colour_is_data_and_not_checked():
    colour = {"nodes": [{"id": 0, "parameters": {"color": {"value": "#000801ff"}}}]}
    registry.refuse_code_in_record(SimulationExperiment.from_dict({"label": "p", "network": colour}), "tvb")
