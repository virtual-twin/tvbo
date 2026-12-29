"""A parameter read from another run's result is reported by its source, never by the placeholder value beside it.

The run replaces a sourced parameter's declared `value` with the other run's output, so a Methods table that printed the value would state a number no run integrated, and a variant that differs from its base only in where a parameter comes from would not be reported as a variant at all.
"""

from tvbo import SimulationExperiment
from tvbo.report.document.experiments import experiment_table
from tvbo.report.document.models import _param_signature
from tvbo.report.document.values import format_number, value_text
from tvbo.specify.datamodel import DataRef, Parameter


def _sourced():
    return Parameter(name="a", value=-0.5, used=DataRef(experiment=6, output="optimization__refine__fitted__dynamics__a"))


def test_a_sourced_parameter_is_reported_by_its_source():
    assert value_text(_sourced()) == "from Experiment 6"


def test_a_sweep_still_replaces_the_source():
    assert value_text(_sourced(), swept="[0, 1], n=3") == "[0, 1], n=3"


def test_a_set_parameter_is_reported_by_its_value():
    assert value_text(Parameter(name="a", value=-0.5)) == "-0.5"


def test_the_source_makes_a_variant():
    assert _param_signature(_sourced()) != _param_signature(Parameter(name="a", value=-0.5))


def test_a_long_list_of_values_is_reported_by_its_count_and_span():
    values = [0.5 + i / 10 for i in range(9)]
    assert value_text(Parameter(name="a", value=values)) == "9 values, 0.5 to 1.3"
    assert format_number([float("nan"), *values]) == "10 values, 0.5 to 1.3, 1 not finite"
    assert format_number([True] * 9) == [True] * 9


def test_two_long_lists_of_one_span_are_told_apart():
    """The comparison table keeps the column of a parameter whose values differ, though count and span say the same of both."""
    lists = [[0.1, 0.2, *[0.5] * 6, 0.9], [0.1, *[0.5] * 7, 0.9]]
    pair = [
        SimulationExperiment(
            id=i,
            label="any",
            dynamics={"name": "M", "parameters": {"w": {"value": v}}, "state_variables": {"x": {"equation": {"rhs": "-w*x"}}}},
        )
        for i, v in enumerate(lists)
    ]
    assert experiment_table(pair, ("w",)).count("9 values, 0.1 to 0.9") == 2
    assert experiment_table([pair[0], pair[0]], ("w",)) == ""


def test_a_short_list_of_values_is_reported_whole():
    assert value_text(Parameter(name="a", value=[0.5, 0.25])) == "[0.5, 0.25]"
