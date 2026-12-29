"""A derived parameter is reported as an equation: displayed and numbered with the model's other equations, and cited from its row of the symbol table."""

import re
from types import SimpleNamespace

import pytest

from tvbo import SimulationStudy

RECIPE = """
title: A study whose model derives a parameter through a function
label: Dose
key: Dose2020
experiments:
  - id: 1
    label: baseline
    dynamics:
      name: Relaxation
      label: Relaxation at a dose-dependent rate
      state_variables:
        x:
          equation: {rhs: "-rate * x"}
          description: deflection
      parameters:
        rate_0: {value: 2.0, description: rate without the drug}
        fall: {value: 0.5, description: fall of the rate at the full dose}
        dose: {value: 0.0, description: dose between 0 and 1}
        steepness: {value: 10.0, description: steepness of the response}
        midpoint: {value: 0.5, description: dose of the half response}
      derived_parameters:
        rate:
          description: rate at the current dose
          equation: {rhs: "rate_0 - fall*(sigma(dose) - sigma(0))/(sigma(1) - sigma(0))"}
      functions:
        sigma:
          arguments: [d]
          equation: {rhs: "1/(1 + exp(-steepness*(d - midpoint)))"}
    integration:
      method: Heun
      duration: 1.0
      step_size: 0.001
"""


@pytest.fixture(scope="module")
def study(tmp_path_factory):
    path = tmp_path_factory.mktemp("study") / "Dose.yaml"
    path.write_text(RECIPE)
    return SimulationStudy.from_file(str(path))


def _row(text, symbol):
    """The cells of the symbol table's row for *symbol*."""
    line = next(line for line in text.splitlines() if line.startswith(f"| ${symbol}$ |"))
    return [cell.strip() for cell in line.strip("|").split("|")]


def test_a_derived_parameter_is_a_numbered_equation_its_row_cites(study):
    text = study.report("qmd")
    assert re.search(r"\$\$\\mathrm\{rate\} = \\mathrm\{rate\}_\{0\} - .+?\$\$ \{#eq-relaxation-rate\}", text)
    assert _row(text, r"\mathrm{rate}")[3] == "@eq-relaxation-rate"


def test_no_table_cell_holds_a_formula(study):
    text = study.report("qmd")
    assert not [line for line in text.splitlines() if line.startswith("|") and "\\frac" in line]


def test_markdown_cites_the_number_the_equation_carries(study):
    text = study.report("markdown")
    number = re.search(r"\$\$\\mathrm\{rate\} = .+? \\tag\{(\d+)\}\$\$", text).group(1)
    assert _row(text, r"\mathrm{rate}")[3] == f"Eq. ({number})"


def test_an_unnumbered_report_still_says_where_the_value_comes_from(study):
    assert _row(study.report("qmd", equations="none"), r"\mathrm{rate}")[3] == "by its equation"


def test_the_symbol_table_alone_names_no_equation():
    from tvbo.report.document.models import symbol_table

    derived = SimpleNamespace(description="rate at the current dose", equation=SimpleNamespace(rhs="2*k"), unit="")
    model = SimpleNamespace(state_variables={}, parameters={}, derived_parameters={"rate": derived})
    table = symbol_table(model)
    assert "Value: by its equation" in table and "2" not in table


def test_a_derived_parameter_without_an_equation_shows_its_value():
    from tvbo.report.document.models import symbol_table

    fixed = SimpleNamespace(description="rate held fixed", equation=None, value=3.0, unit="")
    table = symbol_table(SimpleNamespace(state_variables={}, parameters={}, derived_parameters={"rate": fixed}))
    assert "Value: 3" in table and "by its equation" not in table


def test_a_function_is_defined_in_the_notation_of_its_uses(study):
    text = study.report("qmd")
    defined = next(line for line in text.splitlines() if "#eq-relaxation-sigma" in line)
    assert defined.startswith(r"$$\sigma{\left(d \right)} = ")
    assert r"\sigma{\left(\mathrm{dose} \right)}" in text
    assert "operatorname{sigma}" not in text
