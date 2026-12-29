"""The ``equation`` panel: the equations of the experiment a result was run with, typeset from the recipe the run froze beside it.

What a paper prints as its model's equation: a network of phase oscillators, its state equation and the delayed coupling that joins the nodes. The panel names the experiment and nothing else, so the equation in the figure is read from that run.

Self-contained: a result container and its recipe, dumped from a `SimulationExperiment` the way a run writes it, in ``tmp_path``, rendered under Agg.
"""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

import tvbo.specify.datamodel.pydantic as P
from tvbo.report.figures.blocks import _mathtext
from tvbo.report.figures.captions import _panel_descriptor
from tvbo.report.figures.drawers import CUSTOM_PANELS
from tvbo.report.figures.script import build_context, render, render_code

OSCILLATORS = {
    "id": 1,
    "dynamics": {
        "name": "PhaseOscillator",
        "parameters": {"omega": {"value": 0.06}},
        "coupling_inputs": {"c_glob": {}},
        "state_variables": {"theta": {"equation": {"rhs": "omega + c_glob"}, "coupling_variable": True}},
    },
    "network": {
        "coupling": {
            "Sinusoidal": {
                "parameters": {"a": {"value": 0.5}},
                "pre_expression": {"rhs": "sin(theta_j - theta_i)"},
                "post_expression": {"rhs": "a * gx"},
                "incoming_states": ["theta"],
                "local_states": ["theta"],
                "delayed": True,
            }
        }
    },
}
"""Phase oscillators joined by a delayed sinusoidal coupling, the network Koller2024 Fig. 3a prints the equation of."""

PIECEWISE = {
    "id": 1,
    "dynamics": {
        "name": "Ramp",
        "parameters": {"k": {"value": 1.0}},
        "state_variables": {"x": {"equation": {"rhs": "k", "conditionals": [{"condition": "x > 0", "expression": "-k"}]}}},
    },
}
"""A model whose state equation is written in branches, which the report typesets as cases."""


def _study(root, experiment):
    """A study holding the result container of *experiment* and the recipe its run writes beside it."""
    from tvbo import SimulationExperiment
    from tvbo.specify.sources.result_records import sidecar_path
    from tvbo.specify.sources.study_layout import study_path

    results = study_path("results", root=root)
    results.mkdir(parents=True)
    container = results / "exp-1_result.h5"
    xr.Dataset({"integration": (("time", "node"), np.zeros((3, 1)))}).to_netcdf(container, engine="h5netcdf")
    SimulationExperiment.from_dict(experiment).to_yaml(str(sidecar_path(container)))
    return root


@pytest.fixture
def study(tmp_path):
    """The phase oscillators' study."""
    return _study(tmp_path, OSCILLATORS)


def _figure(kind="equation", equation=None, **panel):
    """One panel typesetting the equations of experiment 1."""
    equation = {"used": {"experiment": 1}} if equation is None else equation
    return P.Figure(
        name="equation", layout="a", panels={"a": P.Panel(panel_key="a", kind=kind, equation=equation or None, **panel)}
    )


def _drawn(fig) -> str:
    """Every text the figure's one panel draws, one per line."""
    return "\n".join(text.get_text() for text in fig.axes[0].texts)


def test_the_network_equation_is_typeset_from_the_run_in_one_line(study):
    """The state equation is drawn at a receiving node with the delayed coupling sum that drives it filled in, one line as a paper prints its network model, its terms in the order the recipe writes them."""
    drawn = _drawn(render(_figure(), str(study), str(study / "out.png")))
    sum_ = r"a \sum_{j=0}^{n_{nodes} - 1} {w}_{i,j} \sin{\left(\theta_{j}{\left(t - {\tau}_{i,j} \right)} - \theta_{i}{\left(t \right)} \right)}"
    assert rf"$\dot{{\theta}}_{{i}} = \omega + {sum_}$" in drawn.splitlines()


def _network(omega=None, coupling=None):
    """The phase oscillators with *omega* and the coupling's entries overridden."""
    dynamics = {**OSCILLATORS["dynamics"], "parameters": {"omega": {"value": 0.06, **(omega or {})}}}
    sinusoidal = {**OSCILLATORS["network"]["coupling"]["Sinusoidal"], **(coupling or {})}
    return {**OSCILLATORS, "dynamics": dynamics, "network": {"coupling": {"Sinusoidal": sinusoidal}}}


def _network_equation(experiment, reorder=False) -> str:
    """The one state equation of *experiment* as a network's."""
    from tvbo import SimulationExperiment
    from tvbo.report.document.equations import network_equations_latex

    (equation,) = network_equations_latex(SimulationExperiment.from_dict(experiment), reorder=reorder)
    return equation


def test_reorder_prints_the_terms_in_sympys_canonical_order():
    """Asked to reorder, the network's equation is parsed evaluated, so its terms stand in SymPy's order rather than the recipe's."""
    assert r"\dot{\theta}_{i} = a \sum" in _network_equation(_network(), reorder=True)
    assert _network_equation(_network(), reorder=True).endswith(r"+ \omega")


def test_as_written_folds_the_numbers_of_a_product_and_keeps_every_other_node():
    """A product's numbers lead as one coefficient, a sum gets no factor of one before its summand, and a sine keeps the sign its argument was written with."""
    from sympy import Eq, IndexedBase, Sum, Symbol, evaluate, parse_expr, sin

    from tvbo.report.document.equations import equation_latex

    j, theta = Symbol("j"), Symbol("theta")
    with evaluate(False):
        product = parse_expr("(x - 1) * 2 * pi / 1000", evaluate=False)
        edges = Sum(Symbol("a") * IndexedBase("w")[j] * sin(IndexedBase("theta")[j] - theta), (j, 0, Symbol("n") - 1))
    y = Symbol("y")
    assert equation_latex(Eq(y, product)) == r"y = \frac{2 \pi}{1000} \left(x - 1\right)"
    assert equation_latex(Eq(y, edges)) == (r"y = \sum_{j=0}^{n - 1} a {w}_{j} \sin{\left({\theta}_{j} - \theta \right)}")


def test_a_parameter_that_takes_a_value_per_node_is_indexed_by_node():
    """A heterogeneous parameter is one value per node, so the network's equation writes it at the receiving node; a scalar one stays bare."""
    assert r"\dot{\theta}_{i} = {\omega}_{i} + a \sum" in _network_equation(_network(omega={"heterogeneous": True}))
    assert r"\dot{\theta}_{i} = \omega + a \sum" in _network_equation(_network())


def test_a_parameter_the_nodes_set_is_indexed_by_node_in_the_panel_too(tmp_path):
    """A node of the network setting a parameter makes it one value per node, and the panel, rebuilt from the run's recipe, prints the equation the report does."""
    from tvbo import SimulationExperiment
    from tvbo.report.document.equations import network_equations_latex

    nodes = [{"id": n, "label": label, "parameters": {"omega": {"value": 0.1 * n}}} for n, label in ((1, "A"), (2, "B"))]
    experiment = {**OSCILLATORS, "network": {**OSCILLATORS["network"], "nodes": nodes}}
    study = _study(tmp_path, experiment)
    drawn = _drawn(render(_figure(), str(study), str(study / "out.png")))
    (equation,) = network_equations_latex(SimulationExperiment.from_dict(experiment))
    assert r"= {\omega}_{i} + a \sum" in drawn and f"${equation}$" in drawn.splitlines()


def test_a_coupling_parameter_named_n_is_not_the_node_count():
    """TVB normalises by a coupling parameter `N`, which is not the number of nodes the sum runs over; its fraction stands before the sum, not under it."""
    equation = _network_equation(
        _network(coupling={"parameters": {"a": {"value": 0.5}, "N": {"value": 1.0}}, "post_expression": {"rhs": "a * gx / N"}})
    )
    assert r"= \omega + \frac{a}{N} \sum_{j=0}^{n_{nodes} - 1}" in equation


def test_the_report_names_the_coupling_by_its_input_and_prints_its_terms_as_written():
    """The coupling equation and the state equation that reads it use one symbol, and the terms keep the order the recipe writes, not SymPy's canonical `-sin(theta_i - theta_j)` and `b + a gx`."""
    from tvbo import SimulationExperiment
    from tvbo.report.document.models import coupling_prose

    offset = _network(
        coupling={"parameters": {"a": {"value": 0.5}, "b": {"value": 0.1}}, "post_expression": {"rhs": "a * gx + b"}}
    )
    prose = coupling_prose([SimulationExperiment.from_dict(offset)])
    assert r"$$c_{glob} = a \sum_{j=0}^{n_{nodes} - 1}" in prose and r"\right)} + b$$" in prose
    assert r"c_{\text{pre}} = \sin{\left(\theta_{j} - \theta_{i} \right)}" in prose
    assert r"c_{\text{post}} = a gx + b" in prose


def test_the_experiment_report_prints_the_coupling_as_the_study_report_does():
    """One experiment's report and a study's name the coupling by its input, read its states at their times over a network with delays and keep the recipe's order; `reorder` asks both for SymPy's."""
    from tvbo import SimulationExperiment

    coupling = {"parameters": {"a": {"value": 0.5}, "b": {"value": 0.1}}, "post_expression": {"rhs": "a * gx + b"}}
    spec = _network(coupling=coupling)
    nodes = [{"id": n, "label": label} for n, label in ((1, "A"), (2, "B"))]
    edges = [{"source": 1, "target": 2, "parameters": {"weight": {"value": 1.0}, "delay": {"value": 5.0, "unit": "ms"}}}]
    experiment = SimulationExperiment.from_dict({**spec, "network": {**spec["network"], "nodes": nodes, "edges": edges}})
    text = experiment.report()
    assert r"$$c_{glob} = a \sum_{j=0}^{n_{nodes} - 1}" in text and r"\theta_{j}{\left(t - {\tau}_{i,j} \right)}" in text
    assert r"c_{\text{pre}} = \sin{\left(\theta_{j} - \theta_{i} \right)}" in text
    assert r"c_{\text{post}} = a \cdot gx + b" in text
    assert r"c_{\text{pre}} = - \sin{\left(\theta_{i} - \theta_{j} \right)}" in experiment.report(reorder=True)


def test_a_declared_display_symbol_prints_in_the_network_equation():
    """A symbol the recipe declares for display is what the report prints, so the network's equation prints it too, for a parameter, one that varies by node, and a state."""
    assert r"= \Omega_{0} + a \sum" in _network_equation(_network(omega={"symbol": "Omega_0"}))
    assert r"= {\Omega_{0}}_{i} + a \sum" in _network_equation(_network(omega={"symbol": "Omega_0", "heterogeneous": True}))
    named = _network()
    named["dynamics"]["state_variables"] = {"theta": {**named["dynamics"]["state_variables"]["theta"], "symbol": "phi"}}
    equation = _network_equation(named)
    assert r"{\phi}_{j}{\left(t - {\tau}_{i,j} \right)} - {\phi}_{i}{\left(t \right)}" in equation and "theta" not in equation
    assert _mathtext(equation)


def test_the_post_expression_reads_the_receiving_node():
    """A diffusive coupling subtracts the receiving node's state after the sum, and a coupling parameter with a value per node is that node's."""
    coupling = {
        "parameters": {"a": {"value": 0.5, "heterogeneous": True}},
        "pre_expression": {"rhs": "x_j"},
        "post_expression": {"rhs": "a * (gx - x_i)"},
    }
    equation = _network_equation(_network(coupling=coupling))
    assert r"\omega + {a}_{i} \left(\sum" in equation and equation.endswith(r"- \theta_{i}{\left(t \right)}\right)")


def test_a_summand_with_a_whole_float_is_printed_under_its_factor():
    """A whole float in the pre-expression prints as an integer, which rebuilds the sum inside the product the post-expression makes of it."""
    equation = _network_equation(_network(coupling={"pre_expression": {"rhs": "2.0 * theta_j"}}))
    assert r"= \omega + a \sum_{j=0}^{n_{nodes} - 1} 2 " in equation


def test_a_curated_coupling_that_names_no_state_reads_the_models_coupling_variable():
    """The curated Kuramoto coupling is written in `x_j` and `x_i`, which the backend binds to the model's coupling variable, so the network's equation prints that state at its times."""
    experiment = {**OSCILLATORS, "network": {"coupling": {"K": {"iri": "tvbo:KuramotoCoupling", "delayed": True}}}}
    equation = _network_equation(experiment)
    assert r"- \theta_{i}{\left(t \right)} + \theta_{j}{\left(t - {\tau}_{i,j} \right)}" in equation and "x_{" not in equation


def test_a_local_input_is_fed_by_no_coupling():
    """A local input is TVB's surface coupling, which a region network does not feed, so the network's one coupling feeds the other input alone, as tvboptim wires it."""
    from tvbo import SimulationExperiment

    dynamics = {**OSCILLATORS["dynamics"], "coupling_inputs": {"c_glob": {}, "local_coupling": {"local": True}}}
    dynamics["state_variables"] = {
        "theta": {"equation": {"rhs": "omega + c_glob + local_coupling"}, "coupling_variable": True}
    }
    assert list(SimulationExperiment.from_dict({**OSCILLATORS, "dynamics": dynamics}).couplings_by_input()) == ["c_glob"]


def test_an_equation_panel_is_a_built_in_drawer(study):
    """`kind: equation` needs no code_modules, the emitted script reads the container when it is drawn, as a layer does, and the caption names the experiment."""
    figure = _figure()
    panel = next(p for p in build_context(figure, study, "out.png")["panels"] if p["key"] == "a")
    assert panel["render"] == "equation" and "equation" in CUSTOM_PANELS
    assert panel["ctx"]["opts"]["container"].endswith("exp-1_result.h5")
    assert _panel_descriptor(figure.panels["a"]) == "equations from experiment 1"


def test_a_missing_result_falls_back_to_the_placeholder(tmp_path):
    """An experiment not run yet draws the declared placeholder, and without one the render names the missing container."""
    fig = render(_figure(placeholder="model equation"), str(tmp_path), str(tmp_path / "o.png"))
    assert "model equation" in _drawn(fig)
    with pytest.raises(FileNotFoundError, match="not found when the figure was generated"):
        render(_figure(), str(tmp_path), str(tmp_path / "o.png"))


def test_a_fraction_standing_in_the_equation_is_set_at_display_size():
    """The report's display sets a fraction in the equation itself at full size and one in an exponent smaller, where mathtext's text style would shrink both."""
    assert _mathtext(r"c = \frac{a}{N} + e^{- \frac{t}{\tau}}") == r"$c = \dfrac{a}{N} + e^{- \frac{t}{\tau}}$"


def test_an_equation_mathtext_cannot_set_is_refused_with_its_parse_error(tmp_path):
    """A branched equation is typeset by the report as cases, which matplotlib's mathtext has no command for."""
    study = _study(tmp_path, PIECEWISE)
    with pytest.raises(ValueError, match=r"\\begin"):
        render(_figure(), str(study), str(study / "o.png"))


def test_an_equation_object_on_another_kind_is_refused(study):
    """`equation` names what a `kind: equation` panel typesets; on a cartesian panel it would be accepted and ignored."""
    with pytest.raises(ValueError, match="panel a: `equation`"):
        render_code(_figure(kind="cartesian"), str(study))


def test_an_equation_panel_names_its_experiment_and_nothing_else(study):
    """Without `equation` there is nothing to typeset, a layer would be ignored, and so would an output or a selection on the binding."""
    with pytest.raises(ValueError, match="panel a: .*names none"):
        render_code(_figure(equation={}), str(study))
    with pytest.raises(ValueError, match="panel a: .*draws no layer"):
        layers = [P.Layer(used=P.DataRef(experiment=1, output="integration"))]
        render_code(_figure(layers=layers), str(study))
    with pytest.raises(ValueError, match="panel a: the experiment.*output"):
        render_code(_figure(equation={"used": {"experiment": 1, "output": "integration"}}), str(study))


def test_a_kit_render_rule_waits_for_the_experiment_an_equation_panel_names():
    """The panel's binding is one of the figure's, so a workflow kit's render rule takes the run's container as an input and binds the script to it."""
    from tvbo.run.workflow.kit import figures as figure_workflow

    assert [str(ref.experiment) for ref in figure_workflow._figure_bindings(_figure())] == ["1"]


def test_a_coupling_neither_form_can_build_prints_no_equation():
    """A coupling whose symbolic form and whose equation both fail leaves its line out rather than failing the report."""
    from tvbo.report.document.equations import coupling_latex

    class Unbuildable:
        delayed = False

        def symbolic(self, delays):
            raise ValueError("no symbolic form")

        @property
        def equation(self):
            raise ValueError("no equation")

    assert coupling_latex(Unbuildable()) == ""
