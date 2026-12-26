"""A call the tvboptim backend renders by position is refused where an argument would reach another parameter than its key names (G17).

An optimization's loss and an exploration's scoring function are called with their ``arguments`` in the order the mapping declares them. An ``iri`` overlay deep-merges a curated loss's arguments with the ones a recipe writes for its own loss function, so the merged order belongs to neither function, and the generated call handed the curated target activity to the recipe's fourth parameter and fitted that. The declaration is now checked where the code is rendered: in a call that names a parameter of its function, every key has to be a positional parameter, at the position it is declared in. A call whose keys are labels of their own keeps the order it declares.
"""

from __future__ import annotations

import re
import sys

import pytest

from tvbo import SimulationExperiment, database_path

pytest.importorskip("tvboptim")

pytestmark = pytest.mark.backend_tvboptim

MODULE = "g17_study_losses"
"""The study-local module the callable loss is imported from, written per test."""

SPEC = """
id: 1
dynamics:
  name: Leak
  parameters:
    k: {value: 1.0}
    tau: {value: 5.0}
  state_variables:
    x: {initial_value: 0.0, equation: {rhs: "(k - x) / tau"}}
  output: [x]
network:
  number_of_nodes: 1
  nodes: [{id: 0, label: r0}]
  edges: []
integration: {method: euler, step_size: 0.1, duration: 4.0, unit: ms}
functions:
FUNCTIONS
observations:
  mean_x: {source: [x], aggregation: mean}
  last_x: {source: [x], aggregation: mean}
BLOCK
"""

FIT = """optimizations:
  fit:
    loss: {LOSS, arguments: {ARGUMENTS}}
    free_parameters: [{parameter: Leak.k}]
    algorithm: adam
    learning_rate: 0.01
    max_iterations: 2
"""

SWEEP = """explorations:
  sweep:
    space: [{parameter: Leak.k, domain: {lo: 0.5, hi: 1.5, n: 2}}]
    observable: {function: offset_loss, arguments: {ARGUMENTS}}
"""

SIGNATURE = r"offset_loss\(pred, target, bias, weight\)"

PRED, TARGET = "pred: {value: mean_x.data}", "target: {value: last_x.data}"

DECLARED = '  offset_loss: {source_code: "jnp.mean((pred - target) ** 2) + weight * bias", arguments: {pred: {}, target: {}, bias: {value: 0.0}, weight: {value: 1.0}}, output_dims: {}}'
"""The loss declared under ``functions:``, whose generated definition takes the arguments without a value first."""

LISTED = f"  listed_loss: {{callable: {{module: {MODULE}, name: offset_loss}}, output_dims: {{}}}}"
"""The module's loss under another name, listed under ``functions:``."""


def _render(block: str, arguments: str, loss: str = "function: offset_loss", functions: str = DECLARED) -> str:
    spec = SPEC.replace("BLOCK", block).replace("ARGUMENTS", arguments).replace("LOSS", loss).replace("FUNCTIONS", functions)
    return SimulationExperiment.from_string(spec).render_code("tvboptim")


def _passed(code: str) -> list[str]:
    """What the rendered call of ``offset_loss`` passes, in the order it passes it."""
    call = re.search(r"return offset_loss\(.*?\n\n", code, flags=re.S).group(0)
    return list(dict.fromkeys(re.findall(r"mean_x|last_x|0\.5|2\.0", call)))


@pytest.fixture
def study_module(tmp_path, monkeypatch):
    """A study-local loss module on ``sys.path``, as a recipe's ``code/`` puts one."""
    (tmp_path / f"{MODULE}.py").write_text(
        "import jax.numpy as jnp\n\n\ndef offset_loss(pred, target, bias=0.0, *, weight=1.0):\n    return jnp.mean((pred - target) ** 2) + weight * bias\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, MODULE, raising=False)


def test_the_merged_arguments_of_a_curated_loss_and_an_own_loss_are_refused():
    """The recipe that found it: the curated experiment's four loss arguments merged under the four of the recipe's own loss function."""
    spec = f"""
id: 1
iri: tvbo:experiments/EI_Tuning_FIC_EIB_Optimization
network: {{bids_dir: "{database_path / "networks" / "bids" / "dk_average"}"}}
functions:
  loss_ei_fcd:
    equation: {{rhs: "sqrt(mean((fc_pred - fc_target)**2)) + lam1 * mean((mean_rate - target_rate)**2) + lam2 * l_fcd"}}
    arguments:
      fc_pred: {{}}
      fc_target: {{}}
      mean_rate: {{}}
      l_fcd: {{}}
      target_rate: {{value: 4.0}}
      lam1: {{value: 1.0}}
      lam2: {{value: 1.0}}
observations:
  mean_H_e: {{source: [S_e], aggregation: mean}}
  l_fcd: {{source: [S_e], aggregation: mean}}
optimizations:
  gradient_eib:
    loss:
      function: loss_ei_fcd
      arguments:
        fc_pred: {{value: observations.fc_gradient.data}}
        fc_target: {{value: observations.fc_target.data}}
        mean_rate: {{value: observations.mean_H_e.data}}
        l_fcd: {{value: observations.l_fcd.data}}
"""
    experiment = SimulationExperiment.from_string(spec)
    assert list(experiment.optimizations["gradient_eib"].loss.arguments) == [
        "fc_pred",
        "fc_target",
        "mean_activity",
        "target_activity",
        "mean_rate",
        "l_fcd",
    ]
    with pytest.raises(
        ValueError,
        match=r"optimization 'gradient_eib': its loss passes 'mean_activity' to loss_ei_fcd\(fc_pred, fc_target, mean_rate, l_fcd, target_rate, lam1, lam2\), which takes no parameter of that name by position",
    ):
        experiment.render_code("tvboptim")


@pytest.mark.parametrize(
    ("block", "owner"),
    [(FIT, "optimization 'fit': its loss"), (SWEEP, "exploration 'sweep': its observable")],
    ids=["loss", "observable"],
)
def test_an_argument_that_is_no_parameter_is_refused(block, owner):
    """Beside arguments that name parameters, its value would reach whichever parameter stands at its position, here ``bias``."""
    with pytest.raises(
        ValueError, match=rf"{owner} passes 'offset' to {SIGNATURE}, which takes no parameter of that name by position"
    ):
        _render(block, f"{PRED}, {TARGET}, offset: {{value: 0.25}}")


@pytest.mark.parametrize(
    ("block", "owner"),
    [(FIT, "optimization 'fit': its loss"), (SWEEP, "exploration 'sweep': its observable")],
    ids=["loss", "observable"],
)
@pytest.mark.parametrize(
    ("arguments", "name", "declared", "parameter", "taker"),
    [(f"{TARGET}, {PRED}", "target", 1, 2, "pred"), (f"{PRED}, {TARGET}, weight: {{value: 2.0}}", "weight", 3, 4, "bias")],
    ids=["swapped", "skipped-default"],
)
def test_an_argument_declared_at_another_position_than_its_parameter_is_refused(
    block, owner, arguments, name, declared, parameter, taker
):
    """Every key is a parameter, and the declared order would hand one's value to another."""
    with pytest.raises(
        ValueError,
        match=rf"{owner} declares '{name}' as argument {declared}, and it is parameter {parameter} of {SIGNATURE}.* would reach '{taker}'",
    ):
        _render(block, arguments)


@pytest.mark.parametrize("block", [FIT, SWEEP], ids=["loss", "observable"])
@pytest.mark.parametrize(
    "extra", ["", ", bias: {value: 0.5}", ", bias: {value: 0.5}, weight: {value: 2.0}"], ids=["required", "one-default", "all"]
)
def test_arguments_declared_in_the_order_of_the_parameters_render_as_declared(block, extra):
    """The leading parameters, in their order, are a call of the function as written; the rest keep their defaults."""
    assert (
        _passed(_render(block, f"{PRED}, {TARGET}{extra}")) == ["mean_x", "last_x", "0.5", "2.0"][: 2 + extra.count("value")]
    )


@pytest.mark.parametrize("block", [FIT, SWEEP], ids=["loss", "observable"])
def test_arguments_labelled_with_names_of_their_own_are_passed_in_the_order_declared(block):
    """No key is a parameter of the function, so the keys are labels and the order is the binding, as in the curated ``rmse(x, y)`` loss."""
    labelled = "simulated: {value: mean_x.data}, empirical: {value: last_x.data}"
    assert _passed(_render(block, labelled)) == ["mean_x", "last_x"]


def test_a_callable_loss_is_held_to_the_signature_of_the_callable(study_module):
    """An imported loss has no declared arguments, so its own signature says what each position takes; a keyword-only parameter takes none."""
    callable_loss = f"callable: {{module: {MODULE}, name: offset_loss}}"
    assert f"from {MODULE} import offset_loss\n" in _render(FIT, f"{PRED}, {TARGET}, bias: {{value: 0.5}}", callable_loss, "")
    with pytest.raises(
        ValueError, match=r"declares 'target' as argument 1, and it is parameter 2 of offset_loss\(pred, target, bias\)"
    ):
        _render(FIT, f"{TARGET}, {PRED}", callable_loss, "")
    with pytest.raises(
        ValueError,
        match=r"passes 'weight' to offset_loss\(pred, target, bias\), which takes no parameter of that name by position",
    ):
        _render(FIT, f"{PRED}, {TARGET}, bias: {{value: 0.5}}, weight: {{value: 2.0}}", callable_loss, "")
    with pytest.raises(
        ValueError,
        match=r"optimization 'fit': its loss declares 'target' as argument 1, and it is parameter 2 of listed_loss\(pred, target, bias\)",
    ):
        _render(FIT, f"{TARGET}, {PRED}", "function: listed_loss", LISTED)


def test_a_callable_that_does_not_import_where_the_code_is_rendered_is_not_checked():
    """Its signature cannot be read without the module, which only the run needs, so the code renders as declared."""
    assert "from g17_absent_losses import offset_loss\n" in _render(
        FIT, f"{TARGET}, {PRED}", "callable: {module: g17_absent_losses, name: offset_loss}", ""
    )
