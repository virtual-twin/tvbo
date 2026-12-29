"""A sweep scored by a function of streamed observations folds them in-carry, as a sweep that bundles them does.

An exploration declaring ``observable: {function: ..., arguments: ...}`` built every cell on the materialise path whatever its observations declared, so ``reduce: streaming`` was honoured by the base run and silently dropped by the sweep. A 379-node network at 0.1 ms over 660 s holds about 40 GB of trajectory per cell, and the first such sweep reached an 83 GB footprint before it was killed. The function now reads its inputs from the folded values whenever the base run streams the experiment's observations, and a plain observation beside them puts the sweep back on the materialise path. Both paths hand the function the same value under the same declaration, compared keyed by the swept parameter.
"""

import re

import numpy as np
import pytest
import xarray as xr

pytest.importorskip("jax")
pytest.importorskip("tvboptim")

from tvbo import SimulationExperiment  # noqa: E402

SPEC = """
label: Function-scored sweep
dynamics:
  name: Ramp
  parameters: {k: {value: 0.5}}
  state_variables:
    x: {equation: {rhs: "k + c_in"}, initial_value: 0.0}
  coupling_inputs: {c_in: {}}
network:
  label: Pair
  number_of_nodes: 2
  nodes: [{id: 0, label: A, dynamics: Ramp}, {id: 1, label: B, dynamics: Ramp}]
  edges:
    - {source: 0, target: 1, parameters: {weight: {value: 0.3}}, source_var: x_out, target_var: c_in, directed: true}
integration: {method: euler, step_size: 1.0, duration: 50.0, unit: ms}
functions:
  spread:
    source_code: "jnp.max(data) - jnp.min(data)"
    output_dims: {}
    arguments:
      data: {description: "The observation's values."}
  same:
    source_code: "data * 1.0"
    output_dims: {of: data}
    arguments:
      data: {description: "The observation's values."}
  scaled:
    source_code: "data * jnp.asarray(alpha)"
    output_dims: {of: data}
    arguments:
      data: {description: "The observation's values."}
      alpha: {description: "A literal factor, a number or a list."}
observations:
{observations}
explorations:
  sweep:
    mode: product
    space:
      - parameter: Ramp.k
        domain: {lo: 0.1, hi: 0.9, n: 3}
    observable:
      function: {function}
      arguments:
        data: {value: m.data}{extra}
"""

STREAMED = {
    "mean": "  m: {source: [x], aggregation: mean, reduce: streaming}",
    "observer": """  m:
    source: [x]
    period: 10.0
    reduce: streaming
    dynamics:
      name: RunningSum
      system_type: discrete
      state_variables:
        acc: {equation: {rhs: 'acc + x'}, initial_value: 0.0}
      output: [acc]""",
}

PLAIN = "\n  raw: {source: [x]}"


def _experiment(observation: str, function: str = "spread", folded: bool = True, extra: str = "") -> SimulationExperiment:
    observations = STREAMED[observation] + ("" if folded else PLAIN)
    spec = SPEC.replace("{observations}", observations).replace("{function}", function).replace("{extra}", extra)
    return SimulationExperiment.from_string(spec)


def _sweep_body(code: str) -> str:
    """The emitted exploration function, up to the next module-level definition."""
    return re.search(r"^def sweep\(.*?(?=^\S)", code, flags=re.M | re.S).group(0)


@pytest.mark.parametrize("observation", sorted(STREAMED))
def test_a_streamed_observation_is_folded_in_the_sweep(observation):
    assert "reduce=_stream_reduction(" in _sweep_body(_experiment(observation).render("tvboptim"))


def test_a_scoring_function_whose_output_axes_nothing_states_is_refused():
    experiment = _experiment("mean")
    experiment.functions["spread"].output_dims = None
    with pytest.raises(ValueError, match=r"'sweep' scores its cells by 'spread'.*`output_dims: \{\}` for one number"):
        experiment.render("tvboptim")


def test_the_axes_of_a_scoring_function_follow_from_its_equation():
    experiment = _experiment("mean", function="scaled", extra="\n        alpha: {value: 2.0}")
    experiment.functions["scaled"] = {
        "name": "scaled",
        "equation": {"rhs": "alpha * data"},
        "arguments": {"data": {}, "alpha": {}},
    }
    scores = SimulationExperiment.from_string(experiment.to_yaml()).run("tvboptim").explorations["sweep"].results
    assert scores.dims[1:] == ("variable", "node")


def test_a_scoring_function_declares_what_its_equation_does_not_tell():
    """The observation comes from a callable whose axes nothing states, so `1 - data` has none that can be followed."""
    opaque = "  m: {source: [x], pipeline: [{callable: {name: max, module: jax.numpy}}]}"
    spec = SPEC.replace('source_code: "jnp.max(data) - jnp.min(data)"', "equation: {rhs: 1 - data}")
    spec = spec.replace("{observations}", opaque).replace("{function}", "spread").replace("{extra}", "")
    experiment = SimulationExperiment.from_string(spec)
    assert experiment.run("tvboptim").explorations["sweep"].results.dims == ("Ramp.k",)
    experiment.functions["spread"].output_dims = None
    with pytest.raises(ValueError, match="scores its cells by 'spread'"):
        experiment.render("tvboptim")


@pytest.mark.parametrize("observation", sorted(STREAMED))
def test_a_set_the_base_run_cannot_stream_keeps_the_materialise_path(observation):
    assert "reduce=" not in _sweep_body(_experiment(observation, folded=False).render("tvboptim"))


@pytest.mark.parametrize("function", ["spread", "same"])
@pytest.mark.parametrize("observation", sorted(STREAMED))
def test_the_function_sees_the_same_value_either_way(observation, function):
    def scores(folded):
        return _experiment(observation, function, folded).run("tvboptim").explorations["sweep"].as_grid()

    folded, materialised = scores(True), scores(False)
    assert "Ramp.k" in folded.dims
    xr.testing.assert_allclose(folded, materialised, rtol=1e-10, atol=1e-12)
    assert float(folded.max() - folded.min()) > 0, "the swept parameter must move the score, or equality proves nothing"


def test_a_scoring_argument_is_a_literal_an_output_or_a_runtime_input():
    from tvbo.generate.backends.tvboptim.explorations import parse_observable_args

    extra = "".join(
        f"\n        {name}: {spec}"
        for name, spec in {
            "a": "{value: 0.5}",
            "b": "{value: 5}",
            "c": "{value: fc}",
            "d": "{}",
            "e": "{value: [0.5, 2.0]}",
        }.items()
    )
    arguments = _experiment("mean", extra=extra).explorations["sweep"].observable.arguments
    assert parse_observable_args(arguments) == [
        {"name": "data", "obs": "m", "key": "data"},
        {"name": "a", "literal": 0.5},
        {"name": "b", "literal": 5},
        {"name": "c", "obs": "fc", "key": "data"},
        {"name": "d", "obs": None, "key": None},
        {"name": "e", "literal": [0.5, 2.0]},
    ]


@pytest.mark.parametrize("alpha", ["0.5", "[0.5, 0.5]"], ids=["number", "list"])
@pytest.mark.parametrize("folded", [True, False])
def test_a_literal_argument_reaches_the_function_as_written(folded, alpha):
    """`alpha: {value: 0.5}` reaches the function as 0.5, not as output `5` of an observation named `0`, and `[0.5, 0.5]` as that list (G15)."""

    def scores(function, extra=""):
        return _experiment("mean", function, folded, extra).run("tvboptim").explorations["sweep"].as_grid()

    scaled = scores("scaled", f"\n        alpha: {{value: {alpha}}}")
    np.testing.assert_allclose(scaled, 0.5 * scores("same"), rtol=1e-12)
