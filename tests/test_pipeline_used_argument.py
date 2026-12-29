"""A pipeline-step argument bound with `used:` to a network's array reads that array, embedded in the generated tvboptim code as a module constant.

The reference is resolved when the code is generated, through the one DataRef resolver (:func:`tvbo.specify.sources.dataref.resolve_dataref`), and written into the script as the network's edge matrices are, so a run and a kit's frozen script need neither the network file nor the tvbo database. The array here is one a small network on disk holds, named by its file.
"""

import ast
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("tvboptim")

from tvbo import Network, SimulationExperiment
from tvbo.specify.datamodel import Parameter

pytestmark = [pytest.mark.backend_tvboptim, pytest.mark.usefixtures("jax_float64")]

_STORED = np.random.default_rng(0).random(100)
_NETWORK = Path(tempfile.mkdtemp(prefix="tvbo_used_")) / "counts_relmat.yaml"
_USED = f"{{used: {{iri: '{_NETWORK}', output: counts}}}}"


@pytest.fixture(scope="module", autouse=True)
def network_with_an_array():
    """A two-node network on disk that holds the array ``counts``, which the recipes name by its file."""
    network = Network.from_matrix(np.array([[0.0, 1.0], [1.0, 0.0]]))
    network.parameters["counts"] = Parameter(name="counts", measure="counts", dims=["bin"])
    network.set_array("counts", _STORED)
    network.save(_NETWORK)
    yield
    shutil.rmtree(_NETWORK.parent)


_DYNAMICS = """
id: 1
dynamics:
  name: Rotor
  parameters:
    w: {value: 0.0628}
  state_variables:
    x: {initial_value: 1.0, equation: {rhs: "w * y"}}
    y: {initial_value: 0.0, equation: {rhs: "-w * x"}}
  output: [x]
integration: {method: rk4, step_size: 1.0, duration: 400.0, transient_time: 0.0, unit: ms}
execution: {random_seed: 0, precision: float64}
functions:
  cdf_distance: {iri: tvbo:functions/CDFDistance}
"""

_SPEC = (
    _DYNAMICS
    + f"""
observations:
  x_trace: {{source: [x], aggregation: none}}
  x_hist:
    source: [x_trace]
    pipeline:
      - callable: {{module: jax.numpy, name: histogram}}
        output: counts, edges
        arguments: {{a: {{value: x_trace}}, bins: {{value: 100}}}}
  distance:
    source: [x_hist]
    pipeline:
      - function: cdf_distance
        arguments: {{p: {{value: x_hist}}, q: {_USED}}}
  passed:
    source: [x]
    pipeline:
      - callable: {{module: jax.numpy, name: asarray}}
        arguments: {{a: {_USED}}}
  doubled:
    source: [x]
    pipeline:
      - name: twice
        equation: {{rhs: "2 * q"}}
        arguments: {{q: {_USED}}}
"""
)


def _embedded(code):
    """``{constant: array}`` for every `used:` array the code embeds as a module-level ``jnp.array`` of a literal."""
    return {
        node.targets[0].id: np.asarray(ast.literal_eval(node.value.args[0]))
        for node in ast.parse(code).body
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "").startswith("_used_")
    }


@pytest.fixture(scope="module")
def observed():
    return SimulationExperiment.from_string(_SPEC).run("tvboptim", quiet=True).observations


def test_the_code_embeds_the_stored_array_once():
    embedded = _embedded(SimulationExperiment.from_string(_SPEC).render("tvboptim"))
    assert len(embedded) == 1
    np.testing.assert_array_equal(next(iter(embedded.values())), _STORED)


def test_a_derived_observation_compares_with_the_embedded_array(observed, observation_values):
    p, q = observation_values(observed.x_hist), _STORED
    want = np.mean(np.abs(np.cumsum(p) / np.sum(p) - np.cumsum(q) / np.sum(q)))
    assert float(observation_values(observed.distance)) == pytest.approx(want, rel=1e-12)


def test_a_callable_step_receives_the_embedded_array(observed, observation_values):
    np.testing.assert_array_equal(observation_values(observed.passed), _STORED)


def test_an_equation_step_binds_the_embedded_array(observed, observation_values):
    np.testing.assert_array_equal(observation_values(observed.doubled), 2 * _STORED)


def test_a_derived_stage_given_its_input_through_used_takes_it_once(observation_values):
    """The stage's input argument `a` reads the array, so the source observation is not also passed positionally (G15)."""
    spec = (
        _DYNAMICS
        + f"""
observations:
  x_trace: {{source: [x], aggregation: none}}
  passed_on:
    source: [x_trace]
    pipeline:
      - callable: {{module: jax.numpy, name: asarray}}
        arguments: {{a: {_USED}}}
"""
    )
    observed = SimulationExperiment.from_string(spec).run("tvboptim", quiet=True).observations
    np.testing.assert_array_equal(observation_values(observed.passed_on), _STORED)


def test_a_kit_freezes_the_embedded_array(tmp_path):
    from tvbo.run.workflow.kit.frozen import freeze_backend_script, freeze_experiment_spec

    exp, spec = SimulationExperiment.from_string(_SPEC), tmp_path / "spec" / "exp-1.yaml"
    spec.parent.mkdir()
    freeze_experiment_spec(exp, spec, tmp_path, workflow_spec={}, bundle_root=None, written=set())
    frozen = (tmp_path / freeze_backend_script(spec, None, tmp_path, "tvboptim", "exp-1")).read_text()
    assert _embedded(frozen).keys() == _embedded(exp.render("tvboptim")).keys()
    np.testing.assert_array_equal(next(iter(_embedded(frozen).values())), _STORED)
    assert not (tmp_path / "constants").exists()


def test_a_local_reference_is_refused():
    spec = (
        _DYNAMICS
        + """
observations:
  x_trace: {source: [x], aggregation: none}
  distance:
    source: [x_trace]
    pipeline:
      - function: cdf_distance
        arguments: {p: {value: x_trace}, q: {used: {output: x_trace}}}
"""
    )
    with pytest.raises(
        ValueError,
        match=r"'distance', pipeline step 'cdf_distance': argument 'q' reads data with `used:` that is not a network's array",
    ):
        SimulationExperiment.from_string(spec).render("tvboptim")
