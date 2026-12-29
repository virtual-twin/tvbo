"""A pipeline-step argument reads an array of its own experiment's network through a `used:` that names no WHERE and an `output` under `network.`.

A reference with no `experiment`, `analysis`, `cohort` or `iri` names this run, and `output: network.<name>` reads the network a run used, as it does from the network a saved run froze beside its container. When the code is generated that network is the experiment's own, so the array is read from it, rows picked by node label through `sel`, and embedded like any network array a `used:` reads. The network here is the curated BIDS folder the curated fits read, which has no sidecar an `iri` could name.
"""

import ast

import numpy as np
import pytest

pytest.importorskip("tvboptim")

from tvbo import SimulationExperiment

pytestmark = pytest.mark.backend_tvboptim

_NETWORK = "tvbo:networks/tpl-MNI152NLin2009cAsym_cohort-HCPYA_rec-SIFT2_atlas-DesikanKilliany_desc-SCFC_relmat"
_SEEDS = ["ctx-lh-lateraloccipital", "ctx-rh-lateraloccipital"]


def _spec(sel: str, output: str = "network.tractLength") -> str:
    return f"""
id: 1
dynamics:
  name: Rotor
  parameters:
    w: {{value: 0.0628}}
  state_variables:
    x: {{initial_value: 1.0, equation: {{rhs: "w * y"}}}}
    y: {{initial_value: 0.0, equation: {{rhs: "-w * x"}}}}
  output: [x]
network:
  iri: {_NETWORK}
integration: {{method: rk4, step_size: 1.0, duration: 4.0, transient_time: 0.0, unit: ms}}
execution: {{random_seed: 0, precision: float64}}
observations:
  seed_distance:
    pipeline:
      - name: distance
        equation: {{rhs: "mean(lengths, 0)"}}
        arguments:
          lengths: {{used: {{output: {output}, sel: {sel}}}}}
"""


def _embedded(code):
    """``{constant: array}`` for every `used:` array the code embeds as a module-level ``jnp.array`` of a literal."""
    return {
        node.targets[0].id: np.asarray(ast.literal_eval(node.value.args[0]))
        for node in ast.parse(code).body
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "").startswith("_used_")
    }


def _rows(exp, labels):
    """The tract-length rows of *labels*, read from the experiment's network by numpy."""
    held = [str(label) for label in exp.network.node_labels]
    lengths = np.asarray(exp.network.matrix("tractLength", format="dense"))
    return lengths[[held.index(label) for label in labels], :]


def test_the_rows_the_labels_name_are_embedded():
    exp = SimulationExperiment.from_string(_spec(f"{{node_i: {_SEEDS}}}"))
    embedded = _embedded(exp.render("tvboptim"))
    assert len(embedded) == 1
    np.testing.assert_array_equal(next(iter(embedded.values())), _rows(exp, _SEEDS))


def test_the_rows_follow_the_labels_not_the_order_of_the_network():
    exp = SimulationExperiment.from_string(_spec(f"{{node_i: {_SEEDS[::-1]}}}"))
    np.testing.assert_array_equal(next(iter(_embedded(exp.render("tvboptim")).values())), _rows(exp, _SEEDS[::-1]))


def test_the_mean_of_the_rows_is_the_seed_distance(observation_values):
    """The equation is the mean of the embedded rows, which the network stores at single precision."""
    exp = SimulationExperiment.from_string(_spec(f"{{node_i: {_SEEDS}}}"))
    got = np.asarray(observation_values(exp.run("tvboptim", quiet=True).observations.seed_distance))
    np.testing.assert_allclose(got.ravel(), _rows(exp, _SEEDS).mean(axis=0), rtol=1e-6)


def test_a_label_the_network_does_not_hold_is_refused_naming_those_it_holds():
    exp = SimulationExperiment.from_string(_spec("{node_i: [ctx-lh-lateraloccipital, ctx-lh-nowhere]}"))
    with pytest.raises(
        ValueError, match=r"'ctx-lh-nowhere'.*node_i.*holds \['ctx-lh-bankssts', 'ctx-lh-caudalanteriorcingulate'"
    ):
        exp.render("tvboptim")


def test_a_layer_the_network_does_not_hold_is_refused():
    exp = SimulationExperiment.from_string(_spec(f"{{node_i: {_SEEDS}}}", output="network.myelin"))
    with pytest.raises(KeyError, match=r"no edge matrix, per-node quantity or network array named 'myelin'"):
        exp.render("tvboptim")


def test_a_selection_on_a_dimension_the_network_labels_nothing_on_is_refused_naming_it():
    exp = SimulationExperiment.from_string(_spec(f"{{region: {_SEEDS}}}"))
    with pytest.raises(ValueError, match=r"`sel` selects on `region`, on which the network's `tractLength` has no labels"):
        exp.render("tvboptim")
