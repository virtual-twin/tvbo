"""A network that declares several couplings keys their parameters by role; the JAX backend hands the coupling a model reads its own parameters, not the whole keyed collection."""

import numpy as np
import pytest

pytest.importorskip("jax")

from tvbo import SimulationExperiment


def _experiment(coupling):
    """ReducedWongWangExcInh, whose one network input is `c_glob`, on a network that declares two couplings beside *coupling*."""
    experiment = SimulationExperiment(
        dynamics={"name": "ReducedWongWangExcInh", "iri": "tvbo:models/ReducedWongWangExcInh"},
        network={"iri": "network:example_3node_network", "coupling": coupling},
        integration={"method": "Heun", "duration": 20, "noise": None},
    )
    assert len(experiment.network.coupling) == 3
    return experiment


def test_a_model_reads_its_coupling_on_a_network_with_several():
    result = _experiment({"c_glob": {"iri": "tvbo:coupling_functions/Linear"}}).run("jax")
    assert np.isfinite(np.asarray(result.data)).all()


@pytest.mark.parametrize("backend", ["jax", "tvb", "tvboptim", "python"])
def test_an_input_no_coupling_is_named_for_is_refused_where_several_could_feed_it(backend):
    with pytest.raises(ValueError, match="name no coupling, and the network declares several they could read"):
        _experiment({"Linear": {"iri": "tvbo:coupling_functions/Linear"}}).run(backend)
