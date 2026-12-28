"""A delayed coupling's declared ``buffer_strategy`` reaches the tvboptim coupling it builds and changes no number of the run; a coupling without delays refuses it."""

import numpy as np
import pytest
import xarray as xr

from tvbo import SimulationExperiment

W = np.array([[0.0, 1.0, 0.0, 4.0], [0.0, 0.0, 2.0, 0.0], [3.0, 0.0, 0.0, 5.0], [0.0, 6.0, 0.0, 0.5]]) / 4.0
"""Source-by-target: ``W[i, j]`` is the weight of the edge ``i → j``."""


def _experiment(strategy=None, delayed=True, length=2.0):
    """Four Generic2dOscillator nodes coupled by Linear through `W`, every edge *length* long at speed 1, which a delayed coupling reads 40 steps of 0.05 back at the default 2."""
    edges = [
        {
            "source": i,
            "target": j,
            "directed": True,
            "parameters": {
                "weight": {"name": "weight", "value": float(W[i, j])},
                "length": {"name": "length", "value": length},
            },
        }
        for i in range(4)
        for j in range(4)
        if W[i, j]
    ]
    coupling = {
        "name": "Linear",
        "iri": "tvbo:Linear",
        "delayed": delayed,
        "parameters": {"a": {"name": "a", "value": 0.3}, "b": {"name": "b", "value": 0.0}},
    }
    if strategy:
        coupling["buffer_strategy"] = strategy
    network = {
        "number_of_nodes": 4,
        "nodes": [{"id": k} for k in range(4)],
        "edges": edges,
        "coupling": {"Linear": coupling},
        "parameters": {"conduction_speed": {"name": "conduction_speed", "value": 1.0}},
    }
    return SimulationExperiment(
        dynamics={"name": "Generic2dOscillator", "iri": "tvbo:Generic2dOscillator"},
        network=network,
        integration={"method": "Heun", "step_size": 0.05, "duration": 10.0},
    )


def _states(experiment):
    """*experiment*'s states on tvboptim as ``(step, variable, node)``."""
    result = experiment.run(format="tvboptim")
    data = next(
        d
        for c in (result, getattr(result, "integration", None))
        for d in (c, getattr(c, "data", None))
        if isinstance(d, xr.DataArray)
    )
    return np.stack([data.sel(variable=v).values.reshape(data.sizes["time"], -1) for v in ("V", "W")], axis=1)


@pytest.mark.backend_tvboptim
@pytest.mark.parametrize("strategy", ["roll", "circular", "preallocated"])
def test_a_declared_strategy_is_the_one_the_coupling_is_built_with(strategy):
    pytest.importorskip("tvboptim")
    module = _experiment(strategy).execute("tvboptim")

    assert module.Linear().buffer_strategy == strategy


@pytest.mark.backend_tvboptim
def test_an_undeclared_strategy_leaves_the_choice_to_tvboptim():
    pytest.importorskip("tvboptim")
    from tvboptim.experimental.network_dynamics.coupling import DelayedLinearCoupling

    assert "buffer_strategy" not in _experiment().render_code("tvboptim").split("class Linear(")[1].split("def pre(")[0]
    assert (
        _experiment().execute("tvboptim").Linear().buffer_strategy
        == DelayedLinearCoupling(incoming_states=["V"]).buffer_strategy
    )


@pytest.mark.backend_tvboptim
@pytest.mark.parametrize("strategy", ["circular", "preallocated"])
def test_every_strategy_integrates_the_same_run(strategy):
    pytest.importorskip("tvboptim")
    roll, other = _states(_experiment("roll")), _states(_experiment(strategy))

    assert np.ptp(roll) > 0.1
    assert float(np.max(np.abs(roll - other))) < 1e-12


def test_a_coupling_without_delays_refuses_a_strategy():
    with pytest.raises(ValueError, match="declares buffer_strategy: roll and is not delayed"):
        _experiment("roll", delayed=False).render_code("tvboptim")


def test_a_delayed_coupling_on_a_network_without_delays_keeps_no_history_to_declare():
    code = _experiment("roll", length=0.0).render_code("tvboptim")

    assert "class Linear(InstantaneousCoupling)" in code
    assert "buffer_strategy" not in code.split("class Linear(")[1].split("def pre(")[0]
