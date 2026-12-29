"""An observer that declares only its per-step output streams it: as a time mean, or as a monitor emitting one sample per period, each in the shape the output itself has.

Such an observer has no recurrence state of its own, so its time mean is the running sum of its output over the measured steps, and a producer bundle's text output is bound as text beside the numeric operators.
"""

from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from tvbo.generate.backends.tvboptim.reductions import resolve_reduction
from tvbo.specify.datamodel import DerivedVariable, Dynamics, Equation, Observation

from .reducer_harness import OBS_TEMPLATE, reducer_namespace


def _observer(output_rhs: str, **slots) -> Observation:
    """An observer of source ``x`` whose one derived variable is its output, with no state."""
    dynamics = Dynamics(
        name="observer",
        derived_variables={"out": DerivedVariable(name="out", equation=Equation(rhs=output_rhs))},
        output=["out"],
    )
    return Observation(name="obs", source=["x"], dynamics=dynamics, **slots)


class _Experiment:
    """The one thing a monitor reads off its experiment: the integration step its period is counted in."""

    integration = type("Integration", (), {"step_size": 1.0})()


def _trajectory(seed: int):
    """A recorded (time, state, node) trajectory with a nonzero offset, so a mean is not near zero."""
    return jnp.asarray(1.0 + 0.3 * np.random.default_rng(seed).standard_normal((512, 4, 6)))


def _run(red, trajectory, blocks):
    """The value the rendered reducer returns after folding *trajectory* in *blocks* equal blocks."""
    namespace = reducer_namespace()
    exec(
        compile(OBS_TEMPLATE.get_def("render_reduction").render(red=red, name="obs", s_idx=0, dt=1.0), "<reducer>", "exec"),
        namespace,
    )
    init, update, finalize = namespace["_reduction_obs"]()
    carry = init(trajectory[0], trajectory.shape[0])
    for block in jnp.split(trajectory, blocks):
        carry = update(carry, block)
    return np.asarray(finalize(carry))


def test_the_time_mean_of_a_stateless_output_is_its_mean_over_every_step():
    trajectory = _trajectory(0)
    value = _run(resolve_reduction(_observer("2 * x", aggregation="mean")), trajectory, 4)
    np.testing.assert_allclose(value, 2 * np.asarray(trajectory)[:, 0].mean(axis=0), rtol=1e-5)


def test_the_time_mean_of_a_scalar_output_is_one_scalar():
    trajectory = _trajectory(3)
    value = _run(resolve_reduction(_observer("sum_axis(x, 0)", aggregation="mean")), trajectory, 4)
    assert value.shape == ()
    np.testing.assert_allclose(value, np.asarray(trajectory)[:, 0].sum(axis=1).mean(), rtol=1e-5)


def test_a_stateless_monitor_emits_its_output_at_every_period():
    trajectory = _trajectory(1)
    value = _run(resolve_reduction(_observer("2 * x", period=8.0), _Experiment()), trajectory, 4)
    np.testing.assert_allclose(value, 2 * np.asarray(trajectory)[7::8, 0], rtol=1e-6)


@pytest.mark.parametrize("dims", [["time"], ["time", "region"], None])
def test_a_monitor_of_a_scalar_output_emits_one_scalar_per_sample_whatever_its_axes_are_called(dims):
    trajectory = _trajectory(2)
    value = _run(resolve_reduction(_observer("sum_axis(x, 0)", period=8.0, dims=dims), _Experiment()), trajectory, 4)
    assert value.shape == (trajectory.shape[0] // 8,)
    np.testing.assert_allclose(value, np.asarray(trajectory)[7::8, 0].sum(axis=1), rtol=1e-5)


def test_a_stateless_monitor_of_a_constant_output_emits_it():
    """An output that does not read the observed signal is still evaluated, once per step, since no state holds it."""
    trajectory = _trajectory(4)
    value = _run(resolve_reduction(_observer("3.0", period=8.0), _Experiment()), trajectory, 4)
    np.testing.assert_allclose(value, np.full(trajectory.shape[0] // 8, 3.0))


def test_a_stateless_observer_with_nothing_to_carry_is_refused_by_name():
    with pytest.raises(ValueError, match=r"'obs': its observer declares no state_variables"):
        resolve_reduction(_observer("2 * x"))


def test_an_observer_with_neither_state_nor_output_is_refused_by_name():
    observer = Observation(name="obs", source=["x"], dynamics=Dynamics(name="observer"), aggregation="mean")
    with pytest.raises(ValueError, match=r"'obs': its observer declares neither a state variable nor an output"):
        resolve_reduction(observer)


@pytest.fixture
def bundle(tmp_path):
    """A produced bundle file holding text group labels beside a numeric operator."""
    import h5py

    path = tmp_path / "bundle.h5"
    with h5py.File(path, "w") as store:
        store["group"] = np.array(["left", "right"], dtype=h5py.string_dtype())
        store["area"] = np.arange(3.0)
    return str(path)


def test_a_partition_over_a_bundle_leaves_its_text_outputs_out(bundle):
    """Only arrays are mapped over groups; the labels a bundle carries beside them are not."""
    from tvbo.generate.backends.tvboptim.reductions import holds_text

    assert holds_text({"lazy": (bundle, "group")})
    assert not holds_text({"lazy": (bundle, "area")})
    assert not holds_text({"value": 1.0})


def test_a_text_constant_stays_text(bundle):
    """A bundle's group labels load as the strings they are, where a numeric operator loads as a JAX array."""
    source = Path(OBS_TEMPLATE.filename).read_text()
    namespace = {"jnp": jnp}
    exec(source[source.index("def _load_constant") : source.index("${render_clock_helpers()}")], namespace)
    load = namespace["_load_constant"]
    assert [str(label) for label in np.asarray(load(bundle, "group")).astype(str)] == ["left", "right"]
    assert isinstance(load(bundle, "area"), jnp.ndarray)


@pytest.mark.parametrize("period, dims, last", [(None, (), 1274.0), (10.0, ("time",), 1275.0)])
def test_an_observer_that_reads_out_one_number_over_all_nodes_has_no_node_axis(period, dims, last):
    """The sum of 1 to 50, less the first step where the observer folds the whole run."""
    pytest.importorskip("tvboptim")
    from tvbo import SimulationExperiment

    spec = {
        "dynamics": {"name": "Ramp", "state_variables": {"x": {"equation": {"rhs": "1.0"}, "initial_value": 0.0}}},
        "network": {"number_of_nodes": 2},
        "integration": {"method": "euler", "step_size": 1.0, "duration": 50.0},
        "observations": {
            "total": {
                "source": ["x"],
                "reduce": "streaming",
                "dynamics": {
                    "name": "Sum",
                    "system_type": "discrete",
                    "state_variables": {"acc": {"equation": {"rhs": "acc + x"}, "initial_value": 0.0}},
                    "derived_variables": {"out": {"record": True, "equation": {"rhs": "mean(acc)"}}},
                },
            }
        },
    }
    if period:
        spec["observations"]["total"]["period"] = period
    total = SimulationExperiment.from_dict(spec).run("tvboptim").observations["total"]
    assert tuple(getattr(total, "dims", ())) == dims
    assert float(np.ravel(total)[-1]) == pytest.approx(last)
