import numpy as np
import pytest

from tvbo import Coupling, Dynamics, Network, Observation, SimulationExperiment, database_path
from tvbo.specify.datamodel import Observation as SchemaObservation
from tvbo.generate.backends.tvboptim.utils import get_observation_refs
from tvbo.specify.sources import yaml_loader


def _two_node_bold_experiment(duration=1000.0):
    network = Network.from_matrix(
        weights=np.array([[0.0, 0.2], [0.1, 0.0]]),
        lengths=np.zeros((2, 2)),
        labels=["left", "right"],
    )
    network.coupling["Linear"] = Coupling.from_db("Linear")
    return SimulationExperiment(
        dynamics=Dynamics.from_db("ReducedWongWang"),
        network=network,
        integration={"method": "Heun", "duration": duration, "step_size": 0.1},
        observations=[
            Observation.from_db("TemporalAverage"),
            Observation.from_db("Bold_TVB"),
        ],
    )


def _aligned_observation_data(left, right):
    left = np.asarray(left)
    right = np.asarray(right)
    if left.ndim == right.ndim - 1 and right.shape[-1] == 1:
        right = right[..., 0]
    if right.ndim == left.ndim - 1 and left.shape[-1] == 1:
        left = left[..., 0]
    if left.shape[0] == right.shape[0] + 1:
        left = left[1:]
    elif right.shape[0] == left.shape[0] + 1:
        right = right[1:]
    return left, right


def test_bold_tvb_metadata_resolves_keyed_parameter_names():
    path = database_path / "observation_models" / "bold_tvb.yaml"
    observation = yaml_loader.load(str(path), target_class=SchemaObservation)

    assert observation.name == "BOLD_TVB"
    assert observation.parameters["TR"].name == "TR"
    assert observation.pipeline[1].equation.parameters["tau_f"].name == "tau_f"
    assert observation.pipeline[-1].equation.parameters["V_0"].name == "V_0"


def test_tvboptim_uses_native_monitors_for_tvb_class_references():
    pytest.importorskip("tvboptim")
    from tvbo.generate.backends.tvboptim.observations import TVBBold, TVBTemporalAverage

    experiment = _two_node_bold_experiment(duration=10.0)

    _, observation_names = get_observation_refs(experiment.observations)
    assert observation_names == ["TemporalAverage", "BOLD_TVB"]

    code = experiment.render_code("tvboptim")

    # The aliased import substring, not the whole `from ... import ...` line: black wraps the longer aliased import (>88 chars) into a parenthesized group, so an exact single-line match is brittle. The alias appears only in the native-monitor import either way.
    assert "TVBBold as _ExtTVBBold" in code
    assert "TVBTemporalAverage as _ExtTVBTemporalAverage" in code
    assert "'hrf_kernel': 'FirstOrderVolterra'" not in code

    namespace = experiment.execute("tvboptim")
    temporal_average = namespace.Temporalaverage(dt=0.1)
    bold = namespace.BoldTvb(dt=0.1)

    assert isinstance(temporal_average._monitor, TVBTemporalAverage)
    assert isinstance(bold._monitor, TVBBold)
    assert bold._monitor.period == 720.0
    assert bold._monitor.downsample_period == 4.0
    assert bold._monitor.k_1 == 5.6
    assert bold._monitor.V_0 == 0.02


def test_tvb_class_reference_monitors_trace_and_differentiate():
    """The monitors a TVB class reference resolves to are JAX code, so they sit inside a loss, a jitted scan or a vmapped sweep."""
    pytest.importorskip("tvboptim")
    import jax
    import jax.numpy as jnp
    from tvboptim.experimental.network_dynamics.result import NativeSolution

    from tvbo.generate.backends.tvboptim.observations import TVBBold, TVBTemporalAverage

    times = jnp.arange(1, 3001) * 1.0
    trajectories = (
        jnp.sin(times / 50.0)[None, :, None, None] * jnp.arange(1.0, 3.0)[:, None, None, None] * jnp.ones((2, 3000, 1, 2))
    )
    for monitor in (TVBTemporalAverage(voi=0, period=3.9), TVBBold(voi=0, period=1000.0, hrf_length=2000.0)):

        def total(ys, monitor=monitor):
            return monitor(NativeSolution(ts=times, ys=ys, dt=1.0, variable_names=("x",))).ys.sum()

        gradients = jax.jit(jax.vmap(jax.grad(total)))(trajectories)
        assert gradients.shape == trajectories.shape
        assert bool(jnp.all(jnp.isfinite(gradients))) and float(jnp.abs(gradients).sum()) > 0


def test_tvboptim_observations_match_native_tvb():
    """The tvboptim and TVB backends return the same observations under the same experiment.

    The tolerance is loose on purpose: two independent float64 Heun implementations (TVB's NumPy path and tvboptim's JAX path) sum and multiply in different orders, so identical maths diverges at the ULP level and accumulates linearly. ~1e-3 covers 10000 dt=0.1 steps; tighten it if either backend's integrator changes.
    """
    pytest.importorskip("tvb")
    pytest.importorskip("tvboptim")

    experiment = _two_node_bold_experiment()

    tvboptim_result = experiment.run("tvboptim")
    tvb_result = experiment.run("tvb")

    assert set(tvboptim_result.integration.observations.keys()) == {"TemporalAverage", "BOLD_TVB"}
    # tvb exposes the same canonical observation keys as tvboptim/jax.
    assert set(tvb_result.integration.observations.keys()) == {"TemporalAverage", "BOLD_TVB"}

    comparisons = [
        (
            tvboptim_result.integration.observations["TemporalAverage"].data,
            tvb_result.integration.observations["TemporalAverage"].data,
        ),
        (
            tvboptim_result.integration.observations["BOLD_TVB"].data,
            tvb_result.integration.observations["BOLD_TVB"].data,
        ),
    ]
    for tvboptim_data, tvb_data in comparisons:
        tvboptim_data, tvb_data = _aligned_observation_data(tvboptim_data, tvb_data)
        np.testing.assert_allclose(tvboptim_data, tvb_data, rtol=2e-3, atol=1e-4)


def test_derived_observation_arguments_bind_by_name():
    """A derived observation's `arguments:` is keyed by the callable's parameter, so the emitted call must name them.

    Emitted positionally, the binding was decided by whatever order the datamodel yielded the arguments mapping: a regenerated datamodel reversed it, and a two-spectrum reducer silently began computing `(post - pre)/post` where the recipe declares `(pre - post)/pre`. Every container written after that stored the wrong column, and nothing raised.
    """
    from tvbo.generate.formats.builtin import _render_tvboptim

    experiment = _two_node_bold_experiment(duration=200.0)
    experiment.observations["ratio"] = SchemaObservation(
        name="ratio",
        source=["TemporalAverage", "Bold_TVB"],
        pipeline=[
            {
                "name": "ratio",
                "callable": {"name": "divide", "module": "numpy"},
                "arguments": {"x1": {"name": "x1", "value": "TemporalAverage"}, "x2": {"name": "x2", "value": "Bold_TVB"}},
            }
        ],
    )
    call = next(line for line in _render_tvboptim(experiment).split("\n") if "numpy.divide(" in line)
    assert "x1=_obs_data(obs.TemporalAverage)" in call, call
    assert "x2=" in call, call
    assert "divide(_obs_data(" not in call, call  # nothing rides on the arguments mapping's order


def _emitted_function(code, name):
    """The function *name* as the rendered *code* defines it, run on its own."""
    import textwrap

    start = code.index(f"def {name}(")
    end = code.index("\n\n\n", start)
    namespace = {}
    exec(textwrap.dedent(code[start:end]), namespace)  # noqa: S102
    return namespace[name]


@pytest.mark.parametrize(
    ("voi", "kept"),
    [
        (slice(1, 3), ("x", "y")),
        (2, ("y",)),
        ([0, 2], ("S", "y")),
        (np.array([0, 2]), ("S", "y")),
        (np.array([True, False, True]), ("S", "y")),
        ([False, True, False], ("x",)),
        ([np.True_, np.False_, np.True_], ("S", "y")),
    ],
    ids=["slice", "index", "list", "array", "mask", "mask-as-list", "mask-of-numpy-bools"],
)
def test_a_monitor_names_the_variables_its_voi_selects_in_every_form(voi, kept):
    pytest.importorskip("tvboptim")
    names = _emitted_function(_two_node_bold_experiment().render_code("tvboptim"), "_kept_variable_names")
    result = type("Result", (), {"variable_names": ("S", "x", "y")})()
    assert names(result, voi) == kept
    with pytest.raises(ValueError, match="a mask of 2 entries"):
        names(result, np.array([True, False]))
