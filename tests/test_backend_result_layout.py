"""A result's mode axis follows the model on every backend: a three-node experiment gives the same axes on tvb, tvboptim, jax and the python runner, with a mode axis exactly where its model declares modes (``number_of_modes`` above 1). Its container names every output by what wrote it, ``<part>__<field>``, and an experiment whose names would meet a name tvbo writes there, or each other, is refused when it loads."""

import re
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

import tvbo
from tvbo import SimulationExperiment
from tvbo.run.results.experiment import ExperimentResult
from tvbo.run.results.optimization import InferenceResult, OptimizationResult
from tvbo.run.results.simulation import SimulationResult
from tvbo.run.results.tuning import AlgorithmResult
from tvbo.specify.elaboration.outputs import WRITTEN_NAMES

pytest.importorskip("tvb")
pytest.importorskip("tvboptim")

INTEGRATION = {"method": "Heun", "step_size": 0.5, "duration": 5.0}
"""Five milliseconds at 0.5 ms."""

LAYOUT = {"time": 10, "variable": ["V", "W"], "node": ["node_0", "node_1", "node_2"]}
"""The axes a Generic2dOscillator trajectory over `INTEGRATION` on `_experiment`'s three nodes has on every backend (`_layout`)."""

MONITOR = {"TemporalAverage": {"iri": "tvbo:observation_models/temporal_average_tvb", "period": 1.0}}
"""A monitor every backend computes."""

MEAN = {"source": ["V"], "pipeline": [{"callable": {"module": "jax.numpy", "name": "mean"}}]}
"""An observation: the mean of ``V``."""


def _experiment(model: str = "Generic2dOscillator", **sections) -> SimulationExperiment:
    """*model* at its curated defaults on a three-node random delay graph over `INTEGRATION`, with *sections* merged into the experiment."""
    return SimulationExperiment(
        id=9,
        label="layout",
        dynamics={"iri": f"tvbo:models/{model}"},
        network={
            "number_of_nodes": 3,
            "graph_generator": {
                "name": "RandomDelayGraph",
                "type": "RandomDelayGraph",
                "seed": 0,
                "parameters": {"max_delay": {"value": 2.0}},
            },
            "parameters": {"conduction_speed": {"value": 1.0}},
            "coupling": {"Linear": {"delayed": True}},
        },
        **{"integration": INTEGRATION} | sections,
    )


def _container(experiment: SimulationExperiment, backend: str, tmp_path, **save) -> xr.Dataset:
    """The result container *experiment* writes when run on *backend* and saved with *save*, read into memory."""
    return _saved(experiment.run(backend), tmp_path / backend, **save)


def _saved(result: ExperimentResult, where, **save) -> xr.Dataset:
    """The container *result* writes under *where*, read into memory."""
    written = result.save(str(where), compress=False, **save)
    with xr.open_dataset(next(path for path in written if path.endswith(".h5")), engine="h5netcdf") as ds:
        return ds.load()


def _sweep(name: str) -> dict:
    """An exploration called *name* over two values of the oscillator's ``a``."""
    return {"name": name, "space": [{"parameter": "Generic2dOscillator.a", "explored_values": [1.0, 2.0]}]}


def _layout(da) -> dict:
    """Each axis of *da* with its labels, the time axis by its length."""
    return {dim: len(da[dim]) if dim == "time" else da[dim].values.tolist() for dim in da.dims}


@pytest.mark.backend_tvb
@pytest.mark.backend_tvboptim
@pytest.mark.backend_jax
def test_one_experiment_lays_its_trajectory_out_alike_on_every_backend():
    layouts = {
        backend: _layout(_experiment().run(backend).integration.data) for backend in ("tvb", "tvboptim", "jax", "python")
    }
    assert all(layout == LAYOUT for layout in layouts.values()), layouts


@pytest.mark.backend_tvb
@pytest.mark.backend_tvboptim
def test_a_forward_run_writes_its_trajectory_as_the_integration_s_trajectory_alike_on_tvb_and_tvboptim(tmp_path):
    tvb, tvboptim = (_container(_experiment(), backend, tmp_path) for backend in ("tvb", "tvboptim"))
    assert list(tvb.data_vars) == list(tvboptim.data_vars) == ["integration__trajectory"]
    assert _layout(tvb["integration__trajectory"]) == _layout(tvboptim["integration__trajectory"]) == LAYOUT


@pytest.mark.backend_tvb
def test_a_result_is_saved_under_its_node_names_whatever_atlas_the_network_names(tmp_path):
    """Several curated atlases answer to Schaefer2018, which only a reader of the regions' other names has to tell apart."""
    experiment = _experiment()
    experiment.network.parcellation = {"atlas": {"name": "Schaefer2018"}}
    with pytest.raises(ValueError, match="Several curated BrainAtlas records"):
        experiment.network.region_alias_map()
    assert _container(experiment, "tvboptim", tmp_path)["integration__trajectory"]["node"].values.tolist() == LAYOUT["node"]


def test_a_monitor_of_a_model_without_modes_has_no_mode_axis_on_tvb():
    observations = _experiment(observations=MONITOR).run("tvb").integration.observations
    assert observations["TemporalAverage"].data.dims == ("time", "variable", "node")


@pytest.mark.backend_tvb
def test_a_model_that_declares_modes_keeps_its_mode_axis_on_tvb():
    data = _experiment("ReducedSetFitzHughNagumo").run("tvb").integration.data
    assert data.dims[-1] == "mode" and data["mode"].values.tolist() == [0, 1, 2]


@pytest.mark.backend_tvb
@pytest.mark.backend_tvboptim
@pytest.mark.parametrize("backend", ["tvb", "tvboptim"])
def test_a_timed_run_whose_integration_is_not_recorded_stores_its_timing_alone(backend, tmp_path):
    experiment = _experiment(integration=INTEGRATION | {"record": False}, execution={"timing": {"repeats": 1}})
    names = set(_container(experiment, backend, tmp_path).data_vars)
    assert names and all(name.startswith("timing__") for name in names), sorted(names)


@pytest.mark.backend_tvboptim
def test_an_integration_declared_recorded_keeps_its_trajectory_beside_its_observations(tmp_path):
    unset = set(_container(_experiment(observations=MONITOR), "tvboptim", tmp_path / "unset").data_vars)
    recorded = _experiment(integration=INTEGRATION | {"record": True}, observations=MONITOR)
    assert "integration__trajectory" not in unset
    assert set(_container(recorded, "tvboptim", tmp_path / "recorded").data_vars) == unset | {"integration__trajectory"}


@pytest.mark.parametrize(
    "slot, key",
    [
        ("observations", "integration"),
        ("observations", "network"),
        ("observations", "trajectory"),
        ("observations", "results"),
        ("observations", "time"),
        ("observations", "population"),
        ("explorations", "timing"),
        ("explorations", "observation"),
        ("explorations", "time"),
        ("explorations", "node"),
    ],
)
def test_a_key_the_result_already_uses_is_refused_at_load(slot, key):
    declared = {"observations": {key: MEAN}, "explorations": {key: _sweep(key)}}[slot]
    with pytest.raises(ValueError, match=rf"{slot} '{key}' .* take a name the result already uses"):
        _experiment(**{slot: declared})


def test_an_exploration_named_as_a_part_is_refused_at_load_whatever_its_key():
    with pytest.raises(ValueError, match=r"explorations 'integration' .* take a name the result already uses"):
        _experiment(explorations={"sweep": _sweep("integration")})


@pytest.mark.parametrize("name", ["trajectory", "results"])
def test_an_exploration_may_take_a_name_tvbo_writes_only_inside_a_part(name):
    """An exploration's name only ever leads the names of its own outputs and names its part of a timing record, so a name tvbo writes beside an observation, such as Schirner2023's `trajectory`, is free for it."""
    assert list(_experiment(explorations={name: _sweep(name)}).explorations) == [name]


def test_an_observation_may_share_a_name_with_a_keyed_spiking_output():
    assert list(_experiment(observations={"firing_rate": MEAN}).observations) == ["firing_rate"]


def test_two_observations_written_under_one_container_name_are_refused_at_load_naming_both():
    """``x_mean`` and ``x__mean`` are two names, and a container name collapses the run of underscores that separates its path's segments, so both would be written as ``integration__x_mean``."""
    with pytest.raises(
        ValueError, match=r"observations 'x_mean' and 'x__mean' .* both written to the result container as 'x_mean'"
    ):
        _experiment(observations={"x_mean": MEAN, "x__mean": MEAN})


def test_a_second_write_to_one_container_name_is_refused_by_that_name_when_saved(tmp_path):
    """The container's own refusal backs the one at load for a result built any other way."""
    level = xr.DataArray([1.0, 2.0], dims=["time"])
    result = ExperimentResult(
        integration=SimulationResult(observations={"x_mean": level, "x__mean": level}), source=_experiment()
    )
    with pytest.raises(ValueError, match=r"under one name, 'integration__x_mean'"):
        result.save(str(tmp_path), compress=False)


@pytest.mark.backend_tvboptim
@pytest.mark.parametrize("sections", [{}, {"observations": {"mean": MEAN | {"record": False}}}])
def test_an_unrecorded_integration_that_recorded_nothing_else_is_refused_when_saved(sections, tmp_path):
    """The refusal waits for the result, since a backend may record outputs of its own, such as Brian2's spikes, that no declaration names."""
    result = _experiment(integration=INTEGRATION | {"record": False}, **sections).run("tvboptim")
    with pytest.raises(ValueError, match=r"holds nothing to write: its integration declares `record: false`"):
        result.save(str(tmp_path), compress=False)


@pytest.mark.backend_tvboptim
def test_save_all_keeps_the_trajectory_of_an_integration_left_unset(tmp_path):
    result = _experiment(observations=MONITOR).run("tvboptim")
    assert "integration__trajectory" not in _saved(result, tmp_path / "recorded")
    assert "integration__trajectory" in _saved(result, tmp_path / "all", record_only=False)


def test_two_algorithms_written_under_one_container_name_are_refused_at_load():
    with pytest.raises(
        ValueError, match=r"algorithms 'tune_a' and 'tune__a' .* both written to the result container as 'tune_a'"
    ):
        _experiment(algorithms={"tune_a": TUNED["algorithms"]["tune"], "tune__a": TUNED["algorithms"]["tune"]})


@pytest.mark.backend_tvboptim
def test_save_all_keeps_the_trajectory_of_an_integration_declared_unrecorded(tmp_path):
    result = _experiment(integration=INTEGRATION | {"record": False}, observations=MONITOR).run("tvboptim")
    assert "integration__trajectory" not in _saved(result, tmp_path / "recorded")
    assert "integration__trajectory" in _saved(result, tmp_path / "all", record_only=False)


@pytest.mark.backend_tvboptim
def test_the_study_report_templates_read_only_what_a_forward_run_writes(tmp_path):
    """A scaffolded study's report reads the container of its forward run, a Generic2dOscillator network as here, so each variable a report template reads is one that container holds."""
    templates = Path(tvbo.__file__).parent / "cli" / "study_template"
    read = {name for path in templates.glob("report*.qmd.tmpl") for name in re.findall(r'ds\["([^"]+)"\]', path.read_text())}
    assert read and read <= set(_container(_experiment(), "tvboptim", tmp_path).data_vars), read


LEAK = {
    "label": "leak",
    "dynamics": {
        "name": "Leak",
        "parameters": {"k": {"value": 0.5}, "I": {"value": 0.0}},
        "state_variables": {"x": {"equation": {"rhs": "-k*x + I"}, "initial_value": 0.0}},
    },
    "network": {"number_of_nodes": 2},
    "integration": {"method": "euler", "step_size": 1.0, "duration": 20.0, "record": True},
    "events": {"I": {"event_type": "stimulus", "equation": {"rhs": "Piecewise((2.0, (t >= 5.0) & (t < 10.0)), (0.0, True))"}}},
    "observations": {"level": {"source": ["x"], "pipeline": MEAN["pipeline"]}},
}
"""Two leaky nodes driven by a pulse, whose trajectory, stimulus and observation ``level`` a run keeps."""

TUNED = {
    "algorithms": {
        "tune": {
            "objective": {"type": "activity_target", "target_variable": "x", "target_value": 0.5},
            "observations": ["level"],
            "update_rules": [
                {"name": "k_update", "target_parameter": {"name": "k"}, "equation": {"rhs": "k - eta * (level - 0.5)"}}
            ],
            "hyperparameters": [{"name": "eta", "value": 0.05}],
            "n_iterations": 3,
        }
    }
}
"""An algorithm tuning ``k`` on ``level``, which the results built by hand below are read against."""

USER_KEYS = {"level", "scan", "Leak.k", "fit", "tune", "k", "posterior", "E"}
"""Every name the containers below hold that their experiment declares: observation, exploration, axis, fit, algorithm, parameter, inference and population."""


def _by_hand(**parts) -> ExperimentResult:
    """A result holding *parts* and the spiking *extras* a backend attaches, read against `LEAK` with `TUNED`."""
    extras = parts.pop("extras", {})
    result = ExperimentResult(source=SimulationExperiment(**LEAK, **TUNED), **parts)
    result._extras.update(extras)
    return result


KINDS = {
    "forward run, events and timing": lambda: SimulationExperiment(**LEAK, execution={"timing": {"repeats": 1}}).run(
        "tvboptim"
    ),
    "sweep": lambda: SimulationExperiment(
        **LEAK, explorations={"scan": {"name": "scan", "space": [{"parameter": "Leak.k", "explored_values": [0.3, 0.5]}]}}
    ).run("tvboptim"),
    "fit": lambda: _by_hand(
        optimizations={
            "fit": OptimizationResult(
                name="fit",
                history={"loss": np.array([1.0, 0.5]), "wall_time": np.array([0.1, 0.2]), "stopped_at": 1},
                simulation=SimulationResult(observations={"level": np.asarray(0.4)}),
            )
        }
    ),
    "algorithm with post-tuning observations and selection": lambda: _by_hand(
        algorithms={
            "tune": AlgorithmResult(
                name="tune",
                state={"dynamics": {"k": np.full(2, 0.3)}},
                history={"level": np.array([0.6, 0.5, 0.4])},
                post_tuning_observations={"level": np.asarray(0.45)},
                selected_iteration=np.asarray(1),
                selected_value=np.asarray(0.5),
                stopped_at=np.asarray(2),
                last_window={"level": np.asarray(0.4)},
            )
        }
    ),
    "inference": lambda: _by_hand(
        inferences={
            "posterior": InferenceResult(
                name="posterior", posterior={"Leak.k": np.linspace(0.3, 0.5, 8)}, diagnostics={"Leak.k": {"r_hat": 1.01}}
            )
        }
    ),
    "spiking and synapse state": lambda: _by_hand(
        extras={
            "spikes": {"E": {"i": np.array([0.0, 1.0]), "t_ms": np.array([1.0, 2.0])}},
            "rates": {"E": 3.0},
            "sizes": {"E": 2},
            "synapse_state": {"E": {"t_ms": np.array([0.0, 1.0]), "vars": {"u": np.array([0.1, 0.2])}}},
        }
    ),
}
"""One result of each kind ``save`` writes: real runs where they are quick, the rest built by hand as their backends hand them over."""


def _unlisted(ds: xr.Dataset) -> list[str]:
    """Each name *ds* holds where an observation's key also lands and which is neither in `USER_KEYS` nor in `WRITTEN_NAMES`: a variable's first segment, its segment after ``integration`` or after an exploration, and its segment after ``algorithm__<name>``; an axis's first segment."""
    known = WRITTEN_NAMES | USER_KEYS
    unlisted = [str(dim) for dim in ds.dims if str(dim).split("__")[0] not in known]
    for name in map(str, ds.data_vars):
        segments = name.split("__")
        at = {0, 1 if segments[0] == "integration" or segments[0] in USER_KEYS else 0, 2 if segments[0] == "algorithm" else 0}
        unlisted += [name for i in at if i < len(segments) and segments[i] not in known]
    return unlisted


@pytest.mark.backend_tvboptim
@pytest.mark.parametrize("kind", KINDS)
def test_every_name_a_container_holds_beside_an_observation_is_listed_as_written(kind, tmp_path):
    """`WRITTEN_NAMES` is what an observation's key is refused against, so a name ``save`` starts writing where an observation lands fails here until it is listed. A search's front (``hypervolume`` on ``generation``), a multi-start fit (``start``, ``repetition``) and a staged algorithm (``stage``) are not among the kinds built here, so their names are held by the list alone."""
    ds = _saved(KINDS[kind](), tmp_path)
    assert len(ds.data_vars) > 1 and not _unlisted(ds), _unlisted(ds)


@pytest.mark.parametrize("backend", ["tvboptim", "jax", "tvb"])
@pytest.mark.parametrize("monitor", ["SubSample", "TemporalAverage", "GlobalAverage", "Raw"])
def test_a_monitor_records_its_source_under_the_axes_of_the_trajectory(backend, monitor):
    """Each backend returns the declared observation alone: one variable where it names one source, whatever else the model has."""
    experiment = _experiment(observations={"m": {"source": ["V"], "iri": f"tvbo:{monitor}", "period": 1.0}})
    recorded = experiment.run(backend).integration.observations["m"]
    recorded = recorded.data if isinstance(recorded, SimulationResult) else recorded.ys
    assert recorded.dims == ("time", "variable", "node") and recorded["variable"].values.tolist() == ["V"]
    assert recorded.sizes["node"] == (1 if monitor == "GlobalAverage" else 3)
