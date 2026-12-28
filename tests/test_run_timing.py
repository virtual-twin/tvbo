"""A run times itself where its experiment declares `execution.timing`, and stores the record in its result.

An evaluation is one execution of a part of the run, the forward run or an exploration, by the program the backend built for it. Each part is evaluated `warmup` times off the clock and `repeats` times on it, the timed evaluations along the record's `evaluation` dimension, from the same state, so the result of a timed run is the result of an untimed one. The record reaches the container as `timing__*` variables a `used:` reference reads. A backend whose record does not list `RunTiming` refuses the declaration by name, every backend that lists it passes the check, and an experiment that declares none renders the script it always did.
"""

from __future__ import annotations

import copy
import weakref
from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr

from tvbo import SimulationExperiment
from tvbo.specify.elaboration.features import refuse_unsupported
from tvbo.specify.sources import dataref

from .refusals import lacking, listing, refuses

MACHINE = {"peak_memory", "load_average", "n_cpus"}
"""The record's variables that describe the process and the machine, present whether or not a part was timed."""

PARTS = {"wall_time", "part_wall_time", "first_call", "finite", "baseline_memory"}
"""The record's variables that describe the timed parts, the process's peak before the first of them included."""


@pytest.fixture(autouse=True)
def _first_timed_run_of_its_process(monkeypatch):
    """Each test times as the first timed run of its process, the one whose record carries a baseline."""
    from tvbo.run import timing

    monkeypatch.setattr(timing, "_TIMED_IN_PROCESS", False, raising=False)


PROBE = {
    "id": 7,
    "label": "timed probe",
    "dynamics": {
        "name": "Probe",
        "parameters": {"k": {"value": -0.1}},
        "coupling_inputs": {"c": {"name": "c"}},
        "output": ["x", "y"],
        "state_variables": {
            "x": {"equation": {"rhs": "k * x"}, "initial_value": 1.0, "variable_of_interest": True, "coupling_variable": True},
            "y": {"equation": {"rhs": "c"}, "initial_value": 0.0, "variable_of_interest": True},
        },
    },
    "network": {
        "number_of_nodes": 2,
        "nodes": [{"id": 0, "label": "r0"}, {"id": 1, "label": "r1"}],
        "edges": [
            {
                "source": i,
                "target": j,
                "directed": True,
                "parameters": {"weight": {"name": "weight", "value": 0.5}, "length": {"name": "length", "value": 4.0}},
            }
            for i, j in ((0, 1), (1, 0))
        ],
        "parameters": {"conduction_speed": {"name": "conduction_speed", "value": 1.0}},
        "coupling": {
            "LinearCoupling": {
                "delayed": True,
                "parameters": {"a": {"value": 1.0}},
                "pre_expression": {"rhs": "x_j"},
                "post_expression": {"rhs": "a * gx"},
                "incoming_states": ["x"],
                "local_states": ["x"],
            }
        },
    },
    "execution": {"random_seed": 0, "precision": "float64"},
    "integration": {"method": "Euler", "step_size": 1.0, "duration": 12.0, "transient_time": 0.0},
}
"""Two nodes that send a decaying ``x`` to each other over a 4 ms tract, which tvboptim and tvb both integrate."""

SWEEP = {
    "sweep": {"name": "sweep", "mode": "product", "space": [{"parameter": "Probe.k", "explored_values": [-0.1, -0.2, -0.3]}]}
}
"""A three-cell grid over the decay rate."""


def _probe(timing=None, **sections):
    """The probe as an experiment, with *timing* under its ``execution`` and *sections* replacing its own."""
    spec = copy.deepcopy(PROBE) | copy.deepcopy(sections)
    if timing is not None:
        spec["execution"] = spec["execution"] | {"timing": timing}
    return SimulationExperiment(**spec)


# --------------------------------------------------------------------------- the record


def _timing():
    from tvbo.run import timing

    return timing


def test_a_part_is_evaluated_warmup_plus_repeats_times_and_the_timed_ones_are_kept():
    timing = _timing().RunTiming(warmup=2, repeats=3)
    calls = []
    assert timing.run("integration", lambda: calls.append(len(calls)) or len(calls)) == 5
    record = timing.record()
    assert record["wall_time"].dims == ("evaluation",) and record["wall_time"].sizes["evaluation"] == 3
    assert list(record["wall_time"]["evaluation"].values) == [0, 1, 2]
    assert record["first_call"].ndim == 0 and float(record["first_call"]) == timing.parts["integration"][0][0]
    np.testing.assert_array_equal(record["wall_time"].values, timing.parts["integration"][0][2:])
    assert set(record) == PARTS | MACHINE


def test_the_wall_time_is_the_sum_over_the_parts_and_each_part_is_kept_by_name():
    timing = _timing().RunTiming(warmup=1, repeats=2)
    timing.run("integration", lambda: 1.0)
    timing.run("sweep", lambda: 2.0)
    record = timing.record()
    assert record["part_wall_time"].dims == ("part", "evaluation")
    assert list(record["part_wall_time"]["part"].values) == ["integration", "sweep"]
    np.testing.assert_allclose(record["wall_time"].values, record["part_wall_time"].sum("part").values)
    np.testing.assert_allclose(float(record["first_call"]), sum(seconds[0] for seconds, _ in timing.parts.values()))
    np.testing.assert_array_equal(record["part_wall_time"].sel(part="sweep").values, timing.parts["sweep"][0][1:])


def test_without_a_warmup_the_first_call_is_the_first_timed_evaluation():
    timing = _timing().RunTiming(warmup=0, repeats=2)
    timing.run("integration", lambda: 1.0)
    record = timing.record()
    assert float(record["first_call"]) == float(record["wall_time"][0])


def test_setup_runs_before_each_evaluation_and_off_the_clock():
    timing = _timing().RunTiming(warmup=1, repeats=2)
    built = []

    def setup():
        import time

        time.sleep(0.05)
        built.append(len(built))
        return built[-1]

    assert timing.run("integration", lambda n: n, setup=setup) == 2
    assert built == [0, 1, 2]
    assert timing.parts["integration"][0].max() < 0.05


def test_an_evaluation_releases_its_result_before_the_next_is_computed():
    """Two results alive at once would double a timed run's peak memory."""
    timing = _timing().RunTiming(warmup=1, repeats=2)
    alive_at_call = []
    previous = []

    class Result:
        pass

    def call():
        alive_at_call.append([ref() is not None for ref in previous])
        result = Result()
        previous.append(weakref.ref(result))
        return result

    timing.run("integration", call)
    assert alive_at_call == [[], [False], [False, False]]


def test_finite_states_whether_the_last_evaluation_returned_finite_values():
    timing = _timing().RunTiming(warmup=0, repeats=1)
    timing.run("integration", lambda: {"x": np.ones(3), "labels": np.array(["a"]), "n": 3})
    assert float(timing.record()["finite"]) == 1.0
    timing.run("sweep", lambda: SimpleNamespace(results=[np.array([1.0, np.nan])]), read=lambda cells: cells.results)
    assert float(timing.record()["finite"]) == 0.0


def test_a_run_that_timed_no_part_records_the_process_and_the_machine_alone():
    record = _timing().RunTiming(warmup=1, repeats=5).record()
    assert set(record) == MACHINE
    assert float(record["peak_memory"]) > 1e6 and float(record["n_cpus"]) >= 1


def test_a_device_that_reports_its_memory_is_recorded_under_its_own_name(monkeypatch):
    timing = _timing()

    class Device:
        def __init__(self, name, stats):
            self.name, self.stats = name, stats

        def __str__(self):
            return self.name

        def memory_stats(self):
            return self.stats

    devices = [
        Device("cuda:0", {"peak_bytes_in_use": 2048, "bytes_in_use": 8}),
        Device("cuda:1", {"peak_bytes_in_use": 4096}),
        Device("cpu:0", None),
    ]
    monkeypatch.setattr(timing.jax, "local_devices", lambda: devices)
    monkeypatch.setattr(timing, "machine", lambda: {"host": "gpu-node"})
    peaks = timing.RunTiming(warmup=0, repeats=1).record()["device_peak_memory"]
    assert peaks.dims == ("device",)
    assert peaks.to_series().to_dict() == {"cuda:0": 2048.0, "cuda:1": 4096.0}


def test_a_host_whose_devices_report_no_memory_records_no_device_peak():
    assert "device_peak_memory" not in _timing().RunTiming(warmup=0, repeats=1).record()


def _wall_time(*seconds):
    """The `wall_time` of a record whose timed evaluations took *seconds*."""
    timing = _timing().RunTiming(warmup=0, repeats=len(seconds))
    timing.add("integration", list(seconds), finite=True)
    return timing.record()["wall_time"]


def test_an_analysis_reduces_timing_records_over_their_evaluations():
    """The ratio of Fig. 6a-c of Pille2026 as its analysis declares it: per model, the mean wall time of one backend over another's."""
    from tvbo.run.analysis.renderers import render
    from tvbo.specify.datamodel import Analysis

    def per_model(*records):
        return xr.concat(records, dim="model").assign_coords(model=["m0", "m1"])

    tvb = per_model(_wall_time(4.0, 6.0, 5.0), _wall_time(9.0, 9.0, 12.0))
    jax = per_model(_wall_time(1.0, 2.0, 3.0), _wall_time(3.0, 4.0, 2.0))
    analysis = Analysis(
        name="ratio",
        execution={"backend": "tvboptim", "precision": "float64"},
        equation={"rhs": "nanmean(tvb, evaluation) / nanmean(jax, evaluation)"},
    )
    out = render(analysis, {"tvb": tvb, "jax": jax})
    assert out.dims == ("model",) and out["model"].values.tolist() == ["m0", "m1"]
    np.testing.assert_allclose(out.values, [2.5, 10.0 / 3.0])


# --------------------------------------------------------------------------- the declaration


def test_the_declaration_loads_with_one_warmup_evaluation_unless_declared():
    timing = _probe(timing={"repeats": 5}).execution.timing
    assert (timing.warmup, timing.repeats) == (1, 5)
    assert _probe().execution.timing is None


@pytest.mark.parametrize("timing", [{}, {"warmup": 1}, {"repeats": 0}, {"repeats": 2, "warmup": -1}])
def test_a_declaration_without_a_positive_number_of_repeats_is_refused_at_load(timing):
    with pytest.raises(ValueError, match="repeats|warmup"):
        _probe(timing=timing)


# --------------------------------------------------------------------------- tvboptim


@pytest.mark.backend_tvboptim
def test_an_experiment_that_declares_no_timing_renders_no_timing_code():
    pytest.importorskip("tvboptim")
    code = _probe(explorations=SWEEP).render("tvboptim")
    assert "_TIMING" not in code and "RunTiming" not in code


@pytest.mark.backend_tvboptim
def test_a_timed_tvboptim_run_returns_the_untimed_result_and_its_record():
    pytest.importorskip("tvboptim")
    plain = _probe().run("tvboptim")
    timed = _probe(timing={"warmup": 1, "repeats": 3}).run("tvboptim")
    np.testing.assert_array_equal(np.asarray(timed.integration.data), np.asarray(plain.integration.data))
    record = timed.timing
    assert set(record) == PARTS | MACHINE
    assert record["wall_time"].sizes == {"evaluation": 3} and bool((record["wall_time"] > 0).all())
    assert list(record["part_wall_time"]["part"].values) == ["integration"]
    assert float(record["finite"]) == 1.0
    assert float(record["first_call"]) > float(record["wall_time"].max()), "the first evaluation pays tracing and compilation"
    assert "timing" not in plain


@pytest.mark.backend_tvboptim
def test_each_exploration_is_a_timed_part_beside_the_forward_run():
    pytest.importorskip("tvboptim")
    plain = _probe(explorations=SWEEP).run("tvboptim")
    timed = _probe(timing={"repeats": 2}, explorations=SWEEP).run("tvboptim")
    np.testing.assert_array_equal(np.asarray(timed.explorations.sweep.results), np.asarray(plain.explorations.sweep.results))
    record = timed.timing
    assert list(record["part_wall_time"]["part"].values) == ["integration", "sweep"]
    np.testing.assert_allclose(record["wall_time"].values, record["part_wall_time"].sum("part").values)
    assert record["wall_time"].sizes == {"evaluation": 2}


@pytest.mark.backend_tvboptim
def test_the_record_reaches_the_container_and_a_used_reference_reads_it(tmp_path):
    pytest.importorskip("tvboptim")
    result = _probe(timing={"repeats": 3}).run("tvboptim")
    container = next(path for path in result.save(str(tmp_path), compress=False) if path.endswith(".h5"))
    with xr.open_dataset(container, engine="h5netcdf") as ds:
        assert {name for name in ds.data_vars if name.startswith("timing__")} == {
            f"timing__{name}" for name in PARTS | MACHINE
        }
        assert ds["timing__wall_time"].dims == ("evaluation",) and ds["timing__part_wall_time"].dims == ("part", "evaluation")
        assert "integration__trajectory" in ds.data_vars, "a timed forward run still stores its trajectory"

    def read(output, **sel):
        ref = SimpleNamespace(
            experiment=7,
            iri=None,
            output=output,
            reconcile=None,
            sel=[SimpleNamespace(name=k, value=v) for k, v in sel.items()] or None,
        )
        return dataref.resolve_dataref(ref, results_root=tmp_path)

    np.testing.assert_array_equal(read("timing__wall_time").values, result.timing["wall_time"].values)
    np.testing.assert_array_equal(read("timing__part_wall_time", part="integration").values, result.timing["wall_time"].values)
    assert float(read("timing__peak_memory")) == float(result.timing["peak_memory"])


@pytest.mark.backend_tvboptim
def test_an_analysis_reduces_a_timed_run_s_wall_time_over_its_evaluations():
    pytest.importorskip("tvboptim")
    from tvbo.run.analysis.renderers import render
    from tvbo.specify.datamodel import Analysis

    time = _probe(timing={"repeats": 3}).run("tvboptim").timing["wall_time"]
    analysis = Analysis(
        name="mean_time",
        execution={"backend": "tvboptim", "precision": "float64"},
        equation={"rhs": "nanmean(time, evaluation)"},
    )
    np.testing.assert_allclose(float(render(analysis, {"time": time})), float(time.mean()))


@pytest.mark.backend_tvboptim
@pytest.mark.parametrize(
    "exploration, named",
    [
        ({"sweep_seeding": "from_previous", "record": ["x_mean"]}, "sweep"),
        (
            {
                "strategy": "nsga2",
                "objectives": ["x_mean"],
                "space": [{"parameter": "Probe.k", "domain": {"lo": -0.3, "hi": -0.1}}],
            },
            "sweep",
        ),
    ],
)
def test_an_exploration_without_one_mapped_execution_is_refused_by_name(exploration, named):
    pytest.importorskip("tvboptim")
    observations = {"x_mean": {"source": ["x"], "pipeline": [{"callable": {"module": "jax.numpy", "name": "mean"}}]}}
    experiment = _probe(timing={"repeats": 2}, explorations={"sweep": SWEEP["sweep"] | exploration}, observations=observations)
    with pytest.raises(NotImplementedError, match=rf"execution\.timing.*{named!r}"):
        experiment.render("tvboptim")


@pytest.mark.backend_tvboptim
def test_a_run_whose_algorithms_replace_the_forward_run_and_that_explores_nothing_is_refused():
    pytest.importorskip("tvboptim")
    from tvbo.generate.backends.tvboptim.explorations import refuse_untimed_parts

    refuse_untimed_parts([], forward_run=True)
    refuse_untimed_parts(
        [{"name": "sweep", "strategy": "grid", "sweep_seeding": "independent", "branch_seed": None}], forward_run=False
    )
    with pytest.raises(NotImplementedError, match=r"execution\.timing.*neither"):
        refuse_untimed_parts([], forward_run=False)


def test_an_exploration_named_as_the_forward_run_part_is_refused_at_load():
    with pytest.raises(ValueError, match=r"explorations 'integration' .* take a name the result already uses"):
        _probe(timing={"repeats": 2}, explorations={"integration": SWEEP["sweep"] | {"name": "integration"}})


@pytest.mark.backend_tvboptim
def test_the_in_process_engine_for_mixed_dynamics_refuses_the_declaration(monkeypatch):
    pytest.importorskip("tvboptim")
    monkeypatch.setattr("tvbo.generate.backends.base.BaseAdapter.is_heterogeneous", lambda adapter: True)
    with pytest.raises(NotImplementedError, match=r"execution\.timing.*HeterogeneousNetwork"):
        _probe(timing={"repeats": 2}).run("tvboptim")


# --------------------------------------------------------------------------- tvb


@pytest.mark.backend_tvb
def test_a_timed_tvb_run_integrates_a_fresh_simulator_per_evaluation_and_returns_the_untimed_result(tmp_path, monkeypatch):
    pytest.importorskip("tvb")
    plain = _probe().run("tvb")
    experiment = _probe(timing={"warmup": 1, "repeats": 2})
    from tvb.simulator.simulator import Simulator

    built, configure = [], Simulator.configure

    def counted(self, *args, **kwargs):
        built.append(self)
        return configure(self, *args, **kwargs)

    monkeypatch.setattr(Simulator, "configure", counted)
    timed = experiment.run("tvb")
    assert len(built) == 3 and len({id(simulator) for simulator in built}) == 3
    np.testing.assert_array_equal(np.asarray(timed.integration.data), np.asarray(plain.integration.data))
    record = timed.timing
    assert set(record) == PARTS | MACHINE
    assert record["wall_time"].sizes == {"evaluation": 2} and list(record["part_wall_time"]["part"].values) == ["integration"]
    assert float(record["finite"]) == 1.0
    container = next(path for path in timed.save(str(tmp_path), compress=False) if path.endswith(".h5"))
    with xr.open_dataset(container, engine="h5netcdf") as ds:
        assert ds["timing__wall_time"].dims == ("evaluation",)


@pytest.mark.backend_tvb
@pytest.mark.parametrize(
    "noise",
    [
        {"parameters": {"sigma": {"value": 0.1}}},
        {"noise_type": "ou", "parameters": {"sigma": {"value": 0.1}, "ntau": {"value": 5.0}}},
    ],
    ids=["white", "coloured"],
)
def test_a_timed_tvb_run_with_noise_returns_the_untimed_result(noise, caplog):
    """Each evaluation draws its noise from the start of the declared seed's stream, not from where the one before it stopped, and TVB finds the amplitudes as declared."""
    pytest.importorskip("tvb")
    sections = {"integration": PROBE["integration"] | {"noise": noise}}
    plain = _probe(**sections).run("tvb")
    timed = _probe(timing={"warmup": 1, "repeats": 2}, **sections).run("tvb")
    assert not np.array_equal(np.asarray(plain.integration.data), np.asarray(_probe().run("tvb").integration.data)), (
        "the noise acts"
    )
    np.testing.assert_array_equal(np.asarray(timed.integration.data), np.asarray(plain.integration.data))
    assert "Bad Simulator.integrator.noise.nsig" not in caplog.text


@pytest.mark.backend_tvb
def test_the_tvb_script_times_itself_where_the_experiment_declares_it():
    pytest.importorskip("tvb")
    assert "RunTiming(warmup=1, repeats=2)" in _probe(timing={"warmup": 1, "repeats": 2}).render("tvb")
    assert "RunTiming" not in _probe().render("tvb")


# --------------------------------------------------------------------------- refusals


@pytest.mark.parametrize("backend", lacking("RunTiming"))
def test_a_backend_that_times_nothing_refuses_the_declaration(backend):
    refuses(lambda: _probe(timing={"repeats": 2}), backend, "RunTiming", r"`execution\.timing`")


@pytest.mark.parametrize("backend", listing("RunTiming"))
def test_a_backend_that_lists_run_timing_passes_the_check(backend):
    refuse_unsupported(_probe(timing={"repeats": 2}), backend)


@pytest.mark.parametrize("backend", ["tvboptim", "tvb", "jax"])
def test_a_timing_declared_on_a_part_of_the_experiment_is_refused_on_every_backend(backend):
    sweep = SWEEP["sweep"] | {"execution": {"timing": {"repeats": 2}}}
    with pytest.raises(NotImplementedError, match=r"execution\.timing.*explorations\.sweep"):
        _probe(explorations={"sweep": sweep}).render(backend)


def test_a_format_that_writes_the_declaration_out_keeps_it():
    assert "timing" in _probe(timing={"repeats": 2}).render("yaml")


def test_an_analysis_that_declares_a_timing_record_is_refused():
    from tvbo.run.analysis.renderers import render

    analysis = SimpleNamespace(
        name="mean", execution=SimpleNamespace(timing=SimpleNamespace(warmup=1, repeats=2), backend=None)
    )
    with pytest.raises(NotImplementedError, match=r"analysis 'mean' declares `execution\.timing`"):
        render(analysis, {})
