"""An exploration whose every cell is a whole run (`each_cell: run`) over any slot of the experiment.

An axis is a dotted path into the experiment, and a cell is the experiment with the axis's value set at that path, as `tvbo run --set` sets it, then run whole: the backend, the model or the network's size is swept as a parameter is, and every cell writes under the stem of the experiment as declared. Each value has one label, the cell's wildcard, `--pin` value and coordinate: a value itself, a mapping whose only key is `iri` its IRI, any other mapping the label the axis declares. A path or a value a cell cannot set is refused by name before any cell runs, and a kit refuses a cell it would run otherwise than the study does.
"""

import copy
import json
import re
import subprocess
import sys

import numpy as np
import pytest
from typer.testing import CliRunner

from tvbo.classes.experiment import SimulationExperiment
from tvbo.classes.network import Network
from tvbo.cli import app
from tvbo.data.dataref import resolve_dataref
from tvbo.data.types import reassemble_experiment_results
from tvbo.datamodel import DataRef, ExplorationAxis
from tvbo.run import study as study_run
from tvbo.run.cells import (
    built_cells,
    cell_pins,
    pinned_value,
    refuse_kit_cells,
    refuse_run_cell_slots,
    run_cell_axes,
)
from tvbo.run.workflow import _read_cells, extract_axes, plan, rule_resources
from tvbo.utils import coerce_value

xr = pytest.importorskip("xarray")

G2D, KURAMOTO, SUPHOPF = "tvbo:models/Generic2dOscillator", "tvbo:models/Kuramoto", "tvbo:models/SupHopf"
_STEM = "exp-9_model-Generic2dOscillator_result"
_BACKEND = "execution.backend"
_N = "network.number_of_nodes"
_TRAJECTORY = "integration__trajectory"
_TIMING = {"timing": {"repeats": 2, "warmup": 0}}
runner = CliRunner()


def _axis(parameter: str, *values, **slots) -> dict:
    """One axis of a whole-run exploration over *values* at *parameter*, keyed by it."""
    return {parameter: {"parameter": parameter, "explored_values": list(values), **slots}}


_NETWORK = {
    "number_of_nodes": 3,
    "graph_generator": {
        "name": "RandomDelayGraph",
        "type": "RandomDelayGraph",
        "seed": 0,
        "parameters": {"max_delay": {"value": 2.0}},
    },
    "parameters": {"conduction_speed": {"value": 1.0}},
    "coupling": {"Linear": {"delayed": True}},
}
"""Three nodes of a generated network with delays, coupled linearly."""


def _experiment(*axes, **sections) -> SimulationExperiment:
    """Generic2dOscillator on :data:`_NETWORK` for ten steps, sweeping *axes* in a whole-run exploration, with *sections* in place of its own."""
    spec = {
        "id": 9,
        "label": "any",
        "dynamics": {"iri": G2D},
        "network": copy.deepcopy(_NETWORK),
        "integration": {"method": "Heun", "step_size": 0.5, "duration": 5.0},
        "execution": {},
        **sections,
    }
    if axes:
        space = {key: axis for declared in axes for key, axis in declared.items()}
        spec["explorations"] = {"bench": {"name": "bench", "each_cell": "run", "space": space}}
    return SimulationExperiment(**spec)


def _run(experiment, out) -> None:
    study_run.run_experiment(experiment, "x.yaml", out, options=study_run.RunOptions(compress=False))


def _plan(experiment):
    """The plan of a Snakemake kit for *experiment*."""
    return plan(study_key="s", experiment=experiment, backend=None, engine="snakemake")


def _kit_check(experiment, frozen) -> None:
    """The check a kit emitting *experiment* from the spec it froze, *frozen*, makes of every cell, given what its plan read of each cell, built once."""
    whole_run = [axis for axis in extract_axes(experiment) if axis.whole_run]
    _, networks = _read_cells(experiment, {}, "snakemake", whole_run, backend=None)
    refuse_kit_cells(experiment, frozen, networks)


def _kit(tmp_path, experiment, *args, engine="snakemake"):
    """What `tvbo workflow <engine>` says emitting a kit into `kit/` for *experiment* frozen under *tmp_path*."""
    spec = tmp_path / "exp.yaml"
    spec.write_text(experiment.freeze_yaml(tmp_path), encoding="utf-8")
    return runner.invoke(app, ["workflow", engine, str(spec), "-o", str(tmp_path / "kit"), *args])


@pytest.fixture(scope="module")
def backends_and_models(tmp_path_factory):
    """The results directory `tvbo run` writes for the timed experiment over `execution.backend: [tvboptim, tvb]` x two curated models, and the backend and model each cell ran with."""
    pytest.importorskip("tvboptim")
    pytest.importorskip("tvb")
    out, ran = tmp_path_factory.mktemp("cells"), []
    real = study_run._exec_one

    def _recorded(run, backend, *args, **kwargs):
        ran.append((backend, run.dynamics.name))
        return real(run, backend, *args, **kwargs)

    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(study_run, "_exec_one", _recorded)
        _run(
            _experiment(
                _axis(_BACKEND, "tvboptim", "tvb"), _axis("dynamics", {"iri": G2D}, {"iri": KURAMOTO}), execution=_TIMING
            ),
            out,
        )
    return out, ran


@pytest.mark.backend_tvboptim
@pytest.mark.backend_tvb
def test_each_cell_of_a_backend_and_a_model_axis_runs_on_its_own_backend_with_its_own_model(backends_and_models):
    _, ran = backends_and_models
    assert ran == [
        ("tvboptim", "Generic2dOscillator"),
        ("tvb", "Generic2dOscillator"),
        ("tvboptim", "Kuramoto"),
        ("tvb", "Kuramoto"),
    ]


@pytest.mark.backend_tvboptim
@pytest.mark.backend_tvb
def test_the_cells_gather_under_the_declared_stem_labelled_by_backend_and_model_iri_each_with_its_own_timing(
    backends_and_models,
):
    out, _ = backends_and_models
    assert sorted(path.name for path in out.glob("*_result.*")) == [f"{_STEM}.h5", f"{_STEM}.yaml"]
    with xr.open_dataset(out / f"{_STEM}.h5", engine="h5netcdf") as ds:
        assert ds.attrs["gathered_parts"] == 4
        assert ds["dynamics"].values.tolist() == [G2D, KURAMOTO] and ds[_BACKEND].values.tolist() == ["tvboptim", "tvb"]
        held = ds["cell_holds__variable"].sel({"dynamics": KURAMOTO, _BACKEND: "tvb"}).values
        assert ds["variable"].values[held].tolist() == ["theta"]
        wall = ds["timing__wall_time"]
        assert wall.dims == ("dynamics", _BACKEND, "evaluation") and (wall.values > 0).all()
        assert len({tuple(cell) for cell in wall.values.reshape(4, -1)}) == 4


@pytest.mark.backend_tvboptim
@pytest.mark.backend_tvb
def test_a_read_selecting_one_cell_by_its_labels_reads_what_the_run_set_there_writes(backends_and_models, tmp_path):
    out, _ = backends_and_models
    read = resolve_dataref(
        DataRef(experiment=9, output=_TRAJECTORY, sel={_BACKEND: "tvb", "dynamics": KURAMOTO}), results_root=out
    )
    _run(_experiment(dynamics={"iri": KURAMOTO}, execution={"backend": "tvb"}), tmp_path)
    with xr.open_dataset(tmp_path / "exp-9_model-Kuramoto_result.h5", engine="h5netcdf") as one:
        assert read["variable"].values.tolist() == ["theta"]
        np.testing.assert_array_equal(read.values, one[_TRAJECTORY].values)


@pytest.mark.backend_tvboptim
@pytest.mark.backend_tvb
def test_a_backend_axis_that_records_only_its_timing_gathers_the_timing_of_each_backend(tmp_path):
    pytest.importorskip("tvboptim")
    pytest.importorskip("tvb")
    unrecorded = {"method": "Heun", "step_size": 0.5, "duration": 5.0, "record": False}
    _run(_experiment(_axis(_BACKEND, "tvboptim", "tvb"), integration=unrecorded, execution=_TIMING), tmp_path)
    with xr.open_dataset(tmp_path / f"{_STEM}.h5", engine="h5netcdf") as ds:
        assert all(str(name).startswith("timing__") for name in ds.data_vars)
        assert ds["timing__wall_time"].dims == (_BACKEND, "evaluation") and (ds["timing__wall_time"].values > 0).all()


@pytest.mark.backend_tvboptim
def test_a_network_size_axis_runs_each_cell_on_a_network_of_its_size(tmp_path):
    pytest.importorskip("tvboptim")
    _run(_experiment(_axis(_N, 3, 4)), tmp_path)
    with xr.open_dataset(tmp_path / f"{_STEM}.h5", engine="h5netcdf") as ds:
        assert ds[_N].values.tolist() == [3, 4]
        assert ds["cell_holds__node"].values.tolist() == [[True, True, True, False], [True] * 4]
        trajectory = ds[_TRAJECTORY]
        assert np.isnan(trajectory.sel({_N: 3, "node": "node_3"})).all() and not np.isnan(trajectory.sel({_N: 4})).any()


@pytest.mark.backend_tvboptim
@pytest.mark.parametrize("pins", [(), (("integration", "fine"),)])
def test_a_duration_an_axis_over_the_integration_would_replace_is_refused(tmp_path, pins):
    axis = _axis("integration", {**_HEUN, "step_size": 1.0}, {**_HEUN, "step_size": 0.5}, explored_labels=["coarse", "fine"])
    options = study_run.RunOptions(duration=3.0, pins=pins)
    with pytest.raises(study_run.StudyRunError, match="--duration does not apply .* pin or whole-run axis 'integration'"):
        study_run.run_experiment(_experiment(axis), "x.yaml", tmp_path, options=options)
    assert not list(tmp_path.rglob("*_result.h5"))


def test_an_axis_over_whole_integration_records_runs_each_cell_at_its_own_step(tmp_path):
    pytest.importorskip("tvboptim")
    coarse, fine = ({"method": "Heun", "step_size": step, "duration": 5.0} for step in (0.5, 0.25))
    _run(_experiment(_axis("integration", coarse, fine, explored_labels=["coarse", "fine"])), tmp_path / "cells")
    read = resolve_dataref(
        DataRef(experiment=9, output=_TRAJECTORY, sel={"integration": "fine"}), results_root=tmp_path / "cells"
    )
    with xr.open_dataset(tmp_path / "cells" / f"{_STEM}.h5", engine="h5netcdf") as ds:
        assert ds["integration"].values.tolist() == ["coarse", "fine"]
        assert ds["cell_holds__time"].values.sum(axis=-1).tolist() == [10, 20]
    _run(_experiment(integration=fine), tmp_path / "one")
    with xr.open_dataset(tmp_path / "one" / f"{_STEM}.h5", engine="h5netcdf") as one:
        np.testing.assert_array_equal(read.values, one[_TRAJECTORY].values)


def test_a_kit_pins_each_cell_on_its_backend_and_model_and_asks_for_no_backend(tmp_path):
    said = _kit(tmp_path, _experiment(_axis(_BACKEND, "tvboptim", "tvb"), _axis("dynamics", {"iri": G2D}, {"iri": KURAMOTO})))
    assert said.exit_code == 0, said.output
    smk = (tmp_path / "kit" / "Snakefile").read_text()
    assert "EXP_EXP_9_BACKEND = ['tvboptim', 'tvb']" in smk and f"EXP_EXP_9_DYNAMICS = ['{G2D}', '{KURAMOTO}']" in smk
    cell = smk.split("rule exp_exp_9:", 1)[1].split("rule exp_exp_9_gather:", 1)[0]
    assert f'f"{{OUT_DIR}}/9/dynamics={{{{dynamics}}}}/backend={{{{backend}}}}/{_STEM}.h5"' in cell
    assert "--pin=dynamics={wildcards.dynamics}" in cell and "--pin=execution.backend={wildcards.backend}" in cell
    assert "--backend" not in cell


@pytest.mark.backend_tvboptim
@pytest.mark.backend_tvb
def test_a_nextflow_kit_pins_each_cell_on_its_backend_and_model_and_asks_for_no_backend(tmp_path):
    said = _kit(
        tmp_path,
        _experiment(_axis(_BACKEND, "tvboptim", "tvb"), _axis("dynamics", {"iri": G2D}, {"iri": KURAMOTO})),
        engine="nextflow",
    )
    assert said.exit_code == 0, said.output
    pipeline = (tmp_path / "kit" / "main.nf").read_text()
    cell = pipeline.split("process exp_exp_9 {", 1)[1].split("process exp_exp_9_gather {", 1)[0]
    assert "--pin=dynamics=${dynamics}" in cell and "--pin=execution.backend=${backend}" in cell
    assert "--backend" not in cell
    assert (
        f"exp_exp_9(channel.of('{G2D}', '{KURAMOTO}').combine(channel.of('tvboptim', 'tvb')), channel.value([]))" in pipeline
    )


def test_an_infinite_value_is_a_cell_which_a_kit_spells_as_python(tmp_path):
    said = _kit(tmp_path, _experiment(_axis("Generic2dOscillator.a", 1.0, float("inf"))))
    assert said.exit_code == 0, said.output
    assert "EXP_EXP_9_A = [1.0, float('inf')]" in (tmp_path / "kit" / "Snakefile").read_text()


def test_a_backend_asked_for_every_cell_of_a_backend_axis_is_refused(tmp_path):
    experiment = _experiment(_axis(_BACKEND, "tvboptim", "tvb"))
    said = _kit(tmp_path, experiment, "--backend", "tvb")
    assert said.exit_code != 0 and "--backend tvb would run every cell on one backend" in str(said.exception)
    with pytest.raises(study_run.StudyRunError, match=r"--backend does not apply to experiment 9"):
        study_run.run_experiment(experiment, "x.yaml", tmp_path, options=study_run.RunOptions(backend="tvb"))


_REFERENCED = {"iri": G2D, "parameters": {"a": {"name": "a", "used": {"experiment": 1, "output": "a"}}}}


@pytest.mark.parametrize(
    "axis, said",
    [
        (_axis(_N, 3, 4), r"cannot run the cell at network.number_of_nodes = 4.0, where This network states"),
        (
            _axis("network", {"number_of_nodes": 2}, {"number_of_nodes": 3}, explored_labels=["two", "three"]),
            r"whole-run axis 'network' sets the whole network",
        ),
        (
            _axis("dynamics", {"iri": G2D}, _REFERENCED, explored_labels=["plain", "referenced"]),
            r"whole-run axis 'dynamics' lists a value carrying a `used:` reference",
        ),
    ],
)
def test_a_kit_refuses_a_cell_it_would_run_otherwise_than_the_study(axis, said, tmp_path):
    emitted = _kit(tmp_path, _experiment(axis))
    told = " ".join(f"{emitted.output} {emitted.exception or ''}".split())
    assert emitted.exit_code != 0 and re.search(said, told), told
    assert not (tmp_path / "kit" / "Snakefile").exists()


def test_a_kit_refuses_a_cell_its_frozen_spec_cannot_pin(tmp_path):
    """A node count above the three nodes of a generated network, which the frozen spec stores."""
    experiment = _experiment(_axis(_N, 3, 4))
    spec = tmp_path / "exp.yaml"
    spec.write_text(experiment.freeze_yaml(tmp_path), encoding="utf-8")
    with pytest.raises(
        ValueError, match=r"the cell at network.number_of_nodes = 4.0 cannot be pinned on the spec a kit freezes"
    ):
        _kit_check(experiment, SimulationExperiment.from_file(str(spec)))


_DYNAMICS = ({"iri": G2D}, {"iri": KURAMOTO})
_HEUN = {"method": "Heun", "step_size": 0.5, "duration": 5.0}
_REFUSED = [
    (_axis("id", 1, 2), r"axis 'id', the experiment's `id`, which a cell cannot set"),
    (_axis("workflow.slurm.gres", "gpu:1", "gpu:4"), r"axis 'workflow.slurm.gres', the experiment's `workflow`"),
    (_axis("explorations", {}, explored_labels=["none"]), r"axis 'explorations', a path that reaches a whole-run exploration"),
    (
        _axis("explorations.bench.n_trials", 1, 2),
        r"axis 'explorations.bench.n_trials', a path that reaches a whole-run exploration",
    ),
    (_axis("explorations.grid.space", 1, 2), r"axis 'explorations.grid.space', a path through an exploration's `space`"),
    (_axis("network.nodes.label", "a", "b"), r"axis 'network.nodes.label', a path through `nodes`, a list"),
    (
        _axis("integration.noise.seed", 1, 2),
        r"axis 'integration.noise.seed', a path through `noise`, which the experiment leaves unset; declare the record",
    ),
    (_axis("execution.no_such_slot", 1, 2), r"axis 'execution.no_such_slot', which names no slot of Execution"),
    (_axis("integration.step_size", "fast", 0.5), r"axis 'integration.step_size' at 'fast', which its slot does not take"),
    (_axis("integration.step_size", float("nan"), 0.5), r"axis 'integration.step_size' at NaN, which labels no cell"),
    (_axis("Generic2dOscillator.a", "x", 1.0), r"axis 'Generic2dOscillator.a', a parameter, at values that are not numbers"),
    (
        _axis("dynamics", {"name": "A"}, {"iri": G2D}),
        r"axis 'dynamics' listing the record \{'name': 'A'\}, which no label names",
    ),
    (_axis("dynamics", *_DYNAMICS, explored_labels=["g2d"]), r"axis 'dynamics' with 1 label\(s\) for 2 value\(s\)"),
    (_axis("dynamics", *_DYNAMICS, explored_labels=["m", "m"]), r"axis 'dynamics' repeating a label of \['m', 'm'\]"),
    (
        _axis("dynamics", *_DYNAMICS, explored_labels=["g 2d", "k"]),
        r"axis 'dynamics' with the label\(s\) \['g 2d'\], which a file path",
    ),
    (
        _axis("dynamics", *_DYNAMICS, explored_labels=["01", "true"]),
        r"axis 'dynamics' with the label\(s\) \['01', 'true'\], which a command line reads back as \[1, True\], naming another label or none",
    ),
    (
        _axis("dynamics", {"iri": G2D}, {"iri": "tvbo:models/NoSuchModel"}),
        r"axis 'dynamics' at \{'iri': 'tvbo:models/NoSuchModel'\}, whose `iri` names no curated Dynamics",
    ),
    (
        _axis(_BACKEND, "tvb", "tvboptim", explored_labels=["a", "b"]),
        r"axis 'execution.backend' with `explored_labels` for values that are their own labels",
    ),
    (
        _axis("a", 1.0, 1.0 + 1e-12),
        r"axis 'a' with the label\(s\) \[1.0, 1.000000000001\], which a command line reads back as \[1.0, 1.000000000001\], naming another label or none",
    ),
    (
        _axis("dynamics", *_DYNAMICS, explored_labels=["../../x", "k"]),
        r"axis 'dynamics' with the label\(s\) \['../../x'\], which would place a cell's results outside the experiment's results folder",
    ),
    (
        _axis("description", "/x", "y"),
        r"axis 'description' with the label\(s\) \['/x'\], which would place a cell's results outside",
    ),
    (
        _axis("integration", _HEUN, {**_HEUN, "step_size": "5e-1"}, explored_labels=["a", "b"]),
        r"would run the cells at integration = 'a' and at integration = 'b' alike",
    ),
    (
        _axis("dynamics.parameters.a", {"name": "b", "value": 1.0}, {"value": 2.0}, explored_labels=["one", "two"]),
        r"axis 'dynamics.parameters.a' at \{'name': 'b', 'value': 1.0\}, which its slot does not take: the entry 'a' of `parameters` states the name 'b', and an entry is named by its key",
    ),
    (
        _axis("dynamics.parameters.a.value", "x", 1.0),
        r"axis 'dynamics.parameters.a.value', a parameter, at values that are not numbers",
    ),
    (
        _axis("model", "Generic2dOscillator", "Kuramoto"),
        r"axis 'model', whose slot `model` the schema marks readonly: Set from `dynamics\.name` when the experiment loads",
    ),
    (
        _axis("connectivity", {"number_of_nodes": 2}, {"number_of_nodes": 3}, explored_labels=["two", "three"]),
        r"axis 'connectivity', whose slot `connectivity` the schema marks deprecated: Use 'network' instead",
    ),
]


@pytest.mark.parametrize("axis, said", _REFUSED)
def test_an_axis_a_cell_cannot_set_is_refused_by_name_before_any_cell_runs(axis, said, tmp_path):
    with pytest.raises(ValueError, match=said):
        plan(study_key="s", experiment=_experiment(axis), backend=None, engine="snakemake")
    with pytest.raises(ValueError, match=said):
        study_run.run_experiment(_experiment(axis), "x.yaml", tmp_path)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "slots, said",
    [
        ({"explored_values": ["tvb", 1.0]}, r"lists \['tvb'\]"),
        ({"explored_values": [1.0], "explored_labels": ["a"]}, r"lists `explored_labels`"),
    ],
)
def test_a_sweep_in_one_program_is_refused_what_only_a_whole_run_sets(slots, said):
    space = {"a": {"parameter": "Generic2dOscillator.a", **slots}}
    with pytest.raises(ValueError, match=rf"exploration 'grid' sweeps axis 'Generic2dOscillator.a' in one program.*{said}"):
        _experiment(explorations={"grid": {"name": "grid", "space": space}})


def test_an_accelerator_axis_is_refused_by_tvbo_run_which_starts_one_process(tmp_path):
    with pytest.raises(study_run.StudyRunError, match=r"sweeps `execution.accelerator` over whole runs"):
        study_run.run_experiment(_experiment(_axis("execution.accelerator", "cpu", "gpu")), "x.yaml", tmp_path)


@pytest.mark.parametrize(
    "axis, label, labels",
    [
        (_axis("dynamics", *_DYNAMICS), "tvbo:models/Nope", rf"\['{G2D}', '{KURAMOTO}'\]"),
        (_axis("execution.random_seed", 0, 1), 7, r"\[0.0, 1.0\]"),
        (
            {"a": {"parameter": "Generic2dOscillator.a", "domain": {"lo": 0.0, "hi": 1.0, "n": 3}}},
            0.3,
            r"\[0.0, 0.5, 1.0\]",
        ),
    ],
)
def test_a_pin_at_a_label_the_axis_does_not_list_is_refused_naming_its_labels(axis, label, labels):
    (parameter,) = (declared["parameter"] for declared in axis.values())
    with pytest.raises(
        study_run.StudyRunError,
        match=rf"--pin {re.escape(parameter)}={re.escape(str(label))}: exploration axis '{parameter}' labels its points {labels}",
    ):
        study_run.apply_axis_pins(_experiment(axis), [(parameter, label)])


def test_a_pin_at_a_label_naming_two_points_is_refused():
    axis = ExplorationAxis(parameter="a", explored_values=[1.0, 1.0 + 1e-12])
    with pytest.raises(ValueError, match=r"labels its points \[1.0, 1.000000000001\], and 1.0 names 2 of them"):
        pinned_value(axis, 1.0)


@pytest.mark.parametrize("parameter", ["nosuch", "network.nosuch", "Generic2dOscillator.nosuch", "integration.nosuch"])
def test_a_pin_that_resolves_to_nothing_is_refused_naming_the_pin(parameter):
    with pytest.raises(study_run.StudyRunError, match=rf"^--pin: cannot resolve axis parameter '{re.escape(parameter)}': "):
        study_run.apply_axis_pins(_experiment(), [(parameter, 1.0)])


@pytest.mark.parametrize("order", [1, -1], ids=["sorted", "reversed"])
def test_a_model_parameter_is_set_on_the_model_a_dynamics_pin_sets_whatever_order_the_pins_come_in(order):
    experiment = _experiment(_axis("dynamics", {"iri": G2D}, {"iri": SUPHOPF}), _axis("a", 7.0))
    for pins, model in zip(cell_pins(run_cell_axes(experiment)), ["Generic2dOscillator", "SupHopf"], strict=True):
        run = copy.deepcopy(experiment)
        study_run.apply_axis_pins(run, pins[::order])
        assert (run.dynamics.name, run.dynamics.parameters["a"].value) == (model, 7.0)


def test_a_cell_whose_model_has_no_parameter_an_axis_sets_is_refused_naming_it_before_any_cell_runs(tmp_path):
    experiment = _experiment(_axis("dynamics", *_DYNAMICS), _axis("Generic2dOscillator.a", 7.0))
    said = rf"cannot run the cell at Generic2dOscillator.a = 7.0, dynamics = '{KURAMOTO}', where --pin: cannot resolve axis parameter 'Generic2dOscillator.a'"
    with pytest.raises(ValueError, match=said):
        plan(study_key="s", experiment=experiment, backend=None, engine="snakemake")
    with pytest.raises(ValueError, match=said):
        study_run.run_experiment(experiment, "x.yaml", tmp_path)
    assert not list(tmp_path.iterdir())


def test_numeric_text_reads_as_a_number_where_the_slot_is_numeric_and_stays_text_where_it_takes_text(tmp_path):
    """YAML reads `1e-3` as text: an in-program sweep, a whole-run parameter axis and the run's seed read it as a number, and the experiment's description keeps it as written, its label, which a `--pin` from the command line reads back as 0.001 and names."""
    spec = tmp_path / "exp.yaml"
    spec.write_text(
        f"""
id: 9
label: any
dynamics: {{iri: "{G2D}"}}
integration: {{method: Heun, step_size: 0.5, duration: 5.0}}
execution: {{}}
explorations:
  grid: {{name: grid, space: {{a: {{parameter: Generic2dOscillator.a, explored_values: [1e-3, 2e-3]}}}}}}
  bench:
    name: bench
    each_cell: run
    space:
      b: {{parameter: Generic2dOscillator.b, explored_values: [1e-3, 2e-3]}}
      seed: {{parameter: execution.random_seed, explored_values: ["7"]}}
      description: {{parameter: description, explored_values: [1e-3]}}
""",
        encoding="utf-8",
    )
    experiment = SimulationExperiment.from_file(str(spec))
    assert experiment.explorations["grid"].space["a"].explored_values == [0.001, 0.002]
    assert [axis.explored_values for axis in experiment.explorations["bench"].space.values()] == [
        [0.001, 0.002],
        [7.0],
        ["1e-3"],
    ]
    study_run.apply_axis_pins(experiment, [("description", coerce_value("1e-3"))])
    assert experiment.description == "1e-3"


def test_text_labels_that_read_back_to_themselves_name_their_cells(tmp_path):
    """`1` and `2` on a text slot, or `1e3` and `1.50` naming two models, read back from a command line as numbers that name their own labels."""
    for experiment in (
        _experiment(_axis("description", "1", "2")),
        _experiment(_axis("dynamics", *_DYNAMICS, explored_labels=["1e3", "1.50"])),
    ):
        plan(study_key="s", experiment=experiment, backend=None, engine="snakemake")
    experiment = _experiment(_axis("description", "1", "2"))
    study_run.apply_axis_pins(experiment, [("description", coerce_value("2"))])
    assert experiment.description == "2"


@pytest.mark.backend_tvboptim
def test_a_pin_beside_a_whole_run_axis_left_unpinned_is_set_in_each_cell_on_what_that_cell_runs(tmp_path):
    pytest.importorskip("tvboptim")
    experiment = _experiment(_axis("dynamics", {"iri": G2D}, {"iri": SUPHOPF}), _axis("a", 7.0, 8.0))
    ran, real = [], study_run._exec_one

    def _recorded(run, *args, **kwargs):
        ran.append((run.dynamics.name, run.dynamics.parameters["a"].value, run._pinned_axes["a"]))
        return real(run, *args, **kwargs)

    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(study_run, "_exec_one", _recorded)
        study_run.run_experiment(
            experiment, "x.yaml", tmp_path, options=study_run.RunOptions(compress=False, pins=[("a", 8.0)])
        )
    assert ran == [("Generic2dOscillator", 8.0, 8.0), ("SupHopf", 8.0, 8.0)]
    with xr.open_dataset(tmp_path / f"{_STEM}.h5", engine="h5netcdf") as ds:
        assert (ds["dynamics"].values.tolist(), float(ds["a"])) == ([G2D, SUPHOPF], 8.0)


_EXECUTIONS = {
    _BACKEND: ({"backend": "tvb"}, {"backend": "tvboptim"}),
    "execution.accelerator": ({"accelerator": "cpu"}, {"accelerator": "gpu"}),
}


@pytest.mark.parametrize("slot", list(_EXECUTIONS))
def test_an_axis_over_the_whole_execution_record_counts_as_one_on_the_backend_or_accelerator_it_sets(slot, tmp_path):
    experiment = _experiment(_axis("execution", *_EXECUTIONS[slot], explored_labels=["one", "two"]))
    if slot == _BACKEND:
        with pytest.raises(ValueError, match=r"sweeps execution.backend over whole runs on its axis 'execution'"):
            plan(study_key="s", experiment=experiment, backend="tvb", engine="snakemake")
        with pytest.raises(study_run.StudyRunError, match=r"--backend does not apply to experiment 9"):
            study_run.run_experiment(experiment, "x.yaml", tmp_path, options=study_run.RunOptions(backend="tvb"))
    else:
        with pytest.raises(
            study_run.StudyRunError, match=r"sweeps `execution.accelerator` over whole runs on its axis 'execution'"
        ):
            study_run.run_experiment(experiment, "x.yaml", tmp_path)
    assert not list(tmp_path.iterdir())


def test_two_whole_run_axes_on_one_slot_are_refused_naming_both():
    experiment = _experiment(_axis("Generic2dOscillator.a", 1.0, 2.0), _axis("a", 5.0))
    with pytest.raises(
        ValueError,
        match=r"cannot run the cell at Generic2dOscillator.a = 1.0, a = 5.0, where --pin: the axis 'Generic2dOscillator.a' of exploration 'bench' and the axis 'a' of exploration 'bench' set one slot, dynamics.parameters.a.value",
    ):
        plan(study_key="s", experiment=experiment, backend=None, engine="snakemake")


def _network(coupling: str) -> dict:
    """:data:`_NETWORK` with its coupling keyed *coupling*, whose `a` it states."""
    return {**_NETWORK, "coupling": {coupling: {"delayed": True, "parameters": {"a": {"name": "a", "value": 1.0}}}}}


@pytest.mark.parametrize(
    "axes, cell",
    [
        (
            (_axis("dynamics", {"iri": G2D}, {"iri": "tvbo:models/JansenRit"}), _axis("Generic2dOscillator.a", 7.0)),
            r"Generic2dOscillator.a = 7.0, dynamics = 'tvbo:models/JansenRit', where .*'Generic2dOscillator' names no coupling of the network, no external input, and not the dynamics 'JansenRit'",
        ),
        (
            (
                _axis("network", _network("Linear"), _network("Sigmoidal"), explored_labels=["lin", "sig"]),
                _axis("Linear.a", 0.25),
            ),
            r"Linear.a = 0.25, network = 'sig', where .*'Linear' names no coupling of the network",
        ),
    ],
    ids=["other-model", "renamed-coupling"],
)
def test_a_qualified_parameter_axis_sets_only_what_it_names_and_a_cell_without_it_is_refused_at_plan(axes, cell):
    with pytest.raises(ValueError, match=rf"cannot run the cell at {cell}"):
        plan(study_key="s", experiment=_experiment(*axes), backend=None, engine="snakemake")


def test_a_cell_that_cannot_be_built_is_refused_naming_it_before_any_cell_runs(tmp_path):
    """A node count above the three nodes a stored network holds fails to build that cell, which is named before any cell runs."""
    Network.from_matrix(weights=np.ones((3, 3)), lengths=np.ones((3, 3)), labels=["A", "B", "C"]).save(tmp_path / "net.yaml")
    stored = {"data_file": str(tmp_path / "net.h5")}
    experiment = _experiment(_axis("network", _NETWORK, stored, explored_labels=["generated", "stored"]), _axis(_N, 5))
    said = r"cannot run the cell at network = 'stored', network.number_of_nodes = 5.0, where This network states `number_of_nodes: 5`"
    with pytest.raises(ValueError, match=said):
        plan(study_key="s", experiment=experiment, backend=None, engine="snakemake")
    out = tmp_path / "out"
    with pytest.raises(ValueError, match=said):
        study_run.run_experiment(experiment, "x.yaml", out)
    assert not out.exists()


_UNREAD = {
    "nodes": [{"id": i, "label": label} for i, label in enumerate("ABC")],
    "edges": [{"label": "weight", "used": {"cohort": "one", "query": {"desc": "SC", "suffix": "relmat"}, "output": "weight"}}],
}
"""A network whose weights a cohort no dataset of the study declares holds, so they cannot be read when a kit is emitted."""


@pytest.mark.parametrize("axis", [_axis(_BACKEND, "tvb", "tvboptim"), _axis("network.conduction_speed", 1.0, 2.0)])
def test_a_kit_reads_no_network_for_an_axis_that_cannot_change_it(axis):
    experiment = _experiment(axis, network=_UNREAD)
    _kit_check(experiment, copy.deepcopy(experiment))


def test_a_kit_refuses_by_name_an_axis_that_can_change_a_network_whose_data_it_cannot_read():
    experiment = _experiment(_axis("network.label", "a", "b"), network=_UNREAD)
    with pytest.raises(
        ValueError,
        match=r"whole-run axis 'network.label' can change the network, whose data cannot be read when the kit is emitted \(cohort 'one'",
    ):
        _kit_check(experiment, copy.deepcopy(experiment))


def test_a_kit_takes_a_network_holding_nan_for_the_network_it_is(tmp_path):
    weights = np.array([[0.0, np.nan, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]])
    Network.from_matrix(weights=weights, lengths=np.ones((3, 3)), labels=["A", "B", "C"]).save(tmp_path / "net.yaml")
    said = _kit(tmp_path, _experiment(_axis("network.label", "a", "b"), network=Network.from_file(str(tmp_path / "net.yaml"))))
    assert said.exit_code == 0, said.output


@pytest.mark.backend_tvboptim
def test_a_run_pinned_on_an_axis_named_like_a_variable_it_writes_is_refused_rather_than_replacing_it(tmp_path):
    """A `--pin` of the bare axis `a` of a sweep, beside whose other axis the container writes the observation `a` bare: the pin's coordinate `a` would replace that variable."""
    pytest.importorskip("tvboptim")
    mean = {"source": ["V"], "pipeline": [{"callable": {"module": "jax.numpy", "name": "mean"}}]}
    experiment = _experiment(observations={"a": mean})
    experiment.explorations = {
        "grid": {"name": "grid", "space": {**_axis("a", 1.0, 2.0), **_axis("Generic2dOscillator.b", -10.0, -9.0)}}
    }
    with pytest.raises(ValueError, match=r"pinned on the axis 'a', .* also writes the variable 'a'"):
        study_run.run_experiment(
            experiment, "x.yaml", tmp_path, options=study_run.RunOptions(compress=False, pins=[("a", 1.0)])
        )


def test_an_axis_reads_the_numbers_it_lists_as_floats_and_keeps_every_other_value():
    axis = ExplorationAxis(parameter="x", explored_values=[0, 3, True, "tvb", {"iri": G2D}])
    assert axis.explored_values == [0.0, 3.0, True, "tvb", {"iri": G2D}]
    assert [type(v) for v in axis.explored_values[:3]] == [float, float, bool]
    axis.explored_values = [np.int64(2)]
    assert type(axis.explored_values[0]) is float


def test_a_read_of_an_output_one_model_never_wrote_is_refused_naming_its_cell_by_label(tmp_path):
    parts = []
    for i, (model, data) in enumerate(
        [(G2D, {"x": ("time", [1.0, 2.0]), "y": ("time", [0.0, 1.0])}), (KURAMOTO, {"y": ("time", [2.0, 3.0])})]
    ):
        path = tmp_path / str(i) / f"{_STEM}.h5"
        path.parent.mkdir()
        xr.Dataset(data, coords={"time": [0.5, 1.0], "dynamics": model}, attrs={"sidecar_file": "r.yaml"}).to_netcdf(
            path, engine="h5netcdf"
        )
        parts.append(str(path))
    out = tmp_path / "out"
    reassemble_experiment_results(
        parts, str(out), stem=_STEM, compress=False, axes=lambda: {"dynamics": (G2D, KURAMOTO)}, whole_run={"dynamics"}
    )
    with pytest.raises(ValueError, match=rf"'x'.*never written by the cell at dynamics = '?{KURAMOTO}"):
        resolve_dataref(DataRef(experiment=9, output="x", sel={"dynamics": KURAMOTO}), results_root=out)
    assert resolve_dataref(DataRef(experiment=9, output="x", sel={"dynamics": G2D}), results_root=out).values.tolist() == [
        1.0,
        2.0,
    ]


def test_a_cell_one_axis_cannot_build_is_refused_naming_it_before_any_cell_runs(tmp_path):
    """A node count above the three nodes a stored network holds, on an axis inside no other, fails to build that cell."""
    Network.from_matrix(weights=np.ones((3, 3)), lengths=np.ones((3, 3)), labels=["A", "B", "C"]).save(tmp_path / "net.yaml")
    experiment = _experiment(_axis(_N, 3, 5), network={"data_file": str(tmp_path / "net.h5")})
    said = r"cannot run the cell at network.number_of_nodes = 5.0, where This network states `number_of_nodes: 5`"
    with pytest.raises(ValueError, match=said):
        plan(study_key="s", experiment=experiment, backend=None, engine="snakemake")
    out = tmp_path / "out"
    with pytest.raises(ValueError, match=said):
        study_run.run_experiment(experiment, "x.yaml", out)
    assert not out.exists()


def test_a_kit_pins_an_axis_together_with_the_whole_run_axis_holding_it():
    generator = copy.deepcopy(_NETWORK["graph_generator"])
    wider = {**generator, "parameters": {"max_delay": {"value": 3.0}}}
    experiment = _experiment(
        _axis("network.graph_generator", generator, wider, explored_labels=["d2", "d3"]),
        _axis("network.graph_generator.seed", 0, 1),
    )
    _kit_check(experiment, copy.deepcopy(experiment))


@pytest.mark.parametrize("prefix", ["Generic2dOscillator", "generic2doscillator", "Osc"])
def test_a_pin_names_the_model_by_any_name_its_axis_may_call_it(prefix):
    """The model's name in any case, and its label, as the classifier of a rendered sweep reads an axis's prefix."""
    experiment = _experiment(dynamics={"iri": G2D, "label": "Osc"})
    experiment.explorations = {"grid": {"name": "grid", "space": _axis(f"{prefix}.a", 1.0, 2.0)}}
    study_run.apply_axis_pins(experiment, [(f"{prefix}.a", 2.0)])
    assert experiment.dynamics.parameters["a"].value == 2.0


def test_a_boolean_axis_labels_its_cells_true_and_false(tmp_path):
    experiment = _experiment(_axis("execution.find_fixpoint", True, False))
    assert [(axis.parameter, axis.values) for axis in extract_axes(experiment)] == [("execution.find_fixpoint", (True, False))]
    assert cell_pins(run_cell_axes(experiment)) == [[("execution.find_fixpoint", True)], [("execution.find_fixpoint", False)]]
    said = _kit(tmp_path, experiment)
    assert said.exit_code == 0, said.output
    assert "EXP_EXP_9_FIND_FIXPOINT = ['true', 'false']" in (tmp_path / "kit" / "Snakefile").read_text()
    (tmp_path / "nextflow").mkdir()
    said = _kit(tmp_path / "nextflow", experiment, engine="nextflow")
    assert said.exit_code == 0, said.output
    pipeline = (tmp_path / "nextflow" / "kit" / "main.nf").read_text()
    assert "channel.of('true', 'false')" in pipeline and "find_fixpoint=true/" in pipeline
    pinned = copy.deepcopy(experiment)
    study_run.apply_axis_pins(pinned, [("execution.find_fixpoint", coerce_value("false"))])
    assert pinned.execution.find_fixpoint is False
    assert pinned._pinned_axes == {"execution.find_fixpoint": False}


def test_an_axis_named_like_a_variable_the_container_writes_is_refused_at_plan(tmp_path):
    mean = {"source": ["V"], "pipeline": [{"callable": {"module": "jax.numpy", "name": "mean"}}]}
    experiment = _experiment(_axis("a", 1.0, 2.0), observations={"a": mean})
    said = (
        r"whole-run axis 'a' is recorded in the result container as a coordinate of that name, beside the variable or axis 'a'"
    )
    with pytest.raises(ValueError, match=said):
        plan(study_key="s", experiment=experiment, backend=None, engine="snakemake")
    with pytest.raises(ValueError, match=said):
        study_run.run_experiment(experiment, "x.yaml", tmp_path)
    assert not list(tmp_path.iterdir())


def test_a_kit_check_that_cannot_pin_a_cell_names_the_experiment_and_the_cell(tmp_path, monkeypatch):
    def _unreadable(*args, **kwargs):
        raise OSError("disk gone")

    experiment = _experiment(_axis("network.label", "a", "b"))
    frozen, networks = copy.deepcopy(experiment), _plan(experiment).cell_networks
    monkeypatch.setattr(study_run, "apply_axis_pins", _unreadable)
    with pytest.raises(
        ValueError, match=r"the cell at network.label = 'a' cannot be pinned on the spec a kit freezes: disk gone"
    ):
        refuse_kit_cells(experiment, frozen, networks)
    monkeypatch.undo()
    monkeypatch.setattr("tvbo.run.cells.refuse_kit_cells", lambda *args: (_ for _ in ()).throw(LookupError("no such slot")))
    said = _kit(tmp_path, experiment)
    assert said.exit_code != 0 and "experiment 9: no such slot" in " ".join(said.output.split()), said.output


def test_each_kit_cell_takes_the_gpu_its_own_accelerator_asks_for(tmp_path):
    """A gpu cell's job asks for a GPU and a cpu cell's for none, read by the cell's wildcard, and each retries as its own cell does; the one `apptainer-args` of the kit hands the GPU to the container."""
    said = _kit(
        tmp_path,
        _experiment(_axis("execution.accelerator", "cpu", "gpu")),
        *("--set", "container=docker://ubuntu:22.04", "--set", "retries=2", "--set", "snakemake.mem=8G"),
    )
    assert said.exit_code == 0, said.output
    cell = (tmp_path / "kit" / "Snakefile").read_text().split("rule exp_exp_9:", 1)[1].split("rule exp_exp_9_gather:", 1)[0]
    assert """gres=lambda wildcards, attempt: {'cpu': "", 'gpu': "gpu:1"}[wildcards.accelerator]""" in cell
    assert "mem_mb=lambda wildcards, attempt: {'cpu': 8192 * attempt, 'gpu': 8192}[wildcards.accelerator]" in cell
    assert "--nv" in (tmp_path / "kit" / "profile" / "config.yaml").read_text()


@pytest.mark.parametrize(
    "axis",
    [
        _axis("execution.accelerator", "cpu", "gpu"),
        _axis("execution", {"accelerator": "cpu"}, {"accelerator": "gpu"}, explored_labels=["c", "g"]),
    ],
)
def test_a_nextflow_kit_refuses_an_accelerator_axis_whose_cells_its_one_process_cannot_place_apart(axis):
    with pytest.raises(
        ValueError, match=r"sweeps execution.accelerator over whole runs.*a Nextflow process states one set of directives"
    ):
        plan(study_key="s", experiment=_experiment(axis), backend=None, engine="nextflow")


class _Cell:
    """The wildcards of a job at one label of the axis `accelerator`."""

    def __init__(self, accelerator):
        self.accelerator = accelerator


def test_each_cell_of_a_kit_retries_as_its_own_resources_say():
    """A cpu cell's memory rises with each attempt and a gpu cell keeps its memory and caps its batch instead."""
    cells = ("accelerator", {"cpu": {"mem": "8G"}, "gpu": {"mem": "8G", "gres": "gpu:1"}})
    resources = rule_resources({"mem": "8G", "gres": "gpu:1"}, retries=2, caps_batch=True, cells=cells)
    taken = {
        (label, attempt): {key: eval(value)(_Cell(label), attempt) for key, value in resources.items() if key != "runtime"}
        for label in ("cpu", "gpu")
        for attempt in (1, 2)
    }
    assert taken == {
        ("cpu", 1): {"mem_mb": 8192, "gres": "", "nvmap_max": 0},
        ("cpu", 2): {"mem_mb": 16384, "gres": "", "nvmap_max": 0},
        ("gpu", 1): {"mem_mb": 8192, "gres": "gpu:1", "nvmap_max": 0},
        ("gpu", 2): {"mem_mb": 8192, "gres": "gpu:1", "nvmap_max": 8},
    }


@pytest.mark.backend_tvboptim
@pytest.mark.backend_jax
def test_each_cell_of_a_backend_and_a_precision_axis_runs_at_its_own_precision_in_one_process(tmp_path):
    pytest.importorskip("tvboptim")
    written, real = [], study_run._exec_one

    def _recorded(run, backend, out_dir, *args, **kwargs):
        real(run, backend, out_dir, *args, **kwargs)
        with xr.open_dataset(out_dir / f"{run.get_result_stem()}.h5", engine="h5netcdf") as ds:
            written.append((backend, run.execution.precision, ds[_TRAJECTORY].dtype.name))

    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(study_run, "_exec_one", _recorded)
        _run(_experiment(_axis(_BACKEND, "tvboptim", "jax"), _axis("execution.precision", "float64", "float32")), tmp_path)
    assert written == [
        ("tvboptim", "float64", "float64"),
        ("tvboptim", "float32", "float32"),
        ("jax", "float64", "float64"),
        ("jax", "float32", "float32"),
    ]


_NOISY = {"method": "Heun", "step_size": 0.5, "duration": 5.0, "noise": {"parameters": {"sigma": {"value": 0.1}}}}
"""The integration of :func:`_experiment` driving every state variable with noise at 0.1."""

_STIMULUS = {
    "stimulus": {
        "event_type": "stimulus",
        "equation": {"rhs": "Piecewise((amplitude, (t >= 1.0) & (t < 2.0)), (0.0, True))"},
        "parameters": {"amplitude": {"value": 0.4}},
        "nodes": [0],
        "weights": [1.0],
    }
}
"""A pulse of amplitude 0.4 into node 0, an external input whose parameter an axis spells `stimulus.amplitude`."""


@pytest.mark.parametrize(
    "axes, slot",
    [
        ((_axis("Generic2dOscillator.a", 1.0, 2.0), _axis("dynamics.parameters.a.value", 5.0)), "dynamics.parameters.a.value"),
        (
            (_axis("network.conduction_speed", 1.0, 2.0), _axis("network.parameters.conduction_speed.value", 5.0)),
            "network.parameters.conduction_speed.value",
        ),
        (
            (_axis("Linear.a", 0.5, 1.0), _axis("network.coupling.Linear.parameters.a.value", 2.0)),
            "network.coupling.Linear.parameters.a.value",
        ),
    ],
    ids=["model", "network", "coupling"],
)
def test_two_spellings_of_one_slot_are_refused_at_plan(axes, slot):
    experiment = _experiment(*axes, network=_network("Linear"))
    with pytest.raises(ValueError, match=rf"set one slot, {re.escape(slot)}, so a cell would set it twice"):
        plan(study_key="s", experiment=experiment, backend=None, engine="snakemake")


def test_a_name_writes_the_value_of_the_parameter_its_cell_holds_and_a_slot_path_the_slot_it_names():
    from tvbo.run.cells import slots_written

    experiment = _experiment(network=_network("Linear"))
    assert [slots_written(experiment, p) for p in ("a", "Linear.a", "dynamics.parameters.a")] == [
        [("dynamics", "parameters", "a", "value")],
        [("network", "coupling", "Linear", "parameters", "a", "value")],
        [("dynamics", "parameters", "a")],
    ]


def test_a_run_that_sets_no_other_model_names_the_model_its_dynamics_declares_when_it_is_saved():
    """Only a pin that sets another model keeps the one declared before it in the result stem."""
    kuramoto = _experiment(dynamics={"iri": KURAMOTO}).dynamics
    unpinned, pinned = _experiment(_axis("Generic2dOscillator.a", 1.0, 2.0)), _experiment(_axis("a", 1.0, 2.0))
    study_run.apply_axis_pins(unpinned, [])
    study_run.apply_axis_pins(pinned, [("a", 1.0)])
    for experiment in (unpinned, pinned):
        experiment.dynamics = copy.deepcopy(kuramoto)
        assert experiment.get_result_stem() == "exp-9_model-Kuramoto_result"
    cell = copy.deepcopy(_experiment(_axis("dynamics", *_DYNAMICS)))
    study_run.apply_axis_pins(cell, [("dynamics", KURAMOTO)])
    assert (cell.dynamics.name, cell.get_result_stem()) == ("Kuramoto", _STEM)


def test_a_parameter_axis_on_an_experiment_without_dynamics_is_refused_naming_it():
    experiment = _experiment(_axis("a", 1.0, 2.0))
    experiment.dynamics = None
    said = (
        r"cannot run the cell at a = 1.0, where --pin: cannot resolve axis parameter 'a': the experiment declares no dynamics"
    )
    with pytest.raises(ValueError, match=said):
        plan(study_key="s", experiment=experiment, backend=None, engine="snakemake")


def test_the_gather_checks_the_declared_exploration_without_building_a_cell(monkeypatch):
    import tvbo.run.cells as cells

    monkeypatch.setattr(cells, "pinned_cell", lambda *args: pytest.fail("the gather built a cell"))
    refuse_run_cell_slots(_experiment(_axis("execution.accelerator", "cpu", "gpu")))


def test_a_kit_builds_each_cell_once(tmp_path, monkeypatch):
    import tvbo.run.cells as cells

    pinned, real = [], cells.pinned_cell

    def _counted(spec, pins):
        pinned.append(pins)
        return real(spec, pins)

    monkeypatch.setattr(cells, "pinned_cell", _counted)
    said = _kit(
        tmp_path, _experiment(_axis("execution.accelerator", "cpu", "gpu")), "--set", "container=docker://ubuntu:22.04"
    )
    assert said.exit_code == 0, said.output
    assert pinned == [[("execution.accelerator", "cpu")], [("execution.accelerator", "gpu")]]


def test_a_pin_sets_the_noise_amplitude_a_swept_grid_sweeps():
    """An in-program axis a kit fans with `--pin noise.sigma=...`, and a whole-run axis whose cells pin it."""
    experiment = _experiment(integration=copy.deepcopy(_NOISY))
    experiment.explorations = {"grid": {"name": "grid", "space": _axis("noise.sigma", 0.1, 0.2)}}
    study_run.apply_axis_pins(experiment, [("noise.sigma", coerce_value("0.2"))])
    assert (experiment.integration.noise.parameters["sigma"].value, experiment.explorations) == (0.2, {})
    experiment = _experiment(_axis("noise.sigma", 0.1, 0.2), integration=copy.deepcopy(_NOISY))
    plan(study_key="s", experiment=experiment, backend=None, engine="snakemake")
    assert [run.integration.noise.parameters["sigma"].value for _, run in built_cells(experiment)] == [0.1, 0.2]


def test_a_pin_sets_the_parameter_of_an_external_input_a_swept_grid_sweeps():
    experiment = _experiment(events=copy.deepcopy(_STIMULUS))
    experiment.explorations = {"grid": {"name": "grid", "space": _axis("stimulus.amplitude", 0.4, 0.8)}}
    study_run.apply_axis_pins(experiment, [("stimulus.amplitude", coerce_value("0.8"))])
    assert (experiment.events["stimulus"].parameters["amplitude"].value, experiment.explorations) == (0.8, {})


@pytest.mark.parametrize("whole_run", ["dynamics.parameters.a.value", "a", "Generic2dOscillator.a"])
def test_a_sweep_on_a_slot_a_whole_run_axis_sets_is_refused_at_plan_naming_both_explorations(whole_run):
    sweep = {"name": "grid", "space": _axis("Generic2dOscillator.a", 5.0, 6.0)}
    experiment = _experiment(
        explorations={"bench": {"name": "bench", "each_cell": "run", "space": _axis(whole_run, 1.0, 2.0)}, "grid": sweep}
    )
    said = rf"the axis '{re.escape(whole_run)}' of exploration 'bench' and the axis 'Generic2dOscillator.a' of exploration 'grid' set one slot, dynamics.parameters.a.value"
    with pytest.raises(ValueError, match=said):
        _plan(experiment)


def test_a_sweep_of_a_parameter_inside_a_whole_run_axis_over_two_models_plans():
    whole_run = {"name": "bench", "each_cell": "run", "space": _axis("dynamics", {"iri": G2D}, {"iri": SUPHOPF})}
    _plan(_experiment(explorations={"bench": whole_run, "grid": {"name": "grid", "space": _axis("a", 5.0, 6.0)}}))


def test_a_pin_collapses_a_sweep_on_its_slot_however_the_sweep_spells_it():
    experiment = _experiment(explorations={"grid": {"name": "grid", "space": _axis("a", 5.0, 6.0)}})
    study_run.apply_axis_pins(experiment, [("Generic2dOscillator.a", 6.0)])
    assert (experiment.dynamics.parameters["a"].value, experiment.explorations, experiment._pinned_axes) == (
        6.0,
        {},
        {"a": 6.0},
    )


_HELD = [
    (
        (_axis("dynamics.parameters.a", {"value": 1.0}, {"value": 2.0}, explored_labels=["one", "two"]), _axis("a", 5.0)),
        {},
        "dynamics.parameters.a",
        "a",
    ),
    (
        (
            _axis(
                "integration.noise",
                *({"parameters": {"sigma": {"value": s}}} for s in (0.1, 0.2)),
                explored_labels=["one", "two"],
            ),
            _axis("noise.sigma", 0.3),
        ),
        {"integration": _NOISY},
        "integration.noise",
        "noise.sigma",
    ),
    (
        (
            _axis(
                "dynamics",
                *({"iri": G2D, "parameters": {"a": {"value": a}}} for a in (1.0, 2.0)),
                explored_labels=["one", "two"],
            ),
            _axis("a", 5.0),
        ),
        {},
        "dynamics",
        "a",
    ),
]


@pytest.mark.parametrize("axes, sections, outer, inner", _HELD, ids=["parameter-record", "noise-records", "models"])
def test_a_whole_run_axis_whose_values_differ_only_where_an_axis_inside_it_sets_is_refused_at_plan(
    axes, sections, outer, inner
):
    said = rf"would run the cells at .*{outer} = 'one'.* and at .*{outer} = 'two'.* alike, once each is set where its pins and the axes swept inside it set it"
    with pytest.raises(ValueError, match=said):
        _plan(_experiment(*axes, **copy.deepcopy(sections)))


def test_an_axis_on_the_noise_amplitude_a_state_variable_declares_and_one_on_noise_are_refused_at_plan():
    """The noise of state variable `V` is the only one driven, so `noise.sigma` sets its amplitude."""
    experiment = _experiment()
    experiment.dynamics.state_variables["V"].noise = {"parameters": {"sigma": {"value": 0.1}}}
    own = "dynamics.state_variables.V.noise.parameters.sigma.value"
    experiment.explorations = {
        "bench": {"name": "bench", "each_cell": "run", "space": {**_axis("noise.sigma", 0.1, 0.2), **_axis(own, 0.7)}}
    }
    with pytest.raises(ValueError, match=rf"and the axis 'noise.sigma' of exploration 'bench' set one slot, {re.escape(own)}"):
        _plan(experiment)
    experiment.explorations = {"bench": {"name": "bench", "each_cell": "run", "space": _axis("noise.sigma", 0.1, 0.2)}}
    study_run.apply_axis_pins(experiment, [("noise.sigma", 0.2)])
    assert experiment.dynamics.state_variables["V"].noise.parameters["sigma"].value == 0.2


def test_an_axis_on_the_noise_amplitude_of_a_state_variable_no_noise_drives_yet_and_one_on_noise_are_refused_at_plan():
    """`noise.sigma` writes the amplitude of every noise a cell may drive, the one `V` declares at 0 among them."""
    experiment = _experiment()
    experiment.dynamics.state_variables["V"].noise = {"parameters": {"sigma": {"value": 0.0}}}
    own = "dynamics.state_variables.V.noise.parameters.sigma.value"
    experiment.explorations = {
        "bench": {"name": "bench", "each_cell": "run", "space": {**_axis("noise.sigma", 0.1, 0.2), **_axis(own, 0.7)}}
    }
    with pytest.raises(ValueError, match=rf"and the axis 'noise.sigma' of exploration 'bench' set one slot, {re.escape(own)}"):
        _plan(experiment)


def _noisy(state: str) -> dict:
    """The state variables of Generic2dOscillator with *state* driven by noise at 0.1."""
    return {state: {"noise": {"parameters": {"sigma": {"value": 0.1}}}}}


@pytest.mark.backend_tvboptim
@pytest.mark.parametrize("declared, driven", [(None, "V"), ("V", "W")], ids=["declared-noiseless", "declared-driving-V"])
def test_a_noise_axis_beside_models_driving_noises_the_declared_model_does_not_sets_each_model_s_own(
    declared, driven, tmp_path
):
    """Each model drives `driven`, so each cell sets the noise of `driven` at its `noise.sigma` and drops that axis, whichever noise the declared model drives."""
    pytest.importorskip("tvboptim")
    models = ({"iri": G2D, "state_variables": _noisy(driven), "parameters": {"a": {"value": a}}} for a in (1.0, 2.0))
    experiment = _experiment(_axis("dynamics", *models, explored_labels=["m1", "m2"]), _axis("noise.sigma", 0.2, 0.3))
    if declared:
        experiment.dynamics.state_variables[declared].noise = _noisy(declared)[declared]["noise"]
    _plan(experiment)
    ran, real = [], study_run._exec_one

    def _recorded(run, *args, **kwargs):
        noise = run.dynamics.state_variables[driven].noise.parameters["sigma"].value
        ran.append((noise, run._pinned_axes["noise.sigma"], run.explorations))
        return real(run, *args, **kwargs)

    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(study_run, "_exec_one", _recorded)
        _run(experiment, tmp_path)
    assert ran == [(sigma, sigma, {}) for _ in ("m1", "m2") for sigma in (0.2, 0.3)]
    with xr.open_dataset(tmp_path / f"{_STEM}.h5", engine="h5netcdf") as ds:
        assert (ds.attrs["gathered_parts"], ds["noise.sigma"].values.tolist()) == (4, [0.2, 0.3])


_RECORDS = {
    "parameter": (
        _axis("dynamics.parameters.a", {"value": 1.0}, {"value": 2.0}, explored_labels=["one", "two"]),
        {},
        lambda run: (run.dynamics.parameters["a"], run.dynamics.parameters["a"].value),
        [("Parameter", "a", 1.0), ("Parameter", "a", 2.0)],
    ),
    "coupling": (
        _axis(
            "network.coupling.Linear",
            *({"delayed": True, "parameters": {"a": {"value": a}}} for a in (0.5, 1.0)),
            explored_labels=["one", "two"],
        ),
        {"network": _network("Linear")},
        lambda run: (run.network.coupling["Linear"], run.network.coupling["Linear"].parameters["a"].value),
        [("Coupling", "Linear", 0.5), ("Coupling", "Linear", 1.0)],
    ),
    "event": (
        _axis(
            "events.stimulus",
            *({**_STIMULUS["stimulus"], "parameters": {"amplitude": {"value": a}}} for a in (0.4, 0.8)),
            explored_labels=["one", "two"],
        ),
        {"events": _STIMULUS},
        lambda run: (run.events["stimulus"], run.events["stimulus"].parameters["amplitude"].value),
        [("Event", "stimulus", 0.4), ("Event", "stimulus", 0.8)],
    ),
}
"""An axis over an entry of a keyed collection of each kind, what it holds in an experiment, how a cell's entry and value are read, and what each cell holds."""


@pytest.mark.parametrize("kind", list(_RECORDS))
def test_an_axis_over_an_entry_of_a_keyed_collection_sets_each_cell_the_record_its_value_validates_to(kind):
    axis, sections, read, held = _RECORDS[kind]
    experiment = _experiment(axis, **copy.deepcopy(sections))
    _plan(experiment)
    cells = [read(run) for _, run in built_cells(experiment)]
    assert [(type(record).__name__, record.name, value) for record, value in cells] == held


_DECLARING = {
    "parameter": {"dynamics": {"iri": G2D, "parameters": {"a": {"value": 2.0}}}},
    "coupling": {"network": {**_NETWORK, "coupling": {"Linear": {"delayed": True, "parameters": {"a": {"value": 1.0}}}}}},
}
"""The sections of an experiment declaring, in place of the axis of :data:`_RECORDS`, the entry the axis sets at its label `two`."""


@pytest.mark.backend_tvboptim
@pytest.mark.parametrize("kind", list(_DECLARING))
def test_a_cell_of_an_axis_over_an_entry_runs_as_the_experiment_declaring_that_entry(kind, tmp_path):
    pytest.importorskip("tvboptim")
    axis, sections, *_ = _RECORDS[kind]
    (parameter,) = axis
    options = study_run.RunOptions(compress=False, pins=[(parameter, "two")])
    study_run.run_experiment(_experiment(axis, **copy.deepcopy(sections)), "x.yaml", tmp_path / "cell", options=options)
    _run(_experiment(**copy.deepcopy(_DECLARING[kind])), tmp_path / "one")
    with (
        xr.open_dataset(tmp_path / "cell" / f"{_STEM}.h5", engine="h5netcdf") as cell,
        xr.open_dataset(tmp_path / "one" / f"{_STEM}.h5", engine="h5netcdf") as one,
    ):
        assert cell[parameter].item() == "two"
        np.testing.assert_array_equal(cell[_TRAJECTORY].values, one[_TRAJECTORY].values)


def test_an_entry_an_axis_sets_keeps_what_the_curated_record_of_its_owner_declares_of_it():
    axis, *_ = _RECORDS["parameter"]
    experiment = _experiment(axis)
    curated = experiment.dynamics.parameters["a"]
    _plan(experiment)
    cells = [run.dynamics.parameters["a"] for _, run in built_cells(experiment)]
    assert curated.domain is not None and curated.description
    assert [(p.value, p.domain, p.description) for p in cells] == [
        (a, curated.domain, curated.description) for a in (1.0, 2.0)
    ]


@pytest.mark.backend_tvboptim
def test_a_float32_run_leaves_what_the_process_computes_after_it_in_float64(tmp_path):
    pytest.importorskip("tvboptim")
    import jax
    import jax.numpy as jnp

    found = jax.config.read("jax_enable_x64")
    jax.config.update("jax_enable_x64", True)
    try:
        _run(_experiment(execution={"precision": "float32"}), tmp_path)
        assert jnp.zeros(1).dtype == jnp.float64
    finally:
        jax.config.update("jax_enable_x64", found)


def test_a_plan_keeps_no_copy_of_a_cell_once_it_has_read_it(monkeypatch):
    import gc
    import weakref

    import tvbo.run.cells as cells

    built, real = [], cells.pinned_cell

    def _tracked(spec, pins):
        run = real(spec, pins)
        built.append(weakref.ref(run))
        return run

    monkeypatch.setattr(cells, "pinned_cell", _tracked)
    experiment = _experiment(_axis("network.label", "a", "b"), _axis("execution.accelerator", "cpu", "gpu"))
    planned = _plan(experiment)
    gc.collect()
    assert len(built) == 4 and not any(ref() for ref in built)
    assert planned.cell_blocks == ("accelerator", {"cpu": {}, "gpu": {"gres": "gpu:1"}})
    assert [list(pins) for pins, _ in planned.cell_networks] == cell_pins(run_cell_axes(experiment))


def test_a_cell_that_fails_to_build_however_is_named_with_its_failure_chained(monkeypatch):
    def _broken(*args, **kwargs):
        raise RuntimeError("no rebuild")

    experiment = _experiment(_axis("network.label", "a", "b"))
    frozen, networks = copy.deepcopy(experiment), _plan(experiment).cell_networks
    monkeypatch.setattr(study_run, "rebuild_invalidated", _broken)
    with pytest.raises(ValueError, match=r"cannot run the cell at network.label = 'a', where no rebuild") as built:
        _plan(experiment)
    with pytest.raises(
        ValueError, match=r"the cell at network.label = 'a' cannot be pinned on the spec a kit freezes: no rebuild"
    ) as frozen_built:
        refuse_kit_cells(experiment, frozen, networks)
    assert isinstance(built.value.__cause__, RuntimeError) and isinstance(frozen_built.value.__cause__, RuntimeError)


@pytest.mark.backend_tvboptim
def test_a_point_read_from_a_reference_is_set_on_the_model_a_listed_axis_sets_by_tvbo_run_and_by_a_kit_job(tmp_path):
    """The axis `a` reads its one point from Exp 1's container, and each cell sets it on the model the `dynamics` axis sets, in one call that pins both."""
    pytest.importorskip("tvboptim")
    xr.Dataset({"held__a": 0.7}).to_netcdf(tmp_path / "exp-1_model-Source_result.h5", engine="h5netcdf")

    def _referencing():
        held = {"a": {"parameter": "a", "values": {"experiment": 1, "output": "held__a"}}}
        return _experiment(_axis("dynamics", {"iri": G2D}, {"iri": SUPHOPF}), held)

    _plan(_referencing())
    ran, real = [], study_run._exec_one

    def _recorded(run, *args, **kwargs):
        ran.append((run.dynamics.name, run.dynamics.parameters["a"].value))
        return real(run, *args, **kwargs)

    job = study_run.RunOptions(compress=False, pins=[("dynamics", SUPHOPF)], results_root=tmp_path)
    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(study_run, "_exec_one", _recorded)
        _run(_referencing(), tmp_path)
        study_run.run_experiment(_referencing(), "x.yaml", tmp_path / "job", options=job)
    assert ran == [("Generic2dOscillator", 0.7), ("SupHopf", 0.7), ("SupHopf", 0.7)]
    with xr.open_dataset(tmp_path / f"{_STEM}.h5", engine="h5netcdf") as ds:
        assert ds["dynamics"].values.tolist() == [G2D, SUPHOPF] and float(ds["a"]) == 0.7


@pytest.mark.backend_tvboptim
@pytest.mark.backend_jax
@pytest.mark.parametrize("backend", ["tvboptim", "jax"])
@pytest.mark.parametrize("precision, context", [("float32", True), ("float64", False)])
def test_a_run_computes_at_its_precision_inside_a_context_setting_another_and_leaves_both_settings(
    backend, precision, context, tmp_path, x64_against
):
    pytest.importorskip("tvboptim")
    _, inside, after = x64_against(
        context, lambda: _run(_experiment(execution={"backend": backend, "precision": precision}), tmp_path)
    )
    with xr.open_dataset(tmp_path / f"{_STEM}.h5", engine="h5netcdf") as ds:
        assert ds[_TRAJECTORY].dtype.name == precision
    assert (inside, after) == (context, not context)


_OMEGAS = _axis("dynamics", {"iri": KURAMOTO}, {"iri": KURAMOTO, "label": "Slow"}, explored_labels=["plain", "slow"])
"""Two Kuramoto models, beside the declared Generic2dOscillator, which `Kuramoto.omega` does not name."""


@pytest.mark.backend_tvboptim
def test_a_parameter_named_by_its_owner_beside_a_dynamics_axis_is_set_on_the_model_each_cell_runs(tmp_path):
    pytest.importorskip("tvboptim")
    ran, real = [], study_run._exec_one

    def _recorded(run, *args, **kwargs):
        ran.append((run._pinned_axes["dynamics"], run.dynamics.parameters["omega"].value))
        return real(run, *args, **kwargs)

    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(study_run, "_exec_one", _recorded)
        _run(_experiment(_OMEGAS, _axis("Kuramoto.omega", 1.0, 2.0)), tmp_path)
    assert ran == [("plain", 1.0), ("slow", 1.0), ("plain", 2.0), ("slow", 2.0)]
    with xr.open_dataset(tmp_path / f"{_STEM}.h5", engine="h5netcdf") as ds:
        assert ds["Kuramoto.omega"].values.tolist() == [1.0, 2.0]


def test_a_parameter_named_by_an_owner_the_declared_model_is_not_and_an_axis_on_its_slot_are_refused_at_plan():
    explorations = {
        "bench": {"name": "bench", "each_cell": "run", "space": {**_OMEGAS, **_axis("Kuramoto.omega", 1.0, 2.0)}},
        "grid": {"name": "grid", "space": _axis("dynamics.parameters.omega.value", 1.0, 2.0)},
    }
    with pytest.raises(
        ValueError,
        match=r"cannot run the cell at Kuramoto.omega = 1.0, dynamics = 'plain', where --pin: the axis 'Kuramoto.omega' of exploration 'bench' and the axis 'dynamics.parameters.omega.value' of exploration 'grid' set one slot, dynamics.parameters.omega.value,",
    ):
        _plan(_experiment(explorations=explorations))


@pytest.mark.parametrize("parameter", ["omega", "Kuramoto.omega"])
def test_a_cell_whose_model_holds_no_parameter_an_axis_beside_it_sets_is_refused_at_plan_naming_the_cell(parameter):
    with pytest.raises(ValueError, match=rf"cannot run the cell at .*{re.escape(repr(G2D))}"):
        _plan(_experiment(_axis("dynamics", {"iri": KURAMOTO}, {"iri": G2D}), _axis(parameter, 1.0)))


def test_a_recipe_that_sets_the_model_slot_loads_and_validates_as_before(tmp_path):
    spec = tmp_path / "exp.yaml"
    spec.write_text("id: 1\nmodel: Generic2dOscillator\n", encoding="utf-8")
    said = runner.invoke(app, ["validate", "schema", str(spec)])
    assert said.exit_code == 0, said.output
    assert SimulationExperiment.from_file(str(spec)).dynamics.name == "Generic2dOscillator"


@pytest.mark.backend_tvboptim
def test_every_cell_of_an_experiment_declaring_no_model_writes_under_its_stem_by_tvbo_run_and_by_a_kit_job(tmp_path):
    pytest.importorskip("tvboptim")

    def _modelless():
        return _experiment(_axis("dynamics", *_DYNAMICS), dynamics=None)

    ran, real = [], study_run._exec_one

    def _recorded(run, *args, **kwargs):
        ran.append(run.get_result_stem())
        return real(run, *args, **kwargs)

    job = study_run.RunOptions(compress=False, pins=[("dynamics", KURAMOTO)])
    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(study_run, "_exec_one", _recorded)
        _run(_modelless(), tmp_path / "run")
        study_run.run_experiment(_modelless(), "x.yaml", tmp_path / "job", options=job)
    assert ran == [_modelless().get_result_stem()] * 3 == ["exp-9_result"] * 3
    for out in ("run", "job"):
        assert [path.name for path in (tmp_path / out).glob("*_result.h5")] == ["exp-9_result.h5"]


@pytest.mark.backend_tvboptim
def test_a_cap_on_iterations_caps_each_cell_of_an_axis_on_an_iteration_count_by_tvbo_run_and_by_a_kit_job(tmp_path):
    """Each run records the count its algorithm would run, and runs without it."""
    pytest.importorskip("tvboptim")

    def _counted():
        return _experiment(_axis("algorithms.a.n_iterations", 200, 2000), algorithms={"a": {"name": "a", "n_iterations": 10}})

    ran, real = [], SimulationExperiment.run

    def _recorded(run, *args, **kwargs):
        ran.append(run.algorithms["a"].n_iterations)
        run.algorithms = None
        return real(run, *args, **kwargs)

    capped = study_run.RunOptions(compress=False, max_iterations=2)
    job = study_run.RunOptions(compress=False, max_iterations=2, pins=[("algorithms.a.n_iterations", 2000)])
    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(SimulationExperiment, "run", _recorded)
        study_run.run_experiment(_counted(), "x.yaml", tmp_path / "run", options=capped)
        study_run.run_experiment(_counted(), "x.yaml", tmp_path / "job", options=job)
    assert ran == [2, 2, 2]


@pytest.mark.parametrize("parameter", ["a", "Generic2dOscillator.a", "dynamics.parameters.a.value"])
def test_text_that_spells_a_number_is_a_number_on_every_spelling_of_a_parameter_s_value(parameter):
    experiment = _experiment(_axis(parameter, "1e-3", "2e-3"))
    assert [run.dynamics.parameters["a"].value for _, run in built_cells(experiment)] == [0.001, 0.002]


_QUIET = {**_NOISY, "noise": {"parameters": {"sigma": {"value": 0.05}}}}
"""The integration of :func:`_experiment` driving every state variable with noise at 0.05."""


@pytest.mark.backend_tvboptim
def test_each_cell_of_a_noise_amplitude_axis_runs_and_is_recorded_at_its_value_zero_included_by_tvbo_run_and_by_a_kit_job(
    tmp_path,
):
    pytest.importorskip("tvboptim")

    def _quiet():
        return _experiment(_axis("noise.sigma", 0.0, 0.1), integration=copy.deepcopy(_QUIET))

    ran, real = [], study_run._exec_one

    def _recorded(run, *args, **kwargs):
        ran.append((run.integration.noise.parameters["sigma"].value, run._pinned_axes, run.explorations))
        return real(run, *args, **kwargs)

    job = study_run.RunOptions(compress=False, pins=[("noise.sigma", 0.0)])
    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(study_run, "_exec_one", _recorded)
        _run(_quiet(), tmp_path / "run")
        study_run.run_experiment(_quiet(), "x.yaml", tmp_path / "job", options=job)
    assert ran == [(sigma, {"noise.sigma": sigma}, {}) for sigma in (0.0, 0.1, 0.0)]
    with xr.open_dataset(tmp_path / "run" / f"{_STEM}.h5", engine="h5netcdf") as ds:
        assert ds["noise.sigma"].values.tolist() == [0.0, 0.1]
    with xr.open_dataset(tmp_path / "job" / f"{_STEM}.h5", engine="h5netcdf") as ds:
        assert float(ds["noise.sigma"]) == 0.0


def test_a_grid_pinned_at_a_noise_amplitude_of_zero_drops_its_axis_and_records_the_pin():
    experiment = _experiment(integration=copy.deepcopy(_QUIET))
    experiment.explorations = {"grid": {"name": "grid", "space": _axis("noise.sigma", 0.0, 0.1)}}
    study_run.apply_axis_pins(experiment, [("noise.sigma", 0.0)])
    assert (experiment.integration.noise.parameters["sigma"].value, experiment.explorations, experiment._pinned_axes) == (
        0.0,
        {},
        {"noise.sigma": 0.0},
    )


def _ran_parameters(experiment, out, *read) -> list:
    """What each of *read* takes of each run of *experiment* written into *out* by `tvbo run`."""
    ran, real = [], study_run._exec_one

    def _recorded(run, *args, **kwargs):
        ran.append(tuple(take(run) for take in read))
        return real(run, *args, **kwargs)

    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(study_run, "_exec_one", _recorded)
        _run(experiment, out)
    return ran


def _coupling_a(run):
    return run.network.coupling["Linear"].parameters["a"].value


def _model_a(run):
    return run.dynamics.parameters["a"].value


@pytest.mark.backend_tvboptim
@pytest.mark.parametrize("model", ["a", "Generic2dOscillator.a", "dynamics.parameters.a.value"])
def test_a_coupling_s_parameter_beside_the_model_s_parameter_of_its_name_sets_each_on_its_own_record(model, tmp_path):
    pytest.importorskip("tvboptim")
    experiment = _experiment(_axis("Linear.a", 0.25, 0.5), _axis(model, 3.0), network=_network("Linear"))
    assert _ran_parameters(experiment, tmp_path, _coupling_a, _model_a) == [(0.25, 3.0), (0.5, 3.0)]


@pytest.mark.backend_tvboptim
def test_a_sweep_of_a_coupling_s_parameter_inside_each_cell_of_an_axis_on_the_model_s_parameter_of_its_name_runs(tmp_path):
    pytest.importorskip("tvboptim")
    explorations = {
        "bench": {"name": "bench", "each_cell": "run", "space": _axis("Generic2dOscillator.a", 2.0, 3.0)},
        "grid": {"name": "grid", "space": _axis("Linear.a", 0.25, 0.5)},
    }
    experiment = _experiment(network=_network("Linear"), explorations=explorations)
    assert _ran_parameters(experiment, tmp_path, _model_a) == [(2.0,), (3.0,)]
    with xr.open_dataset(tmp_path / f"{_STEM}.h5", engine="h5netcdf") as ds:
        assert ds["Generic2dOscillator.a"].values.tolist() == [2.0, 3.0]
        assert ds["Linear.a"].values.tolist() == [0.25, 0.5]


_TWINS = _axis(
    "dynamics", *({"iri": G2D, "parameters": {"a": {"value": a}}} for a in (1.0, 2.0)), explored_labels=["one", "two"]
)
"""Two Generic2dOscillator models differing only in `a`."""


@pytest.mark.backend_tvboptim
def test_models_differing_only_in_a_parameter_beside_a_coupling_s_parameter_of_its_name_run_each(tmp_path):
    pytest.importorskip("tvboptim")
    experiment = _experiment(_TWINS, _axis("Linear.a", 0.25), network=_network("Linear"))
    assert _ran_parameters(experiment, tmp_path, _model_a, _coupling_a) == [(1.0, 0.25), (2.0, 0.25)]


def test_a_pin_on_a_coupling_s_parameter_beside_an_unpinned_axis_over_models_holding_one_of_its_name_is_set():
    experiment = _experiment(_TWINS, network=_network("Linear"))
    study_run.apply_axis_pins(experiment, [("Linear.a", 0.5)])
    assert (_coupling_a(experiment), list(experiment.explorations["bench"].space)) == (0.5, ["dynamics"])


@pytest.mark.parametrize(
    "dynamics, model",
    [({"iri": G2D}, "not the dynamics 'Generic2dOscillator'"), (None, "the experiment declares no dynamics")],
    ids=["other-model", "no-model"],
)
def test_a_parameter_named_by_an_owner_no_record_of_a_cell_bears_is_refused_at_plan_naming_the_cell(dynamics, model):
    said = rf"cannot run the cell at Foo.a = 7.0, where --pin: cannot resolve axis parameter 'Foo.a': 'Foo' names no coupling of the network, no external input, and {model}\."
    with pytest.raises(ValueError, match=said):
        _plan(_experiment(_axis("Foo.a", 7.0), dynamics=dynamics))


def test_a_parameter_whose_owner_is_the_model_in_one_cell_and_a_coupling_in_another_is_set_on_each_cell_s_own():
    """The model is labelled `Linear`, and only the first network couples through a coupling of that name, which a path names before the model."""
    networks = _axis("network", _network("Linear"), _network("Sigmoidal"), explored_labels=["lin", "sig"])
    experiment = _experiment(networks, _axis("Linear.a", 0.5), dynamics={"iri": G2D, "label": "Linear"})
    _plan(experiment)
    set_on = [
        (dict(pins)["network"], _coupling_a(run) if "Linear" in run.network.coupling else _model_a(run))
        for pins, run in built_cells(experiment)
    ]
    assert set_on == [("lin", 0.5), ("sig", 0.5)]


_FRESH = """\
import sys

import jax

jax.config.update("jax_enable_x64", sys.argv[3] == "on")
import jax.numpy as jnp
import numpy as np

from tvbo.classes.experiment import SimulationExperiment

backend, precision = sys.argv[1], sys.argv[2]
experiment = SimulationExperiment(
    id=9,
    dynamics={"iri": "tvbo:models/Generic2dOscillator"},
    network={"number_of_nodes": 2, "coupling": {"Linear": {}}},
    integration={"method": "Heun", "step_size": 0.5, "duration": 5.0},
    execution={"precision": precision},
)
if backend == "tvboptim":
    module = experiment.execute("tvboptim")
    run = module.run_simulation(module.create_network(np.ones((2, 2))), run_main=False)
    print(jax.tree_util.tree_leaves(run.model_fn(run.state))[0].dtype)
else:
    kernel, state = experiment.execute("jax"), experiment.collect_state()

    def loss(x):
        scaled = jax.tree_util.tree_map(lambda leaf: leaf * x if jnp.issubdtype(getattr(leaf, "dtype", int), jnp.floating) else leaf, state)
        return jnp.sum(kernel(scaled).data ** 2)

    print(type(kernel.lower(state)).__name__, float(jax.grad(loss)(1.0)) != 0, bool(jnp.isfinite(jax.jit(loss)(1.0))), jax.vmap(loss)(jnp.ones(2)).shape)
"""
"""A fresh process switching JAX's 64-bit mode as its third argument says, which drives by hand what `execute` returns for the experiment at the precision its second argument names on the backend its first argument names: the tvboptim network's `model_fn`, whose output's dtype it prints, or the jax kernel, lowered, differentiated, jitted and vmapped."""


def _fresh(*argv) -> str:
    """The last line :data:`_FRESH` prints when run with *argv*."""
    said = subprocess.run([sys.executable, "-c", _FRESH, *argv], capture_output=True, text=True, check=True, timeout=600)
    return said.stdout.strip().splitlines()[-1]


@pytest.mark.backend_tvboptim
@pytest.mark.parametrize("precision, x64", [("float64", "off"), ("float32", "on")])
def test_a_tvboptim_module_executed_in_a_process_at_the_other_precision_computes_at_its_own_by_hand(precision, x64):
    pytest.importorskip("tvboptim")
    assert _fresh("tvboptim", precision, x64) == precision


@pytest.mark.backend_jax
def test_the_jax_kernel_of_a_float32_experiment_in_a_64_bit_process_lowers_differentiates_jits_and_vmaps():
    assert _fresh("jax", "float32", "on") == "Lowered True True (2,)"


_TWO_NOISES = {"V": 0.0, "W": 0.05}
"""Each state variable of Generic2dOscillator driven by a noise of its own at this amplitude, V's not driven at all."""


def _noises(experiment, amplitudes):
    """*experiment* with each state variable's own noise at the amplitude *amplitudes* gives it."""
    for state, sigma in amplitudes.items():
        experiment.dynamics.state_variables[state].noise = {"parameters": {"sigma": {"value": sigma}}}
    return experiment


_V_SIGMA = "dynamics.state_variables.V.noise.parameters.sigma.value"


def _noise(experiment, state):
    return experiment.dynamics.state_variables[state].noise.parameters["sigma"].value


def test_a_noise_amplitude_pin_keeps_an_axis_on_the_amplitude_of_a_noise_it_does_not_set():
    experiment = _noises(_experiment(), _TWO_NOISES)
    experiment.explorations = {"grid": {"name": "grid", "space": _axis(_V_SIGMA, 0.0, 0.1)}}
    study_run.apply_axis_pins(experiment, [("noise.sigma", 0.3)])
    assert (_noise(experiment, "V"), _noise(experiment, "W"), list(experiment.explorations["grid"].space)) == (
        0.0,
        0.3,
        [_V_SIGMA],
    )
    assert getattr(experiment, "_pinned_axes", {}) == {}


def test_a_pin_on_one_noise_s_amplitude_beside_a_noise_amplitude_sweep_setting_it_and_another_is_refused():
    experiment = _noises(_experiment(), {"V": 0.1, "W": 0.05})
    experiment.explorations = {"grid": {"name": "grid", "space": _axis("noise.sigma", 0.2, 0.3)}}
    said = rf"the pin '{re.escape(_V_SIGMA)}' sets {re.escape(_V_SIGMA)}, one of the slots the axis 'noise.sigma' of exploration 'grid' sets and not all of them"
    with pytest.raises(study_run.StudyRunError, match=said):
        study_run.apply_axis_pins(experiment, [(_V_SIGMA, 0.2)])


def test_a_pin_silencing_one_noise_leaves_a_noise_amplitude_sweep_on_the_noises_still_driven():
    experiment = _noises(_experiment(), {"V": 0.1, "W": 0.05})
    experiment.explorations = {"grid": {"name": "grid", "space": _axis("noise.sigma", 0.2, 0.3)}}
    study_run.apply_axis_pins(experiment, [(_V_SIGMA, 0.0)])
    assert (_noise(experiment, "V"), list(experiment.explorations["grid"].space), getattr(experiment, "_pinned_axes", {})) == (
        0.0,
        ["noise.sigma"],
        {},
    )


@pytest.mark.parametrize("order", [1, -1], ids=["model-first", "parameter-first"])
def test_a_pin_on_the_model_sets_a_parameter_named_by_that_model_whatever_order_the_pins_come_in(order):
    experiment = _experiment()
    study_run.apply_axis_pins(experiment, [("dynamics", {"iri": KURAMOTO}), ("Kuramoto.omega", 3.0)][::order])
    assert (experiment.dynamics.name, experiment.dynamics.parameters["omega"].value) == ("Kuramoto", 3.0)


def test_a_parameter_named_by_a_coupling_every_cell_holds_under_another_key_is_set_on_that_coupling():
    """The declared network keys its coupling `Linear`; each listed network keys it `c` and names it `Linear`."""
    networks = (
        {
            **_NETWORK,
            "number_of_nodes": n,
            "coupling": {"c": {"name": "Linear", "delayed": True, "parameters": {"a": {"value": 1.0}}}},
        }
        for n in (3, 4)
    )
    experiment = _experiment(
        _axis("network", *networks, explored_labels=["three", "four"]), _axis("Linear.a", 0.5), network=_network("Linear")
    )
    _plan(experiment)
    assert [run.network.coupling["c"].parameters["a"].value for _, run in built_cells(experiment)] == [0.5, 0.5]


def test_a_network_whose_iri_names_no_curated_network_beside_a_qualified_parameter_is_refused_naming_its_axis():
    experiment = _experiment(_axis("network", {"iri": "tvbo:networks/nope"}), _axis("Linear.a", 0.5))
    with pytest.raises(
        ValueError, match=r"axis 'network' at \{'iri': 'tvbo:networks/nope'\}, whose `iri` names no curated Network"
    ):
        _plan(experiment)


def test_an_experiment_listing_text_for_a_parameter_of_an_owner_it_lacks_beside_a_network_no_curated_one_holds_loads():
    experiment = _experiment(_axis("network", {"iri": "tvbo:networks/nope"}), _axis("Foo.a", "1e-3"))
    assert experiment.explorations["bench"].space["Foo.a"].explored_values == [0.001]


def test_a_sweep_inside_each_cell_on_a_slot_a_whole_run_axis_sets_in_some_cells_only_is_refused_naming_that_cell():
    """The model is labelled `Linear`, so in the cells coupled through Sigmoidal `Linear.a` is the model's `a`, which a whole-run axis sets."""
    networks = _axis("network", _network("Linear"), _network("Sigmoidal"), explored_labels=["lin", "sig"])
    experiment = _experiment(
        explorations={
            "bench": {
                "name": "bench",
                "each_cell": "run",
                "space": {**networks, **_axis("dynamics.parameters.a.value", 1.0, 2.0)},
            },
            "grid": {"name": "grid", "space": _axis("Linear.a", 3.0, 4.0)},
        },
        dynamics={"iri": G2D, "label": "Linear"},
    )
    said = r"cannot run the cell at dynamics.parameters.a.value = 1.0, network = 'sig', where --pin: the axis 'dynamics.parameters.a.value' of exploration 'bench' and the axis 'Linear.a' of exploration 'grid' set one slot, dynamics.parameters.a.value"
    with pytest.raises(ValueError, match=said):
        _plan(experiment)


@pytest.mark.parametrize("second", ["Generic2dOscillator.a", "dynamics.parameters.a.value"])
def test_two_pins_on_one_slot_are_refused_naming_both(second):
    experiment = _experiment(explorations={"grid": {"name": "grid", "space": _axis("a", 1.0, 2.0)}})
    with pytest.raises(
        study_run.StudyRunError, match=rf"the pins 'a' and '{re.escape(second)}' set one slot, dynamics.parameters.a.value"
    ):
        study_run.apply_axis_pins(experiment, [("a", 1.0), (second, 2.0)])


@pytest.mark.parametrize(
    "axis",
    [
        _axis("network", {"number_of_nodes": 2, "coupling": {"Linear": {}}}, explored_labels=["two"]),
        _axis("network.coupling", {"Linear": {}}, explored_labels=["linear"]),
    ],
    ids=["network", "network.coupling"],
)
def test_a_coupling_a_whole_run_value_gives_is_filled_from_the_function_it_names(axis):
    ((_, run),) = list(built_cells(_experiment(axis, _axis("Linear.a", 0.5))))
    coupling = run.network.coupling["Linear"]
    assert ({k: p.value for k, p in coupling.parameters.items()}, coupling.pre_expression is not None) == (
        {"a": 0.5, "b": 0.0},
        True,
    )


def test_a_parameter_named_by_the_label_a_whole_run_axis_gives_the_model_is_set_on_it():
    ((_, run),) = list(built_cells(_experiment(_axis("dynamics.label", "A"), _axis("A.a", 1.0))))
    assert (run.dynamics.label, _model_a(run)) == ("A", 1.0)


def test_tvbo_run_a_kit_s_plan_and_tvbo_validate_refuse_a_cell_alike(tmp_path):
    """Each builds every cell before any runs, and refuses the one whose axes set one slot."""
    from types import SimpleNamespace

    from tvbo.utils.study_checks import cell_problems

    said = "cannot run the cell at Generic2dOscillator.a = 1.0, a = 5.0, where --pin: the axis 'Generic2dOscillator.a' of exploration 'bench' and the axis 'a' of exploration 'bench' set one slot"

    def _colliding():
        return _experiment(_axis("Generic2dOscillator.a", 1.0, 2.0), _axis("a", 5.0))

    with pytest.raises(ValueError, match=re.escape(said)):
        _run(_colliding(), tmp_path)
    with pytest.raises(ValueError, match=re.escape(said)):
        _plan(_colliding())
    (problem,) = cell_problems(SimpleNamespace(experiments=[_colliding()]))
    assert problem.startswith("experiment 9: ") and said in problem


def _stored_six(tmp_path) -> dict:
    """A network keeping three of the six nodes a stored network holds."""
    labels = [f"r{i}" for i in range(6)]
    Network.from_matrix(weights=np.ones((6, 6)), lengths=np.ones((6, 6)), labels=labels).save(tmp_path / "six.yaml")
    return {"data_file": str(tmp_path / "six.h5"), "number_of_nodes": 3}


def _pinned_count(experiment, how, count):
    """*experiment*'s copy with its network's node count set to *count* by a pin, a `--set` or a whole-run axis."""
    from tvbo.run.cells import pinned_cell

    if how == "axis":
        experiment.explorations = {"bench": {"name": "bench", "each_cell": "run", "space": _axis(_N, float(count))}}
        ((_, run),) = list(built_cells(experiment))
        return run
    if how == "pin":
        return pinned_cell(experiment, [(_N, count)])
    run = copy.deepcopy(experiment)
    study_run.rebuild_invalidated(study_run.apply_overrides(run, [(_N, count)]), run)
    return run


@pytest.mark.parametrize("how", ["pin", "set", "axis"])
@pytest.mark.parametrize("resolved", [False, True], ids=["as-written", "resolved"])
@pytest.mark.parametrize("count", [3, 2, 6], ids=["declared", "fewer", "all"])
def test_a_node_count_set_on_a_network_kept_from_a_source_is_the_count_the_cell_holds(tmp_path, how, resolved, count):
    """The declared count too, on a network a study constructs as written and on one resolved already."""
    from tvbo.utils.source import as_written

    with as_written(not resolved):
        experiment = _experiment(network=_stored_six(tmp_path))
    if resolved:
        experiment.network.matrix("weight", format="dense")
    run = _pinned_count(experiment, how, count)
    assert (run.network.number_of_nodes, run.network.matrix("weight", format="dense").shape) == (count, (count, count))


_NAMED = (
    _axis(
        "dynamics",
        {"iri": G2D},
        {"iri": G2D, "parameters": {"a": {"value": 2.0}}},
        explored_labels=["plain", "a2"],
        name="model",
    ),
    _axis("integration", {**_HEUN, "method": "Euler"}, _HEUN, explored_labels=["1", "2"]),
)
"""A whole-run axis naming its dimension `model`, and one over two integrators labelled by their order."""


def _named_and_numeric(root):
    """What the container gathered under *root* holds on the axes of :data:`_NAMED`, checking that a `sel` by the name reads one model's cells and that an equation takes the mean over it."""
    from tvbo.data import analysis_io
    from tvbo.datamodel import Analysis

    with xr.open_dataset(root / f"{_STEM}.h5", engine="h5netcdf") as ds:
        held = (ds["model"].values.tolist(), ds["integration"].values.tolist(), "dynamics" in ds.variables)

    def read(**sel):
        return resolve_dataref(DataRef(experiment=9, output=_TRAJECTORY, sel={"integration": 2, **sel}), results_root=root)

    np.testing.assert_array_equal(read(model="a2").values, read().sel(model="a2").values)
    over = Analysis(
        name="over_models",
        execution={"backend": "tvboptim"},
        equation={"rhs": "mean(x, model)"},
        arguments={"x": {"used": {"experiment": 9, "output": _TRAJECTORY, "sel": {"integration": 2}}}},
    )
    with xr.open_dataset(analysis_io.run_analysis(over, root), engine="h5netcdf") as mean:
        (variable,) = mean.data_vars
        np.testing.assert_allclose(mean[variable].values, read().mean("model").values)
    return held


@pytest.mark.backend_tvboptim
def test_an_axis_named_and_one_labelled_by_numbers_are_gathered_so_by_tvbo_run_and_by_a_kit_s_gather(tmp_path):
    pytest.importorskip("tvboptim")
    _run(_experiment(*_NAMED), tmp_path / "run")
    spec = tmp_path / "experiment.yaml"
    spec.write_text(_experiment(*_NAMED).freeze_yaml(tmp_path), encoding="utf-8")
    for i, (pins, _) in enumerate(built_cells(_experiment(*_NAMED))):
        job = study_run.RunOptions(compress=False, pins=[(p, coerce_value(str(label))) for p, label in pins])
        study_run.run_experiment(_experiment(*_NAMED), "x.yaml", tmp_path / "cells" / str(i), options=job)
    said = runner.invoke(
        app,
        ["workflow", "finalize", str(tmp_path / "cells"), "-o", str(tmp_path / "kit"), "--spec", str(spec), "--stem", _STEM],
    )
    assert said.exit_code == 0, said.output
    assert _named_and_numeric(tmp_path / "run") == _named_and_numeric(tmp_path / "kit") == (["plain", "a2"], [1, 2], False)


def test_a_name_two_whole_run_axes_share_and_one_on_a_sweep_in_one_program_are_refused():
    shared = _experiment(_axis("a", 1.0, 2.0, name="x"), _axis("execution.random_seed", 0, 1, name="x"))
    with pytest.raises(
        ValueError,
        match=r"whole-run axes 'a' and 'execution.random_seed' are both recorded in the result container as the coordinate 'x'",
    ):
        _plan(shared)
    swept = _experiment(explorations={"grid": {"name": "grid", "space": _axis("a", 1.0, 2.0, name="x")}})
    with pytest.raises(
        ValueError,
        match=r"exploration axis 'a' states the name 'x', and a sweep the backend evaluates in one program names its dimension by the axis's parameter",
    ):
        extract_axes(swept)


_REFINING = """
experiments:
  - iri: tvbo:experiments/RWW_BOLD_FC_Optimization
    id: 2
    optimizations:
      fc_fitting: &fit
        label: Refined
        algorithm: null
        learning_rate: null
        max_iterations: null
        loss: {function: rmse, arguments: {simulated_fc: {value: observations.fc.data}, empirical_fc: null}}
    explorations:
      cells:
        name: cells
        each_cell: run
        space:
          optimizations.fc_fitting: {explored_values: [*fit], explored_labels: [refined]}
"""
"""A study refining a curated experiment's fit with nulls for slots that have defaults and for one of the curated loss's arguments, and a whole-run axis whose one value is that entry itself."""


def test_a_cell_or_a_set_whose_value_is_the_entry_the_experiment_declares_nulls_included_is_the_experiment_as_loaded():
    import yaml

    from tvbo import SimulationStudy

    (experiment,) = SimulationStudy.from_string(_REFINING).experiments
    declared = experiment.optimizations["fc_fitting"]
    assert (declared.algorithm, declared.learning_rate, declared.max_iterations, list(declared.loss.arguments)) == (
        "adam",
        0.001,
        100,
        ["simulated_fc"],
    )
    ((_, cell),) = list(built_cells(experiment))
    set_on = copy.deepcopy(experiment)
    study_run.apply_overrides(
        set_on, [("optimizations.fc_fitting", yaml.safe_load(_REFINING)["experiments"][0]["optimizations"]["fc_fitting"])]
    )
    assert (
        cell.optimizations["fc_fitting"].model_dump()
        == set_on.optimizations["fc_fitting"].model_dump()
        == declared.model_dump()
    )


@pytest.mark.backend_tvboptim
def test_a_named_axis_labelled_by_numbers_up_to_infinity_is_read_by_its_name_and_refused_across_cells_of_different_lengths(
    tmp_path,
):
    """Two runs of different durations under the labels `10` and `inf`: a `sel` by the name reads one, and a read across both reaches the shorter one's padding."""
    pytest.importorskip("tvboptim")
    extents = _axis(
        "integration", {**_HEUN, "duration": 5.0}, _HEUN | {"duration": 10.0}, explored_labels=["10", "inf"], name="extent"
    )
    _run(_experiment(extents), tmp_path)
    with xr.open_dataset(tmp_path / f"{_STEM}.h5", engine="h5netcdf") as ds:
        assert ds["extent"].values.tolist() == [10.0, float("inf")] and "integration" not in ds.variables

    def read(**sel):
        return resolve_dataref(DataRef(experiment=9, output=_TRAJECTORY, sel=sel), results_root=tmp_path)

    assert read(extent=float("inf")).sizes["time"] == 2 * read(extent=10).sizes["time"]
    with pytest.raises(ValueError, match=r"hold 'time' at different extents \(extent = 10.0: .*; extent = inf: "):
        read()


def _set_three_ways(path, value, sections, read) -> list:
    """What *read* takes of the experiment of *sections* with *value* set at *path* by `--set`, by a pin and by a whole-run axis."""
    by_set = _experiment(**copy.deepcopy(sections))
    study_run.rebuild_invalidated(study_run.apply_overrides(by_set, [(path, copy.deepcopy(value))]), by_set)
    by_pin = _experiment(**copy.deepcopy(sections))
    study_run.apply_axis_pins(by_pin, [(path, copy.deepcopy(value))])
    ((_, by_axis),) = list(
        built_cells(_experiment(_axis(path, copy.deepcopy(value), explored_labels=["v"]), **copy.deepcopy(sections)))
    )
    return [read(run) for run in (by_set, by_pin, by_axis)]


def _coupling(run):
    coupling = run.network.coupling["Linear"]
    return str(coupling.post_expression.rhs), sorted(coupling.parameters or {}), coupling.description


_SIGMOIDAL = "tvbo:coupling_functions/Sigmoidal"
_RWW = "tvbo:models/ReducedWongWang"

_AS_A_RECIPE = {
    "another-coupling": (
        "network.coupling.Linear",
        {"iri": _SIGMOIDAL},
        {"network": _network("Linear")},
        {"network": {**_NETWORK, "coupling": {"Linear": {"iri": _SIGMOIDAL}}}},
        _coupling,
    ),
    "another-coupling-with-a-null": (
        "network.coupling.Linear",
        {"iri": _SIGMOIDAL, "description": None},
        {"network": _network("Linear")},
        {"network": {**_NETWORK, "coupling": {"Linear": {"iri": _SIGMOIDAL, "description": None}}}},
        _coupling,
    ),
    "another-observation": (
        "observations.b",
        {"iri": "tvbo:observation_models/FC"},
        {"observations": {"b": {"iri": "tvbo:observation_models/bold_tvb"}}},
        {"observations": {"b": {"iri": "tvbo:observation_models/FC"}}},
        lambda run: [step.name for step in run.observations["b"].pipeline],
    ),
    "a-model-with-a-null": (
        "dynamics",
        {"iri": _RWW, "derived_variables": None},
        {},
        {"dynamics": {"iri": _RWW, "derived_variables": None}},
        lambda run: (run.dynamics.name, sorted(run.dynamics.derived_variables or {})),
    ),
}
"""A value naming another record than the one its slot holds, with and without a null, set at its slot, the sections of the experiment it is set on, those of a recipe declaring it there, and what is compared."""


@pytest.mark.parametrize("case", list(_AS_A_RECIPE))
def test_a_value_naming_another_record_means_at_its_slot_what_it_means_there_in_a_recipe(case):
    path, value, sections, recipe, read = _AS_A_RECIPE[case]
    assert _set_three_ways(path, value, sections, read) == [read(_experiment(**copy.deepcopy(recipe)))] * 3


_PER_NODE = """
id: 1
label: Decay rate per node
dynamics:
  name: ElemDecay
  parameters:
    k: {{value: 0.5, heterogeneous: true, shape: "(n_nodes,)"}}
  state_variables:
    x: {{equation: {{rhs: "-k*x"}}, initial_value: 0.7}}
network: {{label: Pair, number_of_nodes: 2}}
integration: {{method: euler, step_size: 0.5, duration: 4.0, unit: ms}}
execution: {{}}
explorations:
  rates:
    space:
      {axis}:
        element_domains:
          - {{element: 0, explored_values: [0.1, 0.5]}}
{seeds}"""
"""A decay rate per node, swept element by element, beside an exploration of whole runs where given."""

_SEEDS = """  seeds:
    each_cell: run
    space:
      execution.random_seed: {parameter: execution.random_seed, explored_values: [0, 1]}
"""


def _per_node(axis: str = "ElemDecay.k", seeds: str = _SEEDS):
    return SimulationExperiment.from_string(_PER_NODE.format(axis=axis, seeds=seeds))


def test_an_element_pin_beside_a_whole_run_axis_left_unpinned_is_set_in_each_cell():
    experiment = _per_node()
    shared = study_run.pin_run(experiment, [("ElemDecay.k[0]", 0.9)], None)
    held = [run.network.nodes[0].parameters["k"].value for _, run in built_cells(experiment, shared=shared)]
    assert held == [0.9, 0.9]


def test_an_element_pin_on_an_axis_spelled_by_a_slot_path_is_an_element_pin():
    experiment = _per_node("dynamics.k", seeds="")
    study_run.apply_axis_pins(experiment, [("dynamics.k[0]", 0.9)])
    assert experiment.network.nodes[0].parameters["k"].value == 0.9


def test_a_pin_spelling_a_whole_run_axis_s_slot_otherwise_pins_that_axis():
    experiment = _experiment(_axis("a", 1.0, 2.0), _axis("execution.random_seed", 0, 1))
    shared = study_run.pin_run(experiment, [("Generic2dOscillator.a", 2.0)], None)
    assert shared == [("a", 2.0)]
    assert [(dict(pins)["execution.random_seed"], _model_a(run)) for pins, run in built_cells(experiment, shared=shared)] == [
        (0, 2.0),
        (1, 2.0),
    ]


@pytest.mark.backend_tvboptim
def test_a_pin_spelling_an_in_program_axis_s_slot_otherwise_is_gathered_beside_a_whole_run_axis(tmp_path):
    pytest.importorskip("tvboptim")
    experiment = _experiment(
        explorations={
            "bench": {"name": "bench", "each_cell": "run", "space": _axis("execution.random_seed", 0, 1)},
            "grid": {"name": "grid", "space": _axis("a", 1.0, 2.0)},
        }
    )
    pinned = study_run.RunOptions(compress=False, pins=[("Generic2dOscillator.a", 2.0)])
    study_run.run_experiment(experiment, "x.yaml", tmp_path, options=pinned)
    with xr.open_dataset(tmp_path / f"{_STEM}.h5", engine="h5netcdf") as ds:
        assert (ds["execution.random_seed"].values.tolist(), float(ds["a"])) == ([0, 1], 2.0)


@pytest.mark.parametrize("name", [None, "model"])
def test_a_read_of_an_output_one_cell_never_wrote_is_refused_under_the_axis_s_name_or_parameter(tmp_path, name):
    parts = []
    for i, (model, data) in enumerate(
        [(G2D, {"x": ("time", [1.0, 2.0]), "y": ("time", [0.0, 1.0])}), (KURAMOTO, {"y": ("time", [2.0, 3.0])})]
    ):
        path = tmp_path / str(i) / f"{_STEM}.h5"
        path.parent.mkdir()
        xr.Dataset(data, coords={"time": [0.5, 1.0], "dynamics": model}, attrs={"sidecar_file": "r.yaml"}).to_netcdf(
            path, engine="h5netcdf"
        )
        parts.append(str(path))
    out, dim = tmp_path / "out", name or "dynamics"
    reassemble_experiment_results(
        parts,
        str(out),
        stem=_STEM,
        compress=False,
        axes=lambda: {"dynamics": (G2D, KURAMOTO)},
        whole_run={"dynamics"},
        names={"dynamics": name} if name else None,
    )
    with pytest.raises(ValueError, match=rf"'x'.*never written by the cell at {dim} = '?{KURAMOTO}"):
        resolve_dataref(DataRef(experiment=9, output="x", sel={dim: KURAMOTO}), results_root=out)


@pytest.mark.parametrize(
    "name, said",
    [
        (
            "a",
            r"whole-run axis 'a' is recorded in the result container as a coordinate of that name, beside the variable or axis 'a'",
        ),
        ("x/y", r"whole-run axis 'x/y' is recorded in the result container as the coordinate 'x_y'"),
    ],
    ids=["a-sweep-s-parameter", "unstorable"],
)
def test_a_name_the_container_cannot_hold_beside_what_it_holds_is_refused_by_the_plan_the_run_and_validate(
    name, said, tmp_path
):
    from types import SimpleNamespace

    from tvbo.utils.study_checks import cell_problems

    def _named():
        return _experiment(
            explorations={
                "bench": {"name": "bench", "each_cell": "run", "space": _axis("execution.random_seed", 0, 1, name=name)},
                "grid": {"name": "grid", "space": _axis("a", 1.0, 2.0)},
            }
        )

    with pytest.raises(ValueError, match=said):
        _plan(_named())
    with pytest.raises(ValueError, match=said):
        _run(_named(), tmp_path)
    (problem,) = cell_problems(SimpleNamespace(experiments=[_named()]))
    assert re.search(said, problem)


@pytest.mark.parametrize("path", ["a", "Generic2dOscillator.a", "dynamics.parameters.a.value"])
def test_a_report_states_a_named_axis_s_parameter_as_swept(path):
    from tvbo.utils.report import sweep_axes

    assert list(sweep_axes(_experiment(_axis(path, 1.0, 2.0, name="x")))) == ["a"]


def test_a_pin_named_by_the_declared_model_is_refused_beside_a_pin_that_sets_another_model():
    experiment = _experiment(_axis("a", 1.0, 2.0), _axis("execution.random_seed", 0, 1))
    pins = [("dynamics", "tvbo:models/Kuramoto"), ("Generic2dOscillator.a", 2.0)]
    shared = study_run.pin_run(experiment, pins, None)
    assert shared == pins
    with pytest.raises(ValueError, match="Generic2dOscillator"):
        list(built_cells(experiment, shared=shared))


@pytest.mark.backend_jax
@pytest.mark.parametrize("x64, dtype", [(None, "float64"), (False, "float32"), (True, "float64")])
def test_a_jax_run_computes_at_the_precision_its_enable_x64_asks_for_else_at_the_declared_one(x64, dtype):
    asked = {} if x64 is None else {"enable_x64": x64}
    result = _experiment(network={"number_of_nodes": 2, "coupling": {"Linear": {}}}).run(format="jax", **asked)
    assert result.integration.data.dtype.name == dtype


_UNBOUNDED = """
dynamics:
  iri: tvbo:models/ReducedWongWang
  parameters:
    w: {value: 0.5%s}
integration: {duration: 10.0, step_size: 1.0}
"""


@pytest.mark.parametrize(
    ("declared", "value"),
    [(", domain: null", {"value": 0.6}), ("", {"value": 0.6, "domain": None}), (", domain: null", {"label": "weight"})],
    ids=["the-recipe-states-it", "the-value-states-it", "both-kept-by-a-label"],
)
@pytest.mark.parametrize("set_by", ["set", "axis"])
def test_a_parameter_a_recipe_or_a_value_leaves_unbounded_stays_unbounded_in_the_cell_and_read_back(declared, value, set_by):
    experiment = SimulationExperiment.from_string(_UNBOUNDED % declared)
    if set_by == "set":
        study_run.apply_overrides(experiment, [("dynamics.parameters.w", value)])
    else:
        axis = {"explored_labels": ["one"], "explored_values": [value]}
        space = {"w": {"each_cell": "run", "space": {"dynamics.parameters.w": axis}}}
        experiment = SimulationExperiment.from_string(_UNBOUNDED % declared + f"explorations: {json.dumps(space)}\n")
        ((_, experiment),) = built_cells(experiment)
    experiment.settle()
    assert experiment.dynamics.parameters["w"].domain is None
    assert SimulationExperiment.from_string(experiment.to_yaml()).dynamics.parameters["w"].domain is None


@pytest.mark.parametrize("slot", ["description", "pipeline"])
def test_a_null_set_in_an_entry_that_keeps_its_curated_record_empties_the_slot(slot):
    recipe = "observations: {b: {iri: tvbo:observation_models/bold_tvb}}\n"
    experiment = SimulationExperiment.from_string(recipe)
    before = experiment.observations["b"]
    study_run.apply_overrides(experiment, [("observations.b", {slot: None})])
    experiment.settle()
    entry = experiment.observations["b"]
    assert getattr(before, slot) and not getattr(entry, slot)
    assert (entry.iri, entry.name) == (before.iri, before.name)
    kept = {"description", "pipeline"} - {slot}
    assert all(getattr(entry, other) == getattr(before, other) for other in kept)


@pytest.mark.parametrize(("fmt", "stated"), [("yaml", "2.0"), ("report", "{1, 2}")])
def test_a_format_that_states_the_experiment_holds_a_whole_run_exploration_which_a_backend_refuses(fmt, stated):
    experiment = _experiment(_axis("a", 1.0, 2.0))
    assert stated in experiment.render(fmt)
    with pytest.raises(ValueError, match="'bench' runs each cell as a run of its own"):
        experiment.render("tvboptim")


def test_a_kit_carries_a_whole_run_exploration_of_an_experiment_without_a_network(tmp_path):
    experiment = _experiment(_axis("a", 1.0, 2.0), network=None)
    said = _kit(tmp_path, experiment)
    assert said.exit_code == 0, said.output
    (frozen,) = (tmp_path / "kit").rglob("experiment.yaml")
    assert [run.dynamics.parameters["a"].value for _, run in built_cells(SimulationExperiment.from_file(frozen))] == [1.0, 2.0]
