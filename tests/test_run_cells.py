"""An exploration whose every cell is a whole run (`each_cell: run`).

Each cell is the experiment run at the cell's point, exactly what a run pinned there computes: a fit keeps its own wall-time budget, history, timing record and stop in every cell. `tvbo run` runs the cells one after another and a Snakemake kit fans them out as jobs, and both gather the cells through the one gather of pinned cells (`reassemble_experiment_results`), padding what the runs wrote at different lengths. What only a sweep evaluated in one program reads is refused wherever the cells are planned, run or gathered, and the unpinned experiment is refused by every backend and by the renderer.
"""

from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from tvbo.cli import app
from tvbo.run import inputs
from tvbo.run.axes import gathered_axes
from tvbo.run.cells import cell_pins, run_cell_axes
from tvbo.run.results.shards import reassemble_experiment_results
from tvbo.run.study.errors import StudyRunError
from tvbo.run.study.experiment import _source_root, run_experiment
from tvbo.run.study.options import RunOptions
from tvbo.run.study.overrides import apply_overrides
from tvbo.run.study.pins import apply_axis_pins
from tvbo.run.workflow.planner import plan
from tvbo.specify.datamodel import Exploration, ExplorationAxis, Noise, Parameter, SimulationExperiment, Timing
from tvbo.specify.records import coerce_value

xr = pytest.importorskip("xarray")

_EXP = "tvbo/explore/database/experiments/RWW_BOLD_FC_Optimization.yaml"
_SEED = "execution.random_seed"
_W = "ReducedWongWang.w"
_THREADS = "execution.n_threads"
_STEM = "exp-2_model-ReducedWongWang_result"
runner = CliRunner()


def _seeds(*values, **slots):
    return Exploration(
        name="seeds", each_cell="run", space={_SEED: {"parameter": _SEED, "explored_values": list(values)}}, **slots
    )


def _rww(*seeds, **slots):
    """The curated RWW fit cut to three steps of its global stage on a minute of BOLD, its grid replaced by a whole-run exploration over *seeds*."""
    exp = SimulationExperiment.from_file(_EXP)
    opt = exp.optimizations["fc_fitting"]
    stage = opt.stages[0]
    stage.max_iterations = 3
    stage.save_every = 1
    opt.stages = [stage]
    exp.integration.duration = 60000.0
    exp.integration.transient_time = 0.0
    exp.explorations = {"seeds": _seeds(*seeds, **slots)} if seeds else None
    return exp


def _cell_container(path: Path, n_steps: int, stopped: bool, seed: int, pins=None) -> Path:
    """A result container as a budgeted fit pinned at *seed* writes it: *n_steps* saved steps, an integer history on an axis without labels, a history on an axis the writer prefixed with its variable's name, a stop where *stopped*, the seed's own loss, and the pin and any further *pins* as scalar coordinates."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "optimization__fit__loss_trajectory": ("step", np.linspace(1.0, 0.5, n_steps) + seed),
        "optimization__fit__wall_time": ("step", np.arange(1, n_steps + 1, dtype=float)),
        "algorithm__tune__selected_iteration": ((), float(seed)),
        "estimate__w": ("node", np.full(3, float(seed))),
        "algorithm__tune__history__count": ("iteration", np.arange(n_steps) + seed),
        "algorithm__tune__history__loss": ("algorithm__tune__history__loss__iteration", np.arange(n_steps) + 0.5 + seed),
    }
    if stopped:
        data["optimization__fit__stopped_at"] = ((), float(n_steps - 1))
    coords = {"step": np.arange(n_steps), "node": ["a", "b", "c"], _SEED: seed, **(pins or {})}
    xr.Dataset(data, coords=coords, attrs={"sidecar_file": "r.yaml"}).to_netcdf(path, engine="h5netcdf")
    return path


def _gather(tmp_path, *cells, axes=None):
    """The whole-run cells ``(seed, n_steps, stopped)`` written under *tmp_path* and gathered into ``out/<_STEM>.h5`` as the axes of ``_rww(0, 3)`` place them."""
    parts = [
        _cell_container(tmp_path / str(i) / f"{_STEM}.h5", n, stopped, seed) for i, (seed, n, stopped) in enumerate(cells)
    ]
    declared, whole_run = axes or gathered_axes(_rww(0, 3))
    return reassemble_experiment_results(
        [str(p) for p in parts], str(tmp_path / "out"), stem=_STEM, compress=False, axes=lambda: declared, whole_run=whole_run
    )[0]


def test_a_cell_is_one_simulation_unless_declared_a_run():
    assert Exploration(name="grid").each_cell == "simulation"
    assert cell_pins(run_cell_axes(SimulationExperiment.from_file(_EXP))) == []


def test_the_cells_and_their_axes_do_not_depend_on_declaration_order():
    def _two(order):
        exp = _rww(0, 3)
        axes = {_SEED: exp.explorations["seeds"].space[_SEED], _W: ExplorationAxis(parameter=_W, explored_values=[0.3, 0.5])}
        exp.explorations["seeds"].space = {name: axes[name] for name in order}
        return exp

    forward, backward = _two([_SEED, _W]), _two([_W, _SEED])
    assert (
        cell_pins(run_cell_axes(forward))
        == cell_pins(run_cell_axes(backward))
        == [
            [(_W, 0.3), (_SEED, 0)],
            [(_W, 0.3), (_SEED, 3)],
            [(_W, 0.5), (_SEED, 0)],
            [(_W, 0.5), (_SEED, 3)],
        ]
    )
    planned = [plan(study_key="s", experiment=e, backend="tvboptim", engine="snakemake") for e in (forward, backward)]
    assert (
        [ax.parameter for ax in planned[0].workflow_axes] == [ax.parameter for ax in planned[1].workflow_axes] == [_W, _SEED]
    )
    assert gathered_axes(forward) == gathered_axes(backward)


def test_cells_are_labelled_in_the_type_of_their_slot_and_pinned_at_their_declared_values():
    declared, whole_run = gathered_axes(_rww(0.0, 3.0))
    assert declared == {_SEED: (0, 3)} and whole_run == {_SEED}
    assert all(isinstance(v, int) for v in declared[_SEED])
    exp = _rww()
    exp.explorations = {
        "g": Exploration(name="g", each_cell="run", space={_W: {"parameter": _W, "explored_values": [1.0, 2.0]}})
    }
    cells = cell_pins(run_cell_axes(exp))
    assert cells == [[(_W, 1.0)], [(_W, 2.0)]] and all(isinstance(value, float) for ((_, value),) in cells)
    labels = gathered_axes(exp)[0][_W]
    assert labels == (1.0, 2.0) and all(isinstance(v, float) for v in labels)


@pytest.mark.parametrize(
    "values, said",
    [((0.5, 1), r"at 0.5, which its slot does not take.*integer"), ((float("nan"), 1), r"at NaN, which labels no cell")],
)
def test_values_its_slot_cannot_take_are_refused_when_planned(values, said, tmp_path):
    with pytest.raises(
        ValueError, match=rf"exploration 'seeds' runs each cell as a whole run.*axis 'execution.random_seed'.*{said}"
    ):
        plan(study_key="s", experiment=_rww(*values), backend="tvboptim", engine="snakemake")
    with pytest.raises(ValueError, match=rf"axis 'execution.random_seed'.*{said}"):
        run_experiment(_rww(*values), "x.yaml", tmp_path)


_REFUSED = [
    ({"record": ["fc"]}, r"record"),
    ({"observable": {"function": "rmse"}}, r"observable"),
    ({"algorithms": ["fic"]}, r"algorithms"),
    ({"n_trials": 3}, r"n_trials: 3"),
    ({"strategy": "nsga2"}, r"strategy: nsga2"),
    ({"mode": "zip"}, r"mode: zip"),
    ({"sweep_seeding": "from_previous"}, r"sweep_seeding: from_previous"),
    ({"n_parallel": 2}, r"n_parallel: 2"),
]


@pytest.mark.parametrize("slots, said", _REFUSED)
def test_what_only_a_sweep_in_one_program_reads_is_refused_by_a_run(slots, said, tmp_path):
    with pytest.raises(ValueError, match=rf"exploration 'seeds' runs each cell as a whole run.*{said}"):
        run_experiment(_rww(0, 1, **slots), "x.yaml", tmp_path)


@pytest.mark.parametrize("slots, said", _REFUSED)
def test_what_only_a_sweep_in_one_program_reads_is_refused_by_a_plan(slots, said):
    with pytest.raises(ValueError, match=rf"exploration 'seeds' runs each cell as a whole run.*{said}"):
        plan(study_key="s", experiment=_rww(0, 1, **slots), backend="tvboptim", engine="snakemake")


def test_an_axis_without_static_values_is_refused(tmp_path):
    exp = _rww(0, 1)
    exp.explorations["seeds"].space[_SEED].explored_values = []
    with pytest.raises(ValueError, match=r"axis 'execution.random_seed' without `domain` or `explored_values`"):
        run_experiment(exp, "x.yaml", tmp_path)


_SELECTED = {"experiment": 1, "output": "optimization__guided__selected__w"}


def _stored(tmp_path, held):
    """Exp 1's container in the results under *tmp_path*, holding ``optimization__guided__selected__w`` as *held*."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    xr.Dataset({"optimization__guided__selected__w": held}).to_netcdf(
        tmp_path / "exp-1_model-Source_result.h5", engine="h5netcdf"
    )


def _referencing(tmp_path, held, parameter=_W):
    """``_rww(0, 3)`` whose run exploration also reads *parameter* from Exp 1's ``optimization__guided__selected__w``, stored as *held* in the results under *tmp_path*."""
    exp = _rww(0, 3)
    exp.explorations["seeds"].space[parameter] = ExplorationAxis(parameter=parameter, values=_SELECTED)
    _stored(tmp_path, held)
    return exp


def _again(tmp_path, axis=None, **slots):
    """``_rww()`` whose one run exploration ``again``, declaring *slots*, holds one axis, ``ReducedWongWang.w`` read from Exp 1's stored 0.42 and declaring *axis*."""
    exp = _rww()
    space = {_W: {"parameter": _W, "values": _SELECTED, **(axis or {})}}
    exp.explorations = {"again": Exploration(name="again", each_cell="run", space=space, **slots)}
    _stored(tmp_path, ((), 0.42))
    return exp


def test_an_axis_reading_one_value_from_a_reference_is_one_point_beside_the_static_axes(tmp_path):
    exp = _referencing(tmp_path, ((), 0.42))
    assert cell_pins(run_cell_axes(exp)) == [[(_SEED, 0)], [(_SEED, 3)]]
    assert gathered_axes(exp) == ({_SEED: (0, 3)}, {_SEED})
    planned = plan(study_key="s", experiment=exp, backend="tvboptim", engine="snakemake")
    assert [ax.parameter for ax in planned.workflow_axes] == [_SEED] and planned.n_workflow_cells == 2


def test_each_cell_runs_at_the_value_its_referenced_axis_reads_and_records_it(tmp_path, monkeypatch):
    ran = []

    def _cell(run, backend, out_dir, options, prov_ctx, **_):
        ran.append((run.execution.random_seed, run.dynamics.parameters["w"].value))
        _cell_container(Path(out_dir) / f"{run.get_result_stem()}.h5", 2, False, run.execution.random_seed, pins={_W: 0.42})

    monkeypatch.setattr("tvbo.run.study.experiment._exec_one", _cell)
    run_experiment(_referencing(tmp_path, ((), 0.42)), "x.yaml", tmp_path)
    assert ran == [(0, 0.42), (3, 0.42)]
    with xr.open_dataset(tmp_path / f"{_STEM}.h5", engine="h5netcdf") as ds:
        assert ds[_SEED].values.tolist() == [0, 3] and ds[_W].ndim == 0 and float(ds[_W]) == 0.42


@pytest.mark.parametrize("asked", [None, "elsewhere"])
def test_each_cell_reads_other_experiments_from_the_results_of_the_study(asked, tmp_path, monkeypatch):
    """A cell writes into a directory of its own, and what it reads by reference stands in the results directory, or in the one asked for."""
    read_from = []

    def _cell(run, backend, out_dir, options, prov_ctx, **_):
        read_from.append(Path(_source_root(options, out_dir)))
        _cell_container(Path(out_dir) / f"{run.get_result_stem()}.h5", 2, False, run.execution.random_seed)

    monkeypatch.setattr("tvbo.run.study.experiment._exec_one", _cell)
    options = RunOptions(results_root=asked and tmp_path / asked)
    run_experiment(_rww(0, 3), "x.yaml", tmp_path, options=options)
    assert read_from == [tmp_path / asked if asked else tmp_path] * 2


def test_an_axis_whose_reference_holds_several_values_is_refused_when_its_cells_run(tmp_path):
    with pytest.raises(
        ValueError, match=r"axis 'ReducedWongWang.w': its `values` reference holds 2 point\(s\).*reads one value"
    ):
        run_experiment(_referencing(tmp_path, (("start",), [0.4, 0.5])), "x.yaml", tmp_path)


_REFUSED_ON_THE_AXIS = [
    ({"transform": "log10"}, r"transform on axis 'ReducedWongWang.w'"),
    ({"reduce": {}}, r"reduce on axis 'ReducedWongWang.w'"),
]


@pytest.mark.parametrize(
    "axis, slots, said",
    [(None, slots, said) for slots, said in _REFUSED] + [(axis, {}, said) for axis, said in _REFUSED_ON_THE_AXIS],
)
def test_what_only_a_sweep_in_one_program_reads_is_refused_where_every_axis_reads_a_reference(
    axis, slots, said, tmp_path, monkeypatch
):
    """Held at the one value its reference reads, the axis empties the exploration, which a run then drops; the plan and the run refuse what it declares first, as they do beside a static axis."""
    monkeypatch.setattr("tvbo.run.study.experiment._exec_one", lambda *_, **__: pytest.fail("a refused exploration ran"))
    match = rf"exploration 'again' runs each cell as a whole run.*{said}"
    with pytest.raises(ValueError, match=match):
        plan(study_key="s", experiment=_again(tmp_path, axis, **slots), backend="tvboptim", engine="snakemake")
    with pytest.raises(ValueError, match=match):
        run_experiment(_again(tmp_path, axis, **slots), "x.yaml", tmp_path)


def test_a_reference_beside_listed_points_is_refused_when_the_run_is_planned(tmp_path):
    """The plan reads an axis's `values` through the accessor that refuses a second source of points, so the clash surfaces before any cell is counted."""
    with pytest.raises(ValueError, match=r"exploration axis 'ReducedWongWang.w' declares `values` beside `explored_values`"):
        plan(
            study_key="s",
            experiment=_again(tmp_path, {"explored_values": [0.1, 0.2]}),
            backend="tvboptim",
            engine="snakemake",
        )


@pytest.mark.parametrize(
    "parameter, held, said",
    [
        (_W, np.nan, r"axis 'ReducedWongWang.w' at NaN, which labels no cell"),
        (_THREADS, 2.5, r"axis 'execution.n_threads' at 2.5, which its slot does not take.*integer"),
    ],
)
def test_a_referenced_value_its_slot_cannot_take_is_refused_naming_the_axis(parameter, held, said, tmp_path, monkeypatch):
    monkeypatch.setattr("tvbo.run.study.experiment._exec_one", lambda *_, **__: pytest.fail("a refused cell ran"))
    with pytest.raises(ValueError, match=rf"exploration 'seeds' runs each cell as a whole run.*{said}"):
        run_experiment(_referencing(tmp_path, ((), held), parameter), "x.yaml", tmp_path)


def test_a_referenced_value_is_pinned_in_the_type_of_its_slot(tmp_path, monkeypatch):
    """A whole number stored as a float pins an integer slot as an integer, as a static axis's values are."""
    pinned = []

    def _cell(run, backend, out_dir, options, prov_ctx, **_):
        pinned.append(run._pinned_axes[_THREADS])
        _cell_container(Path(out_dir) / f"{run.get_result_stem()}.h5", 2, False, run.execution.random_seed, pins={_THREADS: 2})

    monkeypatch.setattr("tvbo.run.study.experiment._exec_one", _cell)
    run_experiment(_referencing(tmp_path, ((), 2.0), _THREADS), "x.yaml", tmp_path)
    assert pinned == [2, 2] and all(type(value) is int for value in pinned)


def test_an_axis_repeating_a_value_is_refused():
    with pytest.raises(ValueError, match=r"axis 'execution.random_seed' repeating a label of \[0.0, 1.0, 0.0\]"):
        plan(study_key="s", experiment=_rww(0, 1, 0), backend="tvboptim", engine="snakemake")


def test_an_axis_sized_at_run_time_is_refused_with_what_sizes_it_statically():
    exp = _rww(0, 1)
    exp.explorations["seeds"].space[_W] = ExplorationAxis(
        parameter=_W, element_domains=[{"element": 0, "explored_values": [0.3, 0.5]}]
    )
    with pytest.raises(
        ValueError,
        match=r"axis 'ReducedWongWang.w', whose cells exist only at run time.*give it `explored_values` or a `domain`",
    ):
        plan(study_key="s", experiment=exp, backend="tvboptim", engine="snakemake")


def test_an_optimization_starting_from_the_cells_is_refused(tmp_path):
    exp = _rww(0, 1)
    exp.optimizations["fc_fitting"].depends_on = "seeds"
    with pytest.raises(ValueError, match=r"optimization 'fc_fitting' starting from it"):
        run_experiment(exp, "x.yaml", tmp_path)


def test_a_start_from_a_gathered_whole_run_source_is_refused_naming_it(tmp_path):
    from tvbo.specify.datamodel import InitialState

    path = _gather(tmp_path, (0, 4, True), (3, 2, False))
    exp = _rww()
    with xr.open_dataset(path, engine="h5netcdf") as ds:
        source = ds.load()
    source["S_final"] = ((_SEED, "region"), np.ones((2, len(exp.network.nodes))))
    source.to_netcdf(path, engine="h5netcdf")
    exp.initial_state = InitialState(method="from_experiment", source_experiment="2")
    with pytest.raises(ValueError, match=r"source experiment 2 holds whole-run cells on \['execution.random_seed'\]"):
        inputs.source_endpoint(exp, results_root=tmp_path / "out")


def test_the_unpinned_experiment_is_refused_by_the_renderer():
    with pytest.raises(ValueError, match=r"exploration 'seeds' runs each cell as a run of its own.*--pin"):
        _rww(0, 1).render("tvboptim")


@pytest.mark.parametrize("seed", [0, 3])
def test_a_pinned_cell_renders_the_code_of_the_run_it_stands_for(seed):
    cell = _rww(0, 3)
    apply_axis_pins(cell, [(_SEED, seed)])
    member = _rww()
    member.execution.random_seed = seed
    assert not cell.explorations
    assert cell.render("tvboptim") == member.render("tvboptim")


def test_a_plan_fans_whole_run_cells_even_on_a_backend_that_vectorises_the_axis():
    planned = plan(study_key="s", experiment=_rww(0, 1, 2), backend="tvboptim", engine="snakemake")
    assert [ax.parameter for ax in planned.workflow_axes] == [_SEED] and not planned.vectorize_axes
    assert planned.n_workflow_cells == 3


@pytest.mark.parametrize("named", [_SEED, "random_seed"])
def test_a_plan_refuses_to_vectorise_whole_run_cells(named):
    with pytest.raises(ValueError, match=r"execution.random_seed is in distribute.vectorize.*no backend vectorises"):
        plan(
            study_key="s",
            experiment=_rww(0, 1),
            backend="tvboptim",
            engine="snakemake",
            workflow_spec={"distribute": {"vectorize": [named]}},
        )


def test_a_plan_refuses_a_sweep_fanned_beside_whole_run_cells():
    exp = _rww(0, 1)
    exp.explorations["grid"] = Exploration(name="grid", space={_W: {"parameter": _W, "explored_values": [0.3, 0.5]}})
    with pytest.raises(
        ValueError, match=r"fans ReducedWongWang.w out as jobs beside the whole-run cells of execution.random_seed"
    ):
        plan(
            study_key="s",
            experiment=exp,
            backend="tvboptim",
            engine="snakemake",
            workflow_spec={"distribute": {"workflow": [_W]}},
        )


def test_an_engine_without_a_gather_for_whole_run_cells_is_refused():
    with pytest.raises(ValueError, match=r"the slurm kit has no gather.*tvbo workflow snakemake.*tvbo workflow nextflow"):
        plan(study_key="s", experiment=_rww(0, 1), backend="tvboptim", engine="slurm")


@pytest.mark.parametrize("engine", ["snakemake", "nextflow"])
def test_a_study_kit_fans_whole_run_cells_for_its_gather(engine):
    planned = plan(study_key="s", experiment=_rww(0, 1), backend="tvboptim", engine=engine)
    assert [ax.whole_run for ax in planned.workflow_axes] == [True]


@pytest.mark.parametrize(
    "flag, options", [("--shard", {"shard": (0, 2)}), ("--limit", {"limit": 1}), ("--rendered", {"rendered_code": "run.py"})]
)
def test_a_run_refuses_what_applies_to_one_program(flag, options, tmp_path):
    with pytest.raises(StudyRunError, match=rf"{flag} does not apply.*whole run"):
        run_experiment(_rww(0, 1), "x.yaml", tmp_path, options=RunOptions(**options))


def test_the_gather_stacks_every_cell_on_the_axis_and_pads_the_shorter_runs(tmp_path):
    with xr.open_dataset(_gather(tmp_path, (3, 2, False), (0, 4, True)), engine="h5netcdf") as ds:
        assert ds.attrs["gathered_parts"] == 2 and ds.attrs["sidecar_file"] == "r.yaml"
        assert ds[_SEED].values.tolist() == [0, 3] and ds[_SEED].dtype.kind == "i"
        assert ds["optimization__fit__loss_trajectory"].dims == (_SEED, "step")
        np.testing.assert_allclose(ds["optimization__fit__loss_trajectory"].sel({_SEED: 3}).values[:2], [4.0, 3.5])
        assert np.isnan(ds["optimization__fit__wall_time"].sel({_SEED: 3}).values[2:]).all()
        assert np.isnan(ds["algorithm__tune__history__count"].sel({_SEED: 3}).values[2:]).all()
        np.testing.assert_allclose(ds["optimization__fit__stopped_at"].values, [3.0, np.nan])
        np.testing.assert_allclose(ds["algorithm__tune__selected_iteration"].values, [0.0, 3.0])
        assert ds["estimate__w"].dims == (_SEED, "node") and list(ds["node"].values) == ["a", "b", "c"]


def test_a_reference_to_one_cell_reads_back_what_the_cell_wrote(tmp_path):
    from tvbo.specify.datamodel import DataRef
    from tvbo.specify.sources.dataref import resolve_dataref

    _gather(tmp_path, (0, 4, True), (3, 2, False))
    for i, seed in enumerate((0, 3)):
        for output in ("optimization__fit__loss_trajectory", "algorithm__tune__history__count", "estimate__w"):
            read = resolve_dataref(DataRef(experiment=2, output=output, sel={_SEED: seed}), results_root=tmp_path / "out")
            with xr.open_dataset(tmp_path / str(i) / f"{_STEM}.h5", engine="h5netcdf") as ds:
                xr.testing.assert_identical(read.drop_vars(_SEED), ds[output].load().drop_vars(_SEED))
            assert "cell_dtype" not in read.attrs
    shared = resolve_dataref(
        DataRef(experiment=2, output="algorithm__tune__history__count", sel={"iteration": 1}), results_root=tmp_path / "out"
    )
    assert shared.dims == (_SEED,) and shared.values.tolist() == [1, 4] and shared.dtype.kind == "i"
    assert "cell_dtype" not in shared.attrs and not [name for name in shared.coords if name.startswith("cell_holds__")]


def test_a_reference_to_one_cell_reads_a_history_on_a_prefixed_axis_at_its_own_length(tmp_path):
    """A history the writer stored on `<variable>__iteration` is read back on `iteration`, and the gather's padding mask for that axis is renamed with it, so the cell keeps the iterations it holds."""
    from tvbo.specify.datamodel import DataRef
    from tvbo.specify.sources.dataref import resolve_dataref

    _gather(tmp_path, (0, 4, True), (3, 2, False))
    for seed, n in ((0, 4), (3, 2)):
        read = resolve_dataref(
            DataRef(experiment=2, output="algorithm__tune__history__loss", sel={_SEED: seed}), results_root=tmp_path / "out"
        )
        assert read.dims == ("iteration",)
        np.testing.assert_array_equal(read.values, np.arange(n) + 0.5 + seed)
        assert not [name for name in read.coords if name.startswith("cell_holds__")]


def test_a_whole_read_along_an_axis_the_cells_hold_at_different_extents_is_refused(tmp_path):
    from tvbo.specify.datamodel import DataRef
    from tvbo.specify.sources.dataref import resolve_dataref

    _gather(tmp_path, (0, 4, True), (3, 2, False))
    with pytest.raises(
        ValueError,
        match=r"'iteration'.*execution.random_seed = 0: 4 labels \(0 to 3\).*execution.random_seed = 3: 2 labels \(0 to 1\).*every cell holds 2 labels \(0 to 1\).*sel",
    ):
        resolve_dataref(DataRef(experiment=2, output="algorithm__tune__history__count"), results_root=tmp_path / "out")
    with pytest.raises(ValueError, match=r"'iteration'"):
        resolve_dataref(
            DataRef(experiment=2, output="algorithm__tune__history__count", sel={"iteration": 3}),
            results_root=tmp_path / "out",
        )


def test_a_read_of_an_output_some_cells_never_wrote_is_refused_naming_them(tmp_path):
    from tvbo.specify.datamodel import DataRef
    from tvbo.specify.sources.dataref import resolve_dataref

    _gather(tmp_path, (0, 4, True), (3, 2, False))
    out = tmp_path / "out"
    for sel in (None, {_SEED: 3}):
        with pytest.raises(
            ValueError, match=r"'optimization__fit__stopped_at'.*never written by the cell at execution.random_seed = 3"
        ):
            resolve_dataref(DataRef(experiment=2, output="optimization__fit__stopped_at", sel=sel), results_root=out)
    assert (
        resolve_dataref(DataRef(experiment=2, output="optimization__fit__stopped_at", sel={_SEED: 0}), results_root=out).item()
        == 3.0
    )
    assert resolve_dataref(DataRef(experiment=2, output="estimate__w"), results_root=out).dims == (_SEED, "node")


SEEN: list = []


def received(values):
    """A function written to skip padding, which keeps each array it is handed in :data:`SEEN`."""
    SEEN.append(values)
    return {"size": xr.DataArray(float(values.size))}


_MEDIAN_ARGUMENTS = {
    "values": {"used": {"experiment": 2, "output": "optimization__fit__loss_trajectory"}},
    "times": {"used": {"experiment": 2, "output": "optimization__fit__wall_time"}},
    "dim": {"value": "step"},
    "across": {"value": _SEED},
    "n_points": {"value": 5},
}


def _median_of_seeds(**invocation):
    """The median of the loss of the gathered seeds against their wall time on a grid of 5 times, the function given by *invocation*."""
    from tvbo.specify.datamodel import Analysis

    return Analysis(name="median", arguments=_MEDIAN_ARGUMENTS, **invocation)


_HISTORY = {"experiment": 2, "output": "algorithm__tune__history__count"}


def _seen(tmp_path, sel=None, arguments=None, **slots):
    """What :func:`received` is handed of the gathered integer history, read with *sel*, or of *arguments*, by an analysis with *slots* that declares it skips the padding along the seeds unless they declare otherwise."""
    from tvbo.run.analysis.execute import run_analysis
    from tvbo.specify.datamodel import Analysis

    SEEN.clear()
    analysis = Analysis(
        name="seen",
        callable={"module": "tests.test_run_cells", "name": "received"},
        arguments=arguments or {"values": {"used": {**_HISTORY, "sel": sel}}},
        **{"skips_padding_along": [_SEED], **slots},
    )
    run_analysis(analysis, tmp_path / "out")
    return list(SEEN)


def _unmarked(da) -> bool:
    from tvbo.specify.sources.cells import carries_padding
    from tvbo.specify.sources.labelled import CELL_DTYPE

    return not carries_padding(da) and CELL_DTYPE not in da.attrs


def test_a_function_that_skips_padding_takes_each_series_of_the_cells_at_its_own_length(tmp_path):
    """`SharedGridMedian` declares that it skips the padding of the cells along `across`, so its read of two seeds that stopped after 4 and 2 steps is not refused: it gives the median of each seed's own loss, interpolated onto the stretch of time both cover."""
    from tvbo.run.analysis.execute import run_analysis

    _gather(tmp_path, (0, 4, True), (3, 2, False))
    path = run_analysis(_median_of_seeds(iri="tvbo:functions/SharedGridMedian"), tmp_path / "out")
    series = []
    for i in range(2):
        with xr.open_dataset(tmp_path / str(i) / f"{_STEM}.h5", engine="h5netcdf") as cell:
            series.append((cell["optimization__fit__wall_time"].values, cell["optimization__fit__loss_trajectory"].values))
    grid = np.linspace(max(t[0] for t, _ in series), min(t[-1] for t, _ in series), 5)
    with xr.open_dataset(path, engine="h5netcdf") as ds:
        np.testing.assert_allclose(ds["observation__times"].values, grid)
        np.testing.assert_allclose(
            ds["observation__median"].values, np.median([np.interp(grid, t, v) for t, v in series], axis=0)
        )


def test_a_function_that_declares_no_skipping_is_still_refused_the_padding_of_the_cells(tmp_path):
    """The callable of `SharedGridMedian` stated without its record declares nothing, so its read across the two seeds reaches the padding of the shorter one and is refused."""
    from tvbo.run.analysis.execute import run_analysis

    _gather(tmp_path, (0, 4, True), (3, 2, False))
    analysis = _median_of_seeds(callable={"module": "tvbo.run.analysis.statistics.grids", "name": "shared_grid_median"})
    with pytest.raises(ValueError, match=r"hold 'step' at different extents"):
        run_analysis(analysis, tmp_path / "out")


def test_an_integer_history_reaches_a_function_that_skips_padding_as_nan_across_cells_and_in_its_type_from_one(tmp_path):
    """Across the seeds the integer history, widened to float by the gather, is handed over with NaN exactly where the shorter seed wrote nothing and without the gather's marks or the positions it labelled the history's unlabelled axis with; read at one seed, by `sel` or by mapping the analysis over the seeds, it is that seed's own history in the integer type it was stored in."""
    _gather(tmp_path, (0, 4, True), (3, 2, False))
    (across,) = _seen(tmp_path)
    assert across.dims == (_SEED, "iteration") and "iteration" not in across.coords and _unmarked(across)
    np.testing.assert_array_equal(across.values, [[0, 1, 2, 3], [3, 4, np.nan, np.nan]])
    (one,) = _seen(tmp_path, sel={_SEED: 3})
    mapped = _seen(tmp_path, apply_on_dimension=_SEED)
    for read, want in zip([one, *mapped], [[3, 4], [0, 1, 2, 3], [3, 4]], strict=True):
        assert read.dims == ("iteration",) and read.dtype.kind == "i" and _unmarked(read)
        assert read.values.tolist() == want


def test_an_output_some_cells_never_wrote_reaches_a_function_that_skips_padding_with_nan(tmp_path):
    """The stop only the first seed wrote is handed over across the seeds as that seed's stop and NaN for the other, without the record of the cells that never wrote it."""
    _gather(tmp_path, (0, 4, True), (3, 2, False))
    (stopped,) = _seen(tmp_path, arguments={"values": {"used": {"experiment": 2, "output": "optimization__fit__stopped_at"}}})
    assert stopped.dims == (_SEED,) and _unmarked(stopped)
    np.testing.assert_array_equal(stopped.values, [3.0, np.nan])


def test_a_cohort_whose_subjects_each_gathered_ragged_seeds_reaches_a_function_that_skips_padding_with_nan(tmp_path):
    """Each subject's result is a gather of two seeds that stopped after 4 and 2 records, so a read across the cohort is handed every subject's history with NaN where its shorter seed wrote nothing, stacked along `subject`."""
    import shutil

    for subject in ("01", "02"):
        gathered = _gather(tmp_path / subject, (0, 4, True), (3, 2, False))
        (tmp_path / "out").mkdir(exist_ok=True)
        shutil.copy(gathered, tmp_path / "out" / f"sub-{subject}_{_STEM}.h5")
    (cohort,) = _seen(tmp_path)
    assert cohort.dims == ("subject", _SEED, "iteration") and _unmarked(cohort)
    np.testing.assert_array_equal(cohort.values, [[[0, 1, 2, 3], [3, 4, np.nan, np.nan]]] * 2)


def test_an_analysis_mapped_over_other_cells_hands_a_function_that_skips_padding_each_of_them_with_nan(tmp_path):
    """Cells gathered over the seeds and `w`: an analysis mapped over `w` whose function skips the padding along the seeds is handed, at each `w`, the history of both seeds, NaN exactly where a seed wrote nothing there."""
    parts = [
        _cell_container(tmp_path / f"{seed}-{w}" / f"{_STEM}.h5", n, False, seed, pins={_W: w})
        for seed, w, n in ((0, 0.3, 4), (3, 0.3, 2), (0, 0.5, 3), (3, 0.5, 3))
    ]
    reassemble_experiment_results(
        [str(p) for p in parts],
        str(tmp_path / "out"),
        stem=_STEM,
        compress=False,
        axes=lambda: {_SEED: (0, 3), _W: (0.3, 0.5)},
        whole_run=frozenset({_SEED, _W}),
    )
    seen = _seen(tmp_path, apply_on_dimension=_W)
    assert [da.dims for da in seen] == [(_SEED, "iteration")] * 2 and all(map(_unmarked, seen))
    assert not any("iteration" in da.coords for da in seen)
    np.testing.assert_array_equal(seen[0].values, [[0, 1, 2, 3], [3, 4, np.nan, np.nan]])
    np.testing.assert_array_equal(seen[1].values, [[0, 1, 2, np.nan], [3, 4, 5, np.nan]])


def _curated_sweep(*functions, **slots):
    """The arguments of the median of the gathered seeds (:func:`_median_of_seeds`) handed to each of the curated *functions*, `Reduce` among them taking the mean along `dim`."""
    from tvbo.specify.datamodel import Analysis

    mean = {"statistic": {"value": "mean"}} if "tvbo:functions/Reduce" in functions else {}
    return Analysis(
        name="median",
        arguments={**_MEDIAN_ARGUMENTS, **mean},
        explorations={"over": {"space": {"iri": {"parameter": "iri", "explored_values": list(functions)}}}},
        **slots,
    )


def test_each_cell_of_a_sweep_over_curated_functions_reads_the_padding_as_its_own_function_declares(tmp_path, monkeypatch):
    """Over two seeds that stopped after 4 and 2 steps, the cell of `SharedGridMedian`, which skips the padding along `across`, takes the loss with NaN behind the shorter seed, and the cell of `Reduce`, which declares nothing, is refused it, before any cell is computed. An analysis that declares the skipping for every function of its sweep is refused, since the declaration is each function's."""
    from tvbo.run.analysis.execute import run_analysis
    from tvbo.run.analysis.statistics.reductions import reduce_along

    _gather(tmp_path, (0, 4, True), (3, 2, False))
    handed = []
    reduce = reduce_along
    monkeypatch.setattr(
        "tvbo.run.analysis.statistics.grids.shared_grid_median",
        lambda **kw: handed.append(("median", kw["values"])) or {"median": 0.0},
    )
    monkeypatch.setattr(
        "tvbo.run.analysis.statistics.reductions.reduce_along",
        lambda **kw: handed.append(("reduce", kw["values"])) or reduce(**kw),
    )
    with pytest.raises(ValueError, match=r"hold 'step' at different extents"):
        run_analysis(_curated_sweep("tvbo:functions/SharedGridMedian", "tvbo:functions/Reduce"), tmp_path / "out")
    assert handed == []
    run_analysis(_curated_sweep("tvbo:functions/SharedGridMedian"), tmp_path / "out")
    ((called, values),) = handed
    assert called == "median" and _unmarked(values)
    np.testing.assert_array_equal(np.isnan(values.values), [[False] * 4, [False, False, True, True]])
    with pytest.raises(ValueError, match=r"declares `skips_padding_along` of its own"):
        run_analysis(_curated_sweep("tvbo:functions/Reduce", skips_padding_along=["across"]), tmp_path / "out")


def test_validate_reads_a_sweep_over_curated_functions_once_for_each_way_its_functions_read(tmp_path):
    """`tvbo validate study` reads the arguments of a sweep over curated functions as its run does, in the reading of each function (:func:`tvbo.run.analysis.sweeps.prepare_calls`): over the two seeds that stopped after 4 and 2 steps, a sweep over `SharedGridMedian`, which skips the padding along `across`, passes, and one with `Reduce` beside it, which declares nothing, is listed for each argument that reaches the padding, `values` and `times`, as its run is refused at the first."""
    from types import SimpleNamespace

    from tvbo.report.checks import study as study_checks

    _gather(tmp_path, (0, 4, True), (3, 2, False))

    def problems(*functions):
        study = SimpleNamespace(experiments=[SimpleNamespace(id=2)], analyses=[_curated_sweep(*functions)])
        return study_checks.binding_problems(study, tmp_path / "out")[0]

    assert problems("tvbo:functions/SharedGridMedian") == []
    listed = problems("tvbo:functions/SharedGridMedian", "tvbo:functions/Reduce")
    assert [problem.partition(" (")[0] for problem in listed] == [
        f"analysis median, argument {argument}: cannot be read as its run reads it" for argument in ("values", "times")
    ]
    assert all("(ValueError: " in problem and "hold 'step' at different extents" in problem for problem in listed)


def test_a_curated_function_s_default_names_its_skipped_axis_in_a_sweep_as_alone(tmp_path, monkeypatch):
    """With `SharedGridMedian`'s `across` defaulting to the seeds, an analysis that leaves `across` to that default hands the function the ragged loss with NaN behind the shorter seed alike when it names the function by `iri` and when it sweeps over it."""
    from tvbo.run.analysis.execute import run_analysis
    from tvbo.specify.datamodel import Analysis, dialect

    curated = dialect.curated_entry

    def seeds_by_default(cls_name, name):
        entry = curated(cls_name, name)
        if name != "SharedGridMedian":
            return entry
        return {**entry, "arguments": {**entry["arguments"], "across": {**entry["arguments"]["across"], "value": _SEED}}}

    handed = []
    monkeypatch.setattr(dialect, "curated_entry", seeds_by_default)
    monkeypatch.setattr(
        "tvbo.run.analysis.statistics.grids.shared_grid_median", lambda **kw: handed.append(kw["values"]) or {"median": 0.0}
    )
    _gather(tmp_path, (0, 4, True), (3, 2, False))
    arguments = {k: v for k, v in _MEDIAN_ARGUMENTS.items() if k != "across"}
    over = {"over": {"space": {"iri": {"parameter": "iri", "explored_values": ["tvbo:functions/SharedGridMedian"]}}}}
    for invocation in ({"iri": "tvbo:functions/SharedGridMedian"}, {"explorations": over}):
        run_analysis(Analysis(name="median", arguments=arguments, **invocation), tmp_path / "out")
    alone, swept = handed
    assert _unmarked(alone) and _unmarked(swept)
    xr.testing.assert_identical(alone, swept)
    np.testing.assert_array_equal(np.isnan(alone.values), [[False] * 4, [False, False, True, True]])


def _registered(name: str, transform):
    """*transform* registered under *name* for the duration of a test, which is handed the name."""
    from tvbo.report.figures.registry import register_transform
    from tvbo.specify.sources.array_transforms import TRANSFORMS

    register_transform(name)(transform)
    yield name
    TRANSFORMS.pop(name, None)


@pytest.fixture
def _doubled():
    yield from _registered("_test_doubled", lambda da: 2 * da)


def test_each_entry_of_a_stack_reaches_a_function_that_skips_padding_with_nan(tmp_path):
    """Each entry of a stack of two reads of the ragged history reaches the function that skips the padding along the seeds with NaN where the shorter seed wrote nothing, as a plain read does."""
    _gather(tmp_path, (0, 4, True), (3, 2, False))
    entries = [{"labels": {"read": label}, "used": _HISTORY} for label in ("first", "second")]
    (stacked,) = _seen(tmp_path, arguments={"values": {"stack": {"dims": ["read"], "entries": entries}}})
    assert stacked.dims == ("read", _SEED, "iteration") and _unmarked(stacked)
    np.testing.assert_array_equal(stacked.values, [[[0, 1, 2, 3], [3, 4, np.nan, np.nan]]] * 2)


def test_a_read_through_a_transform_reaches_a_function_that_skips_padding_with_nan(tmp_path, _doubled):
    """The transform reads the ragged history with NaN where the shorter seed wrote nothing, and the function that skips the padding along the seeds takes what it derives."""
    _gather(tmp_path, (0, 4, True), (3, 2, False))
    (transformed,) = _seen(tmp_path, arguments={"values": {"used": {**_HISTORY, "transform": _doubled}}})
    np.testing.assert_array_equal(transformed.values, [[0, 2, 4, 6], [6, 8, np.nan, np.nan]])


@pytest.mark.parametrize(
    ("arguments", "slots", "sel", "said"),
    [
        ({}, {"skips_padding_along": ["values"]}, None, r"names the argument 'values', whose `value` writes no axis name, so"),
        (
            {},
            {"skips_padding_along": ["execution.random_sed"]},
            None,
            r"different extents.*\(`skips_padding_along`\), 'execution.random_sed' is neither an axis nor a coordinate of",
        ),
        (
            {},
            {"skips_padding_along": ["execution.random_sed"]},
            {"iteration": [0, 1]},
            r"names 'execution.random_sed', neither an axis or coordinate an argument carries",
        ),
        (
            {"across": {"value": _SEED}},
            {
                "skips_padding_along": ["across"],
                "explorations": {
                    "x": {"space": {"a": {"parameter": "arguments.across", "explored_values": [_SEED, "iteration"]}}}
                },
            },
            None,
            r"names the argument 'across', whose `value` writes no axis name every cell shares, since it is swept",
        ),
    ],
    ids=["read", "misspelt", "misspelt-within-shared-extent", "swept"],
)
def test_an_entry_of_skips_padding_along_that_names_no_axis_is_refused(tmp_path, arguments, slots, sel, said):
    """An entry naming an argument read through `used:`, a misspelt axis and a swept argument would each match no axis, so the declaration would say nothing. The first and the last are refused before the read; the misspelt axis by the read that reaches the padding along the axis it was meant to name, and once the arguments are read where the read keeps to the labels every seed holds."""
    _gather(tmp_path, (0, 4, True), (3, 2, False))
    with pytest.raises(ValueError, match=said):
        _seen(tmp_path, arguments={"values": {"used": {**_HISTORY, "sel": sel}}, **arguments}, **slots)


def test_a_reference_to_a_cell_no_run_wrote_is_refused_rather_than_matched_to_the_nearest(tmp_path):
    from tvbo.specify.datamodel import DataRef
    from tvbo.specify.sources.dataref import resolve_dataref

    _gather(tmp_path, (0, 4, True), (3, 2, False))
    with pytest.raises(KeyError, match=r"no cell at execution.random_seed = 2.*hold \[0, 3\]"):
        resolve_dataref(DataRef(experiment=2, output="estimate__w", sel={_SEED: 2}), results_root=tmp_path / "out")


def test_a_variable_on_different_axes_in_different_cells_is_not_gathered(tmp_path):
    parts = []
    for seed, dim in ((0, "step"), (3, "iteration")):
        path = tmp_path / str(seed) / "r.h5"
        path.parent.mkdir(parents=True)
        xr.Dataset({"loss": (dim, np.ones(2))}, coords={_SEED: seed}).to_netcdf(path, engine="h5netcdf")
        parts.append(str(path))
    declared, whole_run = gathered_axes(_rww(0, 3))
    with pytest.raises(ValueError, match=r"store 'loss' on the axes \('step',\) and \('iteration',\)"):
        reassemble_experiment_results(parts, str(tmp_path / "out"), axes=lambda: declared, whole_run=whole_run)


def _gathered_fits(tmp_path, *cells):
    """The gather of one whole-run cell per dataset of *cells*, at seeds 0 and 3."""
    parts = []
    for seed, cell in zip((0, 3), cells, strict=True):
        path = tmp_path / str(seed) / "r.h5"
        path.parent.mkdir(parents=True)
        cell.assign_coords({_SEED: seed}).to_netcdf(path, engine="h5netcdf")
        parts.append(str(path))
    declared, whole_run = gathered_axes(_rww(0, 3))
    out = reassemble_experiment_results(parts, str(tmp_path / "out"), axes=lambda: declared, whole_run=whole_run)
    with xr.open_dataset(out[0] if isinstance(out, (list, tuple)) else out, engine="h5netcdf") as grid:
        return grid.load()


def test_a_parameter_one_cell_fits_as_one_value_and_another_per_node_is_gathered_on_the_nodes(tmp_path):
    fitted, history = "optimization__fit__fitted__dynamics__w", "optimization__fit__history__dynamics.w"
    selected, start = "optimization__fit__selected__dynamics__w", "optimization__fit__start__dynamics__w"
    nodes = {"node": ["a", "b", "c"]}
    shared = xr.Dataset({fitted: ((), 0.5), history: ("step", [0.4, 0.5]), "rate": ("node", np.ones(3))}, coords=nodes)
    shared = shared.assign({selected: ((), 0.6), start: ("start", [0.1, 0.2])})
    own = xr.Dataset(
        {fitted: ("node", [1.0, 2.0, 3.0]), history: (("step", "node"), np.arange(6.0).reshape(2, 3))}, coords=nodes
    )
    own = own.assign({selected: ("node", [4.0, 5.0, 6.0]), start: (("start", "node"), np.ones((2, 3)))})
    grid = _gathered_fits(tmp_path, shared, own)
    assert grid[fitted].dims == (_SEED, "node")
    np.testing.assert_array_equal(grid[fitted], [[0.5, 0.5, 0.5], [1.0, 2.0, 3.0]])
    np.testing.assert_array_equal(grid[history].sel({_SEED: 0}), [[0.4] * 3, [0.5] * 3])
    np.testing.assert_array_equal(grid[history].sel({_SEED: 3}), own[history])
    np.testing.assert_array_equal(grid[selected], [[0.6] * 3, [4.0, 5.0, 6.0]])
    np.testing.assert_array_equal(grid[start].sel({_SEED: 0}), [[0.1] * 3, [0.2] * 3])


def test_a_parameter_fitted_as_one_value_lies_on_the_nodes_its_own_cell_holds(tmp_path):
    fitted = "optimization__fit__fitted__dynamics__w"
    shared = xr.Dataset({fitted: ((), 0.5), "rate": ("node", np.ones(2))}, coords={"node": ["a", "b"]})
    own = xr.Dataset({fitted: ("node", [1.0, 2.0, 3.0])}, coords={"node": ["a", "b", "c"]})
    np.testing.assert_array_equal(_gathered_fits(tmp_path, shared, own)[fitted], [[0.5, 0.5, np.nan], [1.0, 2.0, 3.0]])


@pytest.mark.parametrize(
    "name, axis",
    [("optimization__fit__fitted__dynamics__w", "start"), ("observation__rate", "node")],
    ids=["starts", "observation"],
)
def test_only_a_free_parameter_is_laid_on_the_nodes(name, axis, tmp_path):
    with pytest.raises(ValueError, match=f"store '{name}' on the axes"):
        _gathered_fits(tmp_path, xr.Dataset({name: ((), 0.5)}), xr.Dataset({name: (axis, [1.0, 2.0])}))


def test_cells_that_label_an_axis_and_cells_that_hold_it_by_position_are_not_gathered(tmp_path):
    labelled = _cell_container(tmp_path / "0" / "r.h5", 2, stopped=False, seed=0)
    bare = tmp_path / "3" / "r.h5"
    bare.parent.mkdir()
    xr.Dataset({"optimization__fit__wall_time": ("step", np.ones(3))}, coords={_SEED: 3}).to_netcdf(bare, engine="h5netcdf")
    declared, whole_run = gathered_axes(_rww(0, 3))
    with pytest.raises(ValueError, match=r"labels 'step' and cell .* holds it by position"):
        reassemble_experiment_results(
            [str(labelled), str(bare)], str(tmp_path / "out"), axes=lambda: declared, whole_run=whole_run
        )


def test_cells_pinned_on_other_axes_than_the_whole_run_ones_are_not_gathered(tmp_path):
    exp = _rww(0, 3)
    exp.explorations["grid"] = Exploration(name="grid", space={_W: {"parameter": _W, "explored_values": [0.3, 0.5]}})
    declared, whole_run = gathered_axes(exp)
    parts = []
    for i, w in enumerate((0.3, 0.5)):
        path = tmp_path / str(i) / "r.h5"
        path.parent.mkdir(parents=True)
        xr.Dataset({"loss": ((), 1.0)}, coords={_W: w}).to_netcdf(path, engine="h5netcdf")
        parts.append(str(path))
    with pytest.raises(ValueError, match=r"pinned on \['ReducedWongWang.w'\].*whole run are \['execution.random_seed'\]"):
        reassemble_experiment_results(parts, str(tmp_path / "out"), axes=lambda: declared, whole_run=whole_run)


def _kit(tmp_path, exp, *args) -> str:
    spec = tmp_path / "exp.yaml"
    spec.write_text(exp.freeze_yaml(tmp_path), encoding="utf-8")
    result = runner.invoke(app, ["workflow", "snakemake", str(spec), *map(str, args)])
    assert result.exit_code == 0, result.output
    return result.output


def test_a_snakemake_kit_fans_whole_run_cells_and_gathers_them_on_the_cluster(tmp_path):
    said = _kit(tmp_path, _rww(3, 0), "-o", tmp_path / "kit")
    assert "each job renders its own run" in said
    smk = (tmp_path / "kit" / "Snakefile").read_text()
    assert "EXP_EXP_2_RANDOM_SEED = [3.0, 0.0]" in smk
    cell, gather = smk.split("rule exp_exp_2:", 1)[1].split("rule exp_exp_2_gather:", 1)
    assert f'f"{{OUT_DIR}}/2/random_seed={{{{random_seed}}}}/{_STEM}.h5"' in cell
    assert "--pin=execution.random_seed={wildcards.random_seed}" in cell and "scripts/" not in cell
    assert "localrule" not in gather and "2048 + 12 * int(input.size_mb)" in gather
    assert f"--stem {_STEM} --spec spec/2/experiment.yaml" in gather
    assert smk.count("_gather:") == 1


def test_a_kit_renders_no_script_for_whole_run_cells_on_a_noise_seed_axis(tmp_path):
    """A noise seed is an axis kind a backend may vectorise, unlike a parameter; its whole-run cells still render each its own run, so no script of the unpinned experiment is attempted. The noise is declared on the integration, whose seed the axis sets."""
    exp = _rww(0, 3)
    exp.integration.noise = Noise()
    exp.explorations["seeds"].space = {
        "integration.noise.seed": {"parameter": "integration.noise.seed", "explored_values": [0, 3]}
    }
    said = " ".join(_kit(tmp_path, exp, "-o", tmp_path / "kit").split())
    assert "each job renders its own run" in said and "did not render" not in said
    assert not (tmp_path / "kit" / "scripts").exists()


def test_a_kit_printed_to_stdout_gathers_with_the_spec_its_cells_run(tmp_path):
    smk = _kit(tmp_path, _rww(0, 3), "--stdout")
    gather = smk[smk.index("rule exp_exp_2_gather:") :]
    assert f"--spec {tmp_path / 'exp.yaml'}" in gather and "--experiment=2" in gather


def test_finalize_gathers_the_cells_a_kit_wrote_and_refuses_a_missing_one(tmp_path):
    spec = tmp_path / "experiment.yaml"
    spec.write_text(_rww(0, 3).freeze_yaml(tmp_path), encoding="utf-8")
    cells = tmp_path / "derivatives"
    _cell_container(cells / "random_seed=0" / f"{_STEM}.h5", 4, stopped=True, seed=0)
    out = ["workflow", "finalize", str(cells), "-o", str(tmp_path / "out"), "--spec", str(spec), "--stem", _STEM]
    missing = runner.invoke(app, out)
    assert missing.exit_code != 0 and "1 of 2 cells are missing, the first at {'execution.random_seed': 3}" in " ".join(
        missing.output.split()
    )
    _cell_container(cells / "random_seed=3" / f"{_STEM}.h5", 2, stopped=False, seed=3)
    assert runner.invoke(app, out).exit_code == 0
    with xr.open_dataset(tmp_path / "out" / f"{_STEM}.h5", engine="h5netcdf") as ds:
        np.testing.assert_allclose(ds["estimate__w"].sel(node="a").values, [0.0, 3.0])
        assert np.isnan(ds["optimization__fit__wall_time"].sel({_SEED: 3}).values[2:]).all()
        assert ds[_SEED].attrs["each_cell"] == "run"
    assert (tmp_path / "out" / f"{_STEM}.yaml").is_file() and (tmp_path / "out" / "dataset_description.json").is_file()


def test_finalize_refuses_cells_of_an_exploration_declaring_what_a_whole_run_has_no_place_for(tmp_path):
    spec = tmp_path / "experiment.yaml"
    spec.write_text(_rww(0, 3, record=["fc"]).freeze_yaml(tmp_path), encoding="utf-8")
    for seed in (0, 3):
        _cell_container(tmp_path / "cells" / str(seed) / f"{_STEM}.h5", 2, stopped=False, seed=seed)
    result = runner.invoke(
        app,
        ["workflow", "finalize", str(tmp_path / "cells"), "-o", str(tmp_path / "out"), "--spec", str(spec), "--stem", _STEM],
    )
    assert result.exit_code != 0 and "runs each cell as a whole run" in " ".join(result.output.split())
    assert not (tmp_path / "out" / f"{_STEM}.h5").exists()


@pytest.mark.backend_tvboptim
def test_tvbo_run_runs_each_cell_as_the_pinned_run_and_gathers_them(tmp_path):
    pytest.importorskip("tvboptim")

    def _fit(*seeds):
        exp = _rww(*seeds)
        exp.optimizations["fc_fitting"].stages[0].wall_time_budget = 1e-9
        exp.execution.timing = Timing(repeats=1, warmup=0)
        return exp

    options = RunOptions(backend="tvboptim", compress=False)
    run_experiment(_fit(0, 1), "x.yaml", tmp_path / "cells", options=options)
    member = _fit()
    member.execution.random_seed = 1
    run_experiment(member, "x.yaml", tmp_path / "member", options=options)
    (gathered,) = (tmp_path / "cells").glob("*_result.h5")
    (single,) = (tmp_path / "member").glob("*_result.h5")
    assert (tmp_path / "cells" / gathered.name.replace(".h5", ".yaml")).is_file()
    assert (tmp_path / "cells" / "dataset_description.json").is_file()
    with xr.open_dataset(gathered, engine="h5netcdf") as ds, xr.open_dataset(single, engine="h5netcdf") as one:
        assert ds.attrs["gathered_parts"] == 2 and ds[_SEED].values.tolist() == [0, 1]
        assert ds["optimization__fc_fitting__stopped_at"].dims == (_SEED,)
        np.testing.assert_array_equal(ds["optimization__fc_fitting__stopped_at"].values, [0.0, 0.0])
        assert ds["optimization__fc_fitting__wall_time"].dims == (_SEED, "step")
        assert ds["timing__wall_time"].dims == (_SEED, "evaluation")
        np.testing.assert_array_equal(
            ds["optimization__fc_fitting__loss_trajectory"].sel({_SEED: 1}).values,
            one["optimization__fc_fitting__loss_trajectory"].values,
        )
        assert not np.allclose(
            ds["optimization__fc_fitting__loss_trajectory"].sel({_SEED: 0}).values,
            ds["optimization__fc_fitting__loss_trajectory"].sel({_SEED: 1}).values,
        )


def _figure_on_cells(tmp_path, *, sel=None, transform=None, ref_transform=None):
    """A one-panel figure drawing the loss of two whole-run seeds that stopped after 3 and 2 steps, gathered into the experiment's container under the study layout of *tmp_path*, its layer's *transform* and its reference's *ref_transform* as named."""
    import tvbo.specify.datamodel.pydantic as P
    from tvbo.specify.sources.study_layout import study_path

    results = study_path("results", root=tmp_path)
    parts = []
    for seed, loss in ((0, [1.0, 0.5, 0.2]), (1, [1.0, 0.7])):
        part = tmp_path / "cells" / str(seed) / "exp-7_result.h5"
        part.parent.mkdir(parents=True)
        xr.Dataset({"loss": ("step", loss)}, coords={"step": np.arange(len(loss)), _SEED: seed}).to_netcdf(
            part, engine="h5netcdf"
        )
        parts.append(str(part))
    reassemble_experiment_results(
        parts, str(results), stem="exp-7_result", compress=False, axes=lambda: {_SEED: (0, 1)}, whole_run=frozenset({_SEED})
    )
    used = P.DataRef(
        iri="tvbo:exp/S/exp-7",
        output="loss",
        sel={k: P.Argument(name=k, value=v) for k, v in (sel or {}).items()} or None,
        transform=ref_transform,
    )
    layer = P.Layer(used=used, encoding=P.Encoding(x="step", y="loss"), transform=transform)
    return P.Figure(name="f", layout="a", panels={"a": P.Panel(panel_key="a", kind="cartesian", layers=[layer])})


@pytest.fixture
def _seed_mean():
    yield from _registered("_test_mean_over_seeds", lambda da: da.mean(_SEED))


def _drawn(tmp_path, figure):
    """The y values the emitted script of *figure* draws on its one panel."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from tvbo.report.figures.script import render_code

    namespace: dict = {}
    exec(compile(render_code(figure, base_dir=tmp_path), "<emitted>", "exec"), namespace)
    fig, ax = plt.subplots()
    try:
        namespace["_panel_a"](fig, ax)
        return [np.asarray(line.get_ydata()).tolist() for line in ax.lines], namespace
    finally:
        plt.close(fig)


@pytest.mark.parametrize(
    "sel, transform",
    [(None, None), (None, "mean"), ({"step": 2}, "mean"), ({"step": 1}, "mean")],
    ids=["whole", "transform", "transform-then-padding", "transform-then-shared-extent"],
)
def test_a_figure_layer_that_would_draw_padding_is_refused(sel, transform, tmp_path, _seed_mean):
    """A layer's transform reads the array whole, before the layer's selection, so it is refused wherever the array reaches padding, even where the selection made after it keeps to the extent every cell holds."""
    from tvbo.report.figures.containers import container_path, load_layer

    figure = _figure_on_cells(tmp_path, sel=sel, transform=_seed_mean if transform else None)
    with pytest.raises(ValueError, match=r"'step'"):
        _drawn(tmp_path, figure)
    layer = {
        "container": container_path("tvbo:exp/S/exp-7", tmp_path),
        "output": "loss",
        "sel": sel,
        "transform": _seed_mean if transform else None,
    }
    with pytest.raises(ValueError, match=r"'step'"):
        load_layer(layer)


def test_a_figure_layer_within_the_extent_every_cell_holds_is_drawn(tmp_path, _seed_mean):
    """A reference's transform reads what its selection selected, so one within the extent every cell holds is drawn."""
    from tvbo.report.figures.containers import container_path, load_layer

    figure = _figure_on_cells(tmp_path, sel={"step": 1}, ref_transform=_seed_mean)
    drawn, namespace = _drawn(tmp_path, figure)
    assert drawn == [[pytest.approx(0.6)]] or np.allclose(np.ravel(drawn), [0.6])
    layer = {
        "container": container_path("tvbo:exp/S/exp-7", tmp_path),
        "output": "loss",
        "sel": {"step": 1},
        "ref_transform": _seed_mean,
    }
    assert float(load_layer(layer)) == pytest.approx(0.6)
    assert namespace["_frame_positions"]([[layer["container"], "loss"]], "step", None) == [0, 1]


def test_a_pin_on_a_coupling_s_parameter_beside_an_axis_reading_the_model_s_parameter_of_its_name_sets_each(
    tmp_path, monkeypatch
):
    """`FastLinearCoupling.w` is the coupling's own `w`, so the model's `w` still reads 0.42 from its reference."""
    exp = _referencing(tmp_path, ((), 0.42))
    exp.network.coupling["FastLinearCoupling"].parameters["w"] = Parameter(name="w", value=1.0)
    ran = []

    def _cell(run, backend, out_dir, options, prov_ctx, **_):
        coupling = run.network.coupling["FastLinearCoupling"].parameters["w"].value
        ran.append((run.execution.random_seed, run.dynamics.parameters["w"].value, coupling))
        _cell_container(Path(out_dir) / f"{run.get_result_stem()}.h5", 2, False, run.execution.random_seed, pins={_W: 0.42})

    monkeypatch.setattr("tvbo.run.study.experiment._exec_one", _cell)
    pinned = RunOptions(pins=[("FastLinearCoupling.w", coerce_value("5"))])
    run_experiment(exp, "x.yaml", tmp_path, options=pinned)
    assert ran == [(0, 0.42, 5), (3, 0.42, 5)]
    with xr.open_dataset(tmp_path / f"{_STEM}.h5", engine="h5netcdf") as ds:
        assert ds[_SEED].values.tolist() == [0, 3] and float(ds[_W]) == 0.42


@pytest.mark.parametrize(
    "write",
    [
        lambda run: apply_axis_pins(run, [("Linear.a", 0.5)]),
        lambda run: apply_overrides(run, [("network.coupling.Linear.parameters.a.value", 0.5)]),
    ],
    ids=["pin", "set"],
)
def test_a_parameter_of_a_coupling_that_only_names_its_function_is_set_on_the_coupling(write):
    """`Linear` declares no parameters of its own, and the model has an `a` too, which keeps its value."""
    run = SimulationExperiment(
        id=9,
        dynamics={"iri": "tvbo:models/Generic2dOscillator"},
        network={"number_of_nodes": 2, "coupling": {"Linear": {}}},
    )
    model_a = run.dynamics.parameters["a"].value
    write(run)
    coupling = run.elaborate().network.coupling["Linear"]
    assert {name: parameter.value for name, parameter in coupling.parameters.items()} == {"a": 0.5, "b": 0.0}
    assert run.dynamics.parameters["a"].value == model_a != 0.5
