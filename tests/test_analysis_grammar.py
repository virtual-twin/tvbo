"""The analysis grammar a study needs to drop its own code: stacked references (``Argument.stack``), label joins (``Argument.join``), multi-output procedures (``Analysis.procedure``), per-entry calls of a callable (``apply_on_dimension`` on ``inprocess``) and sweeps over arguments and over curated functions (``Analysis.explorations``).

The fixtures take the shapes of the Pille2026 replication: repeated fits of one reading stacked beside another, benchmark cells keyed by model and backend with unequal evaluation counts, published values beside a run, the panels of a multimodal fit, a density on bin midpoints joined to a published one, and the searches over a resolution, a window and the definition of an FCD loss.
"""

import functools
import sys
import types

import numpy as np
import pytest
import xarray as xr
import yaml

from tvbo.run.analysis.arguments import _joined
from tvbo.run.analysis.container import container_path
from tvbo.run.analysis.declared import named_like_a_call
from tvbo.run.analysis.execute import run_analysis
from tvbo.run.analysis.order import dependencies
from tvbo.run.analysis.renderers import render
from tvbo.run.analysis.sweeps import evaluate, evaluated_sweep, swept_axes
from tvbo.specify.datamodel import Analysis, AnalysisArgument, Argument
from tvbo.specify.elaboration.analyses import analysis_refs
from tvbo.specify.sources.arguments import argument_value
from tvbo.specify.sources.result_records import sidecar_path

NODES = ["L.A", "L.B", "R.A", "R.B"]


@pytest.fixture
def calls(monkeypatch):
    """A throwaway module of analysis callables, importable by bare name."""
    mod = types.ModuleType("_test_grammar_calls")

    def ks(y=None, published=None):
        a, b = np.sort(np.ravel(y)), np.sort(np.ravel(published))
        grid = np.concatenate([a, b])
        return {
            "score": float(
                np.abs(np.searchsorted(a, grid, side="right") / a.size - np.searchsorted(b, grid, side="right") / b.size).max()
            ),
            "n": int(a.size),
        }

    def square(x=None):
        return x**2

    def off_grid(x=None, r=None):
        return float(np.abs(x - np.floor(x / r + 0.5) * r).max())

    def scaled(x=None, gain=None, offset=0.0):
        return {"y": x * gain + offset}

    def ones(window=None):
        return np.ones(int(window))

    class Running:
        def __init__(self):
            self.seen = 0.0

        def __call__(self, x=None):
            self.seen += float(np.sum(x))
            return {"total": self.seen}

    class Doubler:
        def __call__(self, x=None):
            return x * 2

    class Spread:
        def __call__(self, values, dim, statistic, ddof=None):
            from tvbo.run.analysis.statistics.reductions import spread_band

            return spread_band(values, dim, statistic, ddof)

    class StaticSpread:
        @staticmethod
        def __call__(values, dim, statistic, ddof=None):
            from tvbo.run.analysis.statistics.reductions import spread_band

            return spread_band(values, dim, statistic, ddof)

    class ClassSpread:
        @classmethod
        def __call__(cls, values, dim, statistic, ddof=None):
            from tvbo.run.analysis.statistics.reductions import spread_band

            return spread_band(values, dim, statistic, ddof)

    def total(values):
        return float(np.sum(values))

    @functools.wraps(total)
    def scaled_total(*args, scale=1.0, **kwargs):
        return scale * total(*args, **kwargs)

    def by_position(values, /, dim):
        return float(np.sum(values))

    def starred(*values):
        return float(np.sum(values))

    def summed(values, *extra, dim, ddof=None):
        return float(np.sum(values))

    mod.ks, mod.square, mod.off_grid, mod.scaled, mod.ones, mod.Running, mod.Doubler = (
        ks,
        square,
        off_grid,
        scaled,
        ones,
        Running,
        Doubler,
    )
    mod.Spread, mod.StaticSpread, mod.ClassSpread = Spread, StaticSpread, ClassSpread
    mod.scaled_total, mod.by_position, mod.starred, mod.summed = scaled_total, by_position, starred, summed
    monkeypatch.setitem(sys.modules, "_test_grammar_calls", mod)
    return mod


def _call(name, fn, arguments=None, **kw):
    return Analysis(name=name, callable={"name": fn, "module": "_test_grammar_calls"}, arguments=arguments or {}, **kw)


def _explored(**axes):
    """An ``explorations`` block of one sweep, each keyword an axis: an argument's name for ``arguments.<name>``, or ``iri``."""
    space = {}
    for key, values in axes.items():
        parameter = key if key == "iri" else f"arguments.{key}"
        space[parameter] = {"parameter": parameter, "explored_values": list(values)}
    return {"sweep": {"space": space}}


def _evaluated(analysis, kwargs, labelled=False):
    """*analysis* evaluated on *kwargs* as a run evaluates it, every cell of its sweep where it declares one; *labelled*, as its container holds it, with the coordinates it declares."""
    axes = swept_axes(analysis)
    if axes:
        return evaluated_sweep(analysis, axes, lambda _: (kwargs, {}))
    return evaluate(analysis, kwargs, {}) if labelled else render(analysis, kwargs)


def _seed_analysis(root, name, array):
    path = container_path(name, root)
    path.parent.mkdir(parents=True, exist_ok=True)
    xr.Dataset({f"observation__{name}": array}).to_netcdf(path, engine="h5netcdf")


def _seed_run(root, exp, **outputs):
    root.mkdir(parents=True, exist_ok=True)
    xr.Dataset(outputs).to_netcdf(root / f"exp-{exp}_model-Test_result.h5", engine="h5netcdf")


def _stored(name, root):
    with xr.open_dataset(container_path(name, root), engine="h5netcdf") as ds:
        return ds.load()


def _matrix(rng):
    return xr.DataArray(rng.standard_normal((4, 4)), dims=["node_i", "node_j"], coords={"node_i": NODES, "node_j": NODES})


def _stack(dims, items):
    return {"stack": {"dims": dims, "entries": [{"labels": labels, "used": used} for labels, used in items]}}


def _read(declared, results_root):
    """One declared analysis argument, built as a recipe builds it and read as an analysis reads it."""
    return argument_value(AnalysisArgument(name="arg", **declared), "arg", results_root=results_root, reconcile=False)


# ------------------------------------------------------------------ C2 stacked references


@pytest.fixture
def fits(tmp_path):
    """The fitted matrix of two readings repeated twice each (Exps 40, 41 and 4010, 4011), as twins of Fig. 4f declare them."""
    rng = np.random.default_rng(0)
    runs = {exp: _matrix(rng) for exp in (40, 41, 4010, 4011)}
    for exp, matrix in runs.items():
        _seed_run(tmp_path, exp, wLRE=matrix, final_loss=xr.DataArray(float(exp)))
    return runs


FIT_ITEMS = [
    ({"reading": "notebook", "repetition": 0}, {"experiment": 40, "output": "wLRE"}),
    ({"reading": "notebook", "repetition": 1}, {"experiment": 41, "output": "wLRE"}),
    ({"reading": "manuscript", "repetition": 0}, {"experiment": 4010, "output": "wLRE"}),
    ({"reading": "manuscript", "repetition": 1}, {"experiment": 4011, "output": "wLRE"}),
]


def test_a_stack_reads_every_item_onto_its_labels_whatever_order_they_are_listed_in(tmp_path, fits):
    """Each stacked dimension takes its labels sorted, so reversing the items gives the same array, and every entry is the run its labels name."""
    stacked = _read(_stack(["reading", "repetition"], FIT_ITEMS), tmp_path)
    reversed_ = _read(_stack(["reading", "repetition"], FIT_ITEMS[::-1]), tmp_path)

    assert stacked.dims == ("reading", "repetition", "node_i", "node_j")
    assert stacked["reading"].values.tolist() == ["manuscript", "notebook"]
    assert stacked["node_i"].values.tolist() == NODES
    xr.testing.assert_identical(stacked, reversed_)
    np.testing.assert_array_equal(stacked.sel(reading="manuscript", repetition=1).values, fits[4011].values)


def test_every_stacked_item_is_a_dependency_of_the_analysis(calls):
    """The planner runs each item's source first, a stack's as a ``used``'s."""
    analysis = _call(
        "twins",
        "ks",
        {"y": _stack(["reading", "repetition"], FIT_ITEMS), "published": {"used": {"analysis": "sheet_4f", "output": "w"}}},
    )
    deps = dependencies(analysis)
    assert {"40", "41", "4010", "4011"} <= deps["experiments"] and deps["analyses"] == {"sheet_4f"}
    assert [r.experiment for r in analysis_refs(analysis)][:4] == [40, 41, 4010, 4011]


def test_benchmark_cells_with_unequal_evaluations_and_a_missing_cell_are_padded_with_nan(tmp_path):
    """Cells keyed by model and backend: a backend timed fewer evaluations is padded along the unlabelled `evaluation` axis, and a model run on one backend only is NaN on the other."""
    _seed_run(tmp_path, 60100, timing__wall_time=xr.DataArray([1.0, 1.1], dims=["evaluation"]))
    _seed_run(tmp_path, 60101, timing__wall_time=xr.DataArray([4.0, 4.2, 4.4], dims=["evaluation"]))
    _seed_run(tmp_path, 60200, timing__wall_time=xr.DataArray([2.0, 2.2, 2.4], dims=["evaluation"]))
    cells = _stack(
        ["model", "backend"],
        [
            ({"model": "Kuramoto", "backend": "tvboptim"}, {"experiment": 60100, "output": "timing__wall_time"}),
            ({"model": "Kuramoto", "backend": "tvb"}, {"experiment": 60101, "output": "timing__wall_time"}),
            ({"model": "GenericLinear", "backend": "tvboptim"}, {"experiment": 60200, "output": "timing__wall_time"}),
        ],
    )
    stacked = _read(cells, tmp_path)

    assert stacked.dims == ("model", "backend", "evaluation") and stacked.shape == (2, 2, 3) and stacked.dtype == float
    np.testing.assert_array_equal(stacked.sel(model="Kuramoto", backend="tvboptim").values, [1.0, 1.1, np.nan])
    assert np.isnan(stacked.sel(model="GenericLinear", backend="tvb").values).all()


def test_published_values_stack_beside_a_run_aligned_by_label(tmp_path):
    """A heterogeneous stack along `side`: the published container and the run carry the nodes in different orders and are matched by label, a node only one side holds is NaN on the other."""
    _seed_analysis(
        tmp_path, "published_5b", xr.DataArray([3.0, 2.0, 1.0], dims=["node"], coords={"node": ["R.A", "L.B", "L.A"]})
    )
    _seed_run(tmp_path, 4, peak=xr.DataArray([1.5, 2.5, 3.5, 4.5], dims=["node"], coords={"node": NODES}))
    sides = _stack(
        ["side"],
        [
            ({"side": "published"}, {"analysis": "published_5b", "output": "published_5b"}),
            ({"side": "ours"}, {"experiment": 4, "output": "peak"}),
        ],
    )
    stacked = _read(sides, tmp_path)

    assert stacked["side"].values.tolist() == ["ours", "published"]
    assert stacked.sel(side="published", node="L.A").item() == 1.0 and stacked.sel(side="ours", node="L.A").item() == 1.5
    assert np.isnan(stacked.sel(side="published", node="R.B").item())


def test_a_stack_whose_entries_label_an_axis_in_part_is_refused(tmp_path):
    """The published container labels its nodes and the run does not, so the run's nodes could be matched neither by label nor by position: refused, naming the entry without them."""
    _seed_analysis(tmp_path, "published_5b", xr.DataArray([3.0, 2.0, 1.0, 0.0], dims=["node"], coords={"node": NODES}))
    _seed_run(tmp_path, 4, peak=xr.DataArray([1.5, 2.5, 3.5, 4.5], dims=["node"]))
    sides = _stack(
        ["side"],
        [
            ({"side": "published"}, {"analysis": "published_5b", "output": "published_5b"}),
            ({"side": "ours"}, {"experiment": 4, "output": "peak"}),
        ],
    )
    with pytest.raises(ValueError, match="'node' carries a coordinate on some entries and not on those at side=ours,"):
        _read(sides, tmp_path)


def test_finite_flags_with_a_missing_evaluation_are_stacked_as_floats(tmp_path):
    """A boolean record with a gap becomes 1.0, 0.0 and NaN rather than an object array no container can hold."""
    _seed_run(tmp_path, 1, timing__finite=xr.DataArray([True, False], dims=["evaluation"]))
    _seed_run(tmp_path, 2, timing__finite=xr.DataArray([True, True, True], dims=["evaluation"]))
    flags = _read(
        _stack(
            ["backend"],
            [
                ({"backend": "tvboptim"}, {"experiment": 1, "output": "timing__finite"}),
                ({"backend": "tvb"}, {"experiment": 2, "output": "timing__finite"}),
            ],
        ),
        tmp_path,
    )
    np.testing.assert_array_equal(flags.sel(backend="tvboptim").values, [1.0, 0.0, np.nan])
    assert (
        _read(_stack(["backend"], [({"backend": "tvb"}, {"experiment": 2, "output": "timing__finite"})]), tmp_path).dtype
        == bool
    )


@pytest.mark.parametrize(
    "items, message",
    [
        (FIT_ITEMS[:1] + FIT_ITEMS[:1], "repeat the labels"),
        ([({"reading": "notebook"}, {"experiment": 40, "output": "wLRE"})], "one label per stacked dimension"),
        (
            [({"reading": "a", "repetition": 0, "seed": 1}, {"experiment": 40, "output": "wLRE"})],
            "one label per stacked dimension",
        ),
        (
            [
                ({"reading": "a", "repetition": 0}, {"experiment": 40, "output": "wLRE"}),
                ({"reading": "b", "repetition": 0}, {"experiment": 40, "output": "final_loss"}),
            ],
            "carry different dimensions",
        ),
        (
            [
                ({"reading": "a", "repetition": 0}, {"experiment": 40, "output": "wLRE"}),
                ({"reading": 1, "repetition": 0}, {"experiment": 41, "output": "wLRE"}),
            ],
            "mix numbers and strings",
        ),
    ],
)
def test_a_stack_that_is_not_keyed_one_to_one_is_refused(tmp_path, fits, items, message):
    with pytest.raises(ValueError, match=message):
        _read(_stack(["reading", "repetition"], items), tmp_path)


def test_an_item_carrying_a_stacked_dimension_is_refused(tmp_path, fits):
    with pytest.raises(ValueError, match="carries the stacked dimension"):
        _read(_stack(["node_i"], [({"node_i": "x"}, {"experiment": 40, "output": "wLRE"})]), tmp_path)


def test_a_stack_beside_a_value_is_refused(tmp_path):
    with pytest.raises(ValueError, match="`stack` and `value` are mutually exclusive"):
        _read({"value": 1.0, **_stack(["side"], [({"side": "a"}, {"analysis": "x"})])}, tmp_path)


def test_a_twin_set_is_scored_per_reading_from_one_stacked_argument(tmp_path, fits, calls):
    """Fig. 4f's twin set: the stacked readings, each scored against the published matrix by one call per reading, stored on `reading`, the stack and the mapped axis in the sidecar."""
    _seed_analysis(tmp_path, "sheet_4f", _matrix(np.random.default_rng(9)))
    twins = _call(
        "twins_fig4f",
        "ks",
        {
            "y": _stack(["reading", "repetition"], FIT_ITEMS),
            "published": {"used": {"analysis": "sheet_4f", "output": "sheet_4f"}},
        },
        apply_on_dimension="reading",
    )
    path = run_analysis(twins, tmp_path)

    stored = _stored("twins_fig4f", tmp_path)
    published = _stored("sheet_4f", tmp_path)["observation__sheet_4f"]
    for reading, exps in (("notebook", (40, 41)), ("manuscript", (4010, 4011))):
        want = calls.ks(np.stack([fits[e].values for e in exps]), published.values)
        assert stored["observation__score"].sel(reading=reading).item() == pytest.approx(want["score"])
    assert stored["observation__n"].values.tolist() == [32, 32]
    record = yaml.safe_load(sidecar_path(path).read_text())
    assert record["arguments"]["y"]["stack"]["entries"][0] == {
        "labels": {"reading": "notebook", "repetition": 0},
        "used": {"experiment": 40, "output": "wLRE"},
    }


# ------------------------------------------------------------------ C3 per-entry calls, joins, procedures


def test_a_callable_mapped_inprocess_equals_the_equation_vmapped_by_tvboptim(calls):
    """One entry at a time on `inprocess` and one vmap on `tvboptim` give the same array on the same labelled axes."""
    x = xr.DataArray(np.arange(12.0).reshape(3, 4), dims=["seed", "node"], coords={"seed": [7, 8, 9], "node": NODES})
    by_entry = render(_call("sq", "square", apply_on_dimension="seed"), {"x": x})
    by_vmap = render(
        Analysis(
            name="sq",
            equation={"rhs": "x**2"},
            apply_on_dimension="seed",
            execution={"backend": "tvboptim", "precision": "float64"},
        ),
        {"x": x},
    )

    xr.testing.assert_allclose(by_entry["sq"], by_vmap)
    assert by_entry["sq"].dims == ("seed", "node") and by_entry["sq"]["seed"].values.tolist() == [7, 8, 9]


def test_a_mapped_callable_refuses_arguments_whose_labels_differ_along_the_axis(calls):
    a = xr.DataArray([1.0, 2.0], dims=["node"], coords={"node": ["L.A", "L.B"]})
    b = xr.DataArray([1.0, 2.0], dims=["node"], coords={"node": ["L.B", "L.A"]})
    with pytest.raises(ValueError, match="with `join` first"):
        render(_call("s", "scaled", apply_on_dimension="node"), {"x": a, "gain": b})


def test_a_join_lays_an_argument_out_on_the_other_arguments_labels(calls):
    """Without a tolerance labels are matched as written: the published density, listed in another order, is paired with ours by bin."""
    ours = xr.DataArray([0.1, 0.2, 0.3], dims=["r"], coords={"r": [-0.5, 0.0, 0.5]})
    published = xr.DataArray([3.0, 1.0, 2.0], dims=["r"], coords={"r": [0.5, -0.5, 0.0]})
    analysis = _call("diff", "scaled", {"x": {"value": 0.0}, "gain": {"value": 0.0, "join": {"dim": "r", "to": "x"}}})
    joined = _joined(analysis, {"x": ours, "gain": published})
    assert joined["gain"]["r"].values.tolist() == [-0.5, 0.0, 0.5] and joined["gain"].values.tolist() == [1.0, 2.0, 3.0]


def test_a_join_with_a_tolerance_matches_bin_midpoints_computed_two_ways(calls):
    """Fig. 9b's density: midpoints from the bundled edges against the published ones, equal to rounding, one to one within the tolerance and labelled as the reference."""
    edges = np.linspace(-1.0, 1.0, 6)
    ours = xr.DataArray(np.arange(5.0), dims=["r"], coords={"r": (edges[:-1] + edges[1:]) / 2})
    published = xr.DataArray(np.arange(5.0)[::-1], dims=["r"], coords={"r": np.round(ours["r"].values, 9)[::-1] + 1e-12})
    analysis = _call(
        "diff", "scaled", {"x": {"value": 0.0}, "gain": {"value": 0.0, "join": {"dim": "r", "to": "x", "tolerance": 1e-9}}}
    )
    joined = _joined(analysis, {"x": ours, "gain": published})
    np.testing.assert_array_equal(joined["gain"]["r"].values, ours["r"].values)
    np.testing.assert_array_equal(joined["gain"].values, np.arange(5.0))


@pytest.mark.parametrize(
    "theirs, join, message",
    [
        ([0.0, 1.0, 3.0], {"dim": "r", "to": "x"}, "carried by one of"),
        ([0.0, 1.0, 2.1], {"dim": "r", "to": "x", "tolerance": 1e-3}, "one to one within"),
        ([0.0, 1.0], {"dim": "r", "to": "x", "tolerance": 1e-3}, "one to one within"),
        ([0.0, 1.0, 2.0], {"dim": "r", "to": "nowhere"}, "names no other argument"),
        ([0.0, 1.0, 2.0], {"dim": "bin", "to": "x"}, "carries no 'bin' axis"),
    ],
)
def test_a_join_that_cannot_pair_every_label_is_refused(calls, theirs, join, message):
    ours = xr.DataArray([1.0, 2.0, 3.0], dims=["r"], coords={"r": [0.0, 1.0, 2.0]})
    other = xr.DataArray(np.ones(len(theirs)), dims=["r"], coords={"r": theirs})
    analysis = _call("diff", "scaled", {"x": {"value": 0.0}, "gain": {"value": 0.0, "join": join}})
    with pytest.raises(ValueError, match=message):
        _joined(analysis, {"x": ours, "gain": other})


@pytest.fixture
def fig5(tmp_path):
    """Exp 4's recorded spectrogram, BOLD and peak frequencies, the inputs of Fig. 5a to c."""
    rng = np.random.default_rng(5)
    _seed_run(
        tmp_path,
        4,
        spectrogram=xr.DataArray(
            rng.random((3, 5, 4)),
            dims=["frequency", "segment_time", "node"],
            coords={"frequency": [0.0, 0.78125, 1.5625], "node": NODES},
        ),
        bold=xr.DataArray(rng.random((6, 4)), dims=["time", "node"], coords={"node": NODES}),
        peak_frequency=xr.DataArray(rng.random(4), dims=["node"], coords={"node": NODES}),
        target_frequency=xr.DataArray(rng.random(4), dims=["node"], coords={"node": NODES}),
    )
    return tmp_path


def test_a_procedure_stores_one_named_output_per_equation(fig5):
    """Fig. 5's panels as one analysis: a step every later expression reads, outputs over the arguments and that step, each stored under its key with the labels its inputs carry."""
    panels = Analysis(
        name="panels_fig5",
        execution={"backend": "tvboptim", "precision": "float64"},
        arguments={
            "spectrogram": {"used": {"experiment": 4, "output": "spectrogram", "sel": {"node": "L.B"}}},
            "fitted": {"used": {"experiment": 4, "output": "peak_frequency"}},
            "target": {"used": {"experiment": 4, "output": "target_frequency"}},
        },
        procedure={
            "steps": {"error": {"equation": {"rhs": "fitted - target"}}},
            "output": {
                "highlighted_spectrogram": {"equation": {"rhs": "spectrogram"}},
                "rho_p": {"equation": {"rhs": "pearson(fitted, target)"}},
                "squared_error": {"equation": {"rhs": "error**2"}},
            },
        },
    )
    path = run_analysis(panels, fig5)

    stored = _stored("panels_fig5", fig5)
    assert set(stored.data_vars) == {
        "observation__highlighted_spectrogram",
        "observation__rho_p",
        "observation__squared_error",
    }
    run = xr.open_dataset(next(fig5.glob("exp-4_*.h5")), engine="h5netcdf").load()
    fitted, target = run["peak_frequency"], run["target_frequency"]
    xr.testing.assert_allclose(stored["observation__squared_error"], (fitted - target) ** 2)
    assert stored["observation__rho_p"].item() == pytest.approx(np.corrcoef(fitted, target)[0, 1])
    assert stored["observation__highlighted_spectrogram"].dims == ("frequency", "segment_time")
    record = yaml.safe_load(sidecar_path(path).read_text())
    assert record["procedure"] == {
        "steps": {"error": "fitted - target"},
        "output": {"highlighted_spectrogram": "spectrogram", "rho_p": "pearson(fitted, target)", "squared_error": "error**2"},
    }


@pytest.mark.parametrize(
    "extra, procedure, message",
    [
        ({"equation": {"rhs": "x"}}, {"output": {"y": {"equation": {"rhs": "x"}}}}, "beside `equation`"),
        ({"apply_on_dimension": "node"}, {"output": {"y": {"equation": {"rhs": "x"}}}}, "beside `apply_on_dimension`"),
        ({}, {"output": {"y": {"type": "normalize", "of": "x"}}}, "type `normalize`"),
        (
            {},
            {"steps": {"x": {"equation": {"rhs": "2*x"}}}, "output": {"y": {"equation": {"rhs": "x"}}}},
            "named like an argument",
        ),
    ],
)
def test_a_procedure_that_is_not_a_plain_sequence_of_equations_is_refused(extra, procedure, message):
    analysis = Analysis(name="p", execution={"backend": "tvboptim"}, procedure=procedure, **extra)
    with pytest.raises(ValueError, match=message):
        render(analysis, {"x": xr.DataArray([1.0, 2.0], dims=["node"])})


@pytest.mark.parametrize(
    "operands, procedure, message",
    [
        (
            ("each", "seed", "centre"),
            {
                "output": {
                    "max": {"equation": {"rhs": "max(each, seed)"}},
                    "all_negative": {"equation": {"rhs": "max(centre) < 0"}},
                }
            },
            "procedure output 'max': is named like the function `max`",
        ),
        (
            ("x",),
            {"steps": {"mean": {"equation": {"rhs": "2*x"}}}, "output": {"y": {"equation": {"rhs": "mean(mean)"}}}},
            "procedure steps 'mean': is named like the function `mean`",
        ),
        (
            ("x", "mean"),
            {"output": {"y": {"equation": {"rhs": "mean(x)"}}, "z": {"equation": {"rhs": "2 * mean"}}}},
            "argument 'mean': is named like the function `mean`",
        ),
    ],
    ids=["output", "step", "argument"],
)
def test_a_name_a_procedure_expression_calls_as_a_function_is_refused_as_an_argument_step_or_output(
    operands, procedure, message
):
    """`max(each, seed)` calls the function `max`, so an output, a step or an argument named `max` would be read where the call is meant; each is refused by name, as one named like an argument or an earlier step is."""
    analysis = Analysis(name="p", execution={"backend": "tvboptim"}, procedure=procedure)
    with pytest.raises(ValueError, match=message):
        render(analysis, {n: xr.DataArray([1.0, -2.0], dims=["node"]) for n in operands})


def test_an_argument_named_like_a_method_an_expression_calls_is_no_clash():
    """`x.mean(axis=0)` calls a method of `x`, not a function `mean`, so an argument `mean` beside it names nothing the procedure calls."""
    analysis = Analysis(name="p", procedure={"output": {"y": {"equation": {"rhs": "x.mean(axis=0) * mean"}}}})
    assert named_like_a_call(analysis, ["x", "mean"]) == []


def test_a_procedure_is_refused_by_the_inprocess_renderer():
    analysis = Analysis(name="p", procedure={"output": {"y": {"equation": {"rhs": "x"}}}})
    with pytest.raises(ValueError, match="only `procedure:`"):
        render(analysis, {"x": 1.0})


# ------------------------------------------------------------------ C5 sweeps over arguments


def test_a_sweep_evaluates_the_analysis_per_cell_on_one_dimension_per_axis(tmp_path, calls):
    """A grid over two arguments: each cell is the direct call, each axis a dimension labelled by its values, and the sidecar keeps the swept values."""
    _seed_analysis(tmp_path, "signal", xr.DataArray([1.0, -2.0, 3.0], dims=["time"]))
    sweep = _call(
        "gains",
        "scaled",
        {"x": {"used": {"analysis": "signal", "output": "signal"}}, "gain": {"value": 1.0}, "offset": {"value": 0.0}},
        explorations=_explored(gain=[1.0, 2.0, 3.0], offset=[0.0, 10.0]),
    )
    path = run_analysis(sweep, tmp_path)

    y = _stored("gains", tmp_path)["observation__y"]
    assert y.dims == ("gain", "offset", "time") and y["offset"].values.tolist() == [0.0, 10.0]
    np.testing.assert_array_equal(y.sel(gain=2.0, offset=10.0).values, [12.0, 6.0, 16.0])
    assert yaml.safe_load(sidecar_path(path).read_text())["explorations"] == {
        "arguments.gain": [1.0, 2.0, 3.0],
        "arguments.offset": [0.0, 10.0],
    }


def test_a_resolution_search_sweeps_an_equation_on_tvboptim_and_a_callable_inprocess_alike(calls):
    """Figs. 3 and 5's frequency resolution: the residual of the peak frequencies off each candidate grid, the same on both renderers."""
    x = xr.DataArray([0.25, 0.5, 1.125, 2.0], dims=["node"])
    explorations, arguments = _explored(r=[0.0125, 0.125, 0.2]), {"r": {"value": 0.0125}}
    on_jax = _evaluated(
        Analysis(
            name="res",
            equation={"rhs": "max(abs(x - floor(x / r + 1/2) * r))"},
            arguments=arguments,
            explorations=explorations,
            execution={"backend": "tvboptim", "precision": "float64"},
        ),
        {"x": x, "r": 0.0125},
    )
    on_host = _evaluated(_call("res", "off_grid", arguments, explorations=explorations), {"x": x, "r": 0.0125})

    xr.testing.assert_allclose(on_jax["observation__res"], on_host["observation__res"])
    np.testing.assert_allclose(on_host["observation__res"].values, [calls.off_grid(x.values, r) for r in (0.0125, 0.125, 0.2)])


def test_a_sweep_over_curated_functions_invokes_each_in_its_cell():
    """The FCD loss search: one cell per curated definition, each the function its `iri` names applied to the same two densities."""
    grid = np.linspace(-1, 1, 50)
    p = xr.DataArray(np.exp(-((grid - 0.3) ** 2) / 0.05), dims=["r"])
    q = xr.DataArray(np.exp(-((grid - 0.1) ** 2) / 0.08), dims=["r"])
    iris = ["tvbo:functions/CDFDistance", "tvbo:functions/KolmogorovSmirnovDistance"]
    search = Analysis(name="loss", explorations=_explored(iri=iris), execution={"backend": "tvboptim", "precision": "float64"})
    out = _evaluated(search, {"p": p, "q": q})["observation__loss"]

    gap = np.abs(np.cumsum(p) / p.sum() - np.cumsum(q) / q.sum()).values
    assert out.dims == ("iri",) and out["iri"].values.tolist() == iris
    np.testing.assert_allclose(out.values, [gap.mean(), gap.max()])


def test_an_iri_axis_on_an_analysis_with_its_own_invocation_is_refused(calls):
    analysis = _call("g", "scaled", explorations=_explored(iri=["tvbo:functions/CDFDistance"]))
    with pytest.raises(ValueError, match="sweeps 'iri' and declares `callable`"):
        swept_axes(analysis)


def test_an_analysis_without_the_new_slots_renders_as_before(tmp_path, calls):
    """No stack, join, procedure, sweep or mapping: the container is the direct call's, keyed as it always was."""
    _seed_analysis(tmp_path, "signal", xr.DataArray([1.0, 2.0], dims=["time"]))
    run_analysis(
        _call("plain", "scaled", {"x": {"used": {"analysis": "signal", "output": "signal"}}, "gain": {"value": 3.0}}), tmp_path
    )
    np.testing.assert_array_equal(_stored("plain", tmp_path)["observation__y"].values, [3.0, 6.0])


# ------------------------------------------------------------------ review round


@pytest.mark.parametrize(
    "form",
    [
        {"callable": {"name": "square", "module": "_test_grammar_calls"}},
        {"class_call": {"name": "Doubler", "module": "_test_grammar_calls"}},
    ],
)
def test_a_procedure_beside_another_invocation_is_refused_on_the_default_renderer(calls, form):
    """The clash is refused before dispatch, so the inprocess renderer cannot run the callable and drop the procedure."""
    analysis = Analysis(name="both", procedure={"output": {"z": {"equation": {"rhs": "x + 100"}}}}, **form)
    with pytest.raises(ValueError, match="declares `procedure:` beside"):
        render(analysis, {"x": xr.DataArray([1.0, 2.0], dims=["i"])})


def test_an_iri_axis_beside_a_procedure_is_refused(calls):
    analysis = Analysis(
        name="p",
        procedure={"output": {"z": {"equation": {"rhs": "p"}}}},
        explorations=_explored(iri=["tvbo:functions/CDFDistance"]),
        execution={"backend": "tvboptim"},
    )
    with pytest.raises(ValueError, match="declares `procedure`"):
        swept_axes(analysis)


def test_stack_and_join_are_refused_on_an_argument_outside_a_study_analysis():
    """A producer's, a pipeline step's or a builder's `Argument` has no reader for them, so the schema refuses them there rather than dropping them."""
    entry = {"labels": {"side": "a"}, "used": {"experiment": 1, "output": "w"}}
    with pytest.raises(ValueError, match="no key 'stack'"):
        Argument(name="y", stack={"dims": ["side"], "entries": [entry]})
    with pytest.raises(ValueError, match="no key 'join'"):
        Argument(name="y", value=1.0, join={"dim": "r", "to": "x"})
    assert Analysis(
        name="a", callable={"name": "ks", "module": "m"}, arguments={"y": {"stack": {"dims": ["side"], "entries": [entry]}}}
    ).arguments["y"].stack.dims == ["side"]


def test_a_class_call_mapped_over_an_axis_builds_one_instance_per_entry(calls):
    """Entries are independent calls: an instance that keeps state between calls must not carry it from one entry to the next."""
    x = xr.DataArray(np.ones((3, 2)), dims=["seed", "node"], coords={"seed": [0, 1, 2]})
    out = render(
        Analysis(name="r", class_call={"name": "Running", "module": "_test_grammar_calls"}, apply_on_dimension="seed"),
        {"x": x},
    )
    assert out["total"].values.tolist() == [2.0, 2.0, 2.0]


def test_a_sweep_whose_output_length_follows_the_swept_value_is_padded_with_nan(calls):
    analysis = _call("fcd", "ones", {"window": {"value": 3}}, explorations=_explored(window=[3, 5]))
    out = _evaluated(analysis, {"window": 3})["observation__fcd"]
    assert out.dims == ("window", "fcd_d0") and out.shape == (2, 5)
    np.testing.assert_array_equal(out.sel(window=3).values, [1.0, 1.0, 1.0, np.nan, np.nan])


# ------------------------------------------------------------------ unread arguments


DENSITIES = {
    "p": xr.DataArray(np.exp(-((np.linspace(-1, 1, 50) - 0.3) ** 2) / 0.05), dims=["r"]),
    "q": xr.DataArray(np.exp(-((np.linspace(-1, 1, 50) - 0.1) ** 2) / 0.08), dims=["r"]),
}


@pytest.mark.parametrize(
    "declared, swept",
    [
        ({"a": 1.0, "b": 2.0, "bb": 3.0}, None),
        ({"a": 1.0, "b": 2.0, "c": 1.0}, {"c": [1.0, 2.0]}),
    ],
)
def test_an_equation_argument_its_expression_never_reads_is_refused(declared, swept):
    """A misspelt argument name is refused, not passed to an expression that never reads it."""
    analysis = Analysis(
        name="e",
        equation={"rhs": "a + b"},
        arguments={key: {"value": value} for key, value in declared.items()},
        execution={"backend": "tvboptim"},
        explorations=_explored(**swept) if swept else {},
    )
    with pytest.raises(ValueError, match="reads no argument named"):
        _evaluated(analysis, declared)


@pytest.fixture
def grid_distance(monkeypatch):
    """A curated function that reads a grid spacing the other distances do not, as `tvbo:functions/Wasserstein1D` does."""
    from tvbo.specify.datamodel import dialect

    iri, expand = "tvbo:functions/TestGridDistance", dialect.expand_iri
    record = {
        "arguments": {"p": {}, "q": {}, "dx": {}},
        "equation": {"rhs": "sum(abs(cumsum(p) / sum(p) - cumsum(q) / sum(q))) * dx"},
    }
    monkeypatch.setattr(dialect, "expand_iri", lambda cls, data: record if data.get("iri") == iri else expand(cls, data))
    return iri


def test_an_argument_one_cell_of_an_iri_sweep_reads_is_accepted_and_handed_only_to_the_cells_that_read_it(grid_distance):
    """The FCD loss search shares `p, q, dx` across its cells: `dx` is read by one of them and reaches only that one."""
    iris = ["tvbo:functions/CDFDistance", grid_distance]
    search = Analysis(name="loss", explorations=_explored(iri=iris), execution={"backend": "tvboptim", "precision": "float64"})
    out = _evaluated(search, {**DENSITIES, "dx": 0.04})["observation__loss"]

    p, q = DENSITIES["p"], DENSITIES["q"]
    gap = np.abs(np.cumsum(p) / p.sum() - np.cumsum(q) / q.sum()).values
    assert out.dims == ("iri",)
    np.testing.assert_allclose(out.values, [gap.mean(), gap.sum() * 0.04])


def test_an_argument_no_cell_of_an_iri_sweep_reads_is_refused():
    iris = ["tvbo:functions/CDFDistance", "tvbo:functions/KolmogorovSmirnovDistance"]
    search = Analysis(
        name="loss", arguments={"dx": {"value": 0.04}}, explorations=_explored(iri=iris), execution={"backend": "tvboptim"}
    )
    with pytest.raises(ValueError, match="reads no argument named `dx`"):
        _evaluated(search, {**DENSITIES, "dx": 0.04})


BAND = {
    "values": xr.DataArray(np.arange(15.0).reshape(3, 5), dims=["node", "trial"], coords={"node": NODES[:3]}),
    "dim": "trial",
    "statistic": "mean_sd",
    "ddof": 1,
    "fitted_a": xr.DataArray(np.arange(12.0).reshape(3, 4), dims=["node", "repetition"], coords={"node": NODES[:3]}),
}
BAND["fitted_b"] = 2 * BAND["fitted_a"]


SPREAD_BAND = {"module": "tvbo.run.analysis.statistics.reductions", "name": "spread_band"}
IRI_OR_OWN = pytest.mark.parametrize(
    "form", [{"iri": "tvbo:functions/SpreadBand"}, {"callable": SPREAD_BAND}], ids=["iri", "own"]
)


def _band(**kw):
    """`spread_band`, named by *kw* through `SpreadBand` or as a callable of the analysis's own, beside two fitted arrays it does not take, each read only by a coordinate on `node`."""
    return Analysis(
        name="band",
        arguments={key: {"value": 0} for key in BAND},
        coords={key[-1]: {"dim": "node", "equation": {"rhs": f"mean({key}, repetition)"}} for key in ("fitted_a", "fitted_b")},
        **kw,
    )


@pytest.mark.parametrize(
    "analysis",
    [
        _band(iri="tvbo:functions/SpreadBand"),
        _band(iri="tvbo:functions/SpreadBand", apply_on_dimension="node"),
        _band(iri="tvbo:functions/SpreadBand", explorations=_explored(ddof=[0, 1])),
        _band(explorations=_explored(iri=["tvbo:functions/SpreadBand"])),
        _band(callable=SPREAD_BAND),
        _band(callable=SPREAD_BAND, apply_on_dimension="node"),
        _band(callable=SPREAD_BAND, explorations=_explored(ddof=[0, 1])),
        _band(callable=SPREAD_BAND, environment={"name": "deps", "requirements": [{"name": "numpy"}]}),
        _band(class_call={"module": "_test_grammar_calls", "name": "Spread"}),
        _band(class_call={"module": "_test_grammar_calls", "name": "StaticSpread"}),
        _band(class_call={"module": "_test_grammar_calls", "name": "ClassSpread"}),
    ],
    ids=[
        "plain",
        "apply_on_dimension",
        "sweep",
        "iri-sweep",
        "own",
        "own-apply_on_dimension",
        "own-sweep",
        "own-requirements",
        "class_call",
        "class_call-staticmethod",
        "class_call-classmethod",
    ],
)
def test_a_function_is_called_with_the_arguments_it_takes_and_one_only_a_coordinate_reads_labels_it(analysis, calls):
    """`spread_band` takes the arguments `SpreadBand` declares, or those its signature takes where the analysis states it as its own callable, one whose environment only lists the packages it needs included, or as the `__call__` of its own `class_call`, a plain method, a `staticmethod` or a `classmethod`; `fitted_a` and `fitted_b`, read only by the coordinates `a` and `b`, label the result along `node` and never reach the call."""
    out = _evaluated(analysis, dict(BAND), labelled=True)
    np.testing.assert_allclose(out["observation__center"].transpose(..., "node").values[..., 0], 2.0)
    np.testing.assert_allclose(out["a"].values, BAND["fitted_a"].mean("repetition").values)
    np.testing.assert_allclose(out["b"].values, BAND["fitted_b"].mean("repetition").values)
    assert out["a"].dims == ("node",)


@IRI_OR_OWN
def test_an_argument_the_function_does_not_take_and_no_coordinate_reads_is_refused(form):
    with pytest.raises(ValueError, match="reads no argument named `fitted_c`"):
        _evaluated(_band(**form), {**BAND, "fitted_c": BAND["fitted_a"]}, labelled=True)


def test_a_wrapper_is_handed_the_keywords_its_own_signature_takes_not_those_of_the_function_it_wraps(calls):
    """`scaled_total` wraps `total` with `functools.wraps` and takes `scale` beside what `total` takes, which reaches it although `total` has no such parameter."""
    analysis = _call("scaled", "scaled_total", {"values": {"value": 0}, "scale": {"value": 0}})
    assert _evaluated(analysis, {"values": np.ones(2), "scale": 2.0}) == 4.0


@pytest.mark.parametrize(
    ("name", "said"),
    [
        ("by_position", r"takes `values` by position only \(`/`\)"),
        ("starred", r"If `dim`, `values` are meant for its positional arguments \(`\*values`\)"),
    ],
    ids=["by_position", "starred"],
)
def test_an_argument_a_callable_takes_only_by_position_is_refused_naming_why(calls, name, said):
    """An analysis hands its arguments by keyword, so a parameter written before `/`, or gathered by `*values`, cannot receive one, and the refusal says so."""
    analysis = _call("positional", name, {"values": {"value": 0}, "dim": {"value": 0}})
    with pytest.raises(ValueError, match=rf"reads no argument named [^;]*`values`.*{said}"):
        _evaluated(analysis, {"values": np.ones(2), "dim": "x"})


def test_a_misspelt_argument_beside_positional_arguments_is_refused_saying_only_that_it_may_be_meant_for_them(calls):
    """`ddoff` is a misspelling of `ddof`, not an argument meant for `*extra`, so the refusal names `*extra` as a possibility and not as the cause."""
    analysis = _call("summed", "summed", {"values": {"value": 0}, "dim": {"value": 0}, "ddoff": {"value": 0}})
    with pytest.raises(
        ValueError, match=r"reads no argument named `ddoff`;.* If `ddoff` is meant for its positional arguments \(`\*extra`\)"
    ):
        _evaluated(analysis, {"values": np.ones(2), "dim": "x", "ddoff": 1})


@IRI_OR_OWN
def test_an_argument_the_function_and_a_coordinate_both_read_reaches_the_function(form):
    """`values` is read by `spread_band` and by the coordinate `mean` on `node`, its mean over the trials, so it is handed to the call as well as labelling the result."""
    analysis = Analysis(
        name="band",
        arguments={key: {"value": 0} for key in ("values", "dim", "statistic", "ddof")},
        coords={"mean": {"dim": "node", "equation": {"rhs": "mean(values, trial)"}}},
        **form,
    )
    out = _evaluated(analysis, {key: BAND[key] for key in ("values", "dim", "statistic", "ddof")}, labelled=True)
    np.testing.assert_allclose(out["observation__center"].values, BAND["values"].mean("trial").values)
    np.testing.assert_allclose(out["mean"].values, BAND["values"].mean("trial").values)


@IRI_OR_OWN
def test_a_spread_over_stacked_fits_mapped_per_parameter_is_labelled_by_the_means_only_its_coordinates_read(tmp_path, form):
    """As Pille2026's `spread_fig3cd` declares it: the fitted `a` and `b` of the first start, stacked along `parameter` and mapped over it, give a centre and band per parameter, and the same fits read only by the coordinates `a` and `b` label them along `node` with their means over the repetitions."""
    rng = np.random.default_rng(3)
    fitted = {
        p: xr.DataArray(rng.random((2, 5, 4)), dims=["start", "repetition", "node"], coords={"start": [0, 1], "node": NODES})
        for p in "ab"
    }
    _seed_run(tmp_path, 2, **{f"fitted__{p}": da for p, da in fitted.items()})
    used = {p: {"experiment": 2, "output": f"fitted__{p}", "sel": {"start": 0}} for p in "ab"}
    analysis = Analysis(
        name="spread",
        apply_on_dimension="parameter",
        arguments={
            "values": {
                "stack": {"dims": ["parameter"], "entries": [{"labels": {"parameter": p}, "used": used[p]} for p in "ab"]}
            },
            "dim": {"value": "repetition"},
            "statistic": {"value": "mean_sd"},
            "ddof": {"value": 0},
            "fitted_a": {"used": used["a"]},
            "fitted_b": {"used": used["b"]},
        },
        coords={p: {"dim": "node", "equation": {"rhs": f"mean(fitted_{p}, repetition)"}} for p in "ab"},
        **form,
    )
    run_analysis(analysis, tmp_path)
    out = _stored("spread", tmp_path)
    for p in "ab":
        mean = fitted[p].sel(start=0).mean("repetition")
        np.testing.assert_allclose(out["observation__center"].sel(parameter=p).values, mean.values)
        np.testing.assert_allclose(out[p].values, mean.values)


def test_a_callable_of_the_analysiss_own_beside_a_curated_iri_takes_its_own_arguments():
    """`numpy.average` stated beside `iri: tvbo:functions/SpreadBand` is the call, so its `a` and `weights` are not held to what `SpreadBand` declares."""
    analysis = Analysis(
        name="weighted",
        iri="tvbo:functions/SpreadBand",
        callable={"module": "numpy", "name": "average"},
        arguments={"a": {"value": 0}, "weights": {"value": 0}},
    )
    out = _evaluated(analysis, {"a": xr.DataArray([1.0, 2.0, 3.0]), "weights": xr.DataArray([3.0, 1.0, 0.0])}, labelled=True)
    np.testing.assert_allclose(out["observation__weighted"].values, 1.25)


@pytest.mark.parametrize(
    "procedure, message",
    [
        ({"output": {"y": {"equation": {"rhs": "a"}}}}, "reads no argument named `b`"),
        (
            {
                "steps": {"s": {"equation": {"rhs": "a + b"}}, "t": {"equation": {"rhs": "a * b"}}},
                "output": {"y": {"equation": {"rhs": "s"}}},
            },
            "step `t`, which no later step or output reads",
        ),
    ],
)
def test_a_procedure_argument_or_step_nothing_reads_is_refused(procedure, message):
    analysis = Analysis(name="p", execution={"backend": "tvboptim"}, procedure=procedure)
    with pytest.raises(ValueError, match=message):
        render(analysis, {"a": 1.0, "b": 2.0})
