"""A `tvboptim` equation analysis combines its operands by axis name, as xarray does: an argument that lacks an axis another carries, or whose axis a reduction removed, is laid on the axes of the combination by name, never by position.

The reference is xarray's own arithmetic on the labelled arguments. The case that found the defect is Pille2026's Fig. S5 bound on Source Data Figure S5: TVB-Optim's run time at the smallest step over its median run time at the steps from 0.1 ms on, smallest over the five models, 9.53.
"""

import re
from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr

pytest.importorskip("jax")

from tvbo.run.analysis.renderers import render_tvboptim

MODELS = ["Generic2dOscillator", "JansenRit", "MontbrioPazoRoxin", "ReducedWongWang", "WilsonCowan"]
STEPS = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0]
LARGE = [0.1, 0.2, 0.5, 1.0, 2.0]
JAX_RUNTIME = [
    [10.75282128651937, 8.630568504333496, 2.05800731976827, 1.428807655970256, 1.10996150970459, 0.8669489224751791, 0.8244161605834961, 0.816414992014567],
    [19.79500881830852, 13.92492818832398, 6.595975001653035, 3.297647635142008, 2.521834294001261, 2.076542297999064, 1.971454699834188, 1.913407961527506],
    [25.15442744890849, 12.4021311601003, 5.95480227470398, 2.898704767227173, 2.186545133590698, 1.795921643575032, 1.615375518798828, 1.665574709574382],
    [10.27170904477437, 8.746880769729614, 2.109283367792765, 1.4161217212677, 1.056772073109945, 0.8910945256551107, 0.8117413520812988, 0.761856476465861],
    [21.18656198183696, 21.71943314870198, 6.739028453826904, 2.91425363222758, 2.205571333567301, 1.841128746668498, 1.724728027979533, 1.667562405268351],
]  # fmt: skip
"""The mean TVB-Optim run times of Source Data Figure S5 (model by step size, ms), as `source_data_figS5` reads them."""

RUNTIME = xr.DataArray(JAX_RUNTIME, dims=["model", "step_size_dt"], coords={"model": MODELS, "step_size_dt": STEPS})
SMALLEST = RUNTIME.sel(step_size_dt=0.01)
LARGE_RUNTIME = RUNTIME.sel(step_size_dt=LARGE)


def _analysis(rhs, dims):
    return SimpleNamespace(
        name="broadcast",
        equation=SimpleNamespace(rhs=rhs),
        apply_on_dimension=None,
        aggregate=None,
        dims=dims,
        callable=None,
        class_call=None,
        function=None,
        procedure=None,
        execution=SimpleNamespace(precision="float64", accelerator="auto"),
    )


def _evaluated(rhs, dims=None, **arguments):
    """The analysis *rhs* evaluated on *arguments*, its output axes declared as *dims* where given."""
    return render_tvboptim(_analysis(rhs, dims), arguments)


def test_the_fig_s5_bound_divides_each_model_by_its_own_median():
    """Pille2026 `published_step_figS5`: the run time at 0.01 ms carries no step axis, the median removes it from the others, and each model is divided by its own median."""
    out = _evaluated(
        "percentile(jax_smallest / median(jax_large, step_size_dt), 0)", jax_smallest=SMALLEST, jax_large=LARGE_RUNTIME
    )
    reference = float((SMALLEST / LARGE_RUNTIME.median("step_size_dt")).min())
    assert reference == pytest.approx(9.532677873878514, rel=1e-15)
    assert float(out) == pytest.approx(reference, rel=1e-12)


@pytest.mark.parametrize(
    ("reduction", "reference"),
    [
        ("median(jax_large, step_size_dt)", lambda x: x.median("step_size_dt")),
        ("percentile(jax_large, 50, step_size_dt)", lambda x: x.quantile(0.5, "step_size_dt").drop_vars("quantile")),
        ("mean(jax_large, 1)", lambda x: x.mean("step_size_dt")),
        ("max(jax_large, 1)", lambda x: x.max("step_size_dt")),
        ("min(jax_large, 1)", lambda x: x.min("step_size_dt")),
        ("sum(jax_large, 1)", lambda x: x.sum("step_size_dt")),
    ],
)
def test_an_argument_without_the_reduced_axis_is_combined_by_name(reduction, reference):
    out = _evaluated(f"jax_smallest / {reduction}", ["model"], jax_smallest=SMALLEST, jax_large=LARGE_RUNTIME)
    expected = SMALLEST / reference(LARGE_RUNTIME)
    assert out.dims == ("model",)
    np.testing.assert_array_equal(out["model"].values, MODELS)
    np.testing.assert_allclose(out.values, expected.values, rtol=1e-12)


def test_an_argument_missing_the_other_axis_is_combined_by_name():
    """The per-step mean over the models divides each model's run times, the argument carrying the step axis and not the model axis."""
    per_step = LARGE_RUNTIME.mean("model")
    out = _evaluated("jax_large / per_step", jax_large=LARGE_RUNTIME, per_step=per_step)
    expected = LARGE_RUNTIME / per_step
    assert out.dims == ("model", "step_size_dt")
    np.testing.assert_allclose(out.values, expected.values, rtol=1e-12)


def test_an_argument_missing_the_other_axis_after_a_reduction_is_combined_by_name():
    first = LARGE_RUNTIME.isel(model=0, drop=True)
    out = _evaluated("first / median(jax_large, model)", ["step_size_dt"], first=first, jax_large=LARGE_RUNTIME)
    expected = first / LARGE_RUNTIME.median("model")
    assert out.dims == ("step_size_dt",)
    np.testing.assert_allclose(out.values, expected.values, rtol=1e-12)


def test_an_argument_holding_its_axes_in_another_order_is_combined_by_name():
    out = _evaluated("jax_large - median(transposed, model)", jax_large=LARGE_RUNTIME, transposed=LARGE_RUNTIME.T)
    expected = LARGE_RUNTIME - LARGE_RUNTIME.median("model")
    assert out.dims == ("model", "step_size_dt")
    np.testing.assert_allclose(out.values, expected.values, rtol=1e-12)


@pytest.mark.parametrize("scale", [2.5, xr.DataArray(2.5)], ids=["number", "labelled-scalar"])
def test_a_scalar_beside_the_arrays_scales_every_entry(scale):
    out = _evaluated(
        "scale * jax_smallest / median(jax_large, step_size_dt)",
        ["model"],
        scale=scale,
        jax_smallest=SMALLEST,
        jax_large=LARGE_RUNTIME,
    )
    expected = 2.5 * SMALLEST / LARGE_RUNTIME.median("step_size_dt")
    assert out.dims == ("model",)
    np.testing.assert_allclose(out.values, expected.values, rtol=1e-12)


def test_a_reduced_result_with_undeclared_dims_takes_the_axes_the_expression_leaves():
    """The result has one axis where its arguments carry two, and without a `dims:` declaration it is named by the axes the expression leaves, never spread over the reduced one."""
    out = _evaluated("jax_smallest / median(jax_large, step_size_dt)", jax_smallest=SMALLEST, jax_large=LARGE_RUNTIME)
    expected = SMALLEST / LARGE_RUNTIME.median("step_size_dt")
    assert out.dims == ("model",)
    np.testing.assert_allclose(out.values, expected.values, rtol=1e-12)


@pytest.mark.parametrize(
    ("condition", "mask"),
    [
        ("per_model > 15", lambda per_model: per_model > 15),
        ("(per_model > 15) & isfinite(per_model)", lambda per_model: (per_model > 15) & np.isfinite(per_model)),
    ],
    ids=["comparison", "conjunction"],
)
def test_a_condition_on_fewer_axes_than_its_values_selects_by_name(condition, mask):
    """A condition on (model) picks among values on (model, step_size_dt), as Koller2024's per-simulation wave share picks among per-node potentials."""
    per_model = SMALLEST
    out = _evaluated(
        f"Piecewise((jax_large / per_model, {condition}), (0, True))", jax_large=LARGE_RUNTIME, per_model=per_model
    )
    expected = xr.where(mask(per_model), LARGE_RUNTIME / per_model, 0.0).transpose("model", "step_size_dt")
    assert out.dims == ("model", "step_size_dt")
    np.testing.assert_allclose(out.values, expected.values, rtol=1e-12)


@pytest.mark.parametrize(
    ("condition", "mask"),
    [
        ("keep", lambda keep: keep),
        ("keep & (jax_large > 2)", lambda keep: keep & (LARGE_RUNTIME > 2)),
        ("~keep", lambda keep: ~keep),
        ("(jax_large > 2) | ~keep", lambda keep: (LARGE_RUNTIME > 2) | ~keep),
    ],
    ids=["bare", "conjunction", "negation", "nested"],
)
def test_a_condition_that_is_an_array_of_truth_values_on_fewer_axes_than_its_values_selects_by_name(condition, mask):
    """A truth array read whole from an argument, `keep` on (model), picks among values on (model, step_size_dt) by name as a comparison does, alone or as an operand of a logical combination at any depth; held as 0 and 1, as a step `1 * (x > 0)` holds it, it is negated as a truth value and not bitwise."""
    keep = SMALLEST > 15
    out = _evaluated(f"Piecewise((jax_large, {condition}), (0, True))", jax_large=LARGE_RUNTIME, keep=keep.astype(int))
    expected = xr.where(mask(keep), LARGE_RUNTIME, 0.0).transpose("model", "step_size_dt")
    assert out.dims == ("model", "step_size_dt")
    np.testing.assert_allclose(out.values, expected.values, rtol=1e-12)


GRID = xr.DataArray(np.arange(25.0).reshape(5, 5), dims=["model", "step"], coords={"model": MODELS, "step": np.arange(5)})
PER_MODEL = xr.DataArray(np.arange(5.0) + 1.0, dims=["model"], coords={"model": MODELS})
PER_STEP = xr.DataArray(np.array([0.5, 1.0, 2.0, 3.0, 4.0]), dims=["step"], coords={"step": np.arange(5)})
PAIR = xr.DataArray(np.arange(25.0).reshape(5, 5) % 7, dims=["model", "model_j"])


@pytest.mark.parametrize(
    ("rhs", "operand", "other"), [("x - squeeze(v)", "squeeze(v)", {"v": PER_MODEL}), ("x - diag(m)", "diag(m)", {"m": PAIR})]
)
def test_an_operand_whose_axes_cannot_be_followed_is_refused_beside_one_whose_can(rhs, operand, other):
    """`squeeze` without an axis and `diag` have no axis rule, so their value could meet `x` on either of its axes; numpy would pair it with the last one by position, whether or not that is the axis the value runs along. The lowering refuses, naming the operand."""
    with pytest.raises(ValueError, match=re.escape(operand)):
        _evaluated(rhs, ["model", "step"], x=GRID, **other)


@pytest.mark.parametrize(
    ("rhs", "reference"), [("2 * diag(m)", lambda m: 2 * np.diag(m)), ("diag(m) * diag(m)", lambda m: np.diag(m) ** 2)]
)
def test_an_operand_whose_axes_cannot_be_followed_combines_with_scalars_and_its_like(rhs, reference):
    """A scalar has no axis to pair by position, and two operands neither of whose axes are known leave the result's axes to its `dims:`."""
    out = _evaluated(rhs, ["model"], m=PAIR)
    np.testing.assert_allclose(out.values, reference(PAIR.values))


def test_a_condition_joining_comparisons_on_different_axes_is_taken_entry_by_entry():
    """`(v > 1.5) & (w > 1.5)` with `v` on model and `w` on step is a model-by-step truth table, joined entry by entry, not a stack of the two comparisons."""
    out = _evaluated("Piecewise((1, (v > 1.5) & (w > 1.5)), (0, True))", v=PER_MODEL, w=PER_STEP)
    expected = ((PER_MODEL > 1.5) & (PER_STEP > 1.5)).astype(float).transpose("model", "step")
    assert out.dims == ("model", "step")
    np.testing.assert_array_equal(out.values, expected.values)
    either = _evaluated("Piecewise((1, (v > 4.5) | (w > 3.5)), (0, True))", v=PER_MODEL, w=PER_STEP)
    np.testing.assert_array_equal(
        either.values, ((PER_MODEL > 4.5) | (PER_STEP > 3.5)).astype(float).transpose("model", "step").values
    )


def test_an_integer_axis_counts_the_operands_own_axes():
    """`mean(w, 0)` with `w` on step beside `x` on (model, step) averages `w` over step, its axis 0, and leaves a scalar to subtract from every entry."""
    out = _evaluated("x - mean(w, 0)", x=GRID, w=PER_STEP)
    np.testing.assert_allclose(out.transpose("model", "step").values, (GRID - PER_STEP.mean()).values)


TURNED = GRID.T * 0
"""An argument on the axes of `GRID` the other way round, which adds nothing."""


@pytest.mark.parametrize(
    "rhs",
    [
        "mean(x, 0)",
        "argmax(ravel(x))",
        "take(ravel(x), 1)",
        "take(x, 1)",
        "take(cumsum(x), 1)",
        "sort(x, 1)",
        "corrcoef(x)",
        "matmul(transpose(x), x)",
        "matmul(x, per_step)",
        "subsample(x, 2)",
        "convolve(x, pair)",
        "zero_diagonal(corrcoef(x))",
        "argmax(max(x, step))",
        "x * w + x",
    ],
)
def test_an_argument_means_the_same_whatever_stands_before_it(rhs):
    """An argument keeps its own axes: declaring another one before it that names them the other way round changes neither an entry nor a name, also where the expression reads `x` by position."""
    pair = xr.DataArray([0.5, 0.5], dims=("lag",))
    alone = {"x": GRID, "per_step": PER_STEP, "pair": pair}
    first, last = (_evaluated(f"{rhs} + sum(w)", **kwargs) for kwargs in ({"w": TURNED} | alone, alone | {"w": TURNED}))
    assert set(first.dims) == set(last.dims)
    if len(set(first.dims)) == first.ndim:
        first = first.transpose(*last.dims)
    np.testing.assert_allclose(first.values, last.values)
    if "w" not in rhs:
        np.testing.assert_allclose(last.values, _evaluated(rhs, **{k: v for k, v in alone.items() if k in rhs}).values)


def test_a_mapped_axis_leads_wherever_an_argument_carries_it():
    analysis = SimpleNamespace(name="mapped", equation={"rhs": "x - mean(x)"}, apply_on_dimension="step")
    out = render_tvboptim(analysis, {"w": TURNED, "x": GRID})
    np.testing.assert_allclose(out.transpose(*GRID.dims).values, (GRID - GRID.mean("model")).values)


def test_declared_dims_lay_a_result_whose_axes_are_told():
    """The names are the same, so the declared order is the one the result is stored in; another name is refused."""
    out = _evaluated("2 * x", ["step", "model"], x=GRID)
    assert out.dims == ("step", "model")
    np.testing.assert_allclose(out.transpose(*GRID.dims).values, 2 * GRID.values)
    with pytest.raises(ValueError, match="never renames"):
        _evaluated("2 * x", ["step", "node"], x=GRID)


def test_a_result_whose_axes_are_not_told_needs_dims_where_the_arguments_differ_in_order():
    rhs = "upper_triangle(corrcoef(x), 1) + sum(w)"
    with pytest.raises(ValueError, match="different orders"):
        _evaluated(rhs, x=GRID, w=TURNED)
    assert _evaluated(rhs, ["pair"], x=GRID, w=TURNED).dims == ("pair",)


TIME_NODE = xr.DataArray(np.arange(6.0).reshape(2, 3) ** 2, dims=["time", "node"])
NODE_TIME = xr.DataArray(np.arange(1.0, 7.0).reshape(3, 2) ** 3, dims=["node", "time"])


@pytest.mark.parametrize(
    "rhs",
    [
        "ravel(a * b)",
        "ravel(mean(a, node) + mean(b, time))",
        "cumsum(a - b)",
        "argmax(a * b)",
        "take(a * b, 4)",
        "max(cumsum(a * b))",
        "mean(a * b, 0)",
        "corrcoef(a * b)",
        "subsample(a * b, 2)",
        "matmul(a * b, a)",
        "matmul(a, a * b)",
    ],
)
def test_a_combination_that_leaves_its_order_open_is_not_read_by_position(rhs):
    """`a` on time and node meets `b` on node and time: neither order is the combination's, so numbering its entries would depend on which is written first, also where the result's own axis is declared."""
    for given in ({"a": TIME_NODE, "b": NODE_TIME}, {"b": NODE_TIME, "a": TIME_NODE}):
        with pytest.raises(ValueError, match="do not tell the order of its axes"):
            _evaluated(rhs, ["cell"], **given)


@pytest.mark.parametrize(
    ("rhs", "reference"),
    [
        ("max(ravel(a * b))", lambda a, b: (a * b).max()),
        ("percentile(ravel(a - b), 25)", lambda a, b: (a - b).quantile(0.25)),
        ("argmax(a * b, time)", lambda a, b: (a * b).argmax("time")),
        ("argmax(mean(a + b, time))", lambda a, b: (a + b).mean("time").argmax()),
        ("cumsum(mean(a + b, time), 0)", lambda a, b: (a + b).mean("time").cumsum("node")),
        ("mean(a + b, node)", lambda a, b: (a + b).mean("node")),
        ("ravel(a * mean(b, time))", lambda a, b: (a * b.mean("time")).transpose("time", "node").values.ravel()),
        ("max(take(ravel(a), round(0 * b * a) + 1))", lambda a, b: a.values.ravel()[1]),
    ],
)
def test_a_combination_is_read_where_its_order_is_told_or_does_not_matter(rhs, reference):
    """A named axis, a function that does not depend on the numbering of a flattened array, and an operand that carries every axis of the combination each settle the reading."""
    for given in ({"a": TIME_NODE, "b": NODE_TIME}, {"b": NODE_TIME, "a": TIME_NODE}):
        out = _evaluated(rhs, ["cell"] if rhs.startswith("ravel") else None, **given)
        np.testing.assert_allclose(np.asarray(out), np.asarray(reference(TIME_NODE, NODE_TIME)), rtol=1e-12)


@pytest.mark.parametrize("weights", [("trial", "resample"), ("resample", "trial")])
@pytest.mark.parametrize("series", [("trial", "lag"), ("lag", "trial"), ("point", "trial", "lag")])
def test_a_matrix_product_sums_over_the_axis_both_operands_name(weights, series):
    """The product is xarray's over the shared name, whichever way either operand is stored."""
    sizes = {"trial": 3, "resample": 4, "lag": 5, "point": 2}
    a = xr.DataArray(np.arange(12.0).reshape([sizes[d] for d in weights]), dims=weights)
    b = xr.DataArray(np.arange(float(np.prod([sizes[d] for d in series]))).reshape([sizes[d] for d in series]), dims=series)
    out = _evaluated("matmul(a, b)", a=a, b=b)
    assert out.dims == (*series[:-2], "resample", "lag")
    np.testing.assert_allclose(out.values, xr.dot(a, b, dim="trial").transpose(*out.dims).values)


def test_a_matrix_product_whose_names_leave_two_axes_to_sum_over_is_refused():
    """Tracts between vertices summed into parcels on both sides. Tracts already summed on one side share `parcel` with the members and hold both ends of `vertex`, so that product is refused; the order that puts the summed axis inside gives numpy's result."""
    tracts = xr.DataArray(np.arange(36.0).reshape(6, 6) ** 2, dims=("vertex", "vertex_j"))
    member = xr.DataArray(np.repeat(np.eye(2), 3, axis=1), dims=("parcel", "vertex"))
    half = xr.DataArray(member.values @ tracts.values, dims=("parcel", "vertex_j"))
    with pytest.raises(ValueError, match="which one is summed over"):
        _evaluated("matmul(half, m)", half=half, m=member)
    out = _evaluated("matmul(matmul(m, t), transpose(m))", m=member, t=tracts)
    np.testing.assert_allclose(out.values, member.values @ tracts.values @ member.values.T)


def test_a_matrix_between_two_ends_of_an_axis_meets_a_vector_on_its_source():
    """`k (time, time_j)` sums over `time_j` though `x` names `time` too, as a network's weights (`node_i`, `node_j`) sum over the source."""
    k = xr.DataArray(np.arange(9.0).reshape(3, 3), dims=("time", "time_j"))
    x = xr.DataArray(np.arange(6.0).reshape(3, 2), dims=("time", "cell"))
    out = _evaluated("matmul(k, x)", k=k, x=x)
    assert out.dims == ("time", "cell")
    np.testing.assert_allclose(out.values, k.values @ x.values)


@pytest.mark.filterwarnings("ignore:Duplicate dimension names")
def test_a_matrix_that_names_one_axis_twice_keeps_both():
    """A matrix on (`node`, `node`) has one order, so a function may read a multiple of it by position, and a product with a series sums over its rows."""
    weights = xr.DataArray(np.arange(9.0).reshape(3, 3), dims=("node", "node"))
    series = xr.DataArray(np.arange(6.0).reshape(3, 2), dims=("node", "time"))
    np.testing.assert_allclose(_evaluated("max(mean(w * 2, 0))", w=weights), (weights.values * 2).mean(0).max())
    out = _evaluated("matmul(x, w)", x=series, w=weights)
    assert out.dims == ("time", "node")
    np.testing.assert_allclose(out.values, series.values.T @ weights.values)
