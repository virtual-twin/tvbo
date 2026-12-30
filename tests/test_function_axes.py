"""A function says which axes its output lies on, and an observation that calls it is named by them.

A curated function declares them in `output_dims`: the axes of one argument, less those it drops, each kept axis twice where it pairs them, followed by those it adds. The tvboptim backend follows every observation through what it computes, its pipeline steps and its own equation, from the model trajectory or from the observations it sources, so the container names an FCD on `(window_i, window_j)` and a phase locking value on the network's edge axes `(node_i, node_j)`, rather than on placeholder axes `<name>_d<i>`. A fitted parameter lies on the axes its layout gives it. A declaration whose rank contradicts what is computed is refused when the code is rendered.
"""

import logging
from types import SimpleNamespace

import numpy as np
import pytest

from tvbo.specify.datamodel import Function, OutputDims
from tvbo.specify.elaboration.axis_rules import ELEMENTWISE, expression_dims
from tvbo.specify.elaboration.observation_axes import call_axes
from tvbo.specify.elaboration.optimization import fitted_dims
from tvbo.specify.elaboration.shapes import EDGE_DIMS, declared_output_dims, shape_dims
from tvbo.specify.equations.expression import parse_eq
from tvbo.specify.equations.python_syntax import array_syntax

NODES = SimpleNamespace(network=SimpleNamespace(node_labels=["A", "B", "C"]), dynamics=None, coupling=None)

PLV = OutputDims(of="phase", drop=["dim"], pairwise=True)

SPEC = """
label: Axes through curated functions
dynamics:
  name: Ramp
  parameters:
    k: {{value: 1.0, heterogeneous: true}}
  state_variables:
    x: {{equation: {{rhs: "-k * x + c_in"}}, initial_value: 0.5}}
  coupling_inputs: {{c_in: {{}}}}
network:
  label: Three
  number_of_nodes: 3
  nodes: [{{id: 0, label: A}}, {{id: 1, label: B}}, {{id: 2, label: C}}]
  edges:
    - {{source: 0, target: 1, weight: 0.3}}
    - {{source: 1, target: 2, weight: 0.3}}
  coupling:
    LinearCoupling:
      label: LinearCoupling
      parameters: {{G: {{value: 0.1}}}}
      pre_expression: {{rhs: "x_j"}}
      post_expression: {{rhs: "G * gx"}}
      incoming_states: [x]
      local_states: [x]
integration: {{method: euler, step_size: 1.0, duration: 200.0, unit: ms}}
functions:
  fcd_matrix: {{iri: tvbo:functions/FCDMatrix}}
  fcd_density: {{iri: tvbo:functions/FCDDistribution}}
  plv: {{iri: tvbo:functions/PhaseLockingValue}}
  every_other:
    equation: {{rhs: "squeeze(slice_axis(subsample(x, 0, step), 1, 0, 1), 1)"}}
    arguments:
      x: {{}}
      step: {{value: 2}}
  node_total:
    equation: {{rhs: "sum_axis(p, 0)"}}
    arguments:
      p: {{}}
  quantiles:
    equation: {{rhs: "percentile(x, q, 0)"}}
    arguments:
      x: {{}}
      q: {{}}
observations:
  x_nodes:
    source: [x]
    pipeline:
      - name: x_nodes
        equation: {{rhs: "sum_axis(data, variable)"}}
  fcd:
    source: [x_nodes]
    {fcd_dims}pipeline:
      - function: fcd_matrix
        arguments:
          bold: {{value: x_nodes}}
          window: {{value: 20}}
          step: {{value: 20}}
  fcd_pdf:
    source: [fcd]
    pipeline:
      - function: fcd_density
        arguments:
          fcd: {{value: fcd}}
  weights:
    source: [network.weight]
{extra}"""

BINDINGS = """  psd:
    source: [x]
    pipeline:
      - function: every_other
        arguments:
          x: {value: integration.result}
      - iri: tvbo:functions/WelchPSD
        arguments:
          x: {value: every_other}
          fs: {value: 500.0}
          nperseg: {value: 32}
          noverlap: {value: 16}
          nfft: {value: 64}
  freqs:
    pipeline:
      - equation: {rhs: "rfftfreq(64, 0.002)"}
  soft_peak:
    source: [psd, freqs]
    pipeline:
      - iri: tvbo:functions/SoftPeakFrequency
        arguments:
          psd: {value: psd}
          freqs: {value: freqs}
          beta: {value: 150.0}
          skip: {value: 1}
  summed:
    source: [x]
    pipeline:
      - name: sum_step
        output: per_node
        input: integration.result
        equation: {rhs: "sum_axis(data, variable)"}
  node_totals:
    source: [summed]
    pipeline:
      - function: node_total
        arguments:
          p: {value: summed.per_node}
  bold:
    iri: tvbo:observation_models/hrf_bold_first_order_volterra
    source: [x]
    period: 20.0
    downsample_period: 1.0
"""

ANALYSES = """  sync:
    source: [x_nodes]
    pipeline:
      - function: plv
        arguments:
          phase: {value: x_nodes}
          dim: {value: time}
  taper:
    pipeline:
      - equation: {rhs: "hann(16)"}
  spread:
    source: [x_nodes]
    equation: {rhs: "std(x_nodes)"}
  lyap:
    analysis: {type: lyapunov}
  grad_k:
    analysis: {type: gradient, target: spread, wrt: [k]}
  grad_g:
    analysis: {type: gradient, target: spread, wrt: [LinearCoupling.G]}
"""


ANALYTIC = """  covariance:
    source: [x]
    analysis: {type: covariance, parameters: {sigma: {value: 0.1}, return: {value: correlation}}}
  spectrum:
    source: [x]
    analysis: {type: psd, parameters: {n_freq: {value: 5}}}
  growth:
    source: [x]
    analysis: {type: stability}
"""


READINGS = """  sync_x:
    source: [x]
    pipeline:
      - function: plv
        arguments:
          phase: {value: x}
          dim: {value: time}
  sync_rows:
    source: [x]
    pipeline:
      - name: nodes
        equation: {rhs: "sum_axis(data, variable)"}
      - function: plv
        arguments:
          phase: {value: nodes}
          dim: {value: time}
      - name: row_sum
        equation: {rhs: "sum_axis(data, node_j)"}
  x_q:
    source: [x_nodes]
    pipeline:
      - function: quantiles
        arguments:
          x: {value: x_nodes}
          q: {value: [5, 95]}
  doubled_mean:
    source: [x_nodes]
    dims: [node]
    aggregation: mean
    pipeline:
      - equation: {rhs: "x_nodes * 2"}
  lyap_declared:
    analysis: {type: lyapunov, parameters: {segment_time: {value: 10.0}}}
    dims: [exponent]
"""


def _experiment(fcd_dims="", extra=""):
    from tvbo import SimulationExperiment

    return SimulationExperiment.from_string(SPEC.format(fcd_dims=fcd_dims, extra=extra))


def _observation_dims(**spec):
    from tvbo.generate.backends.tvboptim.axes import observation_dims

    return observation_dims(_experiment(**spec))


def test_take_lies_on_the_axes_and_labels_of_its_indices():
    """The frequency of each node's peak lies on the node axis argmax leaves, labelled by the node labels, not on the frequencies it reads."""
    pytest.importorskip("jax")
    xr = pytest.importorskip("xarray")
    from tvbo.run.analysis.renderers import render_tvboptim

    freqs = np.array([1.0, 2.0, 4.0, 8.0])
    psd = xr.DataArray(
        np.array([[0, 5, 1], [3, 1, 1], [1, 0, 9], [0, 0, 0]], float),
        dims=["frequency", "node"],
        coords={"frequency": freqs, "node": ["A", "B", "C"]},
    )
    analysis = SimpleNamespace(
        name="peak",
        equation=SimpleNamespace(rhs="take(frequency, argmax(psd, frequency))"),
        apply_on_dimension=None,
        aggregate=None,
        dims=None,
        callable=None,
        class_call=None,
        function=None,
        procedure=None,
        execution=SimpleNamespace(precision="float64", accelerator="auto"),
    )
    peak = render_tvboptim(
        analysis, {"psd": psd, "frequency": xr.DataArray(freqs, dims=["frequency"], coords={"frequency": freqs})}
    )
    assert peak.dims == ("node",)
    assert peak["node"].values.tolist() == ["A", "B", "C"]
    np.testing.assert_array_equal(peak.values, [2.0, 1.0, 4.0])


@pytest.mark.parametrize("call", ["sum", "mean", "argmax"])
def test_an_axis_named_like_a_python_builtin_reads_as_the_axis(call):
    """`bin` is a Python builtin; in an axis position it is the axis of that name."""
    assert expression_dims(parse_eq(f"{call}(x, bin)", parameters=["x"]), {"x": ("time", "bin")}) == ("time",)


def test_a_called_builtin_is_left_as_written():
    assert array_syntax("max(x, 0) + abs(x)") == "max(x, 0) + abs(x)"


@pytest.mark.parametrize(
    ("rhs", "axes"),
    [
        ("hann(16)", ("sample",)),
        ("tukey(16, 0.5)", ("sample",)),
        ("get_window('hann', 16)", ("sample",)),
        ("sampled_convolve(x, hann(16), 4)", ("time", "node")),
        ("strided_convolve(x, hann(16), 4)", ("time", "node")),
        ("outer(sum(x, time), sum(x, node))", ("node", "time")),
        ("outer(x, 2)", None),
    ],
)
def test_window_convolution_and_outer_axes(rhs, axes):
    """A window lies on its samples, a strided convolution keeps its operand's axes, and an outer product with a scalar is unknown, since numpy lays the scalar on an axis no name describes."""
    assert expression_dims(parse_eq(rhs, parameters=["x"]), {"x": ("time", "node")}) == axes


@pytest.mark.parametrize(
    ("declared", "arguments", "texts", "axes"),
    [
        (PLV, {"phase": ("time", "node"), "dim": None}, {"dim": "time"}, EDGE_DIMS),
        (PLV, {"phase": ("time", "region"), "dim": None}, {"dim": "time"}, ("region_i", "region_j")),
        (OutputDims(add=["window_i", "window_j"]), {"bold": ("time", "node")}, {}, ("window_i", "window_j")),
        (PLV, {"phase": None, "dim": None}, {"dim": "time"}, None),
    ],
)
def test_declared_output_dims(declared, arguments, texts, axes):
    assert declared_output_dims(declared, arguments, texts) == axes


@pytest.mark.parametrize(("listed", "axes"), [({}, ("window",)), ({"x": {}}, None)])
def test_an_imported_function_listing_no_arguments_still_declares_the_axes_it_adds(listed, axes):
    """One that lists some is held to them, so a call passing more has unknown axes."""
    imported = Function(name="f", callable={"module": "numpy", "name": "f"}, arguments=listed, output_dims={"add": ["window"]})
    assert call_axes({"f": imported})["f"]([("time",), ("node",)]) == axes


@pytest.mark.parametrize(
    ("declared", "said"),
    [
        (OutputDims(of="signal"), r"`of: signal` names no argument"),
        (OutputDims(of="x", drop=["frequency"]), r"axis 'frequency' is not among the axes \('time', 'node'\) of `x`"),
        (OutputDims(of="x", add=["node"]), r"name an axis twice, \('time', 'node', 'node'\)"),
    ],
)
def test_declared_output_dims_refuses_what_the_arguments_cannot_carry(declared, said):
    with pytest.raises(ValueError, match=said):
        declared_output_dims(declared, {"x": ("time", "node")})


def test_a_curated_record_carries_its_output_dims():
    from tvbo import Function

    declared = Function.from_string("iri: tvbo:functions/PhaseLockingValue").output_dims
    assert declared_output_dims(declared, {"phase": ("time", "node"), "dim": None}, {"dim": "time"}) == EDGE_DIMS


@pytest.mark.parametrize(
    ("shape", "axes"), [("(n_nodes, n_nodes)", EDGE_DIMS), ("(n_nodes,)", ("node",)), ("(3, n_nodes)", ("element_3", "node"))]
)
def test_a_shape_gives_its_axes(shape, axes):
    assert shape_dims(shape) == axes


@pytest.mark.parametrize(
    ("entry", "axes"),
    [
        ({"heterogeneous": False}, ()),
        ({"heterogeneous": True}, ("node",)),
        ({"heterogeneous": True, "shape": "(n_nodes, n_nodes)"}, EDGE_DIMS),
    ],
)
def test_a_fitted_parameter_lies_on_its_layout(entry, axes):
    assert fitted_dims(entry) == axes


def test_an_observation_is_followed_through_the_functions_it_calls():
    """Each observation is named by what it computes: an equation step, a curated function's `output_dims`, a matrix bound from the network, an analysis's outputs and, without sources, its own steps; a scalar is absent."""
    dims = _observation_dims(extra=ANALYSES)
    assert dims["x_nodes"] == ("time", "node")
    assert dims["fcd"] == ("window_i", "window_j")
    assert dims["fcd_pdf"] == ("bin",)
    assert dims["sync"] == EDGE_DIMS
    assert dims["weights"] == EDGE_DIMS
    assert dims["taper"] == ("sample",)
    assert dims["lyap"] == ("exponent",)
    assert dims["lyap_xi"] == ("node",)
    assert dims["grad_k"] == ("node",)
    assert {"spread", "grad_g"}.isdisjoint(dims)


@pytest.mark.backend_tvboptim
def test_an_analysis_lies_on_the_axes_of_its_type_and_not_of_the_states_it_reads(tmp_path, caplog):
    """A covariance pairs the nodes, a spectrum has one row per frequency and a stability value is one number, in the run and in each cell of a sweep, with the nodes labelled and no `dims:` declared."""
    from tvbo import SimulationExperiment

    xr = pytest.importorskip("xarray")
    spec = SPEC.format(fcd_dims="", extra=ANALYTIC).replace(", heterogeneous: true", "")
    sweep = "explorations: {couplings: {record: [covariance, spectrum, growth], space: {LinearCoupling.G: {explored_values: [0.0, 0.1]}}}}"
    with caplog.at_level(logging.WARNING, logger="tvbo.run.results.container"):
        paths = SimulationExperiment.from_string(spec + sweep).run("tvboptim", quiet=True).save(str(tmp_path))
    assert "placeholder axes" not in caplog.text
    with xr.open_dataset(next(p for p in paths if p.endswith(".h5")), engine="h5netcdf") as ds:
        for prefix, over in (("observation__", ()), ("", ("LinearCoupling.G",))):
            assert ds[f"{prefix}growth"].dims == over
            assert ds[f"{prefix}covariance"].dims == (*over, *EDGE_DIMS)
            assert ds[f"{prefix}spectrum"].dims == (*over, "frequency", "node")
        assert list(ds["node_j"].values) == list(ds["node"].values) == ["A", "B", "C"]


def test_an_observation_that_declares_no_aggregation_is_the_trajectory_of_its_source():
    """`aggregation: none` states what leaving it out means."""
    stated = "  plain: {source: [x]}\n  unaggregated: {source: [x], aggregation: none}\n"
    dims = _observation_dims(extra=stated)
    assert dims["unaggregated"] == dims["plain"] == ("time", "variable", "node")


def test_an_analysis_whose_axes_nothing_states_has_none():
    """A gradient over two parameters is not on the axes of the state it names as its source."""
    both = "  both:\n    source: [x]\n    analysis: {type: gradient, target: spread, wrt: [k, LinearCoupling.G]}\n"
    assert "both" not in _observation_dims(extra=ANALYSES + both)


def test_a_pipeline_argument_carries_the_axes_of_what_it_binds():
    """The model trajectory (`integration.result`), a default (`step`), the previous step's output by its function's name, two sources of different axes by name, a step's named output (`summed.per_node`), and a kernel step whose own axes are unknown before the steps that convolve with it."""
    dims = _observation_dims(extra=BINDINGS)
    assert dims["psd"] == ("frequency", "node")
    assert dims["freqs"] == ("frequency",)
    assert dims["soft_peak"] == ("node",)
    assert dims["summed"] == ("time", "node")
    assert dims["node_totals"] == ("node",)
    assert dims["bold"] == ("time", "variable", "node")


def test_each_step_reads_what_it_binds_and_a_transform_after_the_pipeline_leaves_the_value_to_its_declaration():
    """A recorded model variable is its own column of the window; a list is no scalar, so a percentile over it is unknown; an equation step after a curated function reads that function's `output_dims` and renders a named axis of them; an aggregation after the pipeline leaves a declaration of what it collapses to unrefused; a declared Lyapunov analysis still names its vector."""
    experiment = _experiment(extra=READINGS)
    from tvbo.generate.backends.tvboptim.axes import observation_axes

    dims, reads, _ = observation_axes(experiment)
    assert dims["sync_x"] == EDGE_DIMS
    assert dims["sync_rows"] == ("node_i",)
    assert reads["sync_rows"] == [("time", "variable", "node"), ("time", "node"), EDGE_DIMS]
    assert "x_q" not in dims
    assert dims["doubled_mean"] == ("node",)
    assert dims["lyap_declared_xi"] == ("node",)
    assert "_row_sum = jnp.sum(_plv, axis=1)" in experiment.render("tvboptim")


@pytest.mark.parametrize(
    ("value", "axes"), [(3, ()), ("2.5", ()), ([5, 95], None), ({"a": 1}, None), ("data_source.gain", None)]
)
def test_a_bound_value_is_a_scalar_only_where_it_is_a_number(value, axes):
    from tvbo.specify.elaboration.observation_axes import _bound_axes

    assert _bound_axes(value, {}, {}) == axes


def test_a_declaration_of_the_same_rank_names_the_axes():
    assert _observation_dims(fcd_dims="dims: [w_a, w_b]\n    ")["fcd"] == ("w_a", "w_b")


def test_a_declaration_whose_rank_contradicts_what_is_computed_is_refused():
    said = r"Observation 'fcd' declares dims \('window',\), 1 axis/axes, but what it computes is followed to \('window_i', 'window_j'\), 2"
    with pytest.raises(ValueError, match=said):
        _observation_dims(fcd_dims="dims: [window]\n    ")


def test_a_value_without_a_sweep_keeps_its_declared_axes():
    """Without swept axes the value is one cell's own, whatever length its first axis has."""
    from tvbo.run.results.grid import label_cells

    assert label_cells(np.zeros((1, 3)), name="row", dims=("row", "node")).dims == ("row", "node")


def _saved(root, **result):
    xr = pytest.importorskip("xarray")
    from tvbo.run.results.experiment import ExperimentResult

    paths = ExperimentResult(source=NODES, **result).save(str(root), compress=False, record_only=False)
    with xr.open_dataset(next(p for p in paths if p.endswith(".h5")), engine="h5netcdf") as ds:
        return ds.load()


def test_a_single_fit_stores_its_free_parameters_on_their_own_axes(tmp_path):
    """`b` is in the state the fit hands back but was not fitted, so it is not stated as fitted."""
    fitted = {"dynamics": {"a": np.array([0.1, 0.2, 0.3]), "b": np.ones(3)}}
    fit = SimpleNamespace(fitted_params=fitted, final_loss=0.1, _extras={"parameter_dims": {"dynamics.a": ("node",)}})
    ds = _saved(tmp_path, optimizations={"fit": fit})
    assert ds["optimization__fit__fitted__dynamics__a"].dims == ("node",)
    assert ds["optimization__fit__fitted__dynamics__a"]["node"].values.tolist() == ["A", "B", "C"]
    assert "optimization__fit__fitted__dynamics__b" not in ds


def test_a_multistart_fit_lays_each_parameter_on_its_own_axes(tmp_path):
    """A start drawn as one value per start, which the fit broadcasts over the parameter, lies on the start axis alone."""
    from tvbo.run.results.optimization import OptimizationResult
    from tvbo.specify.pytree import Bunch

    starts = Bunch(
        loss_trajectory=np.zeros((2, 1, 3)),
        final_loss=np.array([[0.2], [0.1]]),
        selected=(1, 0),
        fitted={"dynamics.x": np.ones((2, 1, 3)), "coupling.C.G": np.ones((2, 1))},
        history={"dynamics.x": np.ones((2, 1, 3, 3)), "coupling.C.G": np.ones((2, 1, 3))},
        start={"dynamics.x": np.array([0.5, 2.0]), "coupling.C.G": np.array([0.1, 0.2])},
    )
    parameter_dims = {"dynamics.x": ("node",), "coupling.C.G": ()}
    ds = _saved(
        tmp_path,
        optimizations={"fit": OptimizationResult(name="fit", state=None, starts=starts, parameter_dims=parameter_dims)},
    )
    assert ds["optimization__fit__fitted__dynamics__x"].dims == ("start", "repetition", "node")
    assert ds["optimization__fit__selected__dynamics__x"]["node"].values.tolist() == ["A", "B", "C"]
    assert ds["optimization__fit__history__dynamics.x"].dims == ("start", "repetition", "step", "node")
    assert ds["optimization__fit__fitted__coupling__C__G"].dims == ("start", "repetition")
    assert ds["optimization__fit__start__dynamics.x"].dims == ("start",)


def test_a_parameter_whose_rank_contradicts_its_layout_is_still_written(tmp_path, caplog):
    """An edge parameter started from one value per node is stored on placeholder axes with a warning, rather than losing the finished fit."""
    from tvbo.run.results.optimization import OptimizationResult
    from tvbo.specify.pytree import Bunch

    starts = Bunch(
        loss_trajectory=np.zeros((2, 1, 3)),
        final_loss=np.array([[0.2], [0.1]]),
        selected=(1, 0),
        fitted={"coupling.C.w": np.ones((2, 1, 3, 3))},
        start={"coupling.C.w": np.ones((2, 3))},
    )
    fit = OptimizationResult(name="fit", state=None, starts=starts, parameter_dims={"coupling.C.w": EDGE_DIMS})
    with caplog.at_level(logging.WARNING, logger="tvbo.run.results.observations"):
        ds = _saved(tmp_path, optimizations={"fit": fit})
    assert ds["optimization__fit__fitted__coupling__C__w"].dims == ("start", "repetition", *EDGE_DIMS)
    assert ds["optimization__fit__start__coupling.C.w"].dims == ("start", "coupling.C.w_d0")
    assert (
        "'coupling.C.w' lies on ('node_i', 'node_j'), with ('start',) in front, but its stored value has shape (2, 3)"
        in caplog.text
    )


def test_a_placeholder_axis_is_reported_when_saved(tmp_path, caplog):
    with caplog.at_level(logging.WARNING, logger="tvbo.run.results.observations"):
        _saved(tmp_path, observations={"m": np.zeros((2, 3))})
    assert "1 variable(s) on placeholder axes" in caplog.text and "observation__m ('m_d0', 'm_d1')" in caplog.text


@pytest.mark.backend_tvboptim
def test_a_tvboptim_run_names_every_axis_it_stores(tmp_path, caplog):
    pytest.importorskip("tvboptim")
    xr = pytest.importorskip("xarray")

    with caplog.at_level(logging.WARNING, logger="tvbo.run.results.observations"):
        paths = _experiment(extra=BINDINGS).run("tvboptim").save(str(tmp_path), compress=False, record_only=False)
    assert "placeholder axes" not in caplog.text
    with xr.open_dataset(next(p for p in paths if p.endswith(".h5")), engine="h5netcdf") as ds:
        assert ds["observation__fcd"].dims == ("window_i", "window_j")
        assert ds["observation__fcd_pdf"].dims == ("bin",)
        assert ds["observation__weights"].dims == EDGE_DIMS
        assert ds["observation__weights"]["node_j"].values.tolist() == ["A", "B", "C"]
        assert ds["observation__psd"].dims == ("frequency", "node")
        assert ds["observation__soft_peak"]["node"].values.tolist() == ["A", "B", "C"]
        assert ds["observation__bold"].dims == ("observation__bold__time", "observation__bold__variable", "node")
        assert ds["observation__bold__variable"].values.tolist() == ["BOLD(x)"]


ELEMENTWISE_CALLS = {
    name: function.nin
    for name, function in vars(np).items()
    if isinstance(function, np.ufunc) and name in ELEMENTWISE and name not in ("invert", "trunc", "gcd")
}
"""NumPy's elementwise functions with their number of arguments, those aside whose names SymPy reads as its own."""


@pytest.mark.parametrize("name", ELEMENTWISE_CALLS)
def test_an_elementwise_function_keeps_the_axes_of_its_argument(name):
    call = f"{name}({', '.join('cd'[: ELEMENTWISE_CALLS[name]])})"
    axes = {"c": ("row", "column"), "d": ("row", "column")}
    assert expression_dims(parse_eq(call), axes) == ("row", "column")
    assert expression_dims(parse_eq(f"sum_axis({call}, 0)"), axes) == ("column",)
