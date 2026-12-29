"""An equation step's axes follow its expression by name, and an axis argument may be a name.

A derived observation that reshapes its input (``sum_axis``, ``transpose``, ``matmul``, ``welch``) used to be treated as elementwise, so its result inherited the source's axis names positionally and ``(variable, node)`` binding broke the moment a step dropped an axis. :mod:`tvbo.specify.elaboration.shapes` follows the axes through the expression tree instead, the primitives taking an axis accept the axis's NAME where the operand's axes are known, and the tvboptim backend declares the derived observation's axes from that. Where the axes cannot be followed the observation stays undeclared, for its author to say ``dims:``; a name no axis carries is refused at codegen.
"""

from __future__ import annotations

from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest
import sympy as sp

from tvbo.generate.backends.tvboptim.axes import observation_dims
from tvbo.generate.backends.tvboptim.equations import resolve_step_expression
from tvbo.generate.printing.code import render_expression
from tvbo.specify.elaboration.axis_calls import AXIS_ARGUMENTS, resolve_axis
from tvbo.specify.elaboration.axis_labels import Unlabelled
from tvbo.specify.elaboration.axis_rules import axis_symbols, expression_axes, expression_dims
from tvbo.specify.elaboration.observation_axes import equation_dims
from tvbo.specify.equations.array_functions import ARRAY_FUNCTIONS
from tvbo.specify.equations.expression import parse_eq

from .hold_experiment import hold_experiment

TVN = ("time", "variable", "node")


def _expr(rhs, *names):
    return parse_eq(rhs, parameters=list(names) or ["x"])


@pytest.mark.parametrize(
    "rhs,expected",
    [
        ("x", TVN),
        ("x ** 2 + 1", TVN),
        ("x * c", TVN),
        ("sum_axis(x, node)", ("time", "variable")),
        ("sum_axis(x, 2)", ("time", "variable")),
        ("sum_axis(x, -1)", ("time", "variable")),
        ("sum_axis(x, time)", ("variable", "node")),
        ("transpose(sum_axis(x, time))", ("node", "variable")),
        ("matmul(transpose(sum_axis(x, variable)), sum_axis(x, variable))", ("node", "node")),
        ("matmul(x, transpose(sum_axis(x, time)))", ("time", "variable", "variable")),
        ("matmul(transpose(sum_axis(x, time)), x)", ("time", "node", "node")),
        ("matmul(x, x[0, 0])", ("time", "variable")),
        ("outer(sum_axis(sum_axis(x, time), variable), sum_axis(sum_axis(x, time), variable))", ("node", "node")),
        ("rankdata(x, node)", TVN),
        ("slice_axis(x, variable, 0, 1)", TVN),
        ("welch(x, 100, 1.0)", ("frequency", "variable", "node")),
        ("rfftfreq(100, 1.0)", ("frequency",)),
        ("pearson(x, x)", ()),
        ("spearman(x, x, x)", ()),
        ("shape(x, node)", ()),
        ("x[0]", ("variable", "node")),
        ("x[0, 1]", ("node",)),
        ("concatenate(x, x, 0)", TVN),
        ("sum_axis(x, 0) + sum_axis(x, time)", ("variable", "node")),
    ],
)
def test_the_axes_of_an_expression_follow_its_operations(rhs, expected):
    """Every rule in the table, from a (time, variable, node) input; a scalar constant broadcasts without adding an axis."""
    env = {"x": TVN, "c": ()}
    assert expression_dims(_expr(rhs, "x", "c"), env) == expected


@pytest.mark.parametrize(
    "rhs",
    [
        "upper_triangle(x, 1)",
        "diag(x)",
        "scatter_sum(x, x, 3)",
        "x + y",
        "sum_axis(x, 0) + sum_axis(x, 1)",
        "f(x)",
    ],
)
def test_axes_nothing_can_name_are_unknown_not_guessed(rhs):
    """A primitive without a rule, an operand with unknown axes, or two operands whose axes disagree leave the value unknown, never a positional guess."""
    assert expression_dims(_expr(rhs, "x"), {"x": TVN}) is None


WELCH = "welch(x, hann(128), fs, 64, 256, 1)"
"""A Welch spectrum whose FFT length is a literal and whose sampling rate is the argument ``fs``."""


def _frequencies(rhs, **numbers):
    """The labels :func:`expression_axes` gives the `frequency` axis of *rhs* over a signal `x` on 1000 unlabelled `time` samples, each symbol *numbers* names first replaced by its number."""
    expr = _expr(rhs, "x", "fs")
    expr = expr.xreplace({s: sp.Float(numbers[s.name]) for s in expr.free_symbols if s.name in numbers})
    return dict(expression_axes(expr, {"x": (("time", Unlabelled(1000)),), "fs": ()}))["frequency"]


def _bins(nfft, fs):
    """Bin k of an *nfft*-point real FFT at sampling rate *fs*, k * fs / nfft, computed exactly and rounded once."""
    return np.array([float(Fraction(fs) * k / nfft) for k in range(nfft // 2 + 1)])


@pytest.mark.parametrize("rhs", [WELCH, WELCH.replace("welch", "spectrogram")], ids=["welch", "spectrogram"])
def test_a_spectrum_lies_on_the_frequencies_its_fft_length_and_sampling_rate_place(rhs):
    """A spectrum lays bin k at k * fs / nfft, exactly rounded, once its FFT length and sampling rate are numbers: within one ulp of `rfftfreq(nfft, 1 / fs)`, which rounds twice."""
    np.testing.assert_array_equal(_frequencies(rhs, fs=100.0), _bins(256, 100.0))
    np.testing.assert_array_max_ulp(_frequencies(rhs, fs=100.0), np.fft.rfftfreq(256, 1 / 100.0), maxulp=1)


@pytest.mark.parametrize(
    "nfft,n", [("shape(x, 0)", 1000), ("Min(256, shape(x, 0))", 256), ("512.0", 512)], ids=["shape", "min-of-shape", "float"]
)
def test_an_fft_length_known_when_the_code_is_generated_places_the_frequencies(nfft, n):
    """An FFT length written as the signal's length, a bound on it, or a float literal is a number once the signal's axes are sized, so its bins are labelled."""
    np.testing.assert_array_equal(_frequencies(f"welch(x, hann(64), fs, 32, {nfft}, 1)", fs=100.0), _bins(n, 100.0))


def test_a_frequency_two_fft_lengths_share_is_one_float():
    """At 300 Hz, bin 1 of a 100-point and bin 3 of a 300-point spectrum are both 3.0, where `rfftfreq` gives 2.9999999999999996 and 3.0."""
    short, long = (_frequencies(f"welch(x, hann(64), fs, 32, {n}, 1)", fs=300.0) for n in (100, 300))
    assert short[1] == long[3] == 3.0
    assert len(np.union1d(short, long)) == 151


def test_rfftfreq_lies_on_the_frequencies_it_computes():
    """`rfftfreq(n, d)` lays bin k at k / (n * d), exactly rounded."""
    np.testing.assert_array_equal(_frequencies("rfftfreq(10, 0.1)"), _bins(10, Fraction(0.1) ** -1))


def test_a_slice_of_a_spectrum_keeps_the_frequencies_of_the_bins_it_keeps():
    """Dropping the DC and the first bin keeps the frequencies of the 127 bins left."""
    np.testing.assert_array_equal(_frequencies(f"slice_from({WELCH}, 0, 2)", fs=100.0), _bins(256, 100.0)[2:])


@pytest.mark.parametrize("numbers", [{}, {"fs": 0.0}], ids=["traced-sampling-rate", "zero-sampling-rate"])
def test_frequencies_nothing_fixes_are_left_without_labels(numbers):
    """A sampling rate that is not a number or is 0 labels no bin rather than guessing."""
    assert not isinstance(_frequencies(WELCH, **numbers), np.ndarray)


def test_two_spectra_on_different_frequencies_are_refused_rather_than_paired_by_position():
    """Bin k of a spectrum at 100 Hz and bin k of one at 50 Hz lie at different frequencies, so their difference is refused, naming both, rather than taken bin by bin."""
    with pytest.raises(ValueError, match=r"the operands label `frequency` differently"):
        _frequencies(f"{WELCH} - welch(x, hann(128), 50.0, 64, 256, 1)", fs=100.0)


def test_two_stacks_of_matrices_multiply_only_along_the_same_labels():
    def stacked(*cuts):
        return (("cut", np.array(cuts)), ("row", None), ("column", None))

    def product(a, b):
        return expression_axes(_expr("matmul(a, b)", "a", "b"), {"a": a, "b": b})

    (name, labels), *matrix = product(stacked(0.04, 0.05), stacked(0.04, 0.05))
    assert (name, labels.tolist(), matrix) == ("cut", [0.04, 0.05], [("row", None), ("column", None)])
    with pytest.raises(ValueError, match=r"the operands label `cut` differently"):
        product(stacked(0.04, 0.05), stacked(0.05, 0.04))


def test_concatenate_keeps_the_labels_of_the_axes_it_does_not_join():
    """Components of two factorizations joined along their component axis keep the regions both label; the joined axis, whose labels end to end may repeat, is not followed."""
    regions = np.array(["a", "b", "c"])
    env = {"x": (("component", np.arange(2)), ("node", regions)), "y": (("component", np.arange(3)), ("node", regions))}
    axes = dict(expression_axes(_expr("concatenate(x, y, 0)", "x", "y"), env))
    assert axes["component"] is None
    np.testing.assert_array_equal(axes["node"], regions)


@pytest.mark.parametrize(
    ("left", "right", "joined"),
    [
        (["L_V1", "L_V2"], ["R_V1", "R_V2"], ["L_V1", "L_V2", "R_V1", "R_V2"]),
        ([0, 1], [0, 1], None),
        (["L_V1", "L_V2"], None, None),
        ([0, 1], ["R_V1", "R_V2"], None),
    ],
    ids=["two hemispheres", "repeated labels", "an unlabelled part", "numbers beside names"],
)
def test_concatenate_joins_labels_that_stay_unique(left, right, joined):
    """Two parts end to end keep the name of every entry; labels that repeat, differ in type, or that a part lacks, name nothing."""
    env = {name: (("node", None if labels is None else np.array(labels)),) for name, labels in (("x", left), ("y", right))}
    labels = dict(expression_axes(_expr("concatenate(x, y, 0)", "x", "y"), env))["node"]
    assert labels is None if joined is None else labels.tolist() == joined


def test_concatenate_refuses_parts_that_label_an_axis_it_does_not_join_differently():
    """Parts whose regions differ would be stacked by position, so the join is refused naming the axis, as an elementwise combination is."""
    env = {
        "x": (("component", np.arange(2)), ("node", np.array(["a", "b", "c"]))),
        "y": (("component", np.arange(3)), ("node", np.array(["a", "b", "d"]))),
    }
    with pytest.raises(ValueError, match="`node`"):
        expression_axes(_expr("concatenate(x, y, 0)", "x", "y"), env)


def test_every_axis_taking_primitive_has_a_rule_or_is_unknown():
    """The table must cover the vocabulary: a primitive that takes an axis either follows a rule or is explicitly unknown, so adding one to the parser cannot silently fall into the elementwise default."""
    for name in AXIS_ARGUMENTS:
        assert name in ARRAY_FUNCTIONS, name
        value = expression_dims(sp.Function(name)(sp.Symbol("x"), sp.Integer(0)), {"x": TVN})
        assert value is None or isinstance(value, tuple)


def test_an_axis_name_resolves_to_its_position_and_a_literal_stays():
    assert resolve_axis(sp.Integer(1), TVN, "sum_axis(x, axis)") == 1
    assert resolve_axis(sp.Integer(-1), None, "sum_axis(x, axis)") == -1
    assert resolve_axis(sp.Symbol("node"), TVN, "sum_axis(x, axis)") == 2


def test_a_name_that_is_not_an_axis_is_refused_with_the_axes_listed():
    with pytest.raises(ValueError, match=r"'mode' is not an axis of the operand; its axes are \['time', 'variable', 'node'\]"):
        resolve_axis(sp.Symbol("mode"), TVN, "sum_axis(x, axis)")


def test_a_name_on_an_operand_of_unknown_axes_names_the_way_out():
    with pytest.raises(ValueError, match="declare `dims:` on the source"):
        resolve_axis(sp.Symbol("node"), None, "sum_axis(x, axis)")


def test_a_symbolic_non_name_axis_is_refused():
    with pytest.raises(ValueError, match="integer literal or an axis name"):
        resolve_axis(sp.Symbol("k") + 1, TVN, "sum_axis(x, axis)")


def test_axis_symbols_are_the_names_in_axis_positions_only():
    assert axis_symbols(_expr("sum_axis(x, node) + rankdata(x, time) * c", "x", "c")) == {"node", "time"}
    assert axis_symbols(_expr("sum_axis(x, 1)", "x")) == set()


@pytest.mark.parametrize("fmt,mod", [("jax", "jnp"), ("numpy", "np")])
def test_a_named_axis_renders_as_its_position(fmt, mod):
    expr = parse_eq("sum_axis(x, node)", parameters=["x"])
    assert render_expression(expr, format=fmt, dims={"x": TVN}) == f"{mod}.sum(x, axis=2)"


def test_a_named_axis_follows_through_a_nested_operand():
    """The operand's axes are those of the sub-expression, not the source: after summing over time, `variable` is axis 0."""
    expr = parse_eq("rankdata(sum_axis(x, time), variable)", parameters=["x"])
    assert "axis=0" in render_expression(expr, format="jax", dims={"x": TVN})


def test_rendering_a_name_without_known_axes_is_refused():
    expr = parse_eq("sum_axis(x, node)", parameters=["x"])
    with pytest.raises(ValueError, match="not known here"):
        render_expression(expr, format="jax")


def test_a_diagonal_offset_takes_only_a_literal():
    """`upper_triangle`'s k is an offset, not an axis, so no name can stand for it."""
    with pytest.raises(ValueError, match="k must be an integer literal"):
        render_expression(parse_eq("upper_triangle(x, node)", parameters=["x"]), format="jax", dims={"x": TVN})


def test_a_step_expression_does_not_mistake_an_axis_name_for_a_free_variable():
    """`resolve_step_expression` raises on an unresolved symbol; an axis name is not one."""
    expr = resolve_step_expression("sum_axis(data, node)", "_d", {}, {}, {"dt": 0.1, "period": 0.1}, "obs")
    assert str(expr) == "sum_axis(_d, node)"
    with pytest.raises(ValueError, match=r"\['c'\] left unresolved"):
        resolve_step_expression("c * data", "_d", {}, {}, {"dt": 0.1, "period": 0.1}, "obs")


def test_equation_dims_reads_the_input_under_a_generic_or_the_source_name():
    assert equation_dims("sum_axis(data, node)", TVN) == ("time", "variable")
    assert equation_dims("sum_axis(x_tail, node)", TVN, ["x_tail"]) == ("time", "variable")
    assert equation_dims("x_tail * 2", TVN, ["x_tail"]) == TVN
    assert equation_dims("sum_axis(x, 0)", None) is None


def _observation(name, **kwargs):
    return SimpleNamespace(
        **{
            "name": name,
            "reduce": None,
            "pipeline": None,
            "source": None,
            "dims": None,
            "aggregation": None,
            "dynamics": None,
            "class_reference": None,
            **kwargs,
        }
    )


def _equation_step(rhs):
    return SimpleNamespace(equation=SimpleNamespace(rhs=rhs), callable=None, function=None, name="step")


def _experiment(**observations):
    return SimpleNamespace(observations=observations, network=SimpleNamespace(node_labels=["A", "B"]))


def test_a_derived_observation_declares_the_axes_its_equation_leaves():
    """The defect this fixes: a reducing step no longer inherits (time, variable, node) positionally."""
    exp = _experiment(
        x_tail=_observation("x_tail", source=["x"]),
        x_summed=_observation("x_summed", source=["x_tail"], pipeline=[_equation_step("sum_axis(x_tail, node)")]),
        x_t=_observation("x_t", source=["x_tail"], pipeline=[_equation_step("transpose(sum_axis(x_tail, variable))")]),
        x_sq=_observation("x_sq", source=["x_tail"], pipeline=[_equation_step("x_tail ** 2")]),
    )
    dims = observation_dims(exp)
    assert dims["x_summed"] == ("time", "variable")
    assert dims["x_t"] == ("node", "time")
    assert dims["x_sq"] == TVN


def test_a_plain_observation_declares_the_trajectory_axes_it_reads():
    """A bare monitor is the (time, variable, node) window itself and its own equation is followed from there, so the container never names a plain observation's time axis from its shape."""
    exp = _experiment(
        x_tail=_observation("x_tail", source=["x"]),
        x_diff=_observation("x_diff", source=["x", "y"], equation=SimpleNamespace(rhs="x - y")),
        x_total=_observation("x_total", source=["x"], equation=SimpleNamespace(rhs="sum_axis(x, node)")),
    )
    dims = observation_dims(exp)
    assert dims["x_tail"] == TVN
    assert dims["x_diff"] == TVN
    assert dims["x_total"] == ("time", "variable")


def test_a_wrong_axis_name_in_an_observation_equation_is_refused_naming_it():
    exp = _experiment(bad=_observation("bad", source=["x"], equation=SimpleNamespace(rhs="sum_axis(x, mode)")))
    with pytest.raises(ValueError, match=r"Observation 'bad': sum_axis\(x, axis\): axis 'mode' is not an axis"):
        observation_dims(exp)


def test_a_step_whose_axes_cannot_be_followed_leaves_the_observation_undeclared():
    exp = _experiment(
        x_tail=_observation("x_tail", source=["x"]),
        tri=_observation("tri", source=["x_tail"], pipeline=[_equation_step("upper_triangle(x_tail[0], 1)")]),
    )
    assert "tri" not in observation_dims(exp)


def test_a_wrong_axis_name_is_refused_naming_the_observation_and_step():
    exp = _experiment(
        x_tail=_observation("x_tail", source=["x"]),
        bad=_observation("bad", source=["x_tail"], pipeline=[_equation_step("sum_axis(x_tail, mode)")]),
    )
    with pytest.raises(ValueError, match=r"Observation 'bad' step 'step': sum_axis\(x, axis\): axis 'mode' is not an axis"):
        observation_dims(exp)


def test_a_monitor_pipeline_over_the_trajectory_is_followed_from_its_axes():
    """A pipeline on a plain source reads the (time, variable, node) window itself, so its equation steps are declared exactly as a derived observation's are."""
    exp = _experiment(
        x_mon_t=_observation("x_mon_t", source=["x"], pipeline=[_equation_step("transpose(sum_axis(data, variable))")]),
        x_mon_fc=_observation(
            "x_mon_fc",
            source=["x"],
            pipeline=[SimpleNamespace(equation=None, callable=SimpleNamespace(name="compute_fc"), function=None, name="fc")],
        ),
        x_mon_opaque=_observation(
            "x_mon_opaque",
            source=["x"],
            pipeline=[SimpleNamespace(equation=None, callable=SimpleNamespace(name="mystery"), function=None, name="m")],
        ),
    )
    dims = observation_dims(exp)
    assert dims["x_mon_t"] == ("node", "time")
    assert dims["x_mon_fc"] == ("node_i", "node_j")
    assert "x_mon_opaque" not in dims


def test_a_scalar_operand_reports_no_axes_rather_than_unknown_ones():
    with pytest.raises(ValueError, match=r"its axes are \[\]"):
        resolve_axis(sp.Symbol("node"), (), "sum_axis(x, axis)")


SPEC = """
label: Node-summed derived observation
dynamics:
  name: Ramp
  parameters:
    k: {value: 1.0}
  state_variables:
    x: {equation: {rhs: "k + c_in"}, initial_value: 0.0}
  coupling_inputs: {c_in: {}}
network:
  label: Pair
  number_of_nodes: 2
  nodes: [{id: 0, label: A, dynamics: Ramp}, {id: 1, label: B, dynamics: Ramp}]
  edges:
    - {source: 0, target: 1, parameters: {weight: {value: 0.3}}, source_var: x_out, target_var: c_in, directed: true}
integration: {method: euler, step_size: 1.0, duration: 10.0, unit: ms}
observations:
  x_tail:
    source: [x]
    tail_duration: 5.0
  x_summed:
    source: [x_tail]
    pipeline:
      - equation: {rhs: "sum_axis(x_tail, node)"}
  x_t:
    source: [x_tail]
    pipeline:
      - equation: {rhs: "transpose(sum_axis(x_tail, variable))"}
  x_mon_t:
    source: [x]
    pipeline:
      - name: t
        equation: {rhs: "transpose(sum_axis(data, variable))"}
"""


@pytest.mark.backend_tvboptim
def test_a_tvboptim_run_keys_a_reshaped_derived_observation_by_name():
    """End to end: the named axis renders as its position, and the result is selectable by node label after the reshape."""
    pytest.importorskip("tvboptim")
    import numpy as np

    from tvbo import SimulationExperiment

    exp = SimulationExperiment.from_string(SPEC)
    code = exp.render("tvboptim")
    assert "obs.x_summed = jnp.sum(x_tail, axis=2)" in code
    assert "obs.x_t = jnp.sum(x_tail, axis=1).T" in code
    assert "_t = jnp.sum(_data, axis=1).T" in code
    res = exp.run("tvboptim")
    assert res.observations["x_tail"].data.dims == TVN
    x_tail = np.asarray(res.observations["x_tail"].data)
    summed, transposed = res.observations["x_summed"], res.observations["x_t"]
    assert summed.dims == ("time", "variable")
    assert transposed.dims == ("node", "time")
    np.testing.assert_allclose(np.asarray(summed), x_tail.sum(axis=2))
    np.testing.assert_allclose(np.asarray(transposed.sel(node="B")), x_tail[:, 0, 1])
    monitor = res.observations["x_mon_t"].data
    assert monitor.dims == ("node", "time")
    assert monitor.shape[0] == 2


def _called_functions():
    from tvbo import Function

    return {
        "reduce_time": Function(name="reduce_time", equation={"rhs": "sum_axis(a * g, time)"}, arguments={"a": {}, "g": {}}),
        "rmse": Function(name="rmse", equation={"rhs": "sqrt(mean((a - b)**2))"}, arguments={"a": {}, "b": {}}),
        "scale": Function(name="scale", equation={"rhs": "k * a"}, arguments={"a": {}, "k": {"value": 2.0}}),
    }


def test_a_call_to_an_experiment_function_is_followed_through_what_its_body_computes():
    """An equation calling an experiment function of several arguments parses as the call, and its axes are those the function's body leaves on the arguments it is passed, an argument it leaves out taking its declared value."""
    from tvbo.specify.elaboration.observation_axes import laid_equation

    env, functions = {"a": ("time", "node"), "g": ("node",)}, _called_functions()
    assert str(laid_equation("reduce_time(a, g)", None, (), env, functions=functions)[0]) == "sum_axis(a*g, time)"
    assert equation_dims("reduce_time(a, g)", None, (), env, functions=functions) == ("node",)
    assert equation_dims("rmse(a, g) + 1", None, (), env, functions=functions) == ()
    assert equation_dims("scale(a)", None, (), env, functions=functions) == ("time", "node")


CALLING_FUNCTIONS = """
rmse:
  equation: {rhs: "sqrt(mean((a - b)**2))"}
  arguments: {a: {}, b: {}}
loss:
  equation: {rhs: "rmse(p, q) + 1"}
  arguments: {p: {}, q: {}}
energy:
  equation: {rhs: "sum_axis(a * b, 0)"}
  arguments: {a: {}, b: {}}
weigh:
  equation: {rhs: "a * b"}
  arguments: {a: {}, b: {}}
"""

CALLING_OBSERVATIONS = """
fit:
  pipeline:
    - function: loss
      arguments: {p: {value: [1.0, 2.0]}, q: {value: [1.0, 3.0]}}
power:
  source: [x]
  pipeline:
    - name: power
      equation: {rhs: "energy(x, x)"}
"""


def test_a_step_calling_an_experiment_function_of_several_arguments_is_followed_through_its_body():
    """`energy(x, x)` sums over the leading axis, time, in the body of `energy`, so the step leaves the trajectory's variable and node axes."""
    assert observation_dims(hold_experiment(CALLING_FUNCTIONS, CALLING_OBSERVATIONS))["power"] == ("variable", "node")


@pytest.mark.backend_tvboptim
@pytest.mark.filterwarnings("error::sympy.utilities.exceptions.SymPyDeprecationWarning")
def test_a_function_whose_body_calls_another_experiment_function_renders_and_runs(observation_values):
    pytest.importorskip("tvboptim")
    observations = hold_experiment(CALLING_FUNCTIONS, CALLING_OBSERVATIONS).run("tvboptim", quiet=True).observations
    np.testing.assert_allclose(float(observation_values(observations.fit)), np.sqrt(0.5) + 1, rtol=1e-12)
    np.testing.assert_allclose(observation_values(observations.power), np.full(4, 4 * 2.0**2))


def test_a_call_the_follower_keeps_takes_the_axes_its_function_declares():
    """`fc` correlates the nodes of what it is passed over time, as its `output_dims` declares, so a call to it leaves the pair of node axes whatever its arguments carry; `fc1` declares none, so a call to it leaves axes no name describes."""
    from tvbo import Function

    corrcoef = {"module": "numpy", "name": "corrcoef"}
    functions = {
        "fc": Function(
            name="fc",
            callable=corrcoef,
            arguments={"a": {}, "b": {}},
            output_dims={"of": "a", "drop": ["time"], "pairwise": True},
        ),
        "fc1": Function(name="fc1", callable=corrcoef, arguments={"a": {}}),
    }
    env = {"a": ("time", "node")}
    assert equation_dims("fc(a, a)", None, (), env, functions=functions) == ("node_i", "node_j")
    assert equation_dims("fc(a, a) + 1", None, (), env, functions=functions) == ("node_i", "node_j")
    assert equation_dims("fc1(a)", None, (), env, functions=functions) is None


AXES_THROUGH_CALLS = {
    "different-axes": ([{"name": "prod", "equation": {"rhs": "weigh(x, sum_axis(x, time))"}}], np.full((4, 4), 2.0 * 4 * 2.0)),
    "axis-named-around-a-call": (
        [{"name": "total", "equation": {"rhs": "sum_axis(energy(x, x), variable)"}}],
        np.full(4, 4 * 2.0**2),
    ),
}


def _through(pipeline, functions=None):
    """`Hold` declaring :data:`CALLING_FUNCTIONS` and *functions* beside them, with one observation, `through`, of the trajectory computed by *pipeline*."""
    import yaml

    return hold_experiment(
        {**yaml.safe_load(CALLING_FUNCTIONS), **(functions or {})}, {"through": {"source": ["x"], "pipeline": pipeline}}
    )


def test_a_function_named_like_an_operation_reads_that_name_in_its_body_as_the_operation():
    """`subsample` in the body of a function of that name is the strided decimation the printer prints there, not a call back into the function, so a step calling the function keeps the trajectory's axes."""
    subsample = {"equation": {"rhs": "subsample(data, step - 1, step)"}, "arguments": {"data": {}, "step": {"value": 2}}}
    experiment = _through([{"function": "subsample"}], {"subsample": subsample})
    assert observation_dims(experiment)["through"] == ("time", "variable", "node")


def test_a_step_calling_an_experiment_function_on_an_earlier_steps_output_renders():
    """`weigh(x, level)` reads the trajectory beside its sum over time, an earlier step, and renders as the call computes it rather than leaving `weigh` unresolved."""
    level = {"name": "level", "equation": {"rhs": "sum_axis(x, time)"}}
    prod = {
        "name": "prod",
        "equation": {"rhs": "weigh(x, level)"},
        "arguments": {"x": {"value": "x"}, "level": {"value": "level"}},
    }
    assert "_prod = " in _through([level, prod]).render("tvboptim")


@pytest.mark.backend_tvboptim
@pytest.mark.parametrize("case", AXES_THROUGH_CALLS)
def test_an_equation_step_calling_an_experiment_function_computes_on_the_axes_the_call_leaves(case, observation_values):
    """`weigh(x, sum_axis(x, time))` multiplies the trajectory by its sum over time, laid by name; `sum_axis(energy(x, x), variable)` sums over the variable axis of what `energy` leaves once it has summed over time, not over the axis the trajectory holds there."""
    pytest.importorskip("tvboptim")
    pipeline, expected = AXES_THROUGH_CALLS[case]
    got = _through(pipeline).run("tvboptim", quiet=True).observations.through
    np.testing.assert_allclose(observation_values(got), expected)
