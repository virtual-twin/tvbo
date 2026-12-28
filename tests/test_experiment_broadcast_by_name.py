"""An experiment's equations combine their operands by axis name, as tvbo follows them, never by position.

An observation's axes are followed through what it computes (`observation_axes`), and the code the tvboptim backend renders computes on the axes so followed: a function called on a `(frequency,)` grid and a `(node,)` vector lays the two on `(frequency, node)`, at that call and at no other, and so does an equation stage over the same two observations and a monitor step that subtracts a per-time mean from a `(time, node)` trace. The laid axes come in the order the equation first names an operand that carries them, whatever the order of `source:`. The copy of a function laid for one call is printed as the function itself is, its equation parameters read as its own and each text argument the call gives in an axis position written there, and its name is refused where another function already goes by it. An operand that carries one axis name twice cannot be laid by name and is refused.
"""

import numpy as np
import pytest

from tvbo import SimulationExperiment
from tvbo.generate.backends.tvboptim.axes import observation_dims
from tvbo.generate.printing.code import render_expression
from tvbo.specify.elaboration.axis_pairing import broadcast_by_name
from tvbo.specify.equations.expression import parse_eq

GAMMA = 2.0
I_VALUE = 2.0
E_VALUE = 3.0

SPEC = f"""
label: Operands combined by name
dynamics:
  name: Decay
  parameters:
    k: {{value: [0.01, 0.02, 0.03], heterogeneous: true}}
  state_variables:
    x: {{equation: {{rhs: "-k * x"}}, initial_value: 8.0}}
network:
  label: Three
  number_of_nodes: 3
  nodes: [{{id: 0, label: A}}, {{id: 1, label: B}}, {{id: 2, label: C}}]
  edges: []
integration: {{method: euler, step_size: 1.0, duration: 20.0, unit: ms}}
execution: {{random_seed: 0, precision: float64}}
functions:
  cauchy:
    equation: {{rhs: "1.0 / (pi * gamma * (1.0 + ((freqs - f0) / gamma) ** 2))"}}
    arguments:
      freqs: {{}}
      f0: {{}}
      gamma: {{value: {GAMMA}}}
  deviation:
    equation: {{rhs: "a - m"}}
    arguments:
      a: {{}}
      m: {{}}
  scaled:
    equation: {{rhs: "I * E * (f - g)", parameters: {{I: {{value: {I_VALUE}}}, E: {{value: {E_VALUE}}}}}}}
    arguments:
      f: {{}}
      g: {{}}
  centre:
    equation: {{rhs: "u - mean(u, over)"}}
    arguments:
      u: {{}}
      over: {{value: time}}
observations:
  freqs:
    pipeline:
      - name: grid
        equation: {{rhs: "rfftfreq(8, 0.01)"}}
  level:
    source: [x]
    pipeline:
      - name: level
        equation: {{rhs: "mean(sum_axis(data, variable), time)"}}
  target:
    source: [freqs, level]
    pipeline:
      - function: cauchy
        arguments:
          freqs: {{value: freqs}}
          f0: {{value: level}}
  flipped:
    source: [freqs, level]
    pipeline:
      - function: cauchy
        arguments:
          freqs: {{value: level}}
          f0: {{value: freqs}}
  aligned:
    source: [freqs]
    pipeline:
      - function: cauchy
        arguments:
          freqs: {{value: freqs}}
          f0: {{value: freqs}}
  target_reversed:
    source: [level, freqs]
    pipeline:
      - function: cauchy
        arguments:
          freqs: {{value: freqs}}
          f0: {{value: level}}
  gap:
    source: [freqs, level]
    pipeline:
      - equation: {{rhs: "freqs - level"}}
  gap_reversed:
    source: [level, freqs]
    pipeline:
      - equation: {{rhs: "freqs - level"}}
  scaled:
    source: [freqs, level]
    pipeline:
      - function: scaled
        arguments:
          f: {{value: freqs}}
          g: {{value: level}}
  nodes:
    source: [x]
    pipeline:
      - name: nodes
        equation: {{rhs: "sum_axis(data, variable)"}}
  centred:
    source: [x]
    pipeline:
      - name: trace
        equation: {{rhs: "sum_axis(data, variable)"}}
      - name: per_time
        input: trace
        equation: {{rhs: "mean(data, node)"}}
      - function: deviation
        arguments:
          a: {{value: trace}}
          m: {{value: per_time}}
  centred_equation:
    source: [x]
    pipeline:
      - name: trace
        equation: {{rhs: "sum_axis(data, variable)"}}
      - name: per_time
        input: trace
        equation: {{rhs: "mean(data, node)"}}
      - name: residual
        equation: {{rhs: "a - m"}}
        arguments:
          a: {{value: trace}}
          m: {{value: per_time}}
  centred_text:
    source: [x]
    pipeline:
      - name: trace
        equation: {{rhs: "sum_axis(data, variable)"}}
      - function: centre
        arguments:
          u: {{value: trace}}
          over: {{value: node}}
"""


def _experiment(spec=SPEC):
    return SimulationExperiment.from_string(spec)


@pytest.fixture(scope="module")
def followed():
    """The axes :data:`SPEC`'s observations are followed to."""
    return observation_dims(_experiment())


@pytest.fixture(scope="module")
def code():
    """The tvboptim code :data:`SPEC` renders, without whitespace."""
    return "".join(_experiment().render("tvboptim").split())


def _cauchy(freqs, f0):
    return 1.0 / (np.pi * GAMMA * (1.0 + ((freqs - f0) / GAMMA) ** 2))


def test_each_combination_is_followed_to_the_axes_its_operands_carry_by_name(followed):
    assert followed["target"] == ("frequency", "node")
    assert followed["flipped"] == ("node", "frequency")
    assert followed["aligned"] == ("frequency",)
    assert followed["gap"] == ("frequency", "node")
    assert followed["scaled"] == ("frequency", "node")
    assert followed["centred"] == ("time", "node")
    assert followed["centred_equation"] == ("time", "node")
    assert followed["centred_text"] == ("time", "node")


def test_the_laid_axes_follow_the_order_the_equation_names_its_operands_not_the_order_of_its_sources(followed, code):
    assert followed["target_reversed"] == followed["target"] == ("frequency", "node")
    assert followed["gap_reversed"] == followed["gap"] == ("frequency", "node")
    assert "obs.gap=jnp.expand_dims(freqs,(1,))-level" in code
    assert "obs.gap_reversed=jnp.expand_dims(freqs,(1,))-level" in code


def test_a_function_copy_is_printed_as_the_function_is_its_equation_parameters_read_as_its_own(code):
    """``I`` and ``E`` are the function's parameters, not SymPy's imaginary unit and Euler's number, in the copy laid for a call as in the function."""
    generic = code.split("defscaled(", 1)[1].split("def", 1)[0]
    copy = code.split("defscaled__scaled_s0(", 1)[1].split("def", 1)[0]
    assert generic.startswith("f,g,I=2.0,E=3.0):return") and copy.startswith("f,g,I=2.0,E=3.0):return")
    assert copy == generic.replace("(f-g)", "(jnp.expand_dims(f,(1,))-g)")


def _with(functions="", observations=""):
    """:data:`SPEC` with the experiment functions *functions* and the observations *observations* added."""
    return SPEC.replace("observations:\n", f"{functions}observations:\n", 1) + observations


@pytest.mark.parametrize(
    ("functions", "observations", "name"),
    [
        (
            '  cauchy__target_s0:\n    equation: {rhs: "f - g"}\n    arguments: {f: {}, g: {}}\n',
            "",
            "cauchy__target_s0",
        ),
        (
            '  deviation__pair:\n    equation: {rhs: "a - m"}\n    arguments: {a: {}, m: {}}\n',
            "".join(
                f"  {name}:\n    source: [freqs, level]\n    pipeline:\n      - function: {function}\n        arguments: {{a: {{value: freqs}}, m: {{value: level}}}}\n"
                for name, function in [("pair__fit", "deviation"), ("fit", "deviation__pair")]
            ),
            "deviation__pair__fit_s0",
        ),
    ],
    ids=["a declared function", "another copy"],
)
def test_a_copy_whose_name_another_function_goes_by_is_refused_by_name(functions, observations, name):
    with pytest.raises(ValueError, match=f"named {name!r}"):
        _experiment(_with(functions, observations)).render("tvboptim")


def test_a_function_is_laid_at_each_call_on_the_axes_of_that_call_only(code):
    """The function keeps its own definition for a call whose arguments numpy already pairs by name, and each call on other axes calls a copy laid on them."""
    assert "defcauchy(freqs,f0,gamma=2.0):return1.0/(jnp.pi*gamma*(1.0+(freqs-f0)**2/gamma**2))" in code
    laid = "return1.0/(jnp.pi*gamma*(1.0+(jnp.expand_dims(freqs,(1,))-f0)**2/gamma**2))"
    assert f"defcauchy__target_s0(freqs,f0,gamma=2.0):{laid}" in code
    assert f"defcauchy__flipped_s0(freqs,f0,gamma=2.0):{laid}" in code
    assert "=cauchy__target_s0(freqs=_obs_data(obs.freqs),f0=_obs_data(obs.level))" in code
    assert "=cauchy__flipped_s0(freqs=_obs_data(obs.level),f0=_obs_data(obs.freqs))" in code
    assert "=cauchy(freqs=_obs_data(obs.freqs),f0=_obs_data(obs.freqs))" in code
    assert "defdeviation(a,m):returna-m" in code
    assert "_deviation=deviation__centred_s2(a=_trace,m=_per_time)" in code
    assert "_residual=_trace+jnp.expand_dims(-_per_time,(1,))" in code


def test_a_copy_computes_the_call_its_step_makes_each_text_argument_in_an_axis_position_written_there(code):
    """The step gives `over: node`, which stands in the axis position of `mean`, so the copy reduces over the node axis, whatever the function's own default."""
    assert 'defcentre__centred_text_s1(u,over="time"):returnu+jnp.expand_dims(-jnp.mean(u,1),(1,))' in code
    assert '_centre=centre__centred_text_s1(over="node",u=_trace)' in code


def test_a_text_argument_named_as_an_equation_parameter_stands_as_its_text():
    """The step's `over: variable` names the axis `sum_axis` reduces, over the parameter `over` its equation declares."""
    spec = _with(
        observations="""  summed:
    source: [x]
    pipeline:
      - name: total
        equation: {rhs: "sum_axis(data, over)", parameters: {over: {value: 1}}}
        arguments: {over: {value: variable}}
"""
    )
    assert observation_dims(_experiment(spec))["summed"] == ("time", "node")


@pytest.mark.parametrize(
    ("repeated", "dims"),
    [("a", {"a": ("node", "node"), "b": ("time",)}), ("b", {"a": ("time",), "b": ("node", "node")})],
    ids=["first", "second"],
)
def test_an_operand_carrying_one_axis_name_twice_is_refused_where_it_would_be_laid(repeated, dims):
    with pytest.raises(ValueError, match=f"`{repeated}` carries the axis name 'node' more than once"):
        broadcast_by_name(parse_eq("a + b", parameters=["a", "b"]), dims)


def test_an_observation_declared_on_one_axis_name_twice_is_refused_where_its_operands_are_laid():
    spec = _with(
        observations="""  square:
    source: [level]
    dims: [node, node]
    pipeline:
      - equation: {rhs: "outer(level, level)"}
  mixed:
    source: [square, freqs]
    pipeline:
      - equation: {rhs: "square - freqs"}
"""
    )
    with pytest.raises(ValueError, match="`square` carries the axis name 'node' more than once"):
        observation_dims(_experiment(spec))


def test_a_windowed_stage_has_a_reduction_kind_so_it_is_never_laid():
    """`_windowed_corr` hands a windowed stage the whole arrays, and every stage the windowed reducer replaces has a reduction kind that fixes its axes (`step_kind`), so no laid equation is recorded for it and it computes as declared."""
    from tvbo.generate.backends.tvboptim.streaming_reducers import _REGISTRY, is_windowed_reducer
    from tvbo.specify.elaboration.observation_axes import _PIPELINE_STEP_KINDS
    from tvbo.specify.elaboration.pipeline import by_identity

    windowed = [identity for identity in _REGISTRY["tvboptim"] if is_windowed_reducer(identity)]
    assert windowed and all(by_identity(_PIPELINE_STEP_KINDS, identity) for identity in windowed)


def test_an_expression_is_laid_on_the_axes_given_for_it():
    """One parameter carries the axes the operands are laid on, and laying follows from giving it."""
    axes = {"a": ("frequency",), "b": ("node",)}
    assert render_expression("a - b", format="jax", parameters=list(axes), laid_axes=axes) == "jnp.expand_dims(a, (1,)) - b"


@pytest.mark.parametrize(
    ("operands", "laid"),
    [
        ({"a": ("time", "node"), "b": ("node",)}, False),
        ({"a": ("frequency", "node"), "b": ("frequency",)}, True),
        ({"a": ("frequency",), "b": ("node",)}, True),
        ({"a": ("time", "node"), "b": ("node", "time")}, True),
    ],
)
def test_operands_are_laid_only_where_numpy_would_pair_them_otherwise_than_by_name(operands, laid):
    expr = parse_eq("a - b", parameters=list(operands))
    assert (broadcast_by_name(expr, operands) is not expr) is laid


def test_a_positional_expression_numpy_already_pairs_by_name_is_left_as_written():
    """Pille2026's soft peak frequency weights each frequency of a transposed spectrum and sums over the leading axis, which reads the axes in numpy's order."""
    expr = parse_eq("sum(transpose(f * transpose(w)), 0) / sum(w, 0)", parameters=["f", "w"])
    assert broadcast_by_name(expr, {"f": ("frequency",), "w": ("frequency", "node")}) is expr


def test_an_equation_with_an_operand_of_unknown_axes_beside_a_known_one_is_left_as_written():
    """``outer(level, 1)`` makes a column no name describes, which the author pairs with the frequencies by position, as a curated Cauchy density does."""
    spec = _with(
        observations="""  columns:
    source: [freqs, level]
    pipeline:
      - equation: {rhs: "freqs - outer(level, 1)"}
"""
    )
    experiment = _experiment(spec)
    assert "columns" not in observation_dims(experiment)
    code = "".join(experiment.render("tvboptim").split())
    assert "obs.columns=freqs-jnp.outer(level,1)" in code


@pytest.mark.backend_tvboptim
def test_the_run_computes_each_combination_on_the_axes_it_is_followed_to(observation_values):
    pytest.importorskip("tvboptim")
    obs = _experiment().run("tvboptim", quiet=True).observations
    freqs, level = observation_values(obs.freqs), observation_values(obs.level)
    trace = observation_values(obs.nodes)
    assert freqs.shape == (5,) and level.shape == (3,)
    np.testing.assert_allclose(observation_values(obs.target), _cauchy(freqs[:, None], level[None, :]), rtol=1e-15)
    np.testing.assert_allclose(observation_values(obs.flipped), _cauchy(level[:, None], freqs[None, :]), rtol=1e-15)
    np.testing.assert_allclose(observation_values(obs.aligned), _cauchy(freqs, freqs), rtol=1e-15)
    np.testing.assert_allclose(observation_values(obs.gap), freqs[:, None] - level[None, :], rtol=1e-15)
    np.testing.assert_array_equal(observation_values(obs.target_reversed), observation_values(obs.target))
    np.testing.assert_array_equal(observation_values(obs.gap_reversed), observation_values(obs.gap))
    np.testing.assert_allclose(
        observation_values(obs.scaled), I_VALUE * E_VALUE * (freqs[:, None] - level[None, :]), rtol=1e-15
    )
    residual = trace - trace.mean(axis=1, keepdims=True)
    np.testing.assert_allclose(observation_values(obs.centred), residual, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(observation_values(obs.centred_equation), residual, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(observation_values(obs.centred_text), residual, rtol=1e-12, atol=1e-15)
