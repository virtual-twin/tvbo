"""A stage of a monitor's pipeline (an observation of a state variable) binds what its declaration names, as a derived observation's stage does.

A literal argument of an `equation` stage or of a curated function named by `iri`, a number or a boolean, is a constant of the stage, an equation parameter of the same name taking precedence, and an equation parameter read with `used:` from another run's output is resolved when the code is rendered, as an argument's `used:` is, a scalar as its literal and an array as a staged module constant. Both were left unresolved in a pipeline of more than one stage, where only the equation's literal parameters and the names of earlier stages were bound, and a curated function after the first stage dropped its observation from the run without a word, its input argument counted as one without a value. A later stage is handed one series, so an argument it leaves without a value besides its input is refused.
"""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

pytest.importorskip("tvboptim")
scipy_signal = pytest.importorskip("scipy.signal")

from tvbo import SimulationExperiment, SimulationStudy
from tvbo.run.study.selection import runtime_experiment, select_experiments
from tvbo.specify.sources.study_layout import study_path

pytestmark = [pytest.mark.backend_tvboptim, pytest.mark.usefixtures("jax_float64")]

_FS = 1000.0
_NFFT = 256
GAIN = 0.75

_DYNAMICS = f"""
id: 1
dynamics:
  name: Rotor
  parameters:
    w: {{value: {2 * np.pi * 10.0 / 1000.0!r}}}
  state_variables:
    x: {{initial_value: 1.0, equation: {{rhs: "w * y"}}}}
    y: {{initial_value: 0.0, equation: {{rhs: "-w * x"}}}}
  output: [x]
integration: {{method: rk4, step_size: 1.0, duration: 2048.0, transient_time: 0.0, unit: ms}}
execution: {{random_seed: 0, precision: float64}}
"""

_LITERAL = (
    _DYNAMICS
    + f"""
observations:
  x_trace: {{source: [x], aggregation: none}}
  psd:
    source: [x]
    pipeline:
      - {{name: scaled, equation: {{rhs: "X * k"}}, arguments: {{k: {{value: 2.0}}}}}}
      - iri: tvbo:functions/WelchPSD
        arguments: {{fs: {{value: {_FS}}}, nperseg: {{value: {_NFFT}}}, noverlap: {{value: 0}}, nfft: {{value: {_NFFT}}}}}
"""
)

_GAIN_REF = "{used: {experiment: 7, output: observation__gain}}"

_BOUND = {
    "equation-parameter": f'{{name: taper, equation: {{rhs: "X * n", parameters: {{n: {_GAIN_REF}}}}}}}',
    "stage-argument": f'{{name: taper, equation: {{rhs: "X * n"}}, arguments: {{n: {_GAIN_REF}}}}}',
}
"""The first stage of a two-stage monitor, its `n` read from Exp 7's stored gain on its equation or among its arguments."""


def _values(observation):
    return np.squeeze(np.asarray(getattr(observation, "data", observation)))


def test_literal_arguments_of_each_stage_are_its_constants():
    """An equation stage's `k` and a curated WelchPSD's `fs`, `nperseg`, `noverlap` and `nfft` are bound: the monitor gives the Welch spectrum of twice the trace."""
    observed = SimulationExperiment.from_string(_LITERAL).run("tvboptim", quiet=True).observations
    _, want = scipy_signal.welch(2.0 * _values(observed.x_trace), fs=_FS, window="hann", nperseg=_NFFT, noverlap=0, nfft=_NFFT)
    np.testing.assert_allclose(_values(observed.psd), want, rtol=1e-6, atol=1e-12)


def _bound_experiment(tmp_path, stage, gain, source="x"):
    """Exp 1 of a study whose observation `tapered` of *source* runs *stage*, with Exp 7's stored gain *gain* in the study's results: a monitor of the state variable `x` by default, which halves after the stage, or a derived observation of `x_trace`, whose one `equation` stage is its whole value."""
    halved = '\n      - {name: halved, equation: {rhs: "X / 2"}}' if source == "x" else ""
    (tmp_path / "dataset_description.json").write_text('{"Name": "Toy", "BIDSVersion": "1.9.0"}')
    observations = f"""
observations:
  x_trace: {{source: [x], aggregation: none}}
  tapered:
    source: [{source}]
    pipeline:
      - {stage}{halved}
"""
    body = "\n".join("    " + line if line else line for line in (_DYNAMICS.strip() + observations).splitlines())
    spec = tmp_path / "Toy.yaml"
    spec.write_text("tvbo_class: SimulationStudy\ntitle: Toy\nexperiments:\n  - " + body[4:] + "\n")
    results = study_path("results", root=tmp_path)
    results.mkdir(parents=True)
    gain = np.asarray(gain)
    xr.Dataset({"observation__gain": (("node",)[: gain.ndim], gain)}).to_netcdf(
        results / "exp-7_model-Rotor_result.h5", engine="h5netcdf"
    )
    study = SimulationStudy.from_file(str(spec))
    return runtime_experiment(study, select_experiments(study, "1")[0])


@pytest.mark.parametrize("stage", _BOUND.values(), ids=_BOUND.keys())
def test_a_stage_value_read_from_another_run_is_resolved(tmp_path, stage):
    """`n: {used: {experiment: 7, ...}}` on the first stage takes Exp 7's stored gain, and the script carries it as the literal it is."""
    experiment = _bound_experiment(tmp_path, stage, GAIN)
    with experiment.arguments_bound():
        assert repr(GAIN) in experiment.render("tvboptim")
        observed = experiment.run("tvboptim", quiet=True).observations
    np.testing.assert_allclose(_values(observed.tapered), GAIN * _values(observed.x_trace) / 2, rtol=1e-12)


@pytest.mark.parametrize("source", ["x", "x_trace"], ids=["monitor", "derived"])
@pytest.mark.parametrize("stage", _BOUND.values(), ids=_BOUND.keys())
def test_a_stage_array_read_from_another_run_is_a_staged_constant(tmp_path, stage, source):
    """An `n` that reads a per-node gain is staged as the module constant the script reads it into, as an argument's array is, and the observation takes it, whether it reads a state variable or another observation."""
    experiment = _bound_experiment(tmp_path, stage, [GAIN], source)
    with experiment.arguments_bound():
        (staged,) = experiment.staged_arrays()
        assert f"{staged.name} = " in experiment.render("tvboptim")
        observed = experiment.run("tvboptim", quiet=True).observations
    want = GAIN * _values(observed.x_trace) / (2 if source == "x" else 1)
    np.testing.assert_allclose(_values(observed.tapered), want, rtol=1e-12)


def test_an_equation_parameter_keeps_its_own_value_after_the_block(tmp_path):
    """A parameter that declares a `value` beside its `used:` is refused when bound, and comes out of the block with both as declared."""
    stage = '{name: taper, equation: {rhs: "X * n", parameters: {n: {value: 1.0, used: {experiment: 7, output: observation__gain}}}}}'
    experiment = _bound_experiment(tmp_path, stage, GAIN)
    ((_, parameter),) = experiment.bound_arguments()
    ref = parameter.used
    with pytest.raises(ValueError, match="mutually exclusive"), experiment.arguments_bound():
        pass
    assert (parameter.value, parameter.used) == (1.0, ref)


@pytest.mark.parametrize("source", ["x", "x_trace"], ids=["monitor", "derived"])
def test_a_bool_argument_of_an_equation_stage_is_a_constant(source):
    """`flag: {value: true}` beside `X * 2` is a literal of the stage, as `rowvar: false` is of a curated FC, whether the stage reads a state variable or another observation."""
    spec = (
        _DYNAMICS
        + f"""
observations:
  x_trace: {{source: [x], aggregation: none}}
  doubled:
    source: [{source}]
    pipeline: [{{name: scale, equation: {{rhs: "X * 2"}}, arguments: {{flag: {{value: true}}}}}}]
"""
    )
    observed = SimulationExperiment.from_string(spec).run("tvboptim", quiet=True).observations
    np.testing.assert_allclose(_values(observed.doubled), 2 * _values(observed.x_trace), rtol=1e-12)


def _combo(stages, source="x"):
    """The experiment with the observation `combo` of *source* running the pipeline *stages*, and the trace `x_trace`."""
    pipeline = "".join(f"\n      - {stage}" for stage in stages)
    return SimulationExperiment.from_string(
        _DYNAMICS
        + f"\nobservations:\n  x_trace: {{source: [x], aggregation: none}}\n  combo:\n    source: [{source}]\n    pipeline:{pipeline}\n"
    )


_SCALED = '{name: scaled, equation: {rhs: "X * 2"}}'


_HALVED = '{name: halved, equation: {rhs: "X / 2"}}'


@pytest.mark.parametrize(
    ("arguments", "refused"),
    [("{X: {}, a: {}}", r"\['X', 'a'\]"), ("{a: {}}", r"\['a'\]")],
    ids=["two-inputs", "beside-the-implicit-input"],
)
def test_a_later_stage_argument_without_a_value_is_refused(arguments, refused):
    """A later stage is handed one series, the output of the stage before, which its one input takes: `X` and `a` both left without a value, or `a` left without one beside the `X` its equation reads, are refused by name instead of reading the series twice. With no step before the one before it, the refusal names none to bind, since binding the step before would read its series twice."""
    experiment = _combo([_SCALED, f'{{name: mix, equation: {{rhs: "X + a"}}, arguments: {arguments}}}'])
    with pytest.raises(
        ValueError,
        match=rf"'combo'.*'mix'.*{refused}.*one series.*which its one input takes, and every other argument needs a value of its own\. Give",
    ) as refusal:
        experiment.run("tvboptim", quiet=True)
    assert "value: scaled" not in str(refusal.value)


@pytest.mark.parametrize(("first", "hint"), [(_SCALED, True), ('{equation: {rhs: "X * 2"}}', False)], ids=["named", "unnamed"])
def test_the_refusal_names_a_step_before_the_one_before_where_one_is_named(first, hint):
    experiment = _combo([first, _HALVED, '{name: mix, equation: {rhs: "X + a"}, arguments: {a: {}}}'])
    with pytest.raises(ValueError, match=r"'combo'.*'mix'.*\['a'\]") as refusal:
        experiment.run("tvboptim", quiet=True)
    assert ("an earlier step's output is bound by naming it, as in `a: {value: scaled}`" in str(refusal.value)) is hint


@pytest.mark.parametrize("source", ["x", "x_trace"], ids=["monitor", "derived"])
def test_a_first_stage_argument_without_a_value_is_refused(source):
    """The first stage of an observation with a source is handed that one series, so `a` left without a value beside the `X` its equation reads is refused by name, where it was bound to the same series and gave twice the trace."""
    with pytest.raises(ValueError, match=r"'combo'.*'mix'.*\['a'\].*one series"):
        _combo(['{name: mix, equation: {rhs: "X + a"}, arguments: {a: {}}}'], source).run("tvboptim", quiet=True)


def test_an_earlier_step_is_bound_by_naming_it():
    """`a: {value: scaled}` on the third stage binds the output of the first, `scaled`, as the refusal advises: `X + a` after `X * 2` and `X / 2` is three times the trace."""
    observed = _combo([_SCALED, _HALVED, '{name: mix, equation: {rhs: "X + a"}, arguments: {a: {value: scaled}}}']).run(
        "tvboptim", quiet=True
    )
    np.testing.assert_allclose(_values(observed.observations.combo), 3 * _values(observed.observations.x_trace), rtol=1e-12)
