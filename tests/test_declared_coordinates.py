"""`coords:` labels an output axis that no input labels: keyed by the axis's name, each an `equation` evaluated once, over the analysis's arguments and literals, to one label per entry of that axis.

It is declared on an analysis, on a step or output of its procedure, and on an observation, whose equation reads literals only. A coordinate whose length differs from the axis, one on an axis no output carries or that its inputs already label, one that is not one-dimensional and one reading a name that is no argument are refused by name, rather than the labels being dropped or the axis keeping a coordinate the declaration contradicts.
"""

import numpy as np
import pytest
import xarray as xr

pytest.importorskip("jax")

from tvbo.run.analysis import analysis_io
from tvbo.specify.datamodel import Analysis

SPECTRUM = xr.DataArray(np.arange(10.0).reshape(5, 2), dims=["frequency", "node"], coords={"node": ["a", "b"]})
FREQUENCY = {"frequency": {"equation": {"rhs": "rfftfreq(nperseg, 1 / rate)"}}}
SETTINGS = {"nperseg": 8, "rate": 100.0}


def _analysis(coords=FREQUENCY, rhs="spectrum * 2", **slots):
    return Analysis(
        name="scaled",
        execution={"backend": "tvboptim", "precision": "float64"},
        equation={"rhs": rhs},
        coords=coords,
        **slots,
    )


def _procedure(steps, output, **slots):
    return Analysis(
        name="summary",
        execution={"backend": "tvboptim", "precision": "float64"},
        procedure={"steps": steps, "output": output},
        **slots,
    )


def test_an_analysis_output_axis_takes_its_declared_coordinate():
    """`frequency` is labelled `rfftfreq(nperseg, 1 / rate)` of the analysis's own arguments, which nothing else reads, and the node labels the input carries stay."""
    out = analysis_io._evaluate(_analysis(), {"spectrum": SPECTRUM, **SETTINGS}, None)["observation__scaled"]
    np.testing.assert_array_equal(out["frequency"].values, np.fft.rfftfreq(8, 1 / 100.0))
    assert list(out["node"].values) == ["a", "b"]
    np.testing.assert_array_equal(out.values, 2 * SPECTRUM.values)


def test_a_procedure_output_takes_its_declared_coordinate():
    output = {"bold": {"equation": {"rhs": "spectrum + 1"}, "coords": {"frequency": {"equation": {"rhs": "tr * arange(5)"}}}}}
    out = analysis_io._render(_procedure({}, output), {"spectrum": SPECTRUM, "tr": 0.72})
    np.testing.assert_allclose(out["bold"]["frequency"].values, 0.72 * np.arange(5), rtol=0, atol=0)


def test_a_procedure_step_coordinate_is_carried_to_the_steps_after_it():
    steps = {"own": {"equation": {"rhs": "spectrum * 2"}, "coords": FREQUENCY}}
    out = analysis_io._render(
        _procedure(steps, {"halved": {"equation": {"rhs": "own / 2"}}}), {"spectrum": SPECTRUM, **SETTINGS}
    )
    np.testing.assert_array_equal(out["halved"]["frequency"].values, np.fft.rfftfreq(8, 1 / 100.0))


@pytest.mark.parametrize(
    ("coords", "kwargs", "match"),
    [
        (FREQUENCY, {"nperseg": 16, "rate": 100.0}, r"coordinate 'frequency': holds 9 labels where the axis has 5"),
        (
            {"segment": {"equation": {"rhs": "arange(5)"}}},
            {},
            r"coordinate 'segment': labels an axis no output carries \(they carry \['frequency', 'node'\]\)",
        ),
        ({"node": {"equation": {"rhs": "arange(2)"}}}, {}, r"coordinate 'node': labels an axis its inputs already label"),
        (
            {"frequency": {"equation": {"rhs": "rate"}}},
            {"rate": 100.0},
            r"coordinate 'frequency': is 0-dimensional; a coordinate is one label per entry",
        ),
        (
            {"frequency": {"equation": {"rhs": "arange(n)"}}},
            {},
            r"coordinate 'frequency': reads \['n'\], which name no argument",
        ),
    ],
    ids=["length", "absent-axis", "labelled-axis", "not-one-dimensional", "unknown-name"],
)
def test_a_coordinate_that_cannot_label_its_axis_is_refused(coords, kwargs, match):
    with pytest.raises(ValueError, match=r"analysis 'scaled'.*" + match):
        analysis_io._evaluate(_analysis(coords), {"spectrum": SPECTRUM, **kwargs}, None)


def test_a_coordinate_on_a_call_step_that_is_no_output_is_refused():
    steps = {
        "own": {
            "type": "call",
            "callable": {"module": "numpy", "name": "asarray"},
            "arguments": {"a": {"of": "spectrum"}},
            "coords": FREQUENCY,
        }
    }
    with pytest.raises(
        ValueError, match=r"procedure steps 'own': declares `coords`.*a `call` step that is no output is never stored"
    ):
        analysis_io._render(_procedure(steps, {"out": {"equation": {"rhs": "own"}}}), {"spectrum": SPECTRUM, **SETTINGS})


def test_a_coordinate_beside_a_table_is_refused():
    analysis = Analysis(
        name="sheet",
        table={"source": "sheet.csv", "variables": [{"name": "x", "dims": ["row"]}]},
        coords={"row": {"equation": {"rhs": "arange(3)"}}},
    )
    with pytest.raises(ValueError, match=r"`coords`"):
        analysis_io._refuse_beside(analysis)


_ROTOR = f"""
id: 1
dynamics:
  name: Rotor
  parameters:
    w: {{value: {2 * np.pi * 10.0 / 1000.0!r}}}
  state_variables:
    x: {{initial_value: 1.0, equation: {{rhs: "w * y"}}}}
    y: {{initial_value: 0.0, equation: {{rhs: "-w * x"}}}}
  output: [x]
integration: {{method: rk4, step_size: 1.0, duration: 1024.0, transient_time: 0.0, unit: ms}}
execution: {{random_seed: 0, precision: float64}}
observations:
  psd:
    source: [x]
    pipeline:
      - iri: tvbo:functions/WelchPSD
        arguments: {{fs: {{value: 1000.0}}, nperseg: {{value: 256}}, noverlap: {{value: 0}}, nfft: {{value: 256}}}}
    coords: {{frequency: {{equation: {{rhs: "{{rhs}}"}}}}}}
"""


@pytest.mark.backend_tvboptim
@pytest.mark.usefixtures("jax_float64")
def test_an_observation_axis_takes_its_declared_coordinate_in_the_container(tmp_path):
    pytest.importorskip("tvboptim")
    from tvbo import SimulationExperiment

    experiment = SimulationExperiment.from_string(_ROTOR.replace("{rhs}", "rfftfreq(256, 1 / 1000)"))
    experiment.run("tvboptim", quiet=True).save(tmp_path)
    (h5,) = tmp_path.glob("*.h5")
    with xr.open_dataset(h5, engine="h5netcdf") as ds:
        np.testing.assert_array_equal(ds["observation__psd"]["frequency"].values, np.fft.rfftfreq(256, 1e-3))


@pytest.mark.backend_tvboptim
@pytest.mark.usefixtures("jax_float64")
def test_an_observation_coordinate_of_another_length_is_refused(tmp_path):
    pytest.importorskip("tvboptim")
    from tvbo import SimulationExperiment

    result = SimulationExperiment.from_string(_ROTOR.replace("{rhs}", "arange(10)")).run("tvboptim", quiet=True)
    with pytest.raises(ValueError, match=r"observation 'psd', coordinate 'frequency': holds 10 labels where the axis has 129"):
        result.save(tmp_path)


@pytest.mark.parametrize(
    ("rhs", "match"),
    [
        ("arange(n)", r"observation 'psd', coordinate 'frequency': reads \['n'\]"),
        ("outer(arange(2), arange(3))", r"observation 'psd', coordinate 'frequency': is 2-dimensional"),
    ],
)
def test_an_observation_coordinate_that_cannot_be_evaluated_is_refused_before_the_run(rhs, match):
    """An observation's coordinates read literals only, so they are evaluated where the experiment is elaborated (`elaborate`), and one that cannot be is refused before any simulation, not when the container is written."""
    from tvbo import SimulationExperiment

    experiment = SimulationExperiment.from_string(_ROTOR.replace("{rhs}", rhs))
    with pytest.raises(ValueError, match=match):
        experiment.elaborate()


STATES = xr.DataArray([6, 2, 4], dims=["model"], coords={"model": ["c", "a", "b"]})
RATIO = xr.DataArray([1.0, 2.0, 3.0], dims=["model"], coords={"model": ["a", "b", "c"]})


def test_a_coordinate_that_is_no_dimension_is_joined_on_the_labels_of_its_axis():
    """`n_state_vars` lies along `model`; its argument labels the models in another order, and it is joined on those labels, not laid by position."""
    analysis = _analysis(coords={"n_state_vars": {"equation": {"rhs": "states"}, "dim": "model"}}, rhs="ratio * 2")
    out = analysis_io._evaluate(analysis, {"ratio": RATIO, "states": STATES}, None)
    variable = next(iter(out.data_vars.values()))
    assert variable["n_state_vars"].dims == ("model",)
    np.testing.assert_array_equal(variable["n_state_vars"].values, [2, 4, 6])


@pytest.mark.parametrize(
    ("states", "match"),
    [
        (STATES.sel(model=["a", "b"]), r"coordinate 'n_state_vars': holds no value for the labels \['c'\] of `model`"),
        (
            xr.DataArray([6, 2, 4], dims=["model"]),
            r"coordinate 'n_state_vars': lies along `model` and reads nothing labelled along it",
        ),
    ],
    ids=["missing-label", "unlabelled"],
)
def test_a_joined_coordinate_that_cannot_be_joined_is_refused(states, match):
    analysis = _analysis(coords={"n_state_vars": {"equation": {"rhs": "states"}, "dim": "model"}}, rhs="ratio * 2")
    with pytest.raises(ValueError, match=match):
        analysis_io._evaluate(analysis, {"ratio": RATIO, "states": states}, None)


@pytest.mark.parametrize(
    ("rhs", "kwargs", "match"),
    [
        (
            "slice_axis(states, 0, 0, 2)",
            {"states": STATES},
            r"coordinate 'n_state_vars': holds 2 values where `model` has the 3 labels of `states`",
        ),
        (
            "states + counts",
            {"states": STATES, "counts": STATES.sortby("model")},
            r"coordinate 'n_state_vars': reads \['counts', 'states'\], which label `model` differently",
        ),
    ],
    ids=["shortened", "labelled-differently"],
)
def test_a_joined_coordinate_whose_value_does_not_match_its_labels_is_refused(rhs, kwargs, match):
    """The value is joined entry by entry on the labels of what it reads, so it holds one value per label, and the arguments it reads label its axis alike."""
    analysis = _analysis(coords={"n_state_vars": {"equation": {"rhs": rhs}, "dim": "model"}}, rhs="ratio * 2")
    with pytest.raises(ValueError, match=match):
        analysis_io._evaluate(analysis, {"ratio": RATIO, **kwargs}, None)


NAMES = xr.DataArray(["six", "two", "four"], dims=["model"], coords={"model": ["c", "a", "b"]})
KIND = {"kind": {"equation": {"rhs": "names"}, "dim": "model"}}


@pytest.mark.parametrize("holder", ["analysis", "output", "step"])
def test_an_argument_only_a_coordinate_reads_is_no_operand(holder):
    """`names` holds text and only the coordinate `kind` reads it, so it labels the result and never reaches the expression's kernel, its frame of dims or the labelled-beside-unlabelled check as an operand; the step's result is read by the output after it."""
    kwargs = {"ratio": RATIO, "names": NAMES}
    if holder == "step":
        steps = {"own": {"equation": {"rhs": "ratio * 2"}, "coords": KIND}}
        out = analysis_io._render(_procedure(steps, {"o": {"equation": {"rhs": "own + 1"}}}), kwargs)["o"]
        np.testing.assert_array_equal(out.values, [3.0, 5.0, 7.0])
        return
    if holder == "analysis":
        out = next(iter(analysis_io._evaluate(_analysis(coords=KIND, rhs="ratio * 2"), kwargs, None).data_vars.values()))
    else:
        out = analysis_io._render(_procedure({}, {"o": {"equation": {"rhs": "ratio * 2"}, "coords": KIND}}), kwargs)["o"]
    assert out["kind"].values.tolist() == ["two", "four", "six"]
    np.testing.assert_array_equal(out.values, [2.0, 4.0, 6.0])
