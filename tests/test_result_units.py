"""A result container states the unit of each array it holds, and a figure prints that unit behind the name its spec gives an axis.

The unit is the one the study declares: a parameter's, a state's, an observation's, the clock's ``unit``, an analysis's ``units``. A figure states none, so a label and the numbers beside it cannot disagree. A container written without its units is answered from the study around it.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
import xarray as xr
import yaml

import tvbo.specify.datamodel.pydantic as P
from tvbo.report.figures.containers import reading_containers, used_ref
from tvbo.report.figures.registry import register_panel, register_transform
from tvbo.report.figures.script import build_context, render
from tvbo.run.results import units as result_units
from tvbo.run.results.io import write_container

EXPERIMENT = {
    "id": 1,
    "dynamics": {
        "name": "M",
        "parameters": {"p": {"value": 0.0, "unit": "per_s"}, "C": {"value": 1.0}},
        "state_variables": {"v": {"unit": "mV"}},
    },
    "network": {"coupling": {"fast": {"parameters": {"C": {"value": 2.0, "unit": "nA"}}}}},
    "integration": {"method": "Heun", "step_size": 1.0, "unit": "ms"},
    "events": {"stim": {"parameters": {"onset": {"value": 2.0, "unit": "s"}}}},
    "observations": {
        "trace": {"source": ["v"], "aggregation": "none"},
        "average": {"source": ["trace"], "aggregation": "mean"},
        "spread": {"source": ["v"], "aggregation": "variance"},
        "peak": {"source": ["v"], "pipeline": [{"name": "peak"}], "unit": "Hz"},
        "score": {"source": ["v"], "pipeline": [{"name": "score"}]},
    },
}


@pytest.fixture(autouse=True)
def _fresh():
    """Each test's study is read anew, and the figures it leaves open are closed."""
    for cached in (
        result_units._recipes,
        result_units._declared,
        result_units._declared_units,
        result_units._stored_units,
        result_units._axes,
    ):
        cached.cache_clear()
    yield
    plt.close("all")


@pytest.fixture
def study(tmp_path):
    """A study with one run and one analysis of it, both stored without their units, as containers written before units were stored are."""
    (tmp_path / "dataset_description.json").write_text("{}")
    recipe = {
        "citekey": "S",
        "experiments": [EXPERIMENT],
        "analyses": {
            "spectrum": {"units": {"peak": "Hz"}, "arguments": {"x": {"used": {"experiment": 1, "output": "average"}}}}
        },
    }
    (tmp_path / "S.yaml").write_text(yaml.safe_dump(recipe))
    results = tmp_path / "derivatives" / "tvbo"
    results.mkdir(parents=True)
    (results / "dataset_description.json").write_text("{}")
    time = np.arange(0.0, 5000.0, 1000.0)
    run = xr.Dataset({"trace": (("p", "time"), np.ones((2, 5)))}, coords={"p": [0.0, 1.0], "time": time})
    write_container(run, results / "exp-1_model-M_result.h5")
    (results / "exp-1_model-M_result.yaml").write_text(yaml.safe_dump(EXPERIMENT))
    write_container(
        xr.Dataset({"observation__peak": ("p", [1.0, 2.0])}, coords={"p": [0.0, 1.0]}), results / "ana-spectrum_result.h5"
    )
    return tmp_path


def _render(root, used, encoding, theme=None, kind="cartesian", **panel):
    """One panel drawing *used* through *encoding* in the study at *root*."""
    layer = P.Layer(used=P.DataRef(**used), encoding=P.Encoding(**encoding))
    drawn = P.Panel(panel_key="a", kind=kind, layers=[layer], **panel)
    theme = P.Theme(unit_format=" [{}]") if theme is None else theme
    figure = P.Figure(name="units", layout="a", panel_numbers=False, theme=theme, panels={"a": drawn})
    return render(figure, str(root), str(root / "out.png"))


def test_an_observation_takes_its_source_unit_only_where_it_keeps_it():
    units = result_units.experiment_units(EXPERIMENT)
    assert {k: units[k] for k in EXPERIMENT["observations"]} == {
        "trace": "mV",
        "average": "mV",
        "spread": None,
        "peak": "Hz",
        "score": None,
    }


def test_a_name_that_declares_no_unit_does_not_borrow_another_quantity_of_that_name():
    """The model's ``C`` has no unit and the coupling's has one: each name answers for its own."""
    units = result_units.experiment_units(EXPERIMENT)
    assert result_units.named_unit(units, "C") is None
    assert result_units.named_unit(units, "fast.C") == "nA"
    assert result_units.named_unit(units, "optimization__fit__observation__peak") == "Hz"
    assert result_units.named_unit(units, "p[0]") == "per_s"


def test_an_undeclared_clock_has_no_unit():
    """The simulator runs it in ms; a label must not say so in the study's name."""
    silent = {**EXPERIMENT, "integration": {"method": "Heun", "step_size": 1.0}}
    assert result_units.experiment_units(silent)["time"] is None


def test_the_writer_states_the_unit_on_every_array_and_xarray_reads_the_numbers_as_stored(tmp_path):
    ds = xr.Dataset({"trace": ("time", [1.0, 2.0])}, coords={"time": [0.0, 1.0]})
    write_container(ds, tmp_path / "r.h5", units=result_units.experiment_units(EXPERIMENT))
    with xr.open_dataset(tmp_path / "r.h5", engine="h5netcdf") as stored:
        assert stored.trace.attrs["units"] == "mV" and stored.time.attrs["units"] == "ms"
        assert stored.time.dtype == float
    assert "units" not in ds.trace.attrs


def test_a_container_without_units_is_answered_by_its_study(study):
    results = study / "derivatives" / "tvbo"
    run, spectrum = results / "exp-1_model-M_result.h5", results / "ana-spectrum_result.h5"
    assert [result_units.unit_of(run, name) for name in ("time", "p", "trace")] == ["ms", "per_s", "mV"]
    assert result_units.unit_of(spectrum, "peak") == "Hz"
    assert result_units.unit_of(spectrum, "p") == "per_s", "a coordinate keeps the unit of the input it came from"


def test_the_label_names_the_quantity_and_the_specification_its_unit(study):
    used = {"experiment": 1, "output": "trace", "sel": {"p": P.Argument(name="p", value=0.0)}}
    ax = _render(study, used, {"x": "time"}, xlabel="Time", ylabel="Potential").axes[0]
    assert (ax.get_xlabel(), ax.get_ylabel()) == ("Time [ms]", "Potential [mV]")
    ax = _render(study, used, {"x": "time"}, xlabel="", ylabel="Potential", theme=P.Theme()).axes[0]
    assert (ax.get_xlabel(), ax.get_ylabel()) == ("", "Potential")


def test_a_heatmap_and_its_bar_take_their_units(study):
    fig = _render(
        study,
        {"experiment": 1, "output": "trace"},
        {"x": "time", "y": "p"},
        kind="heatmap",
        ylabel="Input",
        colorbar=P.Colorbar(label="Potential"),
    )
    ax, bar = fig.axes
    assert ax.get_ylabel() == "Input [1/s]"
    assert "Potential [mV]" in (bar.get_ylabel(), bar.get_xlabel(), bar.get_title())


def test_a_channel_is_shown_in_another_unit_from_an_origin_the_run_declares(study):
    """Time stored in ms, read in s from an onset the event declares in s."""
    used = {"experiment": 1, "output": "trace", "sel": {"p": P.Argument(name="p", value=0.0)}}
    ax = _render(study, used, {"x": "time", "display": {"x": {"unit": "s", "origin": "stim.onset"}}}, xlabel="Time").axes[0]
    np.testing.assert_allclose(ax.lines[0].get_xdata(), [-2.0, -1.0, 0.0, 1.0, 2.0])
    assert ax.get_xlabel() == "Time [s]"


@pytest.mark.parametrize(
    ("display", "message"),
    [
        ({}, "state the `unit`"),
        ({"unit": "s", "factor": 2.0}, "one of the two"),
        ({"unit": "mV"}, "does not convert"),
        ({"origin": "stim.offset"}, "declares no number"),
    ],
)
def test_a_display_the_declarations_cannot_carry_is_refused(study, display, message):
    with pytest.raises(ValueError, match=message):
        _render(study, {"experiment": 1, "output": "trace"}, {"x": "time", "display": {"x": display}})


def test_a_quantity_without_a_unit_is_dimensionless(study):
    """`score` declares no unit: it prints none, is shown in percent when asked, and never in seconds."""
    path = study / "derivatives" / "tvbo" / "exp-1_model-M_result.h5"
    write_container(xr.Dataset({"score": ("p", [0.1, 0.2])}, coords={"p": [0.0, 1.0]}), path)
    used = {"experiment": 1, "output": "score"}
    assert _render(study, used, {"x": "p"}, ylabel="Score").axes[0].get_ylabel() == "Score"
    ax = _render(study, used, {"x": "p", "display": {"y": {"unit": "percent"}}}, ylabel="Score").axes[0]
    np.testing.assert_allclose(ax.lines[0].get_ydata(), [10.0, 20.0])
    assert ax.get_ylabel() == "Score [%]"
    with pytest.raises(ValueError, match="does not convert"):
        _render(study, used, {"x": "p", "display": {"y": {"unit": "s"}}})


def test_a_transformed_layer_prints_a_unit_only_where_its_display_keeps_one(study):
    """A transform may turn a coordinate into a ratio, so neither axis keeps its declared unit unasked."""

    @register_transform("relative_time")
    def relative_time(array):
        return array.assign_coords(time=array.time / 1000.0)

    used = {"experiment": 1, "output": "trace", "sel": {"p": P.Argument(name="p", value=0.0)}, "transform": "relative_time"}
    ax = _render(study, used, {"x": "time", "display": {"y": {"unit": "mV"}}}, xlabel="Fraction", ylabel="Potential").axes[0]
    assert (ax.get_xlabel(), ax.get_ylabel()) == ("Fraction", "Potential [mV]")


def test_a_custom_panel_takes_the_unit_of_the_layer_that_encodes_the_channel(study):
    """Its first layer may only hand the drawer a list, such as the names of the studies on the axis."""
    register_panel("bare")(lambda fig, ax, ctx: None)
    used = P.DataRef(experiment=1, output="trace")
    layers = [P.Layer(used=used), P.Layer(used=used, encoding=P.Encoding(y="trace"))]
    panel = P.Panel(panel_key="a", kind="custom", render="bare", layers=layers, ylabel="Potential")
    figure = P.Figure(name="c", layout="a", panel_numbers=False, theme=P.Theme(unit_format=" [{}]"), panels={"a": panel})
    assert render(figure, str(study), str(study / "out.png")).axes[0].get_ylabel() == "Potential [mV]"


def test_a_custom_drawer_is_handed_the_unit_text_of_what_its_layers_encode(study):
    """The engine labels the panel's own axes; the axes a drawer makes itself are labelled by the drawer."""
    handed = []
    register_panel("own_axes")(lambda fig, ax, ctx: handed.extend(layer["unit_text"] for layer in ctx["layers"]))
    seconds = P.Encoding(x="time", y="trace", display={"x": P.DisplayScale(channel="x", unit="s")})
    used = P.DataRef(experiment=1, output="trace")
    panel = P.Panel(
        panel_key="a", kind="custom", render="own_axes", layers=[P.Layer(used=used, encoding=seconds), P.Layer(used=used)]
    )
    for theme, expected in ((P.Theme(unit_format=" [{}]"), {"x": " [s]", "y": " [mV]"}), (P.Theme(), {"x": "", "y": ""})):
        handed.clear()
        render(
            P.Figure(name="c", layout="a", panel_numbers=False, theme=theme, panels={"a": panel}),
            str(study),
            str(study / "out.png"),
        )
        assert handed == [expected, {}]


def test_a_rescaled_quantity_prints_no_unit(study):
    used = {"experiment": 1, "output": "trace", "sel": {"p": P.Argument(name="p", value=0.0)}}
    ax = _render(study, used, {"x": "time", "display": {"x": {"factor": 0.5}}}, xlabel="Time").axes[0]
    assert ax.get_xlabel() == "Time"


def test_a_blank_label_prints_no_unit(study):
    used = {"experiment": 1, "output": "trace", "sel": {"p": P.Argument(name="p", value=0.0)}}
    ax = _render(study, used, {"x": "time"}, xlabel="Time", ylabel=" ").axes[0]
    assert not ax.get_ylabel().strip()


def _time_panel(experiment, **display):
    layer = P.Layer(
        used=P.DataRef(experiment=experiment, output="trace"), encoding=P.Encoding(x="time", display={"x": display})
    )
    panel = P.Panel(panel_key="a", kind="cartesian", layers=[layer], xlabel="Time", placeholder="pending")
    return P.Figure(name="t", layout="a", theme=P.Theme(unit_format=" [{}]"), panels={"a": panel})


@pytest.mark.parametrize("display", [{"unit": "s"}, {"origin": "stim.onset"}])
def test_a_run_not_on_disk_leaves_its_panel_the_placeholder(study, display):
    fig = render(_time_panel(9, **display), str(study), str(study / "out.png"))
    assert "pending" in [text.get_text() for text in fig.axes[0].texts]


@pytest.mark.parametrize("ran", [True, False])
@pytest.mark.parametrize("out_dir", ["results", "/scratch/kit/results"])
def test_the_script_of_a_kit_states_units_by_the_study_that_emits_it(study, ran, out_dir):
    """The kit's rule writes its container later, in no study, so the study the figure is declared in answers."""
    if not ran:
        for path in (study / "derivatives" / "tvbo").glob("exp-1_*"):
            path.unlink()
    figure = _time_panel(1, unit="s", origin="stim.onset")
    ref = str(used_ref(figure.panels["a"].layers[0].used))
    with reading_containers({ref: f"{out_dir}/exp-1/exp-1_model-M_result.h5"}):
        panel = build_context(figure, study, "out.png")["panels"][0]
    shown = panel["layers"][0]["display"]["x"]
    assert (panel["axopts"]["xlabel"], shown["factor"], shown["origin"]) == ("Time [s]", 0.001, 2000.0)


def test_stating_a_unit_marks_no_analysis_stale():
    from tvbo.run.study.manifest import analysis_fingerprint

    bare = P.Analysis(name="a", callable=P.Callable(name="f", module="m"))
    stated = bare.model_copy(update={"units": P.Analysis(name="a", units={"peak": {"unit": "Hz"}}).units})
    assert analysis_fingerprint(stated) == analysis_fingerprint(bare)
