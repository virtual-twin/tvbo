"""An exploration axis takes its values from another run's array, `ExplorationAxis.values: <DataRef>`, run on tvboptim.

The array's leading axis gives the axis's points, and an array of one value is one point: a fit that stored one per-node vector per repetition sweeps those vectors. The reference is read on the Python side when the experiment runs, as a builder's arguments are, so the script never carries the array, and the source is a dependency of the experiment. Refused, each by name: a zipped exploration whose axes hold different numbers of points, whether listed or referenced; `values` beside another source of points; `values` on the seed axis; a reference that holds node-labelled points first; and an exploration on PyRates, which reads no other run's array.
"""

from __future__ import annotations

import re

import numpy as np
import pytest
import xarray as xr

from tvbo import SimulationExperiment, SimulationStudy
from tvbo.report.document.experiments import _axis_range
from tvbo.run.study.experiment import run_experiment
from tvbo.run.study.selection import runtime_experiment, select_experiments
from tvbo.specify.datamodel import ExplorationAxis
from tvbo.specify.sources.study_layout import study_path

pytestmark = [pytest.mark.backend_tvboptim, pytest.mark.usefixtures("jax_float64")]

FITTED = np.array([[[0.113, 0.227, 0.331], [0.419, 0.523, 0.617], [0.709, 0.811, 0.907]]])
"""Exp 7's fitted per-node rate on (start, repetition, node): one start, three repetitions, three nodes."""

_EXPERIMENT = """
  - id: 1
    dynamics:
      name: MaskDecay
      parameters:
        k: {{value: 0.0, heterogeneous: true, shape: "(n_nodes,)"}}
        c: {{value: 0.0}}
      state_variables:
        x: {{equation: {{rhs: "-k*x + c"}}, initial_value: 0.7}}
    network: {{label: Trio, number_of_nodes: 3}}
    integration: {{method: euler, step_size: 0.5, duration: 4.0, unit: ms}}
    execution: {{random_seed: 0, precision: float64}}
    observations:
      x_last: {{label: Final x, source: [x], aggregation: last}}
    explorations:
      fitted:
        label: Each fitted rate
        mode: zip
        space:
          MaskDecay.k:
            {rates}
          MaskDecay.c:
            explored_values: {drives}
"""


_VALUES = "values: {experiment: 7, output: observation__fitted_k, sel: {start: 0}}"


def _study(root, drives=(0.0, 0.1, 0.2), rates=_VALUES, fitted=None):
    """A study at *root* whose Exp 1 sweeps the rates *rates* declares, Exp 7's fitted ones by default, zipped with *drives*, with Exp 7's container, *fitted* or the stored fit, in its results."""
    root.mkdir(parents=True, exist_ok=True)
    (root / "dataset_description.json").write_text('{"Name": "Toy", "BIDSVersion": "1.9.0"}')
    spec = root / "Toy.yaml"
    spec.write_text(
        "tvbo_class: SimulationStudy\ntitle: Toy\nexperiments:" + _EXPERIMENT.format(drives=list(drives), rates=rates)
    )
    results = study_path("results", root=root)
    results.mkdir(parents=True, exist_ok=True)
    if fitted is None:
        fitted = xr.Dataset(
            {"observation__fitted_k": (("start", "repetition", "node"), FITTED)},
            coords={"start": [0], "repetition": [0, 1, 2]},
        )
    fitted.to_netcdf(results / "exp-7_model-Source_result.h5", engine="h5netcdf")
    return spec


def _experiment(spec):
    study = SimulationStudy.from_file(str(spec))
    return runtime_experiment(study, select_experiments(study, "1")[0])


def _final_x(k: np.ndarray, c: float) -> np.ndarray:
    """The state after the eight Euler steps of the run, per node."""
    x = np.full_like(k, 0.7)
    for _ in range(8):
        x = x + 0.5 * (-k * x + c)
    return x


def test_each_point_of_a_referenced_array_is_one_cell(tmp_path):
    """The three repetitions' rate vectors, zipped with three drives, give three cells, each at its own vector's final state."""
    spec = _study(tmp_path)
    run_experiment(_experiment(spec), str(spec))
    (container,) = study_path("results", root=tmp_path).glob("exp-1_*_result.h5")
    with xr.open_dataset(container, engine="h5netcdf") as ds:
        final = ds["x_last"].load().squeeze()
    assert final.sizes["node"] == 3 and final.size == 9, dict(final.sizes)
    rows = final.transpose(..., "node").values.reshape(3, 3)
    for i, c in enumerate((0.0, 0.1, 0.2)):
        np.testing.assert_allclose(rows[i], _final_x(FITTED[0, i], c), rtol=1e-6)


def test_the_script_carries_no_array_and_the_source_is_a_dependency(tmp_path):
    """The rendered script looks the values up by the axis's name at run time and spells none of them, and Exp 7 is a source of Exp 1."""
    experiment = _experiment(_study(tmp_path))
    code = experiment.render("tvboptim")
    assert re.search(r"_bdv\(['\"]MaskDecay\.k['\"]\)", code)
    assert not [value for value in FITTED.ravel() if repr(float(value)) in code]
    assert [ref.experiment for ref in experiment.held_references()] == [7]


def test_a_zipped_axis_of_another_length_is_refused(tmp_path):
    """Three fitted vectors beside two drives cannot be paired: the run refuses before integrating, naming both lengths and how a reference is cut down."""
    spec = _study(tmp_path, drives=(0.0, 0.1))
    with pytest.raises(ValueError, match=r"MaskDecay\.k 3.*MaskDecay\.c 2.*`sel`|MaskDecay\.c 2.*MaskDecay\.k 3.*`sel`"):
        run_experiment(_experiment(spec), str(spec))


def test_zipped_lists_of_different_lengths_are_refused_without_a_reference(tmp_path):
    """Two listed axes of three and two points are refused as well, where the sweep would otherwise be cut to the shorter one, and the refusal does not speak of a reference none of them has."""
    spec = _study(tmp_path, drives=(0.0, 0.1), rates="explored_values: [0.113, 0.227, 0.331]")
    with pytest.raises(ValueError, match=r"different numbers of points") as refused:
        run_experiment(_experiment(spec), str(spec))
    assert "sel" not in str(refused.value)


@pytest.mark.parametrize("beside", ["explored_values: [0.1, 0.2, 0.3]", "domain: {lo: 0.1, hi: 0.3, n: 3}"])
def test_values_beside_another_source_of_points_are_refused(tmp_path, beside):
    """An axis whose points come from a reference and from a list or a domain at once is refused, naming both, instead of one of them being dropped."""
    spec = _study(tmp_path, rates=_VALUES + "\n            " + beside)
    with pytest.raises(ValueError, match=r"MaskDecay\.k.*declares `values` beside `(explored_values|domain)`"):
        _experiment(spec).render("tvboptim")


def test_a_seed_axis_with_values_is_refused_before_its_reference_is_read(tmp_path):
    """A seed axis refuses `values` because its seeds are fixed when the code is generated, and does so where the reference is first met, when the experiment's sources are listed, so a reference naming no stored result is not reported in its place."""
    spec = _study(tmp_path)
    spec.write_text(
        spec.read_text().replace(
            "MaskDecay.c:\n            explored_values: [0.0, 0.1, 0.2]",
            "execution.random_seed:\n            values: {experiment: 9, output: observation__seeds}",
        )
    )
    with pytest.raises(ValueError, match=r"execution\.random_seed.*seeds are fixed"):
        _experiment(spec).held_references()


def test_points_stored_after_the_nodes_are_refused(tmp_path):
    """A source laid out (node, repetition), its nodes labelled, would sweep the nodes, since the leading axis gives the points: it is refused, naming its axes."""
    fitted = xr.Dataset(
        {"observation__fitted_k": (("start", "node", "repetition"), FITTED.transpose(0, 2, 1))},
        coords={"start": [0], "node": ["a", "b", "c"], "repetition": [0, 1, 2]},
    )
    spec = _study(tmp_path, fitted=fitted)
    with pytest.raises(ValueError, match=r"MaskDecay\.k.*\['node', 'repetition'\].*'node'"):
        run_experiment(_experiment(spec), str(spec))


def test_a_reference_that_leaves_one_value_is_an_axis_of_one_point(tmp_path):
    """A `sel` that leaves a single value gives the axis one point, which a zip pairs with one drive, so the run is one cell at that rate."""
    spec = _study(
        tmp_path,
        drives=(0.1,),
        rates="values: {experiment: 7, output: observation__fitted_k, sel: {start: 0, repetition: 0, node: 0}}",
    )
    run_experiment(_experiment(spec), str(spec))
    (container,) = study_path("results", root=tmp_path).glob("exp-1_*_result.h5")
    with xr.open_dataset(container, engine="h5netcdf") as ds:
        final = ds["x_last"].load().squeeze()
    np.testing.assert_allclose(final.values, _final_x(np.full(3, FITTED[0, 0, 0]), 0.1), rtol=1e-6)


def test_a_values_axis_is_not_taken_for_a_branch_axis(tmp_path):
    """Over a recorded branch, an axis that declares `values` is not the axis the branch supplies, so a restart whose only axis it is lacks one and is refused, instead of sweeping the branch while the plan reads the reference."""
    spec = _study(tmp_path)
    text = spec.read_text().replace("\n          MaskDecay.c:\n            explored_values: [0.0, 0.1, 0.2]", "")
    spec.write_text(
        text.replace(
            "    execution:",
            "    initial_state: {method: from_experiment, source_experiment: 7, source_point: branch}\n    execution:",
        )
    )
    with pytest.raises(ValueError, match="exactly one axis whose values are supplied by the from_experiment branch"):
        _experiment(spec).render("tvboptim")


def test_pyrates_refuses_an_axis_whose_points_a_reference_holds():
    """PyRates sweeps the points an axis lists or bounds and reads no other run's array, so an axis with `values` is refused instead of left out of its grid."""
    pytest.importorskip("pyrates")
    spec = (
        _EXPERIMENT.format(drives=[0.0, 0.1, 0.2], rates=_VALUES)
        .replace("\n    ", "\n")
        .replace("  - id: 1", "id: 1")
        .replace(', heterogeneous: true, shape: "(n_nodes,)"', "")
        .replace("observations:\n  x_last: {label: Final x, source: [x], aggregation: last}\n", "")
    )
    with pytest.raises(NotImplementedError, match=r"MaskDecay\.k.*`values`"):
        SimulationExperiment.from_string(spec).run("pyrates")


@pytest.mark.parametrize(
    ("reference", "extent"),
    [
        ({"experiment": 7, "output": "fit"}, "output `fit` of Experiment 7"),
        ({"cohort": "young", "output": "fit"}, "output `fit` of the cohort young"),
        ({"iri": "fits.h5"}, "the values of fits.h5"),
    ],
)
def test_the_report_names_the_reference_an_axis_reads(reference, extent):
    """The methods sentence gives a referenced axis's extent as the output it reads and where that is stored, also for a reference that names no `output`."""
    assert _axis_range(ExplorationAxis(parameter="k", values=reference)) == extent
