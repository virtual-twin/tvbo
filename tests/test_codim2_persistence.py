"""A continuation's codim-2 curves reach the result container under the branch that declared them (G14).

Each curve is stored beside the equilibrium branch as ``continuation__<continuation>__<curve>__<variable>`` on its own ``__step`` axis, with both parameters under their names, its stability and its special points. A curve is named after its declared branch, and a branch continued from every point of a kind (``fold:all``) names each curve after the point it starts from (``<branch>_LP2``), so a stored curve is never told apart by position.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from tvbo.generate.backends.continuation import ContinuationAdapter
from tvbo.run.results.continuation import BifurcationResult
from tvbo.run.results.experiment import ExperimentResult

xr = pytest.importorskip("xarray")

PREFIX = "continuation__eq_I_o"


def _branch(**columns):
    """A branch Dataset along ``step`` holding *columns*, one value per step each."""
    n = len(next(iter(columns.values())))
    return xr.Dataset({name: ("step", np.asarray(values)) for name, values in columns.items()}, coords={"step": np.arange(n)})


def _equilibria(*curves):
    """An equilibrium branch in ``I_o`` with *curves* as its codim-2 curves."""
    branch = _branch(param=[0.0, 0.2, 0.4], S=[0.1, 0.3, 0.6], stable=[True, False, True], specialpoint=["", "fold", ""])
    return BifurcationResult(branch=branch, ICS="I_o", codim2_curves=list(curves))


def _fold_curve(name, w):
    """A fold curve in (``I_o``, ``w``) named *name*, its second parameter *w*, as every backend hands it over: the primary in ``param``, the second in ``param2``."""
    branch = _branch(
        param=[0.3322, 0.2, 0.0],
        param2=w,
        stable=[False, False, False],
        specialpoint=["cusp", "", ""],
        sp_param=[0.3322, np.nan, np.nan],
    )
    return BifurcationResult(branch=branch, ICS="I_o", second="w", name=name)


def _saved(tmp_path, continuation):
    """The container a run holding *continuation* as ``eq_I_o`` writes, opened."""
    source = SimpleNamespace(network=SimpleNamespace(node_labels=["n0"]), dynamics=None, coupling=None)
    written = ExperimentResult(continuations={"eq_I_o": continuation}, source=source).save(
        str(tmp_path), compress=False, record_only=False
    )
    return xr.open_dataset(next(p for p in written if p.endswith(".h5")), engine="h5netcdf")


def test_a_codim2_curve_is_stored_under_its_branch_with_both_parameters(tmp_path):
    with _saved(tmp_path, _equilibria(_fold_curve("fold_I_o_w", [0.884, 2.0, 2.92]))) as ds:
        curve = f"{PREFIX}__fold_I_o_w"
        assert ds[f"{curve}__I_o"].values.tolist() == pytest.approx([0.3322, 0.2, 0.0])
        assert ds[f"{curve}__w"].values.tolist() == pytest.approx([0.884, 2.0, 2.92])
        assert ds[f"{curve}__stable"].values.tolist() == [False, False, False]
        assert ds[f"{curve}__specialpoint"].values.tolist() == ["cusp", "", ""]
        assert ds[f"{curve}__sp_param"].values[0] == pytest.approx(0.3322)
        assert ds[f"{curve}__w"].dims == (f"{curve}__step",)
        assert f"{curve}__param2" not in ds and f"{curve}__param" not in ds
        assert ds[f"{PREFIX}__S"].values.tolist() == pytest.approx([0.1, 0.3, 0.6])


def test_each_curve_of_a_branch_continued_from_every_fold_is_stored_apart(tmp_path):
    curves = _fold_curve("fold_I_o_w_LP1", [0.884, 2.0, 2.92]), _fold_curve("fold_I_o_w_LP2", [0.884, 9.0, 20.71])
    with _saved(tmp_path, _equilibria(*curves)) as ds:
        assert ds[f"{PREFIX}__fold_I_o_w_LP1__w"].values[-1] == pytest.approx(2.92)
        assert ds[f"{PREFIX}__fold_I_o_w_LP2__w"].values[-1] == pytest.approx(20.71)


def test_a_curve_of_cycles_and_the_cycles_below_a_periodic_orbit_are_stored_with_their_profiles(tmp_path):
    """A fold of limit cycles is a curve of periodic solutions, and a cycle continued in a second parameter hangs off the periodic-orbit branch it starts from."""
    model = SimpleNamespace(state_variables={"S": None})
    profiles = np.arange(15.0).reshape(3, 5, 1)
    fold = _fold_curve("po_HB1_folds", [0.884, 2.0, 2.92])
    fold.orbit_profiles, fold.model = profiles, model
    along_w = BifurcationResult(
        branch=_branch(param=[1.0, 1.5, 2.0], stable=[True, True, False], specialpoint=["", "fold", ""]),
        ICS="w",
        name="along_w_1",
        orbit_profiles=profiles,
        model=model,
    )
    orbit = BifurcationResult(
        branch=_branch(param=[0.3, 0.35, 0.4], stable=[True, True, True], specialpoint=["", "", ""]),
        ICS="I_o",
        periodic_orbits=[along_w],
    )
    equilibria = _equilibria(fold)
    equilibria.periodic_orbits = [orbit]
    with _saved(tmp_path, equilibria) as ds:
        below = f"{PREFIX}__po0__along_w_1"
        assert ds[f"{below}__w"].values.tolist() == pytest.approx([1.0, 1.5, 2.0])
        assert ds[f"{below}__specialpoint"].values.tolist() == ["", "fold", ""]
        for stored in (below, f"{PREFIX}__po_HB1_folds"):
            assert ds[f"{stored}__profile"].dims == (f"{stored}__step", f"{stored}__phase", f"{stored}__var")
            assert ds[f"{stored}__profile"].values == pytest.approx(profiles)
            assert ds[f"{stored}__var"].values.tolist() == ["S"]
        assert f"{PREFIX}__po0__profile" not in ds


@pytest.mark.parametrize(
    ("source_point", "stored"), [("fold:1", "fold_I_o_w"), ("fold:-1", "fold_I_o_w"), ("fold:all", "fold_I_o_w_LP2")]
)
def test_a_curve_is_named_after_its_branch_and_after_its_point_where_the_branch_takes_every_point(source_point, stored):
    branch = SimpleNamespace(name="fold_I_o_w", source_point=source_point)
    assert ContinuationAdapter.codim2_curve_name(branch, "LP2") == stored


EXP6 = {
    "dynamics": {
        "name": "ReducedWongWang",
        "iri": "tvbo:models/ReducedWongWang",
        "parameters": {"I_o": {"value": 0.3}, "w": {"value": 1.0}},
    },
    "continuations": {
        "eq_I_o": {
            "dynamics": "ReducedWongWang",
            "free_parameters": [{"name": "I_o", "value": 0.0, "domain": {"lo": 0.0, "hi": 0.75}}],
            "ds": 0.001,
            "ds_min": 1.0e-8,
            "ds_max": 0.01,
            "max_steps": 4000,
            "detect_fold": True,
            "detect_bifurcation": 2,
            "initial_state": {"method": "time_integration", "duration": 5000.0},
            "bothside": True,
            "branches": {
                "fold_I_o_w": {
                    "source_point": "fold:1",
                    "bothside": True,
                    "continuation": {
                        "name": "fold_I_o_w",
                        "free_parameters": [{"name": "w", "domain": {"lo": 0.0, "hi": 25.0}}],
                        "ds": 0.001,
                        "ds_max": 0.01,
                        "max_steps": 4000,
                        "n_inversion": 10,
                        "max_bisection_steps": 60,
                    },
                }
            },
        }
    },
    "execution": {"backend": "bifurcationkit"},
}
"""Pille2026's Exp 6: the reduced Wong-Wang equilibria in ``I_o`` at ``w = 1``, the first fold continued in (``I_o``, ``w``) through the cusp."""


@pytest.mark.slow
@pytest.mark.julia
@pytest.mark.backend_julia
def test_bifurcationkit_s_fold_curve_reaches_the_container_through_the_cusp(tmp_path, monkeypatch):
    """Source Data S1a puts the cusp at (0.3322, 0.884), one end of the fold curve at I_o = 0, w = 2.92, the other at (0.223, 20.71)."""
    pytest.importorskip("juliacall")
    from tvbo import SimulationExperiment

    monkeypatch.chdir(tmp_path)
    result = SimulationExperiment(**EXP6).run("bifurcationkit")
    (curve,) = result.continuations["eq_I_o"].codim2_curves
    assert curve.name == "fold_I_o_w"
    written = result.save(str(tmp_path), compress=False, record_only=False)
    with xr.open_dataset(next(p for p in written if p.endswith(".h5")), engine="h5netcdf") as ds:
        stored = f"{PREFIX}__fold_I_o_w"
        i_o, w = ds[f"{stored}__I_o"].values, ds[f"{stored}__w"].values
        assert f"{stored}__specialpoint" in ds and f"{stored}__param2" not in ds
    cusp = int(np.argmin(w))
    assert (i_o[cusp], w[cusp]) == pytest.approx((0.3322, 0.884), abs=0.01)
    assert np.nanmin(i_o) == pytest.approx(0.0, abs=1e-3)
    assert w[int(np.nanargmin(i_o))] == pytest.approx(2.92, abs=0.05)


@pytest.mark.parametrize("curves", [(), (_fold_curve("fold_I_o_w_LP1", [0.884, 2.0, 2.92]),)], ids=["diagram", "curves"])
def test_a_plot_on_given_axes_leaves_the_look_of_their_figure(curves):
    """The look is global, so a plot that puts its own in force would restyle every other panel of the figure it is drawn into."""
    import matplotlib.pyplot as plt

    result = _equilibria(*curves)
    with plt.rc_context({"font.size": 5.0, "axes.edgecolor": "#123456"}):
        look, (figure, axes) = dict(plt.rcParams), plt.subplots()
        assert result.plot(ax=axes) is axes
        assert dict(plt.rcParams) == look
        plt.close(figure)
