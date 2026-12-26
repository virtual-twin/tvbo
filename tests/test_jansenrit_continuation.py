"""The curated Jansen-Rit continuation, and the continuation defects it exposed on all three backends.

The spec named ``p`` and ``C``, parameters of ``tvbo:JansenRit1995``, while resolving to ``tvbo:JansenRit``, so BifurcationKit raised ``KeyError: 'p'`` and AUTO-07p ``Name 'p' not found``. Its warm-up ran at the model's own input, where the column oscillates, so Newton had no equilibrium to start from. PyRates compiled ``A`` and ``a`` into one symbol of case-insensitive Fortran. Its two-parameter curves used ``initial_state.method: from_branch``, which no backend implements, and ran as one-parameter continuations. Found alongside: a bound of ``0`` read as no bound, ``auto``/``auto-07p`` rendered PyRates code while running AUTO-07p, the PyRates script reloaded the model from the ontology and lost the experiment's overrides, and no backend started from the value the continuation declares for its parameter.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

import tvbo
from tvbo import SimulationExperiment
from tvbo.generate.backends.auto7p.adapter import NumContAdapter
from tvbo.generate.backends.base import ContinuationAdapter
from tvbo.generate.backends.bifurcationkit.adapter import BifurcationKitAdapter
from tvbo.generate.backends.pyrates.bifurcation import PyRatesBifurcationAdapter
from tvbo.generate.backends.pyrates.circuit import PYRATES_REPL, operator_template, pyrates_names, to_pyrates_yaml_string
from tvbo.run.analysis.bifurcation import _label_tokens

from .test_continuation_and_base_fixes import AutoSolution

SPEC = Path(tvbo.__file__).parent / "explore" / "database" / "experiments" / "bifurcation" / "JansenRit-bifurcation.yaml"
BACKENDS = (BifurcationKitAdapter, NumContAdapter, PyRatesBifurcationAdapter)
PARAMETERS = "A, B, C, a, b, v0, e0, r, p"


@pytest.fixture(scope="module")
def experiment():
    return SimulationExperiment.from_file(str(SPEC))


def _variant(tmp_path, edit) -> SimulationExperiment:
    """The curated spec with *edit* applied to its parsed YAML, loaded as the curated file is."""
    spec = yaml.safe_load(SPEC.read_text())
    edit(spec)
    path = tmp_path / "variant.yaml"
    path.write_text(yaml.safe_dump(spec, sort_keys=False))
    return SimulationExperiment.from_file(str(path))


def _eq_in_p(spec) -> dict:
    return spec["continuations"]["eq_in_p"]


# ── The spec ──────────────────────────────────────────────────────────────


def test_the_spec_continues_the_model_whose_parameters_it_frees(experiment):
    cont = experiment.continuations["eq_in_p"]
    assert experiment.dynamics.name == "JansenRit1995"
    assert list(experiment.continuations) == ["eq_in_p"]
    ContinuationAdapter.refuse_unrunnable(experiment.dynamics, cont, "eq_in_p")


def test_the_two_parameter_curves_are_branches_of_the_equilibrium_continuation(experiment):
    cont = experiment.continuations["eq_in_p"]
    read = {
        name: (
            ContinuationAdapter.source_point(branch, cont),
            getattr(ContinuationAdapter.codim2_parameter(branch, cont), "name", None),
        )
        for name, branch in cont.branches.items()
    }
    assert read == {"po_alpha_rhythm": (("HB", None), None), "fold_p_C": (("LP", 1), "C"), "hopf_p_C": (("HB", 1), "C")}


def test_the_warm_up_settles_on_an_equilibrium_at_the_declared_start(experiment):
    """The model's rates are per second, so ten time units settle it; at its own input p = 220 the column oscillates and no warm-up ends on an equilibrium."""
    from tvbo.generate.backends.auto7p.adapter import _warmup_to_steady_state

    cont = experiment.continuations["eq_in_p"]
    for model, settles in (
        (ContinuationAdapter.start_dynamics(experiment.dynamics, cont), True),
        (experiment.dynamics, False),
    ):
        state = _warmup_to_steady_state(model, cont)
        rate = max(abs(float(v)) for v in model.execute(format="python")(state, 0.0))
        assert (rate < 1e-6) is settles, (model.parameters["p"].value, rate)


@pytest.mark.parametrize("backend", BACKENDS, ids=lambda cls: cls.__name__)
def test_every_backend_renders_the_spec(experiment, backend):
    assert backend(experiment).render_code()


def test_bifurcationkit_renders_the_two_curves_as_codim2(experiment):
    code = BifurcationKitAdapter(experiment).render_code()
    assert "# Codim-2 branch: fold_p_C (fold → C)" in code
    assert "# Codim-2 branch: hopf_p_C (hopf → C)" in code


def test_bifurcationkit_continues_every_parameter_of_a_branch_as_a_float(experiment):
    """The model declares ``C: 135``, an integer, and BifurcationKit's codim-2 step cannot mix it with a Float64 ``C``."""
    assert "p = merge(p, (p = 50.0, C = 135.0,))" in BifurcationKitAdapter(experiment).render_code()


def test_a_bifurcationkit_codim2_branch_takes_every_setting_it_leaves_unset_from_its_parent(experiment):
    code = BifurcationKitAdapter(experiment).render_code()
    for name in ("fold_p_C", "hopf_p_C"):
        expected = f"ContinuationPar(p_min = 10.0, p_max = 500.0, ds = 0.5, dsmax = {BRANCH_STEPS[name]['ds_max']}, max_steps = {BRANCH_STEPS[name]['max_steps']}, dsmin = 0.0001, nev = 6, n_inversion = 10, max_bisection_steps = 60, detect_bifurcation = 2, newton_options = NewtonPar(tol = 1e-09))"
        assert code.count(expected) == 1, name


def _hopf_curve_declares_newton_tol(spec):
    _eq_in_p(spec)["branches"]["hopf_p_C"]["continuation"]["newton_tol"] = 1e-8


def test_the_pyrates_continuation_uses_autos_own_newton_constants():
    """The time integration PyRates starts from leaves ITMX = 2 and NWTN = 2, with which AUTO labels neither fold."""
    adapter = PyRatesBifurcationAdapter(SimpleNamespace())
    fields = ("bothside", "ds", "ds_min", "ds_max", "max_steps", "tol_stability", "newton_tol", "newton_max_iterations")
    undeclared = SimpleNamespace(**dict.fromkeys(fields))
    keys = ("ITNW", "ITMX", "NWTN", "EPSL", "EPSU")
    assert {k: adapter._cont_to_auto_kwargs(undeclared, "p", 0, 1, bothside=False)[k] for k in keys} == {
        "ITNW": 5,
        "ITMX": 9,
        "NWTN": 3,
        "EPSL": 1e-7,
        "EPSU": 1e-7,
    }
    declared = SimpleNamespace(**{**vars(undeclared), "newton_max_iterations": 12})
    assert {k: adapter._cont_to_auto_kwargs(declared, "p", 0, 1, bothside=False)[k] for k in keys} == {
        "ITNW": 12,
        "ITMX": 12,
        "NWTN": 3,
        "EPSL": 1e-7,
        "EPSU": 1e-7,
    }


def test_the_pyrates_continuation_locates_special_points_whatever_the_stability_tolerance():
    """AUTO's EPSS is the accuracy a special point is located to, and ``tol_stability`` bounds an eigenvalue's real part; one does not set the other."""
    adapter = PyRatesBifurcationAdapter(SimpleNamespace())
    fields = ("bothside", "ds", "ds_min", "ds_max", "max_steps", "tol_stability", "newton_tol", "newton_max_iterations")
    undeclared = SimpleNamespace(**dict.fromkeys(fields))
    declared = SimpleNamespace(**{**vars(undeclared), "tol_stability": 1e-10})
    assert adapter._cont_to_auto_kwargs(declared, "p", 0, 1, bothside=False)["EPSS"] == 1e-6


# ── One meaning of newton_tol ─────────────────────────────────────────────


def _auto_runs(monkeypatch, experiment) -> list[dict]:
    """The keywords of every ``auto.run`` NumCont makes for *experiment*, against a stand-in AUTO whose equilibrium branch labels three Hopf points and two folds."""
    import sys

    from tvbo.generate.backends.auto7p import adapter as numcont
    from tvbo.run.analysis.bifurcation import BifurcationResult

    class Bundle(list):
        """An AUTO result: its labelled special points, a label lookup returning the label, and no periodic solutions."""

        def __call__(self, label=None):
            return [] if label is None else AutoSolution(label)

    bundle = Bundle(
        [SimpleNamespace(labels=SimpleNamespace(by_label={"HB": dict.fromkeys((1, 2, 3)), "LP": dict.fromkeys((4, 5))}))]
    )
    calls = []
    fake = SimpleNamespace(
        run=lambda **kw: calls.append(kw) or bundle,
        sv=lambda *a: None,
        merge=lambda r: bundle,
        parseC=SimpleNamespace(parseC=dict),
    )
    monkeypatch.setitem(sys.modules, "auto", fake)
    monkeypatch.setattr("tvbo.generate.backends.auto7p.auto_dir.check_auto_dir", lambda: None)
    monkeypatch.setattr(numcont, "_initial_state_dict", lambda model, cont: {1: 0.0})
    monkeypatch.setattr(
        BifurcationResult,
        "from_auto",
        classmethod(
            lambda cls, *a, periodic_orbits=(), **k: SimpleNamespace(
                periodic_orbits=[SimpleNamespace() for _ in periodic_orbits]
            )
        ),
    )
    NumContAdapter(experiment).run()
    return calls


def test_newton_tol_sets_autos_convergence_criteria_on_every_auto_run(tmp_path, monkeypatch):
    """AUTO-07p ignored `newton_tol`: every run took EPSL = EPSU = 1e-7. Each branch now takes its own, else its parent's, as BifurcationKit's `NewtonPar` does."""
    calls = _auto_runs(monkeypatch, _variant(tmp_path, _hopf_curve_declares_newton_tol))
    runs = [(kw.get("data", "eq"), kw["EPSL"], kw["EPSU"], kw["ITNW"], kw["ITMX"]) for kw in calls]
    # Both directions of the equilibrium, the orbit from every Hopf point, and both directions of each curve.
    assert runs == [
        *[("eq", 1e-9, 1e-9, 5, 9)] * 2,
        *[(f"HB{k}", 1e-7, 1e-7, 5, 9) for k in (1, 2, 3)],
        *[("LP1", 1e-9, 1e-9, 5, 9)] * 2,
        *[("HB1", 1e-8, 1e-8, 5, 9)] * 2,
    ]
    assert [kw.get("JAC") for kw in calls[:2]] == [-1, -1]


def test_every_backend_hands_a_branch_its_own_newton_tol_else_its_parents(tmp_path):
    experiment = _variant(tmp_path, _hopf_curve_declares_newton_tol)
    cont = experiment.continuations["eq_in_p"]
    orbit, fold, hopf = (cont.branches[name] for name in ("po_alpha_rhythm", "fold_p_C", "hopf_p_C"))
    assert "NewtonPar(tol = 1e-07)" in BifurcationKitAdapter._prepare_branch(orbit, cont)["po_cp_args_str"]
    for branch, tol in ((fold, "1e-09"), (hopf, "1e-08")):
        codim2 = BifurcationKitAdapter._prepare_codim2_branch(branch, cont, experiment.dynamics, (-50.0, 400.0))
        assert f"NewtonPar(tol = {tol})" in codim2["codim2_cp_str"]
    pyrates = PyRatesBifurcationAdapter(experiment)
    for branch, tol in ((orbit, 1e-7), (fold, 1e-9), (hopf, 1e-8)):
        kwargs = pyrates._cont_to_auto_kwargs(branch.continuation, "p", 0, 1, parent=cont, bothside=False)
        assert (kwargs["EPSL"], kwargs["EPSU"]) == (tol, tol)
        assert ContinuationAdapter.auto_constants(branch.continuation, cont)["EPSL"] == tol


BRANCH_STEPS = {
    "po_alpha_rhythm": {"ds": 0.5, "ds_min": 1e-4, "ds_max": 1.0, "max_steps": 200},
    "fold_p_C": {"ds": 0.5, "ds_min": 1e-4, "ds_max": 5.0, "max_steps": 500},
    "hopf_p_C": {"ds": 0.5, "ds_min": 1e-4, "ds_max": 1.0, "max_steps": 4000},
}
"""Each branch's steps: its nested continuation's where it declares them, else the parent's ``ds: 0.5``, ``ds_min: 1e-4``, ``ds_max: 1.0``."""


def test_every_backend_hands_a_branch_its_parents_steps_where_it_declares_none(experiment, monkeypatch):
    """The orbit branch declares only ``max_steps`` and each curve leaves ``ds_min`` unset. AUTO-07p ran the orbit at 0.01, 1e-6 and 0.1 and PyRates at 0.01, 1e-8 and 0.1, BifurcationKit ran the curves at its own ``dsmin``, and only BifurcationKit's orbit, built on the parent's `ContinuationPar`, took the parent's."""
    cont = experiment.continuations["eq_in_p"]
    branches = {name: cont.branches[name] for name in BRANCH_STEPS}
    orbit = BifurcationKitAdapter._prepare_branch(branches["po_alpha_rhythm"], cont)["po_cp_args_str"]
    assert "ds = 0.5, dsmin = 0.0001, dsmax = 1.0, max_steps = 200" in orbit
    for name in ("fold_p_C", "hopf_p_C"):
        curve = BifurcationKitAdapter._prepare_codim2_branch(branches[name], cont, experiment.dynamics, (-50.0, 400.0))
        assert (
            f"ds = 0.5, dsmax = {BRANCH_STEPS[name]['ds_max']}, max_steps = {BRANCH_STEPS[name]['max_steps']}, dsmin = 0.0001"
            in curve["codim2_cp_str"]
        )

    pyrates = PyRatesBifurcationAdapter(experiment)
    keys = {"ds": "DS", "ds_min": "DSMIN", "ds_max": "DSMAX", "max_steps": "NMX"}
    for name, steps in BRANCH_STEPS.items():
        kwargs = pyrates._cont_to_auto_kwargs(branches[name].continuation, "p", 0, 1, parent=cont, bothside=False)
        assert {slot: kwargs[key] for slot, key in keys.items()} == steps

    runs = _auto_runs(monkeypatch, experiment)
    orbit = next(kw for kw in runs if kw["IPS"] == 2)
    curve = next(kw for kw in runs if kw["ISW"] == 2 and kw["data"] == "LP1")
    for run, name in ((orbit, "po_alpha_rhythm"), (curve, "fold_p_C")):
        assert {slot: run[key] for slot, key in keys.items()} == BRANCH_STEPS[name]


# ── An analytic Jacobian where AUTO-07p would difference twice ────────────


def test_numcont_carries_the_jacobian_where_a_two_parameter_curve_needs_it(experiment):
    """AUTO-07p differences ``FUNC`` for its Jacobian, and a two-parameter curve differences that again: at ``newton_tol`` 1e-9 this spec's Hopf curve stopped within its first steps and its fold curve short of the Bogdanov-Takens point."""
    model = experiment.dynamics
    entry = re.compile(r"^ +DFDU\(\d \+ \d\*NDIM\) = ", re.M)
    source = NumContAdapter(experiment).render_continuation(model, experiment.continuations["eq_in_p"])
    assert "IF (IJAC == 0) RETURN" in source and len(entry.findall(source)) == 13
    assert "IJAC ==" not in NumContAdapter(experiment).render_continuation(model, None)


def test_the_numcont_jacobian_is_the_derivative_of_the_right_hand_side(experiment):
    import numpy as np
    import sympy as sp

    from tvbo.generate.backends.auto7p.adapter import _param_values, _state_jacobian

    model = experiment.dynamics
    entries = _state_jacobian(model, experiment.continuations["eq_in_p"])
    values = {sp.Symbol(name): value for name, value in _param_values(model).items()}
    for name, derived in model.in_dependency_order("derived_parameters").items():
        values[sp.Symbol(name)] = model.symbolic_rhs(derived).xreplace(values)
    n = len(model.state_variables)
    matrix = sp.Matrix(n, n, lambda i, j: entries.get((i, j), 0)).xreplace(values)
    analytic = sp.lambdify([[sp.Symbol(name) for name in model.state_variables]], matrix)
    dfun = model.execute(format="python")
    x = np.array([0.1, 1.0, 12.0, 20.0, 15.0, -3.0])
    steps = 1e-6 * np.maximum(1.0, np.abs(x))
    differenced = np.column_stack(
        [
            (np.asarray(dfun(x + dx, 0.0)) - np.asarray(dfun(x - dx, 0.0))) / (2 * h)
            for h, dx in zip(steps, np.diag(steps), strict=True)
        ]
    )
    np.testing.assert_allclose(np.asarray(analytic(x), dtype=float), differenced, rtol=1e-6, atol=1e-4)


# ── One Fortran rename ────────────────────────────────────────────────────


def test_fortran_names_separate_case_twins_and_reserved_arguments():
    names = ContinuationAdapter.fortran_names(["A", "a", "B", "b", "u", "C1", "a"], reserved=("U",))
    assert names == {"A": "A", "a": "alow", "B": "B", "b": "blow", "u": "u_par", "C1": "C1"}


@pytest.mark.parametrize("names", [["AB", "Ab"], ["A", "a", "alow"]])
def test_fortran_names_refuse_twins_no_rename_separates(names):
    with pytest.raises(ValueError, match="case-insensitive Fortran"):
        ContinuationAdapter.fortran_names(names)


def test_pyrates_renames_the_case_twins_on_the_fortran_path_only(experiment):
    model = experiment.dynamics
    assert pyrates_names(model) is PYRATES_REPL
    names = pyrates_names(model, fortran=True)
    assert {key: names[key] for key in ("A", "a", "B", "b", "p", "C", "c_intercolumn")} == {
        "A": "A",
        "a": "alow",
        "B": "B",
        "b": "blow",
        "p": "p",
        "C": "C",
        "c_intercolumn": "c_intercolumn",
    }
    fortran, plain = operator_template(model, fortran=True), operator_template(model)
    assert {"alow", "blow"} <= set(fortran["variables"]) and not {"a", "b"} & set(fortran["variables"])
    assert {"a", "b"} <= set(plain["variables"]) and not {"alow", "blow"} & set(plain["variables"])
    assert "alow" in to_pyrates_yaml_string(model, fortran=True)
    assert "alow" not in to_pyrates_yaml_string(model)


def test_numcont_and_pyrates_rename_through_the_one_helper(experiment):
    model, cont = experiment.dynamics, experiment.continuations["eq_in_p"]
    replace = NumContAdapter._prepare_context(model, cont)["replace"]
    assert replace["a"] == pyrates_names(model, fortran=True)["a"] == "alow"
    assert pyrates_names(model, fortran=True)["p"] == "p"


def test_the_numcont_template_declares_the_renamed_symbols(experiment):
    code = NumContAdapter(experiment).render_code()
    assert "DOUBLE PRECISION A, B, C, alow, blow, v0, e0, r, p" in code


# ── Refusals, by name, before anything renders or runs ────────────────────


def _free(*names):
    return [{"name": name, "domain": {"lo": 0, "hi": 1}} for name in names]


def _unbounded(spec):
    _eq_in_p(spec)["branches"]["fold_p_C"]["continuation"]["free_parameters"][0].pop("domain")


REFUSALS = {
    "no free parameter": (lambda spec: _eq_in_p(spec).pop("free_parameters"), "frees no parameter"),
    "unbounded second": (_unbounded, "branch 'fold_p_C' continues 'C' with no lo or hi bound"),
    "codim-2 without source point": (
        lambda spec: _eq_in_p(spec)["branches"]["hopf_p_C"].pop("source_point"),
        "two-parameter branch 'hopf_p_C' declares no source_point",
    ),
    "periodic orbit from a fold": (
        lambda spec: _eq_in_p(spec)["branches"]["po_alpha_rhythm"].update(source_point="fold:1"),
        "periodic-orbit branch 'po_alpha_rhythm' declares source_point 'fold:1'",
    ),
    "bothside declared twice": (
        lambda spec: _eq_in_p(spec)["branches"]["fold_p_C"]["continuation"].update(bothside=False),
        "branch 'fold_p_C' declares bothside True and its continuation bothside False",
    ),
    "unknown primary": (
        lambda spec: _eq_in_p(spec).update(free_parameters=_free("mu")),
        rf"frees 'mu'.*its parameters are {PARAMETERS}\.",
    ),
    "unknown second": (
        lambda spec: _eq_in_p(spec)["branches"]["fold_p_C"]["continuation"].update(free_parameters=_free("J")),
        rf"frees 'J'.*its parameters are {PARAMETERS}\.",
    ),
    "from_branch": (
        lambda spec: _eq_in_p(spec)["initial_state"].update(method="from_branch"),
        "'from_branch', which no continuation backend implements",
    ),
    "a simulation's seed": (
        lambda spec: _eq_in_p(spec)["initial_state"].update(method="from_working_point"),
        "'from_working_point', which seeds a simulation, and a continuation starts by one of time_integration, given, newton",
    ),
    "given off an equilibrium": (
        lambda spec: _eq_in_p(spec)["initial_state"].update(method="given"),
        "starts by initial_state.method 'given' from a state of 'JansenRit1995' that is not an equilibrium",
    ),
    "two free parameters": (
        lambda spec: _eq_in_p(spec).update(free_parameters=_free("p", "C")),
        r"frees 2 parameters \(p, C\)",
    ),
}


@pytest.mark.parametrize("backend", BACKENDS, ids=lambda cls: cls.__name__)
@pytest.mark.parametrize("case", list(REFUSALS))
def test_a_spec_no_backend_runs_is_refused_by_name_before_rendering(tmp_path, backend, case):
    edit, message = REFUSALS[case]
    adapter = backend(_variant(tmp_path, edit))
    adapter.render_continuation = lambda *a, **k: pytest.fail("rendered a refused spec")
    adapter.run_one = lambda *a, **k: pytest.fail("ran a refused spec")
    for call in (adapter.render_code, adapter.run):
        with pytest.raises(ValueError, match=f"continuation 'eq_in_p'(?s:.*){message}"):
            call()


def _below_the_orbit(source_point):
    """An edit that gives the periodic-orbit branch one branch of its own, started from *source_point* and continued in ``C``."""

    def edit(spec):
        below = {"along_C": {"source_point": source_point, "continuation": {"name": "along_C", "free_parameters": _free("C")}}}
        _eq_in_p(spec)["branches"]["po_alpha_rhythm"].setdefault("continuation", {"name": "po"})["branches"] = below

    return edit


@pytest.mark.parametrize(
    ("source_point", "message"),
    [
        ("at:900", "branch 'along_C' starts at p = 900, outside the range"),
        ("at:high", "after 'at:' stands the value of the parent's free parameter"),
        ("hopf:1", r"starts from its folds \('fold:<n>', 'fold:all'\) or from the cycle at a value"),
    ],
)
def test_auto_refuses_a_branch_of_a_periodic_orbit_branch_it_cannot_start(tmp_path, source_point, message):
    adapter = NumContAdapter(_variant(tmp_path, _below_the_orbit(source_point)))
    with pytest.raises(ValueError, match=f"continuation 'eq_in_p'(?s:.*){message}"):
        adapter.render_code()


@pytest.mark.parametrize("backend", [b for b in BACKENDS if b is not NumContAdapter], ids=lambda cls: cls.__name__)
def test_a_backend_that_runs_no_branch_of_a_periodic_orbit_branch_refuses_it_by_name(tmp_path, backend):
    adapter = backend(_variant(tmp_path, _below_the_orbit("fold:all")))
    with pytest.raises(
        ValueError,
        match="declares the branches 'along_C', and .* runs no branch of a periodic-orbit branch; continue it on auto-07p",
    ):
        adapter.render_code()


def test_auto_continues_the_folds_of_every_orbit_in_two_parameters(tmp_path, monkeypatch):
    """A fold of limit cycles is restarted as the extended periodic problem, whose first run only builds its starting data."""
    calls = _auto_runs(monkeypatch, _variant(tmp_path, _below_the_orbit("fold:all")))
    folds = [kw for kw in calls if (kw.get("IPS"), kw.get("ISW")) == (2, 2)]
    assert [kw["ICP"] for kw in folds] == [["p", "C", "PERIOD"]] * 12
    assert [kw["data"] for kw in folds[:4:2]] == ["LP1", "LP2"]
    assert all(not isinstance(kw["data"], str) for kw in folds[1::2])
    assert [kw["JAC"] for kw in calls[:2]] == [-1, -1]


def _fake_auto(run, labels, point):
    """AUTO's interface with *run* in place of its solver, and a run whose bundle carries *labels*, each reading as ``point(label)``."""

    class Bundle(list):
        def __call__(self, label):
            return point(label)

    bundle = Bundle([SimpleNamespace(labels=SimpleNamespace(by_label=labels))])
    return SimpleNamespace(run=run, sv=lambda *a: None, merge=lambda r: r), bundle


def _branch_in_C(name, source_point):
    """A branch that continues in C from *source_point*, and the continuation in p it stands below."""
    free = SimpleNamespace(name="C", domain=SimpleNamespace(lo=0.0, hi=1.0))
    nested = SimpleNamespace(free_parameters=[free], bothside=None)
    branch = SimpleNamespace(name=name, source_point=source_point, bothside=None, continuation=nested)
    return branch, SimpleNamespace(free_parameters=[SimpleNamespace(name="p")])


@pytest.mark.parametrize("source_point", ["fold:3", "fold:all"])
def test_a_cycle_fold_auto_cannot_continue_leaves_the_rest_standing(source_point):
    """An orbit may have fewer folds than the ordinal asks for, and AUTO may fail from one it has."""

    def run(data, **_):
        if data == "LP1":
            raise RuntimeError("no convergence")
        return data

    auto, bundle = _fake_auto(run, {"LP": {1: None, 2: None}}, AutoSolution)
    fold, cont = _branch_in_C("folds", source_point)
    kwargs = {"ICP": ["p", "PERIOD"], "RL0": 0.0, "RL1": 1.0}
    with pytest.warns(UserWarning, match="Continuation of branch 'folds' from .* failed"):
        curves = NumContAdapter(SimpleNamespace())._run_cycle_folds(
            auto, bundle, fold, None, cont, kwargs, SimpleNamespace(parameters={}), "po_HB1"
        )
    assert [name for name, *_ in curves] == ([] if source_point == "fold:3" else ["po_HB1_folds_LP2"])


def test_auto_marks_the_orbits_at_the_value_a_branch_below_them_starts_from(tmp_path, monkeypatch):
    calls = _auto_runs(monkeypatch, _variant(tmp_path, _below_the_orbit("at:120")))
    orbits = [kw for kw in calls if (kw.get("IPS"), kw.get("ISW")) == (2, 1)]
    assert [kw["UZR"] for kw in orbits] == [{"p": [120.0]}] * 3


def test_auto_continues_a_cycle_in_its_second_parameter_from_each_cycle_at_the_declared_value():
    values = {"UZ1": 120.0, "UZ2": 200.0, "UZ3": 120.0000001}

    def cycle(label):
        solution = AutoSolution(label)
        solution.PAR = {"p": values[label]}
        return solution

    started = []
    auto, bundle = _fake_auto(
        lambda **kw: started.append(kw) or "R",
        {"UZ": dict.fromkeys(values)},
        cycle,
    )
    branch, cont = _branch_in_C("along_C", "at:120")
    runs = NumContAdapter(SimpleNamespace())._run_cycles_from(
        auto, bundle, branch, None, cont, {"ICP": ["p", "PERIOD"]}, SimpleNamespace(parameters={}), {120.0, 200.0}
    )
    assert [(name, free) for name, free, _ in runs] == [("along_C_1", "C"), ("along_C_2", "C")]
    assert [kw["data"] for kw in started] == ["UZ1", "UZ3"]
    assert all((kw["IPS"], kw["ISW"], kw["ICP"], kw["UZSTOP"]) == (2, 1, ["C", "PERIOD"], {"C": [0.0, 1.0]}) for kw in started)


# ── Bounds, start value, alias ────────────────────────────────────────────


def _dynamics_bounding_p(lo, hi):
    return SimpleNamespace(parameters={"p": SimpleNamespace(domain=SimpleNamespace(lo=lo, hi=hi))})


@pytest.mark.parametrize(
    ("lo", "hi", "own", "bounds"),
    [
        (0, 0.5, (None, None), (0.0, 0.5)),
        (-1, 0, (-5, 5), (-1.0, 0.0)),
        (None, 0.5, (-3, None), (-3.0, 0.5)),
        (None, None, (0, 9), (0.0, 9.0)),
    ],
)
def test_a_bound_is_the_free_parameters_else_the_dynamics_and_zero_is_one(lo, hi, own, bounds):
    """BifurcationKit, AUTO-07p and PyRates filled a missing bound with nothing, ±10 and ±20."""
    fp = SimpleNamespace(name="p", domain=SimpleNamespace(lo=lo, hi=hi))
    assert ContinuationAdapter.parameter_bounds(fp, _dynamics_bounding_p(*own), "c") == bounds
    cont = SimpleNamespace(name="c", free_parameters=[fp])
    assert ContinuationAdapter.free_parameter(cont, _dynamics_bounding_p(*own)) == ("p", *bounds)


def test_a_bound_neither_declares_is_refused_by_name():
    fp = SimpleNamespace(name="p", domain=SimpleNamespace(lo=None, hi=4))
    with pytest.raises(ValueError, match=r"continuation 'c' continues 'p' with no lo bound"):
        ContinuationAdapter.parameter_bounds(fp, _dynamics_bounding_p(None, 9), "continuation 'c'")


@pytest.mark.parametrize("backend", BACKENDS, ids=lambda cls: cls.__name__)
def test_every_backend_starts_from_the_declared_value(experiment, backend):
    adapter = backend(experiment)
    adapter.run_one = lambda model, cont, name, **kwargs: model
    (started,) = adapter.run().values()
    assert started.parameters["p"].value == 50.0
    assert experiment.dynamics.parameters["p"].value == 220


def test_the_rendered_source_starts_from_the_declared_value(experiment, tmp_path):
    assert "p = merge(p, (p = 50.0, C = 135.0,))" in BifurcationKitAdapter(experiment).render_code()
    assert "    p: 50.0\n" in PyRatesBifurcationAdapter(experiment).render_code()
    undeclared = _variant(tmp_path, lambda spec: _eq_in_p(spec)["free_parameters"][0].pop("value"))
    assert "p = merge(p, (p = 220.0, C = 135.0,))" in BifurcationKitAdapter(undeclared).render_code()


def test_the_pyrates_script_carries_the_experiments_dynamics(tmp_path):
    overridden = _variant(tmp_path, lambda spec: spec["dynamics"].update(parameters={"C": {"value": 200.0}}))
    code = PyRatesBifurcationAdapter(overridden).render_code()
    assert "    C: 200.0\n" in code
    assert "from_ontology" not in code


def test_auto_renders_the_numcont_source_it_runs(experiment):
    from tvbo.generate.formats import resolve

    assert {resolve(key).key for key in ("auto", "auto-07p", "auto07p", "numcont")} == {"numcont"}
    assert not {"auto", "auto-07p"} & set(resolve("pyrates-bifurcation").aliases)
    code = experiment.render_code("auto-07p")
    assert code == NumContAdapter(experiment).render_code()
    assert code.lstrip().startswith("SUBROUTINE FUNC")


def test_the_formats_page_lists_every_built_in_format_with_its_aliases():
    """The page listed `auto` and `auto-07p` under PyRates after they moved to the `numcont` format."""
    import re

    from tvbo.generate.formats.builtin import _BUILTINS

    page = (Path(tvbo.__file__).parents[1] / "docs" / "CLI" / "formats.qmd").read_text()
    listed = {}
    for key, notes in re.findall(r"^\| `([^`]+)` \| `[^`]+` \| [^|]+ \|([^|]*)\|$", page, re.MULTILINE):
        listed[key] = set(re.findall(r"`([^`]+)`", notes.split(";")[0]))
    assert listed == {fmt.key: set(fmt.aliases) for fmt in _BUILTINS}


# ── A BifurcationKit fold is a fold ───────────────────────────────────────


def _labelled(params, row, label="bp"):
    """The labels `_reclassify_folds` leaves on an equilibrium branch through *params* whose step *row* BifurcationKit labelled *label*."""
    import xarray as xr

    from tvbo.run.analysis.bifurcation import BifurcationResult

    branch = xr.Dataset(
        {"param": ("step", list(params)), "specialpoint": ("step", [label if i == row else "" for i in range(len(params))])}
    )
    result = BifurcationResult(branch=branch)
    result._reclassify_folds()
    return [label for label in result.branch["specialpoint"].values if label]


@pytest.mark.parametrize(
    ("params", "row"),
    [
        ([110.0, 112.0, 113.58, 113.556, 112.0, 110.0], 3),
        ([110.0, 112.0, 113.556, 113.58, 112.0, 110.0], 2),
        ([110.0, 112.0, 113.58, 112.0, 110.0], 2),
    ],
    ids=["step past the turn", "step before it, on a reversed half", "at the turn"],
)
def test_a_bifurcationkit_branch_point_beside_a_parameter_turn_is_a_fold(params, row):
    """BifurcationKit labels the fold of JansenRit at p = 113.556 `bp`, the step past the turn at 113.586, where the parameter itself does not turn."""
    assert _labelled(params, row) == ["fold"]


def test_a_branch_point_the_parameter_passes_through_stays_one():
    assert _labelled([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 3) == ["bp"]
    assert _labelled([1.0, 2.0, 3.0, 4.0, 3.0, 2.0], 1) == ["bp"]


# ── The continuation, run ─────────────────────────────────────────────────


def _special(result, kind, column="param") -> list[float]:
    """The *column* values of every special point of *kind* on *result*'s branch."""
    labels = result.branch["specialpoint"].values
    return [float(p) for label, p in zip(labels, result.branch[column].values, strict=True) if kind in label.split(",")]


def _points(curve, kind) -> list[tuple[float, float]]:
    """The (p, C) of every special point of *kind* on the codim-2 *curve*."""
    return list(zip(_special(curve, kind), _special(curve, kind, "param2"), strict=True))


BK_GH_PIN = (42.8805, 137.1533)
"""A regression pin, not an external value: the Bautin point BifurcationKit itself locates on the Hopf curve in (p, C), held against change."""


def _assert_near(found, expected, tol=0.05):
    assert all(any(abs(f - e) < tol for f in found) for e in expected), (found, expected)


def _needs_auto():
    if not os.environ.get("AUTO_DIR"):
        pytest.skip("AUTO_DIR is not set")


def _curves(result) -> dict:
    """*result*'s codim-2 curves by source kind, each checked to carry the primary ``p`` in ``param`` and the second ``C`` in ``param2`` within its domain."""
    curves = {curve._source_type: curve for curve in result.codim2_curves}
    assert set(curves) == {"fold", "hopf"} and all(curve.n_steps > 10 for curve in curves.values())
    for curve in curves.values():
        assert (curve._ics_name, curve._fp2_name) == ("p", "C")
        assert 10 - 1e-6 <= float(curve.branch["param2"].min()) and float(curve.branch["param2"].max()) <= 500 + 1e-6
    return curves


@pytest.mark.slow
def test_auto07p_finds_both_folds_and_three_hopf_points(experiment, monkeypatch, tmp_path):
    """AUTO-07p labels a near-continuous `gh` train along the Hopf curve at C ≈ 137-138, where the first Lyapunov coefficient is close to zero, bracketing BifurcationKit's one Bautin point, so no Bautin point of its own is pinned."""
    _needs_auto()
    monkeypatch.chdir(tmp_path)
    result = experiment.run("auto-07p").continuations["eq_in_p"]
    _assert_near(_special(result, "fold"), [113.586, -41.301])
    _assert_near(_special(result, "hopf"), [-12.148, 89.829, 315.696])
    assert len(result.periodic_orbits) == 3
    curves = _curves(result)
    # The fold curve runs through its cusp and stops where C leaves its domain, not where p would.
    _assert_near(_special(curves["fold"], "cusp"), [168.705])
    assert float(curves["fold"].branch["param2"].max()) == pytest.approx(500.0)
    # With the analytic Jacobian both curves reach their Bogdanov-Takens point at the equilibrium's newton_tol.
    for curve in curves.values():
        _assert_near(_special(curve, "bt"), [15.937])


@pytest.mark.slow
def test_auto07p_continues_the_cycles_and_their_folds_in_a_second_parameter(monkeypatch, tmp_path):
    _needs_auto()

    def edit(spec):
        free = [{"name": "C", "domain": {"lo": 120.0, "hi": 150.0}}]
        below = {
            "along_C": {
                "source_point": "at:150",
                "bothside": True,
                "continuation": {"name": "along_C", "free_parameters": free},
            },
            "cycle_folds": {
                "source_point": "fold:1",
                "bothside": True,
                "continuation": {"name": "cycle_folds", "free_parameters": free},
            },
        }
        # The orbit from the first Hopf point folds at p near 137, some 500 steps along it.
        _eq_in_p(spec)["branches"]["po_alpha_rhythm"]["continuation"].update(branches=below, max_steps=700)

    monkeypatch.chdir(tmp_path)
    result = _variant(tmp_path, edit).run("auto-07p").continuations["eq_in_p"]
    along = [cycles for orbit in result.periodic_orbits for cycles in orbit.periodic_orbits]
    assert along and all(cycles.name.startswith("along_C_") and cycles.ICS == "C" for cycles in along)
    folds = [curve for curve in result.codim2_curves if curve._source_type == "cycle fold"]
    assert folds and all((curve._ics_name, curve._fp2_name) == ("p", "C") for curve in folds)
    for cycles in (*along, *folds):
        second = cycles.branch["param" if cycles in along else "param2"]
        assert 120 - 1e-6 <= float(second.min()) < 135 < float(second.max()) <= 150 + 1e-6
        assert cycles.orbit_profiles.shape[0] == cycles.n_steps > 10


@pytest.mark.slow
@pytest.mark.backend_pyrates
def test_pyrates_finds_both_folds_and_three_hopf_points(experiment, monkeypatch, tmp_path):
    _needs_auto()
    pytest.importorskip("pycobi")
    monkeypatch.chdir(tmp_path)
    result = experiment.run("pyrates-bifurcation").continuations["eq_in_p"]
    _assert_near(_special(result, "fold"), [113.586, -41.301])
    _assert_near(_special(result, "hopf"), [-12.148, 89.829, 315.696])
    assert len(result.periodic_orbits) == 3
    curves = _curves(result)
    _assert_near(_special(curves["fold"], "cusp"), [168.705])
    assert float(curves["fold"].branch["param2"].max()) == pytest.approx(500.0)
    for curve in curves.values():
        _assert_near(_special(curve, "bt"), [15.937])


@pytest.mark.slow
@pytest.mark.julia
@pytest.mark.backend_julia
def test_bifurcationkit_finds_the_folds_the_hopf_points_and_the_orbit_between_two_of_them(experiment, monkeypatch, tmp_path):
    pytest.importorskip("juliacall")
    monkeypatch.chdir(tmp_path)
    result = experiment.run("bifurcationkit").continuations["eq_in_p"]
    # BifurcationKit labels the fold at p = 113.6 a branch point, at the step past the turn of p.
    _assert_near(_special(result, "fold"), [113.586, -41.301])
    assert not _special(result, "bp")
    # Detection level 2 flags a Hopf point at the step past its crossing, without bisecting to it.
    _assert_near(_special(result, "hopf"), [-12.148, 89.829, 315.696], tol=1.5)
    assert any(
        float(orbit.branch["param"].min()) < 95 and float(orbit.branch["param"].max()) > 310
        for orbit in result.periodic_orbits
    )
    assert all(float(orbit.branch["period"].min()) > 0 for orbit in result.periodic_orbits)
    curves = _curves(result)
    _assert_near(_special(curves["fold"], "cusp"), [168.705])
    bt = {kind: _points(curve, "bt") for kind, curve in curves.items()}
    # Both curves locate one Bogdanov-Takens point, the same in p and in C within 0.05, at AUTO-07p's p = 15.937.
    assert len(bt["fold"]) == len(bt["hopf"]) == 1, bt
    (fold_p, fold_c), (hopf_p, hopf_c) = bt["fold"][0], bt["hopf"][0]
    assert abs(fold_p - hopf_p) < 0.05 and abs(fold_c - hopf_c) < 0.05, bt
    _assert_near([fold_p], [15.937])
    _assert_near([hopf_p], [15.937])
    hopf = curves["hopf"].branch
    flagged = [
        (p, c)
        for label, p, c in zip(hopf["specialpoint"].values, hopf["param"].values, hopf["param2"].values, strict=True)
        if _label_tokens(label)
    ]
    # The point BifurcationKit flagged at p = 13.131, C = 138.003, with the frequency's sign flipped and no converged bisection, is not reported.
    assert not [(p, c) for p, c in flagged if abs(p - 13.131) < 0.05 and abs(c - 138.003) < 0.05], flagged
    # The curve meets its Bautin point once on each sign of the frequency, and reports it once.
    gh = _points(curves["hopf"], "gh")
    assert len(gh) == 1 and all(abs(a - b) < 0.05 for a, b in zip(gh[0], BK_GH_PIN, strict=True)), gh
    # BifurcationKit continues a curve in C, so the finaliser stops it at the first step where p leaves its domain.
    assert all(((p := curve.branch["param"].values[1:-1]) >= -50).all() and (p <= 400).all() for curve in curves.values())
