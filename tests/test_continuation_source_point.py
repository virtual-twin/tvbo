"""A branch declares where it starts, and a backend that cannot honour that says so.

`Continuation.branches` accepts `source_point: "<kind>:<n>"`. The BifurcationKit codim-1 path emits a periodic-orbit continuation, which starts from a Hopf point; it has no equilibrium branch switching. Before, a `bp:` or `fold:` source was parsed for its index and its KIND was dropped, so the emitted Julia looked for Hopf points, found none where the declaration meant a pitchfork, and wrote a result with the branch simply missing — a spec that validates, a run that succeeds, and an output that is quietly short one branch.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from tvbo.generate.backends.bifurcationkit.adapter import BifurcationKitAdapter
from tvbo.generate.backends.continuation import ContinuationAdapter
from tvbo.run.runtimes.auto import _continued, _starts


def _branch(source_point, name="po"):
    """A minimal periodic-orbit BranchSwitch stand-in: only what `_prepare_branch` reads."""
    return SimpleNamespace(
        name=name, source_point=source_point, continuation=None, discretization=None, delta_p=None, bothside=None
    )


@pytest.mark.parametrize("source", ["hopf:all", "hopf:1", "hopf:-1", None])
def test_a_hopf_source_is_accepted(source):
    """The kinds this path actually emits, including the unset default."""
    assert BifurcationKitAdapter._prepare_branch(_branch(source))


@pytest.mark.parametrize("source", ["bp:1", "fold:2", "bp:all"])
def test_a_source_the_backend_cannot_start_from_is_refused(source):
    """Silently emitting a Hopf switch for a declared branch point is the failure this guards."""
    with pytest.raises(ValueError, match="source_point"):
        BifurcationKitAdapter._prepare_branch(_branch(source))


def test_the_refusal_names_the_branch_and_what_to_declare_instead():
    """A spec author has to be able to act on it without reading the adapter."""
    with pytest.raises(ValueError) as excinfo:
        BifurcationKitAdapter._prepare_branch(_branch("bp:1", name="nontrivial"))
    message = str(excinfo.value)
    assert "nontrivial" in message
    assert "hopf" in message
    assert "initial_state" in message


# ── One reading of `source_point` for every backend ───────────────────────


@pytest.mark.parametrize(
    ("declared", "parsed"),
    [
        ("hopf:all", ("HB", None)),
        ("hopf", ("HB", None)),
        ("HB:ALL", ("HB", None)),
        ("hopf:2", ("HB", 2)),
        ("hopf:-1", ("HB", -1)),
        ("fold:1", ("LP", 1)),
        ("saddle-node:3", ("LP", 3)),
        ("bp:-2", ("BP", -2)),
        ("branch_point:1", ("BP", 1)),
    ],
)
def test_every_spelling_reads_as_one_kind_and_index(declared, parsed):
    assert ContinuationAdapter.codim2_source(_branch(declared)) == parsed


def _parent_and_codim2(source_point):
    """A continuation freeing ``p``, and a branch of it continued in ``C`` from *source_point*."""
    parent = SimpleNamespace(free_parameters=[SimpleNamespace(name="p")])
    branch = _branch(source_point, name="c2")
    branch.continuation = SimpleNamespace(free_parameters=[SimpleNamespace(name="C")])
    return parent, branch


def test_an_undeclared_periodic_orbit_source_is_every_hopf_point():
    parent = SimpleNamespace(free_parameters=[SimpleNamespace(name="p")])
    assert ContinuationAdapter.PERIODIC_ORBIT_SOURCE == "hopf:all"
    assert ContinuationAdapter.periodic_orbit_source(_branch(None)) is None
    assert ContinuationAdapter.source_point(_branch(None), parent) == ("HB", None)


@pytest.mark.parametrize("undeclared", [None, ""])
def test_an_undeclared_codim2_source_is_refused_by_name(undeclared):
    """A fold curve or a Hopf curve: which one to continue is the declaration's to make, not a backend's."""
    parent, branch = _parent_and_codim2(undeclared)
    for read in (lambda: ContinuationAdapter.source_point(branch, parent), lambda: ContinuationAdapter.codim2_source(branch)):
        with pytest.raises(ValueError, match="two-parameter branch 'c2' declares no source_point"):
            read()


def test_a_codim2_source_may_be_any_kind():
    parent, branch = _parent_and_codim2("bp:2")
    assert ContinuationAdapter.source_point(branch, parent) == ("BP", 2)


@pytest.mark.parametrize("declared", ["hopf:x", "hopf:0", "hopf:1.5", "hopf:*", "pd:1", "hopfish:1", "3"])
def test_anything_else_is_refused_by_naming_the_accepted_forms(declared):
    """A non-numeric index read as "all" on one backend, as "last" on another and as nothing on a third."""
    with pytest.raises(ValueError, match=r"'<kind>:<n>'"):
        ContinuationAdapter.codim2_source(_branch(declared))


class Run(list):
    """A stand-in for a run of AUTO-07p: how many special points of each code its branches label, and by label the solution at one, which states a parameter ``p``."""

    def __init__(self, *branches, p=None):
        super().__init__(SimpleNamespace(labels=SimpleNamespace(by_label=dict(branch))) for branch in branches)
        self.p = p or {}

    def __call__(self, label):
        return SimpleNamespace(PAR={"p": self.p[label]})


THREE = Run({"HB": {4: None, 7: None}}, {"HB": {9: None}, "LP": {2: None}})


@pytest.mark.parametrize(
    ("index", "selected"), [(None, ["HB1", "HB2", "HB3"]), (1, ["HB1"]), (3, ["HB3"]), (-1, ["HB3"]), (-3, ["HB1"])]
)
def test_auto_counts_the_points_of_a_kind_from_one_and_back_from_the_last(index, selected):
    assert _starts(THREE, "HB", index) == selected


def test_an_index_past_the_points_found_is_refused_and_none_found_selects_none():
    with pytest.raises(ValueError, match="out of range"):
        _starts(THREE, "HB", 4)
    assert _starts(THREE, "BP", 2) == []


def test_auto_selects_every_cycle_at_the_value_a_branch_starts_from():
    marked = Run({"UZ": dict.fromkeys(range(3))}, p={"UZ1": 120.0, "UZ2": 200.0, "UZ3": 120.0000001})
    assert _starts(marked, "UZ", parameter="p", at=120.0, among=[120.0, 200.0]) == ["UZ1", "UZ3"]


@pytest.mark.parametrize("index", [3, None])
def test_a_branch_of_cycles_auto_cannot_continue_leaves_the_rest_standing(index, monkeypatch):
    """A run of cycles may have fewer folds than the ordinal asks for, and AUTO may fail from one it has."""
    monkeypatch.setattr("tvbo.run.runtimes.auto.steps", lambda run, states, parameters: ({}, None))

    def follow(constants, both, origin=None, point=None, name=None):
        if point == "LP1":
            raise RuntimeError("no convergence")
        return Run({"HB": {1: None}, "LP": {1: None, 2: None}})

    folds = {
        "name": "{parent}_folds_{point}",
        "start": {"kind": "LP", "index": index},
        "constants": {},
        "both": True,
        "second": "C",
    }
    orbit = {"name": "po_{point}", "start": {"kind": "HB", "index": 1}, "constants": {}, "both": False, "branches": [folds]}
    with pytest.warns(UserWarning, match="folds.* from .* failed"):
        recorded = _continued(follow, {}, True, [orbit], free="p", states={}, parameters={"p": "p", "C": "C"})
    (cycles,) = recorded["branches"]
    assert cycles["name"] == "po_HB1"
    assert [branch["name"] for branch in cycles["branches"]] == ([] if index else ["po_HB1_folds_LP2"])


@pytest.mark.parametrize(
    ("source", "julia"),
    [("hopf:all", None), ("hopf", None), ("hopf:2", "2"), ("hopf:-1", "end"), ("hopf:-2", "end-1"), (None, None)],
)
def test_bifurcationkit_emits_the_parsed_hopf_point(source, julia):
    """A bare kind is every point of it, and so is an undeclared source."""
    assert BifurcationKitAdapter._prepare_branch(_branch(source))["hopf_idx_jl"] == julia


@pytest.mark.parametrize(("source", "kind", "julia"), [("fold:2", "fold", "2"), ("bp", "bp", None), ("HB:-1", "hopf", "end")])
def test_bifurcationkit_codim2_emits_the_parsed_source(source, kind, julia):
    fp = SimpleNamespace(name="C", domain=SimpleNamespace(lo=0.0, hi=1.0))
    branch = _branch(source, name="c2")
    branch.continuation = SimpleNamespace(
        free_parameters=[fp],
        **{
            k: None
            for k in (
                "ds",
                "ds_min",
                "ds_max",
                "max_steps",
                "tol_stability",
                "nev",
                "n_inversion",
                "max_bisection_steps",
                "detect_bifurcation",
            )
        },
    )
    context = BifurcationKitAdapter._prepare_codim2_branch(branch, None, SimpleNamespace(parameters={}), (0.0, 1.0))
    assert (context["source_type"], context["source_idx_jl"], context["is_fold"]) == (kind, julia, kind in ("fold", "bp"))
