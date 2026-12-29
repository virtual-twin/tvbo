"""What the runtime asks of AUTO: the runs it starts, from which solution and with which constants, against a stand-in AUTO, so they are held where AUTO is not installed."""

from __future__ import annotations

import contextlib
import sys
from types import ModuleType, SimpleNamespace

import pytest

from tvbo.run.runtimes import auto as runtime

EQUILIBRIUM = {"IPS": 1, "ISW": 1, "DS": 0.1}
CYCLE_FOLD = {"IPS": 2, "ISW": 2, "DS": 0.1}
REPORTED = {"free": "p", "states": {}, "parameters": {"p": "p"}}


class Run(list):
    """A run of the stand-in with two Hopf points and one fold, whose solution at a point is a dictionary that names it."""

    def __init__(self, name):
        super().__init__([SimpleNamespace(labels=SimpleNamespace(by_label={"HB": {1: None, 2: None}, "LP": {3: None}}))])
        self.name = name

    def __call__(self, point):
        return {"point": f"{self.name}:{point}", "BR": 7, "LAB": 42}


def _branch(kind, constants, both=False, **slots):
    return {"name": "{parent}{point}", "start": {"kind": kind}, "constants": constants, "both": both, **slots}


@pytest.fixture
def calls(monkeypatch, tmp_path):
    """The keywords of every ``auto.run``, its results numbered in the order they were made; a run that starts from ``HB2`` fails."""
    made = []

    def run(**keywords):
        made.append(keywords)
        if isinstance(keywords.get("data"), dict) and keywords["data"]["point"].endswith("HB2"):
            raise RuntimeError("AUTO stopped")
        return Run(f"run{len(made)}")

    auto = ModuleType("auto")
    auto.run, auto.merge, auto.parseC = run, lambda course: course, SimpleNamespace(parseC=lambda: "own constants")
    monkeypatch.setitem(sys.modules, "auto", auto)
    monkeypatch.setenv("AUTO_DIR", str(tmp_path))
    monkeypatch.setattr(runtime, "steps", lambda run, states, parameters: ({}, None))
    return made


def test_the_first_run_starts_from_the_model_and_goes_both_ways(calls):
    runtime.on_fortran("model", EQUILIBRIUM, True, [], **REPORTED)
    assert [call["DS"] for call in calls] == [0.1, -0.1]
    for call in calls:
        assert (call["c"], call["s"], call["e"].rsplit("/", 1)[-1]) == ("own constants", None, "model")
        assert "data" not in call


def test_a_branch_starts_from_the_renumbered_solution_at_its_point(calls):
    """AUTO counts branches and labels on through every run started from another."""
    found = runtime.on_fortran("model", EQUILIBRIUM, False, [_branch("LP", EQUILIBRIUM, both=True)], **REPORTED)
    assert [call.get("data") for call in calls] == [None, *[{"point": "run1:LP1", "BR": 1, "LAB": 1}] * 2]
    assert [call["DS"] for call in calls[1:]] == [0.1, -0.1]
    assert not {"c", "s", "e"} & {*calls[1], *calls[2]}
    assert [branch["name"] for branch in found["branches"]] == ["LP1"]


def test_the_fold_of_a_cycle_is_restarted_before_it_is_continued(calls):
    """AUTO continues the fold of a cycle from a run that first computes the extended system there, in the direction declared."""
    runtime.on_fortran("model", EQUILIBRIUM, False, [_branch("LP", CYCLE_FOLD, both=True)], **REPORTED)
    _, restart, forward, backward = calls
    assert restart["data"] == {"point": "run1:LP1", "BR": 1, "LAB": 1}
    assert (forward["data"].name, backward["data"].name) == ("run2", "run2")
    assert [call["DS"] for call in (restart, forward, backward)] == [0.1, 0.1, -0.1]


def test_a_start_auto_cannot_continue_leaves_the_rest_standing(calls):
    below = _branch("LP", EQUILIBRIUM)
    with pytest.warns(UserWarning, match="'HB2' from HB2 failed: RuntimeError: AUTO stopped"):
        found = runtime.on_fortran("model", EQUILIBRIUM, False, [_branch("HB", EQUILIBRIUM, branches=[below])], **REPORTED)
    (branch,) = found["branches"]
    assert branch["name"] == "HB1"
    assert [nested["name"] for nested in branch["branches"]] == ["HB1LP1"]


def test_a_circuit_is_continued_from_the_point_its_settle_ends_on(monkeypatch, tmp_path):
    made = []

    class System:
        def __init__(self, **_):
            pass

        def run(self, **keywords):
            made.append(keywords)
            return None, Run(f"run{len(made)}")

    circuit = SimpleNamespace(get_run_func=lambda **_: None)
    monkeypatch.setenv("AUTO_DIR", str(tmp_path))
    monkeypatch.setattr("tvbo.run.runtimes.pyrates.loaded", lambda source: contextlib.nullcontext(circuit))
    monkeypatch.setattr(runtime, "_solutions_only", lambda: System)
    monkeypatch.setattr(runtime, "steps", lambda run, states, parameters: ({}, None))
    runtime.on_circuit("circuit", {"T": 10.0}, "EP", EQUILIBRIUM, True, [_branch("HB", CYCLE_FOLD)], **REPORTED)
    settle, *runs = made
    assert settle == {"T": 10.0}
    assert [(run["origin"].name, run["starting_point"], run["name"], run["bidirectional"]) for run in runs] == [
        ("run1", "EP", "equilibria", True),
        ("run2", "HB1", "HB1", False),
        ("run2", "HB2", "HB2", False),
    ]
    assert [run["IPS"] for run in runs] == [1, 2, 2]
