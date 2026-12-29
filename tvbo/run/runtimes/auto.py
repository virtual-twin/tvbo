"""Runs the continuations of an experiment in AUTO-07p, on the Fortran tvbo writes (`on_fortran`) or on what PyRates writes of a circuit, through PyCoBi (`on_circuit`).

A program hands over plain data (`tvbo.generate.backends.auto7p.adapter.AutoAdapter`): the source, the constants of the run along the equilibria, and the `branches` started from it. A branch states its `name`, the `start` it is continued from, its `constants`, whether it runs `both` ways, and the branches started from it in turn. What comes back is what `tvbo.run.results.continuation` reads.
"""

from __future__ import annotations

import contextlib
import io
import os
import tempfile
import warnings
from pathlib import Path

import numpy as np

from tvbo.generate.backends.auto7p.adapter import PERIOD

LABELS = {
    "HB": "hopf",
    "LP": "fold",
    "BP": "bp",
    "PD": "pd",
    "TR": "ns",
    "EP": "endpoint",
    "MX": "mx",
    "UZ": "uz",
    "BT": "bt",
    "CP": "cusp",
    "GH": "gh",
    "ZH": "zh",
}
"""AUTO's code of a special point → the name a result states it by."""


def auto_dir() -> str:
    """The folder of the AUTO-07p installation, which the environment variable ``AUTO_DIR`` names.

    Raises:
        OSError: ``AUTO_DIR`` is not set.
        FileNotFoundError: It names no folder.
    """
    named = os.environ.get("AUTO_DIR", "").strip()
    if not named:
        raise OSError(
            "AUTO_DIR is not set. Export it to your auto-07p installation, e.g. `export AUTO_DIR=$HOME/Applications/auto-07p`."
        )
    folder = Path(os.path.expandvars(named)).expanduser().resolve()
    if not folder.is_dir():
        raise FileNotFoundError(f"AUTO_DIR={str(folder)!r} does not point to an existing directory.")
    os.environ["AUTO_DIR"] = str(folder)
    return str(folder)


def on_fortran(source: str, constants: dict, both: bool, branches, **reported) -> dict:
    """The continuation of the model in the Fortran *source*, in a folder of its own."""
    auto_dir()
    with contextlib.redirect_stdout(io.StringIO()):
        import auto
        from auto import parseC

    with tempfile.TemporaryDirectory(prefix="tvbo_auto_") as folder, contextlib.chdir(folder):
        Path("model.f90").write_text(source)

        def follow(constants, both, origin=None, point=None, name=None):
            """A run from *point* of the run *origin*; the first run starts from no solution and AUTO's own constants, since AUTO keeps those of the last run of the process and would start from them."""
            start = {"c": parseC.parseC(), "s": None, "e": str(Path("model").resolve())} if origin is None else {}
            if origin is not None:
                start = {"data": _renumbered(origin(point))}
            if (constants["IPS"], constants["ISW"]) == (2, 2):
                start = {"data": auto.run(**start, **constants)}
            course = auto.run(**start, **constants)
            return auto.merge(course + auto.run(**start, **{**constants, "DS": -constants["DS"]})) if both else course

        return _continued(follow, constants, both, branches, **reported)


def on_circuit(source: str, settle: dict, begin: str, constants: dict, both: bool, branches, **reported) -> dict:
    """The continuation of the PyRates circuit *source*, from the point *begin* of the initial-value run *settle*, through the Fortran PyRates writes of it."""
    from tvbo.run.runtimes.pyrates import loaded

    auto_dir()
    with loaded(source) as circuit:
        circuit.get_run_func(
            func_name="tvbo_rhs",
            file_name="tvbo_bif",
            step_size=1e-4,
            auto=True,
            backend="fortran",
            solver="scipy",
            vectorize=False,
            float_precision="float64",
        )
        system = _solutions_only()(eq_file="tvbo_bif", working_dir=None, init_cont=False)
        _, settled = system.run(**settle)

        def follow(constants, both, origin=settled, point=begin, name="equilibria"):
            """A run from *point* of the run *origin*."""
            return system.run(origin=origin, starting_point=point, name=name, bidirectional=both, **constants)[1]

        return _continued(follow, constants, both, branches, **reported)


def _solutions_only():
    """PyCoBi's `ODESystem` without the table it builds of each run, whose cost grows with the square of the steps saved and which nothing reads, each run numbered anew (`_renumbered`)."""
    from pandas import DataFrame
    from pycobi import ODESystem

    class SolutionsOnly(ODESystem):
        def _create_summary(self, **_):
            return DataFrame()

        def get_solution(self, cont, point=None):
            solution, *kind = super().get_solution(cont, point)
            return (solution if point is None else _renumbered(solution), *kind)

    return SolutionsOnly


def _renumbered(solution):
    """The AUTO *solution*, renumbered so that the run started from it counts anew: AUTO counts branches and labels on through every run started from another, and its files hold no branch number above 9999."""
    solution["BR"] = solution["LAB"] = 1
    return solution


def _continued(follow, constants, both, branches, free: str, states: dict, parameters: dict) -> dict:
    """The run along the equilibria by *follow* and every branch started from it. *free* is its free parameter, and *states* and *parameters* say how the source spells what a table reports."""

    def table(run, free, second=None) -> dict:
        """What is reported of *run*."""
        freed = {name: parameters[name] for name in (free, second) if name}
        columns, profiles = steps(run, states, freed)
        return {"free": free, "second": second, "branch": columns, "profiles": profiles}

    def started(run, branches, free, parent="") -> list[dict]:
        """Each of *branches* from every point of *run* it starts from. A start AUTO cannot continue is warned about and left out, and so is a point one run of cycles among several lacks."""
        found = []
        for branch in branches:
            try:
                selected = _starts(run, **branch["start"])
            except ValueError as error:
                if not parent:
                    raise
                _skipped(branch["name"], parent, error)
                continue
            for number, point in enumerate(selected, 1):
                name = branch["name"].format(parent=parent, point=point, number=number)
                try:
                    course = follow(branch["constants"], branch["both"], run, point, name)
                except Exception as error:
                    _skipped(name, point, error)
                    continue
                own = branch.get("free", free)
                found.append(
                    {
                        "name": name,
                        "source": branch.get("source"),
                        **table(course, own, branch.get("second")),
                        "branches": started(course, branch.get("branches", ()), own, name),
                    }
                )
        return found

    course = follow(constants, both)
    return {**table(course, free), "branches": started(course, branches, free)}


def _skipped(name: str, point: str, error: Exception) -> None:
    """Warn that the branch *name* is not continued from *point*, which *error* stopped, so that one failed start leaves the rest standing."""
    warnings.warn(f"Continuation of branch {name!r} from {point} failed: {type(error).__name__}: {error}", stacklevel=3)


def _starts(run, kind: str, index: int | None = None, parameter=None, at=None, among=()) -> list[str]:
    """AUTO's labels, ``HB1`` the first, of the points of the code *kind* on *run*: the one at the 1-based *index*, a negative one counting back from the last, or every one; or those where *parameter* takes the value *at*, the nearest to it *among* the values the run marks.

    A run without a point of the kind selects none.

    Raises:
        ValueError: *index* lies past either end of the points found.
    """
    found = sum(len(branch.labels.by_label.get(kind) or {}) for branch in run)
    points = [f"{kind}{ordinal}" for ordinal in range(1, found + 1)]
    if at is not None:
        return [point for point in points if min(among, key=lambda value: abs(value - run(point).PAR[parameter])) == at]
    if index is None or not points:
        return points
    position = index - 1 if index > 0 else found + index
    if not 0 <= position < found:
        raise ValueError(f"source point {index} is out of range: the continuation found {found} ({', '.join(points)}).")
    return [points[position]]


def steps(run, states: dict, parameters: dict):
    """The columns of an AUTO *run*, one value per step, and, of a run of cycles, their profiles as ``[step, phase, state]``, else ``None``.

    The values come from the solutions AUTO saved, so a step it saved none of is left out. Its own branch table cuts a name after 13 characters, lists six state variables at most and keeps no minimum of a cycle; from it come the special points and the stability of every step (`_stability`).

    Args:
        run: AUTO's ``bifDiag``.
        states: Every state variable by its name in the model, with its name in the source.
        parameters: The free parameters likewise, the primary first.
    """
    points = [branch._gettypelabel(step) for branch in run for step in range(len(branch))]
    saved = np.array(["solution" in point for _, point in points], dtype=bool)
    if not saved.any():
        return {}, None
    solved = [point["solution"] for _, point in points if "solution" in point]
    rows = [solved[0].coordnames.index(name) for name in states.values()]
    values = [np.asarray(solution.coordarray, dtype=float)[rows] for solution in solved]

    columns = {name: np.array([float(solution.PAR[source]) for solution in solved]) for name, source in parameters.items()}
    highest = np.array([value.max(axis=1) for value in values])
    columns.update(zip(states, highest.T, strict=True))
    profiles = None
    if solved[0]["IPS"] == 2:
        lowest = np.array([value.min(axis=1) for value in values])
        columns.update({f"max_{name}": column for name, column in zip(states, highest.T, strict=True)})
        columns.update({f"min_{name}": column for name, column in zip(states, lowest.T, strict=True)})
        columns["period"] = np.array([float(solution.PAR(PERIOD)) for solution in solved])
        profiles = np.array([_on_one_phase(solution, rows) for solution in solved])
    columns["stable"] = np.concatenate([_stability(branch) for branch in run])[saved]
    columns["specialpoint"] = [LABELS.get(kind, "") for kind, point in points if "solution" in point]
    columns["branch_id"] = np.repeat(np.arange(len(run)), [len(branch) for branch in run])[saved]
    return columns, profiles


def _on_one_phase(solution, rows, n_phase=101) -> np.ndarray:
    """The variables at *rows* of the cycle *solution* over one period, as ``[phase, variable]``: AUTO meshes every cycle adaptively, and one grid lets the cycles of a branch stand in one array."""
    phase = np.asarray(solution.indepvararray, dtype=float)
    grid = np.linspace(phase[0], phase[-1], n_phase)
    return np.column_stack([np.interp(grid, phase, solution.coordarray[row]) for row in rows])


def _stability(branch) -> np.ndarray:
    """Whether each step of the AUTO *branch* is stable, from the last step of each stretch of one stability, which AUTO counts from 1 and signs: negative where the stretch is stable."""
    ends = np.array(branch.stability(), dtype=int)
    return np.repeat(ends < 0, np.diff(np.abs(ends), prepend=0))
