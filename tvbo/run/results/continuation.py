"""The result of a continuation, the same whichever tool ran it: `continuation_result` builds it from what the tool's program recorded.

A program records one continuation as plain data, a mapping of

- ``free``, the parameter it is continued in, and ``second``, the other one of a curve continued in two;
- ``branch``, its steps as a column of values for each recorded quantity: the parameters by name, else ``param``, the states, ``stable``, ``specialpoint``;
- ``points``, where the tool lists the special points it located apart from the steps, each with its ``type``, ``step`` and ``param``;
- ``profiles``, the cycles of a run along periodic orbits over one period, as ``[step, phase, state]``;
- ``name`` and ``source``, the kind of special point it started from, where it is a branch of another; and ``branches``, those started from it, in the same form.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import xarray as xr

from tvbo.specify.elaboration.continuations import special_point_code
from tvbo.specify.elaboration.outputs import container_name
from tvbo.specify.equations.symbols import BUILTIN_SHADOW

STEP = "step"
"""The dimension a continuation branch is laid out along."""

LABEL_VARS = ("specialpoint", "sp_status")
"""Branch variables holding text: a step's special points (``"hopf"``, ``"fold,bp"``) and its bisection status, ``""`` where there is none."""


class BifurcationResult:
    """One branch of a continuation, of equilibria, of periodic orbits or of special points in two parameters, with the branches started from it.

    Attributes:
        branch: Its steps as a Dataset along ``step``: the freed parameters under their names and as ``param`` and ``param2``, the state variables, ``stable``, and ``specialpoint``, the special points of each step separated by commas. A branch of periodic orbits holds ``max_<state>``, ``min_<state>`` and ``period``. Where the tool located a point between two steps, ``sp_param`` is the parameter there, ``sp_status`` whether its bisection converged, ``sp_precision`` the width it converged to, and ``sp_<name>`` each quantity recorded at it.
        ICS: The parameter it is continued in.
        second: The second parameter of a curve continued in two.
        source: The kind of special point such a curve is made of: ``fold``, ``hopf``, ``bp`` or ``cycle fold``.
        name: The branch's name, where it is started from another.
        model: The `Dynamics` continued.
        orbit_profiles: Every periodic orbit of the branch over one period, as ``[step, phase, state]``.
        periodic_orbits: The branches of periodic orbits started from it.
        codim2_curves: The curves in two parameters started from it, those of its periodic orbits' folds included.
    """

    def __init__(
        self,
        branch: xr.Dataset,
        *,
        ICS: str = "param",
        second: str | None = None,
        source: str | None = None,
        name: str | None = None,
        model=None,
        orbit_profiles=None,
        periodic_orbits=(),
        codim2_curves=(),
    ):
        self.branch = branch
        self.ICS = ICS
        self.second = second
        self.source = source
        self.name = name
        self.model = model
        self.orbit_profiles = orbit_profiles
        self.periodic_orbits = list(periodic_orbits)
        self.codim2_curves = list(codim2_curves)

    @property
    def n_steps(self) -> int:
        """How many continuation steps the branch holds."""
        return int(self.branch.sizes.get(STEP, 0))

    @property
    def states(self) -> list[str]:
        """The names of the state variables, empty where no model describes the branch."""
        return [str(name) for name in getattr(self.model, "state_variables", None) or ()]

    @property
    def df(self):
        """The branch as a pandas DataFrame, one row per step: a view for code that reads a table."""
        return self.branch.to_dataframe()

    def values(self, expression: str) -> np.ndarray:
        """*expression* at every step, a recorded variable or an expression of several.

        Raises:
            ValueError: It reads what the branch does not record.
        """
        if expression in self.branch.data_vars:
            return self.branch[expression].values
        from sympy import lambdify

        parsed = BUILTIN_SHADOW.parse(expression)
        names = sorted(map(str, parsed.free_symbols))
        if missing := [name for name in names if name not in self.branch.data_vars]:
            raise ValueError(
                f"{expression!r} reads {missing}, which the branch does not record; it has {sorted(self.branch.data_vars)}."
            )
        return np.asarray(lambdify(names, parsed, modules="numpy")(*(self.branch[name].values for name in names)), dtype=float)

    def to_dataset(self) -> xr.Dataset:
        """The branch as a file holds it: the parameters under their own names as coordinates of ``step``, which counts from 0 whatever the tool's own step numbers, and every other recorded quantity as a variable; empty for a branch without steps."""
        if not self.n_steps:
            return xr.Dataset()
        freed = {"param": self.ICS, "param2": self.second or "param2"}
        coords = {
            name: (STEP, self.branch[column].values.astype(float)) for column, name in freed.items() if column in self.branch
        }
        kept = {
            name: (STEP, da.values) for name, da in self.branch.data_vars.items() if name not in freed and name not in coords
        }
        return xr.Dataset(kept, coords={STEP: np.arange(self.n_steps), **coords}, attrs={"ICS": self.ICS})

    def plot(self, ax=None, **options):
        """The bifurcation diagram, or, where curves were continued in two parameters, those in the plane of both (`tvbo.report.plot.bifurcation.plot_diagram`)."""
        from tvbo.report.plot.bifurcation import plot_curves, plot_diagram

        return (plot_curves if self.codim2_curves else plot_diagram)(self, ax=ax, **options)

    def plot_3d(self, ax=None, **options):
        """The diagram in three dimensions, its periodic orbits as surfaces (`tvbo.report.plot.bifurcation.plot_3d`)."""
        from tvbo.report.plot.bifurcation import plot_3d

        return plot_3d(self, ax=ax, **options)

    def animate(self, dynamics, parameter, values, *dims, **options):
        """The course of *dynamics* beside this diagram as *parameter* takes each of *values* (`tvbo.report.plot.bifurcation.animate`)."""
        from tvbo.report.plot.bifurcation import animate

        return animate(self, dynamics, parameter, values, *dims, **options)


def continuation_result(recorded: Mapping, model=None) -> BifurcationResult:
    """The result of the continuation *recorded* of *model*, by the form this module states."""
    result = _branch(recorded, model)
    if recorded.get("points"):
        result.branch = _with_folds(result.branch)
    for declared in recorded.get("branches", ()):
        branch = _branch(declared, model)
        (result.codim2_curves if branch.second else result.periodic_orbits).append(branch)
    cycles = [declared for declared in recorded.get("branches", ()) if not declared.get("second")]
    for orbit, declared in zip(result.periodic_orbits, cycles, strict=True):
        for below in declared.get("branches", ()):
            branch = _branch(below, model)
            (result.codim2_curves if branch.second else orbit.periodic_orbits).append(branch)
    return result


def _branch(recorded: Mapping, model) -> BifurcationResult:
    """The one branch *recorded*, without those started from it."""
    free, second = recorded["free"], recorded.get("second")
    columns = dict(recorded["branch"])
    if recorded.get("points"):
        columns |= _located(columns, recorded["points"])
    if columns:
        columns["param"] = columns[free] = columns.get(free, columns.get("param"))
        if second:
            columns["param2"] = columns[second]
    return BifurcationResult(
        branch_table(columns),
        ICS=free,
        second=second,
        source=recorded.get("source"),
        name=recorded.get("name"),
        model=model,
        orbit_profiles=recorded.get("profiles"),
    )


def branch_table(columns: Mapping) -> xr.Dataset:
    """The Dataset holding *columns*, each one value per step, a label variable (`LABEL_VARS`) as text. A ``step`` column is the coordinate, the tool's own numbers of the steps; positions otherwise."""
    held = {name: labels(values) if name in LABEL_VARS else np.asarray(values) for name, values in columns.items()}
    steps = held.pop(STEP, None)
    if steps is None:
        steps = np.arange(len(next(iter(held.values()), ())))
    return xr.Dataset({name: (STEP, values) for name, values in held.items()}, coords={STEP: steps})


def labels(values) -> np.ndarray:
    """*values* as text, ``""`` for an absent one, however absence is spelled (``None``, NaN, ``"None"``, pandas's ``<NA>``)."""
    text = ["" if value is None else str(value) for value in np.ravel(np.asarray(values, dtype=object))]
    return np.array(["" if value.lower() in ("none", "nan", "<na>") else value for value in text], dtype=str)


def label_tokens(label) -> list[str]:
    """The special points one step's label lists, in lower case, the end of a branch left out."""
    return [token for token in (part.strip().lower() for part in str(label).split(",")) if token not in ("", "endpoint")]


def of_kind(specialpoint, kind: str) -> np.ndarray:
    """Which steps of a branch carry a special point of *kind*, from the label of each, in any spelling of either (`special_point_code`)."""
    wanted = special_point_code(kind) or kind.strip().lower()
    return np.array(
        [wanted in {special_point_code(token) or token for token in label_tokens(label)} for label in labels(specialpoint)],
        dtype=bool,
    )


def _located(columns: Mapping, points) -> dict:
    """The columns that place the special *points* a tool lists on the steps of *columns*: each on the step it names, else on the one nearest to it in the parameter. BifurcationKit labels the step past a crossing, so what it located between two steps stands beside the label."""
    n = len(columns["param"])
    steps, params = np.asarray(columns.get(STEP, np.arange(n))), np.asarray(columns["param"], dtype=float)
    kinds, status = [[] for _ in range(n)], [""] * n
    located: dict[str, np.ndarray] = {}
    for point in points:
        rows = np.flatnonzero(steps == point["step"])
        for row in rows if rows.size else [int(np.abs(params - point["param"]).argmin())]:
            if point["type"] not in kinds[row]:
                kinds[row].append(point["type"])
            status[row] = point.get("status", "")
            values = {key: point[key] for key in ("param", "norm", "idx", "precision") if key in point}
            for key, value in {**values, **point.get("record", {})}.items():
                located.setdefault(f"sp_{key}", np.full(n, np.nan))[row] = value
    return {"specialpoint": [",".join(kind) for kind in kinds], "sp_status": status, **located}


def _with_folds(branch: xr.Dataset) -> xr.Dataset:
    """*branch*, of equilibria, with each ``bp`` at a turn of the parameter named the fold it is.

    BifurcationKit labels both a branch point and a fold ``bp``; the taxonomy tells them apart by the geometry of the branch, a fold being where the parameter turns around. Without bisection the label stands on the step past the crossing, on the reversed half of a branch continued both ways the step before it, so the turn it belongs to is at its own step or at either neighbour.
    """
    course = branch["param"].values.astype(float)

    def turns(row: int) -> bool:
        """Whether the parameter turns around at *row*, against its nearest neighbours of another value."""
        before, after = (np.flatnonzero(side != course[row]) for side in (course[:row], course[row + 1 :]))
        if not (before.size and after.size):
            return False
        return (course[row] - course[before[-1]]) * (course[row + 1 + after[0]] - course[row]) < 0

    named = [
        ",".join(
            "fold"
            if special_point_code(kind) == "BP" and any(turns(at) for at in range(max(row - 1, 0), min(row + 2, len(course))))
            else kind
            for kind in label.split(",")
        )
        for row, label in enumerate(branch["specialpoint"].values)
    ]
    return branch.assign(specialpoint=(STEP, np.array(named, dtype=str)))


def _storable(da):
    """*da* in a dtype HDF5 accepts: an object column of labels becomes fixed-width text, so fold and Hopf markers survive the round trip.

    A missing entry becomes the empty string rather than the text ``"None"``, which would read back as a special point on every step of the branch, and text rather than bytes, so a consumer's ``== "hopf"`` still matches after the round trip.
    """
    if da.dtype != object:
        return da
    try:
        text = np.array(["" if v is None else str(v) for v in np.ravel(da.values)], dtype=str)
    except (TypeError, ValueError):
        return None
    return da.copy(data=text.reshape(da.shape))


def _branch_variables(prefix, branch):
    """``(n_steps, variables)`` for one continuation branch stored under *prefix*, or None when it has no stepped dataset.

    The branch keeps its own ``step`` dimension, renamed ``<prefix>__step`` so several branches and the sweep grid coexist, and its coordinates (the continuation parameter, e.g. ``G``) become data variables beside its observables.
    """
    bds = branch.to_dataset()
    if "step" not in bds.sizes:
        return None
    step = f"{prefix}__step"
    bds = bds.rename({"step": step}).reset_coords()
    variables = {}
    for vname, da in bds.data_vars.items():
        stored = _storable(da)
        if stored is not None:
            variables[f"{prefix}__{container_name(vname)}"] = stored
    return bds.sizes[step], variables


def _orbit_variables(prefix, branch, n_steps):
    """The orbit waveforms of a *branch* of periodic solutions stored under *prefix*, as ``{"<prefix>__profile": [step, phase, var]}``; empty where the branch carries none for its *n_steps*.

    A backend that reconstructs the orbits attaches them as ``orbit_profiles``, resampled over one period, so the waveform of every state variable at every step is in the container.
    """
    if branch.orbit_profiles is None:
        return {}
    profiles = np.asarray(branch.orbit_profiles, dtype=float)
    if profiles.shape[0] != n_steps:
        return {}
    names = branch.states or [f"v{j}" for j in range(profiles.shape[2])]
    phase, var = f"{prefix}__phase", f"{prefix}__var"
    return {
        f"{prefix}__profile": xr.DataArray(
            profiles,
            dims=[f"{prefix}__step", phase, var],
            coords={phase: np.linspace(0.0, 1.0, profiles.shape[1]), var: names},
        )
    }


def _cycle_variables(prefix, branch):
    """The variables of *branch* stored under *prefix* (`_branch_variables`), with its orbit waveforms where it carries them; empty for a branch without a stepped dataset."""
    stepped = _branch_variables(prefix, branch)
    if stepped is None:
        return {}
    n_steps, variables = stepped
    return {**variables, **_orbit_variables(prefix, branch, n_steps)}


def continuation_variables(prefix: str, result: BifurcationResult) -> dict:
    """The container variables of a continuation stored under *prefix*, empty where it has no stepped branch.

    The branches of periodic orbits started from it lie under ``__po<n>__``, counted from 0, those started from one of them under ``__po<n>__<name>__``, and each curve of special points in two parameters under ``__<name>__``, the name its backend gives it.
    """
    stepped = _branch_variables(prefix, result)
    if stepped is None:
        return {}
    variables = dict(stepped[1])
    for i, orbits in enumerate(result.periodic_orbits):
        variables |= _cycle_variables(f"{prefix}__po{i}", orbits)
        for below in orbits.periodic_orbits:
            variables |= _cycle_variables(f"{prefix}__po{i}__{container_name(below.name)}", below)
    for curve in result.codim2_curves:
        variables |= _cycle_variables(f"{prefix}__{container_name(curve.name)}", curve)
    return variables
