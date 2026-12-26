"""Writes the continuations of an experiment as a program that runs them in AUTO-07p: the Fortran of each model, and what is continued from where (`tvbo.run.runtimes.auto`).

`AutoAdapter` states what AUTO-07p is told on both backends that run it, this one, on the Fortran tvbo writes, and `tvbo.generate.backends.pyrates.bifurcation`, on the Fortran PyRates writes.
"""

from __future__ import annotations

import numpy as np

from tvbo.generate.backends.continuation import ContinuationAdapter
from tvbo.specify.records import as_list

PERIOD, ANGLE = 11, 12
"""The entries of ``PAR`` AUTO-07p keeps for the period and the angle of a cycle; the parameters of a model take the others."""

FUNC_ARGUMENTS = ("ndim", "u", "icp", "par", "ijac", "f", "dfdu", "dfdp")
"""The arguments of AUTO's ``FUNC`` subroutine, in scope wherever the emitted model's symbols are, so a symbol spelled like one is renamed (`fortran_names`)."""

CYCLE_FOLD = "cycle fold"
"""The source a result records for a fold of limit cycles continued in two parameters, beside the `ContinuationAdapter.SOURCE_KINDS` names of the equilibrium curves."""


def par_index(position: int) -> int:
    """The entry of ``PAR`` the parameter at the zero-based *position* of a model stands in."""
    return position + 1 if position < PERIOD - 1 else position + 3


class AutoAdapter(ContinuationAdapter):
    """What AUTO-07p continues, stated as plain data: the constants of the run along the equilibria and of every branch started from it, with the point each starts from. A subclass adds the source of a model and where its first run starts."""

    TEMPLATE = "tvbo-auto-continuations.py.mako"

    RUN: str
    """The function of `tvbo.run.runtimes.auto` the program hands each plan to."""

    CONTINUES_FROM_CYCLES = True

    AUTO_CONSTANTS = {
        "NMX": ("max_steps", int, 1000),
        "DS": ("ds", float, 0.01),
        "DSMIN": ("ds_min", float, 1e-6),
        "DSMAX": ("ds_max", float, 0.1),
        "EPSL": ("newton_tol", float, 1e-7),
        "EPSU": ("newton_tol", float, 1e-7),
        "ITNW": ("newton_max_iterations", int, 5),
        "ITMX": ("newton_max_iterations", int, 9),
    }
    """The AUTO-07p constants a continuation declares, each with its slot, its type and its value where the slot is unset. AUTO tests the Newton correction rather than the residual, so ``newton_tol`` sets both of its relative criteria, EPSL on the parameter and EPSU on the state."""

    AUTO_FIXED_CONSTANTS = {"EPSS": 1e-6, "NWTN": 3, "IADS": 1, "IAD": 3, "ISP": 2, "MXBF": 50}
    """The AUTO-07p constants of every run on both AUTO backends: how precisely it locates a special point and how it adapts."""

    AUTO_LABELS = 9000
    """How many solutions a run saves at most. AUTO-07p writes a solution's number in four digits, and a run of more than 9999 cannot be read back."""

    @classmethod
    def auto_constants(cls, continuation, parent=None) -> dict:
        """The constants of a run of *continuation* on both AUTO backends: `AUTO_FIXED_CONSTANTS`, and those it declares (`AUTO_CONSTANTS`), each slot it leaves unset taken from *parent* (`setting`). A result is read from the solutions a run saves, so it saves every step, or every n-th where its steps are more than `AUTO_LABELS`."""
        constants = dict(cls.AUTO_FIXED_CONSTANTS)
        for key, (slot, cast, default) in cls.AUTO_CONSTANTS.items():
            value = cls.setting(slot, continuation, parent)
            constants[key] = cast(default if value is None else value)
        constants["NPR"] = 1 + constants["NMX"] // cls.AUTO_LABELS
        return constants

    @classmethod
    def auto_mesh(cls, branch, parent=None) -> dict:
        """The mesh AUTO-07p solves the cycles of *branch* on: the ``mesh_intervals`` and ``degree`` of its discretization, else of the one of *parent*, the branch of cycles it starts from, else of the schema's default one."""
        from tvbo.specify.datamodel import Discretization

        discretization = cls.setting("discretization", branch, parent) or Discretization()
        return {"NTST": cls.mesh_setting(discretization, "mesh_intervals"), "NCOL": cls.mesh_setting(discretization, "degree")}

    def prepare_context(self) -> dict:
        """The plans, and the function that runs one."""
        return {**super().prepare_context(), "run": self.RUN, "backend": self.backend}

    def plan(self, model, continuation) -> dict:
        """The keywords of `RUN`: the `source` of *model*, the constants of the run along the equilibria, the branches started from it, and the names a result reports."""
        name, lo, hi = self.free_parameter(continuation, model)
        names = self.names(model)
        source, first = self.first_run(model, continuation)
        constants = {
            "ICP": [names[name]],
            "RL0": lo,
            "RL1": hi,
            "IPS": 1,
            "ILP": 1,
            "ISW": 1,
            **self.auto_constants(continuation),
        }
        return {
            **source,
            "constants": {**constants, **first},
            "both": self.bothside(continuation),
            "branches": [
                self._curve(branch, continuation, model, constants)
                if self.is_codim2(branch, continuation)
                else self._cycles(branch, continuation, model, constants)
                for branch in self.branches_of(continuation).values()
            ],
            "free": name,
            "states": {state: names[state] for state in model.state_variables},
            "parameters": {parameter: names[parameter] for parameter in self._freed(continuation)},
        }

    def names(self, model) -> dict[str, str]:
        """Each symbol of *model* as its source spells it."""
        raise NotImplementedError

    def first_run(self, model, continuation) -> tuple[dict, dict]:
        """The source of *model* and what else `RUN` starts from, as its keywords, and the constants of the run along the equilibria beside those both backends set."""
        raise NotImplementedError

    def _freed(self, continuation) -> list[str]:
        """Every parameter *continuation* or a branch of it frees, once each."""
        nested = (branch.continuation for branch in self.declared_branches(continuation))
        freed = (as_list(getattr(declaring, "free_parameters", None)) for declaring in (continuation, *nested))
        return list(dict.fromkeys(str(parameter.name) for parameters in freed for parameter in parameters))

    def _cycles(self, branch, continuation, model, equilibria: dict) -> dict:
        """The periodic-orbit *branch*: from each Hopf point its `source_point` selects, and from its cycles the branches below it. The run marks every cycle at a value one of those starts from."""
        below = self.cycle_branches(branch, continuation)
        (free,) = equilibria["ICP"]
        starts = sorted({value for value in map(self.source_value, below.values()) if value is not None})
        constants = {
            **equilibria,
            "ICP": [free, PERIOD],
            "IPS": 2,
            "UZR": {free: starts} if starts else {},
            **self.auto_constants(branch.continuation, continuation),
            **self.auto_mesh(branch),
        }
        return {
            "name": f"{branch.name}_{{point}}",
            "start": {"kind": "HB", "index": self.periodic_orbit_source(branch)},
            "constants": constants,
            "both": self.bothside(branch),
            "branches": [self._from_cycles(each, branch, continuation, model, constants, starts) for each in below.values()],
        }

    def _curve(self, branch, continuation, model, equilibria: dict) -> dict:
        """The two-parameter *branch* from the special points its `source_point` selects.

        AUTO's ``ISW=2`` traces the curve with both parameters free. It bounds the primary by ``RL0`` and ``RL1``, the bounds of the run along the equilibria, so the second parameter's domain stops the curve through ``UZSTOP``.
        """
        kind, index = self.codim2_source(branch)
        second, symbol, bounds = self._second(branch, continuation, model)
        return {
            "name": self.codim2_curve_name(branch, "{point}"),
            "start": {"kind": kind, "index": index},
            "constants": {
                **equilibria,
                "ICP": [*equilibria["ICP"], symbol],
                "ISW": 2,
                "ILP": 0,
                "UZSTOP": {symbol: bounds},
                **self.auto_constants(branch.continuation, continuation),
            },
            "both": self.bothside(branch),
            "source": self.SOURCE_KINDS[kind],
            "second": second,
        }

    def _from_cycles(self, branch, cycles, continuation, model, constants: dict, starts: list) -> dict:
        """The *branch* of the periodic-orbit branch *cycles*: its folds in two parameters, or from each cycle at the value `source_point` names, one of the *starts* the run marks, those cycles in the second parameter with the first held there."""
        second, symbol, bounds = self._second(branch, continuation, model)
        shared = {
            **constants,
            "UZR": {},
            "UZSTOP": {symbol: bounds},
            **self.auto_constants(branch.continuation, continuation),
            **self.auto_mesh(branch, cycles),
        }
        at = self.source_value(branch)
        if at is None:
            return {
                "name": "{parent}_" + self.codim2_curve_name(branch, "{point}"),
                "start": {"kind": "LP", "index": self.codim2_source(branch)[1]},
                "constants": {**shared, "ISW": 2, "ICP": [constants["ICP"][0], symbol, PERIOD]},
                "both": self.bothside(branch),
                "source": CYCLE_FOLD,
                "second": second,
            }
        return {
            "name": f"{branch.name}_{{number}}",
            "start": {"kind": "UZ", "parameter": constants["ICP"][0], "at": at, "among": starts},
            "constants": {**shared, "ICP": [symbol, PERIOD], "RL0": bounds[0], "RL1": bounds[1]},
            "both": self.bothside(branch),
            "free": second,
        }

    def _second(self, branch, continuation, model) -> tuple[str, str, list[float]]:
        """The second parameter of *branch*, by its name and as the source spells it, and its bounds."""
        second = self.codim2_parameter(branch, continuation)
        name = str(second.name)
        return name, self.names(model)[name], list(self.parameter_bounds(second, model, f"branch {branch.name!r}"))


class NumContAdapter(AutoAdapter):
    """Writes the continuations of an experiment for AUTO-07p on the Fortran of `fortran`."""

    RUN = "on_fortran"

    backend = "numcont"

    def names(self, model) -> dict[str, str]:
        """AUTO is told the names of the model itself (``parnames``, ``unames``), whatever the Fortran calls them."""
        return {str(name): str(name) for name in (*model.state_variables, *model.parameters)}

    def first_run(self, model, continuation) -> tuple[dict, dict]:
        """The Fortran of *model*, and its dimensions, names and values, the state the run starts from, and ``JAC``, inherited by every run started from this one: -1 where the source carries the Jacobian, else AUTO differences ``FUNC``."""
        jacobian = _state_jacobian(model, continuation)
        parameters = {par_index(i): str(name) for i, name in enumerate(model.parameters)}
        start = start_state(model, continuation)
        return {"source": fortran(model, jacobian)}, {
            "NDIM": len(start),
            "NPAR": max([ANGLE, *parameters]),
            "parnames": {**parameters, PERIOD: "PERIOD", ANGLE: "ANGLE"},
            "unames": {i: str(name) for i, name in enumerate(model.state_variables, 1)},
            "PAR": _param_values(model),
            "U": {i: float(value) for i, value in enumerate(start, 1)},
            "IID": 0,
            "JAC": -1 if jacobian else 0,
        }


def fortran(model, jacobian: dict | None = None) -> str:
    """The AUTO-07p source of *model*, its right-hand side as the subroutine ``FUNC``, which carries the *jacobian* where one is given (`_state_jacobian`) and zeroes the coupling inputs of a single node."""
    from tvbo.generate.templates import lookup

    emitted = [
        *model.state_variables,
        *model.parameters,
        *(model.in_dependency_order("derived_variables") if model.derived_variables else ()),
        *(model.in_dependency_order("derived_parameters") if model.derived_parameters else ()),
    ]
    return lookup.get_template("tvbo-auto7p.f90.mako").render(
        model=model,
        replace=fortran_names(emitted, reserved=FUNC_ARGUMENTS),
        coupling_zero=list(model.coupling_inputs or ()),
        jacobian=jacobian,
    )


def fortran_names(names, reserved=()) -> dict[str, str]:
    """Each of *names* as Fortran may declare it, keyed by the name: the one renaming both AUTO-07p Fortran emitters apply.

    Fortran is case-insensitive, so two names differing only in case are one symbol there. A name whose lowercase spelling is one of *reserved* (the enclosing subroutine's own arguments) is suffixed ``_par``; of names sharing a lowercase spelling, one starting in lowercase is suffixed ``low``, so ``A`` keeps its name and ``a`` becomes ``alow``. Every other name is its own.

    Raises:
        ValueError: If two of the Fortran names still differ only in case.
    """
    names = list(dict.fromkeys(str(name) for name in names))
    reserved = {str(name).lower() for name in reserved}
    lowered = [name.lower() for name in names]

    def rename(name):
        if name.lower() in reserved:
            return name + "_par"
        if name[0].islower() and lowered.count(name.lower()) > 1:
            return name + "low"
        return name

    renamed = {name: rename(name) for name in names}
    spelled: dict[str, list[str]] = {}
    for name, fortran in renamed.items():
        spelled.setdefault(fortran.lower(), []).append(name)
    clashes = [group for group in spelled.values() if len(group) > 1]
    if clashes:
        raise ValueError(
            "these names are one symbol in case-insensitive Fortran, and no rename separates them: "
            + "; ".join(", ".join(f"{name!r} as {renamed[name]!r}" for name in group) for group in clashes)
            + "."
        )
    return renamed


SCIPY_SOLVERS = {"Dopri5": "RK45", "Dopri853": "DOP853"}
"""Each canonical integration method SciPy's ``solve_ivp`` implements → its name there, the Dormand–Prince pairs; ``solve_ivp``'s own method names (``SOLVE_IVP_METHODS``) are taken as they are."""

SOLVE_IVP_METHODS = ("RK45", "RK23", "DOP853", "Radau", "BDF", "LSODA")


def start_state(model, cont) -> np.ndarray:
    """The state AUTO starts *cont* from, by the ``initial_state`` `ContinuationAdapter.initial_state` resolves.

    - ``given`` and ``newton``: *model*'s declared initial state (`ContinuationAdapter.declared_state`), which `ContinuationAdapter.start_dynamics` set to the Newton equilibrium for ``newton``, with no integration.
    - ``time_integration``, the default: integrate the model's vector field for ``initial_state.duration`` time units and return the final state, by the ``initial_state.solver`` declared. An adaptive solver SciPy implements (`SCIPY_SOLVERS`, `SOLVE_IVP_METHODS`) runs at the ``initial_state``'s ``abs_tol`` and ``rel_tol``, the pair BifurcationKit reads; a fixed-step method (Euler, Heun, RungeKutta4thOrder) steps by its update expression (`integration_step`) at the solver's ``step_size``. Without a solver the settle is SciPy's LSODA, tolerance-controlled like BifurcationKit's rather than stepped by a fixed-step method, which a stiff or fast model would take outside its stability region at a step nobody declared.

    Raises:
        ValueError: The solver is one SciPy does not implement (``Tsit5``, `Solver.method`'s default, among them), a fixed-step method without a ``step_size``, or an adaptive one with one.
        RuntimeError: The adaptive integration fails.
    """
    from scipy.integrate import solve_ivp

    from tvbo.specify.datamodel import InitialState, Integrator
    from tvbo.specify.elaboration.integration import integration_method, integration_step

    x0 = ContinuationAdapter.declared_state(model)
    if not ContinuationAdapter.integrates_to_start(cont):
        return x0

    declared, default = ContinuationAdapter.initial_state(cont), InitialState()
    duration, atol, rtol = (
        float(getattr(default, slot) if getattr(declared, slot, None) is None else getattr(declared, slot))
        for slot in ("duration", "abs_tol", "rel_tol")
    )
    tolerances = {"atol": atol, "rtol": rtol}
    solver = getattr(declared, "solver", None)
    name = str(solver.method) if solver is not None else "LSODA"
    step_size = getattr(solver, "step_size", None)
    canonical = integration_method(name, strict=False)
    dfun = model.execute(format="python")

    adaptive = SCIPY_SOLVERS.get(canonical, name if name in SOLVE_IVP_METHODS else None)
    if adaptive is not None:
        if step_size:
            raise ValueError(
                f"initial_state.solver declares step_size {step_size} for {name}, an adaptive solver, which chooses its own step from abs_tol and rel_tol"
            )
        solution = solve_ivp(lambda t, u: dfun(u, t), (0.0, duration), x0, method=adaptive, **tolerances)
        if not solution.success:
            raise RuntimeError(f"the time-integration warm-up of {model.name} failed: {solution.message}")
        return np.asarray(solution.y[:, -1], dtype=float)

    try:
        step = integration_step(Integrator(method=canonical or name))
    except ValueError as err:
        raise ValueError(
            f"initial_state.solver.method {name!r} is not a solver the numcont warm-up can integrate by: it integrates with SciPy, by one of "
            f"{', '.join(SOLVE_IVP_METHODS)}, Dopri5 or Dopri853, or by a fixed-step method (Euler, Heun, RungeKutta4thOrder) at a step_size. "
            f"Declare one of them, or continue on bifurcationkit, which hands {name!r} to DifferentialEquations.jl."
        ) from err
    if not step_size:
        raise ValueError(
            f"initial_state.solver.method {name!r} is a fixed-step method, and initial_state.solver declares no step_size"
        )
    state = x0
    for k in range(int(round(duration / step_size))):
        state = step(dfun, state, k * step_size, step_size)
    return np.asarray(state, dtype=float)


def _param_values(model) -> dict[str, float]:
    """Default parameter values keyed by name (skips None)."""
    from tvbo.specify.elaboration.values import is_array_valued

    out = {}
    for p in model.parameters.values():
        if p.value is not None and not is_array_valued(p.value):
            out[p.name] = float(p.value)
    return out


def _state_jacobian(model, continuation) -> dict | None:
    """The nonzero entries of the Jacobian ``DFDU`` of *model*'s single node, keyed by 0-based ``(equation, state variable)``, where *continuation* declares a two-parameter branch; else ``None``.

    AUTO-07p differences ``FUNC`` wherever the source supplies no ``DFDU``, and on a two-parameter curve it differences that Jacobian again, which leaves its Newton corrector too little accuracy to meet the ``newton_tol`` an equilibrium meets, so the curve stops short. So the source carries the analytic Jacobian there, with every model function inlined and every coupling input zeroed as ``FUNC`` zeroes it, and AUTO runs with ``JAC=-1``, differencing only in the parameters. A continuation without a two-parameter branch keeps AUTO's differences, which meet its tolerances, rather than paying for a symbolic Jacobian whose size grows with the model's. Where an entry has no closed form (a derivative of ``abs``, ``Mod`` or ``Heaviside``, or of a function SymPy cannot differentiate), this is ``None`` too, and AUTO differences.
    """
    import sympy as sp
    from sympy.core.function import AppliedUndef

    from tvbo.specify.elaboration.linear_response import jacobian_terms

    branches = ContinuationAdapter.declared_branches(continuation)
    if not any(ContinuationAdapter.is_codim2(branch, continuation) for branch in branches):
        return None
    zero = {sp.Symbol(name): sp.S.Zero for name in model.coupling_inputs or ()}
    jacobian = jacobian_terms(model, inline_functions=True)["Jloc"].xreplace(zero)
    entries = {(i, j): jacobian[i, j] for i in range(jacobian.rows) for j in range(jacobian.cols) if jacobian[i, j] != 0}
    if any(entry.has(sp.Derivative, sp.Subs, sp.DiracDelta) or entry.atoms(AppliedUndef) for entry in entries.values()):
        return None
    return entries
