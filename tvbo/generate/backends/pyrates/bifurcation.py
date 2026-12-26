"""Writes the continuations of an experiment for AUTO-07p on the Fortran PyRates writes of its circuit, which PyCoBi runs (`tvbo.run.runtimes.auto.on_circuit`)."""

from __future__ import annotations

from tvbo.generate.backends.auto7p.adapter import AutoAdapter
from tvbo.generate.backends.pyrates.circuit import pyrates_names, to_pyrates_yaml_string


class PyRatesBifurcationAdapter(AutoAdapter):
    """What `AutoAdapter` states, on the PyRates circuit of each model."""

    RUN = "on_circuit"

    backend = "pyrates-bifurcation"

    CONTINUES_FROM_CYCLES = False

    TIME_RUN = {
        "c": "ivp",
        "name": "time",
        "DS": 1e-4,
        "DSMIN": 1e-10,
        "DSMAX": 1.0,
        "EPSL": 1e-08,
        "EPSU": 1e-08,
        "EPSS": 1e-06,
        "NMX": 50000,
    }
    """The initial-value run of PyRates's constants file (``c.ivp``), which integrates the model from its compiled initial state, ``PAR(14)`` its time; the run along the equilibria starts on it."""

    @classmethod
    def refuse_unrunnable(cls, model, continuation, name: str | None = None) -> None:
        """What no backend runs, and a settle that declares ``initial_state.solver``: PyRates settles by AUTO-07p's own initial-value run (`TIME_RUN`), which integrates by no solver a continuation can name.

        Raises:
            ValueError: *continuation* integrates to its start and declares a solver.
        """
        super().refuse_unrunnable(model, continuation, name)
        solver = getattr(cls.initial_state(continuation), "solver", None)
        if solver is not None and cls.integrates_to_start(continuation):
            raise ValueError(
                f"continuation {name or getattr(continuation, 'name', '?')!r} settles by initial_state.solver {str(getattr(solver, 'method', solver))!r}, and "
                "pyrates-bifurcation settles by AUTO-07p's own initial-value run, which takes no solver. Drop the solver, or continue on "
                "auto-07p (SciPy solvers) or bifurcationkit (DifferentialEquations.jl solvers)."
            )

    def names(self, model) -> dict[str, str]:
        """The names PyRates's Fortran declares the symbols of *model* under."""
        return pyrates_names(model, fortran=True)

    def first_run(self, model, continuation) -> tuple[dict, dict]:
        """The circuit of *model*, the initial-value run it settles by, and the point of that run the equilibria are continued from: where *continuation* integrates to its start, the first user point, ``PAR(14)`` at the ``initial_state`` duration; otherwise the first point of a single step, the model's initial state as `ContinuationAdapter.start_dynamics` left it."""
        settle, begin = {**self.TIME_RUN, "NMX": 1}, "EP1"
        if self.integrates_to_start(continuation):
            duration = float(self.initial_state(continuation).duration)
            settle, begin = {**self.TIME_RUN, "UZR": {14: duration}, "STOP": {"UZ1"}}, "UZ1"
        return {"source": to_pyrates_yaml_string(model, fortran=True, seed=None), "settle": settle, "begin": begin}, {}
