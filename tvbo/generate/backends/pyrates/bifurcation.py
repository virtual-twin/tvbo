"""PyRates/PyCoBi bifurcation analysis backend adapter for SimulationExperiment.

Uses PyRates to generate Fortran code for AUTO-07p, and PyCoBi as the Python interface to run parameter continuations and detect bifurcations.

Reuses the same ``Continuation`` schema as the BifurcationKit.jl backend, so ``exp.run("pyrates-bifurcation")`` and ``exp.run("bifurcationkit.jl")`` accept the same YAML specification.
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING

from tvbo.generate.backends.base import ContinuationAdapter
from tvbo.generate.backends.pyrates.circuit import pyrates_names

if TYPE_CHECKING:
    from tvbo.run.analysis.bifurcation import BifurcationResult


def _solutions_only():
    """PyCoBi's `ODESystem` without the table it builds of each run, whose cost grows with the square of the steps saved and which nothing reads, each run numbered anew (`tvbo.generate.backends.auto7p.adapter.start_solution`)."""
    from pandas import DataFrame
    from pycobi import ODESystem

    from tvbo.generate.backends.auto7p.adapter import start_solution

    class SolutionsOnly(ODESystem):
        def _create_summary(self, **_):
            return DataFrame()

        def get_solution(self, cont, point=None):
            solution, *kind = super().get_solution(cont, point)
            return (solution if point is None else start_solution(solution), *kind)

    return SolutionsOnly


class PyRatesBifurcationAdapter(ContinuationAdapter):
    """Adapter for running bifurcation analysis via PyRates + PyCoBi (AUTO-07p).

    Like ``BifurcationKitAdapter``, it renders one ``(Dynamics, Continuation)`` pair at a time and takes that pair's resolution from [`ContinuationAdapter`](#tvbo.generate.backends.base.ContinuationAdapter).
    """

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
    """The AUTO-07p initial-value run of PyRates's constants file (``c.ivp``), which integrates the model from its compiled initial state, ``PAR(14)`` its time; the parameter run starts on it (`start_run`)."""

    @classmethod
    def refuse_unrunnable(cls, model, continuation, name: str | None = None) -> None:
        """`ContinuationAdapter.refuse_unrunnable`, and a settle that declares ``initial_state.solver``: PyRates settles by AUTO-07p's own initial-value run (`TIME_RUN`), which integrates by no solver a continuation can name.

        Raises:
            ValueError: If *continuation* integrates to its start and declares a solver.
        """
        super().refuse_unrunnable(model, continuation, name)
        solver = getattr(cls.initial_state(continuation), "solver", None)
        if continuation is not None and solver is not None and cls.integrates_to_start(continuation):
            raise ValueError(
                f"continuation {name or getattr(continuation, 'name', '?')!r} settles by initial_state.solver {str(getattr(solver, 'method', solver))!r}, and "
                "pyrates-bifurcation settles by AUTO-07p's own initial-value run, which takes no solver. Drop the solver, or continue on "
                "auto-07p (SciPy solvers) or bifurcationkit (DifferentialEquations.jl solvers)."
            )

    @classmethod
    def start_run(cls, cont) -> tuple[dict, str]:
        """The keywords of the initial-value run *cont* starts from, and the label of the solution on it that the parameter run starts at.

        Where *cont* integrates to its start (`ContinuationAdapter.integrates_to_start`), the run stops at its first user point, ``PAR(14)`` equal to the ``initial_state`` duration (``UZ1``). Otherwise it takes one step, and the parameter run starts at its first point (``EP1``), the model's initial state as `ContinuationAdapter.start_dynamics` left it.
        """
        if cls.integrates_to_start(cont):
            return {**cls.TIME_RUN, "UZR": {14: float(cls.initial_state(cont).duration)}, "STOP": {"UZ1"}}, "UZ1"
        return {**cls.TIME_RUN, "NMX": 1}, "EP1"

    # ── Public API ───────────────────────────────────────────────────────

    def render_continuation(self, model, continuation, **kwargs) -> str:
        """Executable Python for the PyRates/PyCoBi bifurcation workflow of *continuation* on *model*, carrying *model*'s PyRates YAML as `run_one` compiles it."""
        fp_name, p_min, p_max = self.free_parameter(continuation, model)
        names = pyrates_names(model, fortran=True)
        pyrates_fp_name = names[fp_name]
        auto_kwargs = self._cont_to_auto_kwargs(
            continuation, pyrates_fp_name, p_min, p_max, bothside=self.bothside(continuation)
        )

        time_run, start_label = self.start_run(continuation)

        states = {name: names[name] for name in model.state_variables}
        yaml_literal = '"""' + self._pyrates_yaml(model).replace("\\", "\\\\").replace('"""', '\\"\\"\\"') + '"""'

        code = f'''\
from pycobi import ODESystem

from tvbo.run.runtimes.pyrates import loaded

# PyRates YAML of the model, as its Fortran backend compiles it
CIRCUIT = {yaml_literal}

with loaded(CIRCUIT) as circuit:
    # Generate Fortran + AUTO constants
    circuit.get_run_func(
        func_name="tvbo_rhs", file_name="tvbo_bif",
        step_size=1e-4, auto=True, backend="fortran",
        solver="scipy", vectorize=False, float_precision="float64",
    )

    ode = ODESystem(eq_file="tvbo_bif", working_dir=None, init_cont=False)

    # Initial-value run the parameter continuation starts on
    t_sols, t_cont = ode.run(
        {self._format_auto_kwargs(time_run)}
    )

    # Continuation in {fp_name}, which PyRates calls {pyrates_fp_name}
    p_sols, p_cont = ode.run(
        origin=t_cont, starting_point="{start_label}", name="param",
        {self._format_auto_kwargs(auto_kwargs)}
    )

# Plot bifurcation diagram
import matplotlib.pyplot as plt
fig, axes = plt.subplots(1, {len(states)}, figsize=({5 * len(states)}, 5))
if {len(states)} == 1:
    axes = [axes]
for ax, (sv, source) in zip(axes, {states!r}.items()):
    ode.plot_continuation("{pyrates_fp_name}", source, cont="param", ax=ax)
    ax.set_xlabel("{fp_name}")
    ax.set_ylabel(sv)
    ax.set_title(f"Bifurcation: {{sv}} vs {fp_name}")
plt.tight_layout()
plt.show()
'''
        return code

    # ── Core workflow ────────────────────────────────────────────────────

    def run_one(self, model, cont, name, **kwargs) -> BifurcationResult:
        """Continue *cont* on *model* through PyRates and PyCoBi, with the periodic-orbit and codim-2 branches it declares."""
        from tvbo.run.analysis.bifurcation import BifurcationResult
        from tvbo.run.runtimes.pyrates import loaded

        # Resolve free parameter
        fp_name, p_min, p_max = self.free_parameter(cont, model)
        names = pyrates_names(model, fortran=True)
        free = (names[fp_name], p_min, p_max)

        with loaded(self._pyrates_yaml(model)) as circuit:
            # Generate Fortran + AUTO constants
            eq_file = "tvbo_bif"
            circuit.get_run_func(
                func_name="tvbo_rhs",
                file_name=eq_file,
                step_size=1e-4,
                auto=True,
                backend="fortran",
                solver="scipy",
                vectorize=False,
                float_precision="float64",
            )

            ode = _solutions_only()(eq_file=eq_file, working_dir=None, init_cont=False)
            time_run, start_label = self.start_run(cont)
            _, start = ode.run(**time_run)
            _, run = ode.run(
                origin=start,
                starting_point=start_label,
                name="param",
                **self._cont_to_auto_kwargs(cont, *free, bothside=self.bothside(cont)),
            )

            cycles, curves = [], []
            for branch in self.branches_of(cont).values():
                if self.is_codim2(branch, cont):
                    curves += self._run_codim2_branch(ode, run, branch, cont, free, model, names)
                else:
                    cycles += self._run_branch(ode, run, branch, cont, free)

            return BifurcationResult.from_auto(
                run, model=model, ICS=fp_name, names=names, periodic_orbits=cycles, codim2_curves=curves, ode=ode
            )

    def _run_from(self, ode, run, branch, kind, index, **constants) -> list:
        """The ``(point, run)`` of each point of the kind *kind* that *index* selects on the parameter *run*, by AUTO's label of it, continued from there with *constants*; a start AUTO cannot continue is warned about and left out."""
        runs = []
        for point in self.auto_points(run, kind, index):
            try:
                _, continued = ode.run(origin="param", starting_point=point, name=f"{branch.name}_{point}", **constants)
            except Exception as error:
                warnings.warn(
                    f"Continuation of branch {branch.name!r} from {point} failed: {type(error).__name__}: {error}",
                    stacklevel=2,
                )
                continue
            runs.append((point, continued))
        return runs

    def _run_branch(self, ode, run, branch, cont, free) -> list:
        """The runs of the cycles *branch* continues from each Hopf point its `source_point` selects (`ContinuationAdapter.periodic_orbit_source`)."""
        constants = self._cont_to_auto_kwargs(branch.continuation, *free, parent=cont, bothside=self.bothside(branch))
        constants.update(IPS=2, ISW=-1, **self.auto_mesh(branch))
        cycles = self._run_from(ode, run, branch, "HB", self.periodic_orbit_source(branch), **constants)
        return [run for _, run in cycles]

    def _run_codim2_branch(self, ode, run, branch, cont, free, model, names) -> list:
        """The ``(name, source type, second parameter, run)`` of each curve *branch* continues in the primary parameter and its second (`ContinuationAdapter.codim2_parameter`), from the points its `source_point` selects.

        AUTO's ``ISW=2`` traces the curve with both parameters free. It bounds the primary by RL0 and RL1, so the second parameter's domain stops the curve through UZSTOP.
        """
        second = self.codim2_parameter(branch, cont)
        source = names[str(second.name)]
        constants = self._cont_to_auto_kwargs(branch.continuation, *free, parent=cont, bothside=self.bothside(branch))
        constants.update(
            ICP=[free[0], source],
            ISW=2,
            ILP=0,
            UZSTOP={source: list(self.parameter_bounds(second, model, f"branch {branch.name!r}"))},
        )
        kind, index = self.codim2_source(branch)
        curves = self._run_from(ode, run, branch, kind, index, **constants)
        return [
            (self.codim2_curve_name(branch, point), self.SOURCE_KINDS[kind], str(second.name), curve)
            for point, curve in curves
        ]

    # ── Helpers ──────────────────────────────────────────────────────────

    @staticmethod
    def _pyrates_yaml(model) -> str:
        """*model*'s PyRates YAML as the AUTO-07p continuation compiles it, through PyRates's Fortran backend, starting from each state variable's initial value."""
        from tvbo.generate.backends.pyrates.circuit import to_pyrates_yaml_string

        return to_pyrates_yaml_string(model, fortran=True, seed=None)

    def _cont_to_auto_kwargs(self, cont, icp_name, p_min, p_max, parent=None, *, bothside) -> dict:
        """The PyCoBi keywords of an equilibrium run of *cont* in the parameter PyRates calls *icp_name*, between *p_min* and *p_max*: AUTO-07p's constants as both AUTO backends set them (`ContinuationAdapter.auto_constants`), *parent*'s where *cont* leaves a setting unset, in both directions where *bothside*."""
        return dict(
            ICP=icp_name,
            RL0=p_min,
            RL1=p_max,
            bidirectional=bool(bothside),
            IPS=1,
            ILP=1,
            ISW=1,
            **self.auto_constants(cont, parent),
        )

    @staticmethod
    def _format_auto_kwargs(kw):
        """Format AUTO kwargs dict as a string for rendered code."""
        lines = []
        for k, v in kw.items():
            if isinstance(v, bool):
                lines.append(f"{k}={v}")
            elif isinstance(v, str):
                lines.append(f'{k}="{v}"')
            else:
                lines.append(f"{k}={v}")
        return ",\n    ".join(lines)
