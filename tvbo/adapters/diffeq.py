"""DifferentialEquations.jl backend adapter for SimulationExperiment.

Generates a self-contained Julia script from the existing Julia templates and executes it via juliacall, returning a TVBO TimeSeries.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from tvbo.adapters.base import BaseAdapter, on_the_measurement_clock

if TYPE_CHECKING:
    from tvbo.classes.experiment import SimulationExperiment
    from tvbo.data.types import ExperimentResult


REQUIRED_PACKAGES = [
    "OrdinaryDiffEqTsit5",
    "StochasticDiffEq",
]


def _strip_plot_lines(code: str) -> str:
    """Remove 'using Plots' and plot() calls — plotting is handled in Python."""
    lines = []
    for line in code.splitlines():
        s = line.strip()
        if s.startswith("using Plots"):
            continue
        if s.startswith("plot(") and "sol" in s:
            continue
        lines.append(line)
    return "\n".join(lines)


class DiffEqAdapter:
    """Adapter for running SimulationExperiment via DifferentialEquations.jl.

    Renders the Julia DifferentialEquations template, executes it via juliacall, and returns a TVBO TimeSeries.
    """

    def __init__(self, experiment: SimulationExperiment):
        self.experiment = experiment

    def render_code(self, **kwargs) -> str:
        """Render Julia code for this experiment.

        Reads the experiment and does not modify it, like every other renderer: a model is normalised when it is built, and re-normalising here made the emitted source depend on how many times it had already been rendered. The time span opens at ``-transient_time``, so the settle ends and the measured window opens at ``t = 0`` as on every backend.
        """
        from tvbo import templates

        exp = self.experiment
        model = exp.dynamics
        window = BaseAdapter(exp).get_integration_info()

        ctx = {
            "experiment": exp,
            "model": model,
            "duration": window["duration"],
            "transient_time": window["transient_time"],
            "dt": window["dt"],
            "plot": False,
            "fout": False,
        }
        ctx.update(kwargs)

        template = templates.lookup.get_template("tvbo-julia-DifferentialEquations.jl.mako")
        return template.render(**ctx)

    def run(self, **kwargs) -> ExperimentResult:
        """Run simulation using DifferentialEquations.jl.

        Returns:
        -------
        ExperimentResult
            Simulation results with named dimensions and coordinates.
        """
        from tvbo.data.types import ExperimentResult, SimulationResult
        from tvbo.run.julia import (
            ensure_packages,
            extract_ode_solution,
            run_julia_code,
            solution_to_dataarray,
        )

        exp = self.experiment
        model = exp.dynamics

        # 1. Ensure required Julia packages, the declared method's solver among them
        from tvbo.adapters.julia_model import julia_solve

        ensure_packages(
            *REQUIRED_PACKAGES, julia_solve(bool(exp.noise_driven), exp.integration, exp.integration.step_size)["package"]
        )

        # 2. Generate Julia code, strip plotting
        code = self.render_code(**kwargs)
        code = _strip_plot_lines(code)

        # 3. Execute in Julia
        run_julia_code(code)

        # 4. Extract solution
        t, u, sol = extract_ode_solution()

        # 5. Build xr.DataArray directly — dims (time, variable, node[, mode])
        sv_names = list(model.state_variables.keys())
        n_modes = getattr(model, "number_of_modes", 1) or 1
        da = solution_to_dataarray(t, u, sv_names, 1, n_modes)

        da, n_settle = on_the_measurement_clock(da, 0.0, exp.integration.step_size)
        sim = SimulationResult(data=da, n_transient=n_settle)
        return ExperimentResult(
            integration=sim,
            source=exp,
            name=getattr(exp, "label", None),
            sol=sol,
        )
