"""Writes a `SimulationExperiment` as a DifferentialEquations.jl script."""

from __future__ import annotations

from tvbo.generate.backends.base import BaseAdapter
from tvbo.specify.elaboration.integration import integration_window


class DiffEqAdapter(BaseAdapter):
    """Writes one model of an experiment, or its bare dynamics, for DifferentialEquations.jl."""

    TEMPLATE = "tvbo-julia-DifferentialEquations.jl.mako"

    def prepare_context(self) -> dict:
        """What the script's template reads: the experiment, its model and the window.

        Reads the experiment and does not modify it, like every other renderer: a model is normalised when it is built, and re-normalising here made the emitted source depend on how many times it had already been rendered. The time span opens at ``-transient_time``, so the settle ends and the measured window opens at ``t = 0`` as on every backend.
        """
        exp = self.experiment
        window = integration_window(self.experiment)
        return {
            "experiment": exp,
            "model": exp.dynamics,
            "duration": window["duration"],
            "transient_time": window["transient_time"],
            "dt": window["dt"],
            "plot": False,
        }
