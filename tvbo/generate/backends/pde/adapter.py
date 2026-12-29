"""Writes an experiment over a field as a finite-element program."""

from __future__ import annotations

from tvbo.generate.backends.base import BaseAdapter


class PdeAdapter(BaseAdapter):
    """Writes the field of a `SimulationExperiment` as a finite-element program."""

    TEMPLATE = "tvbo-pde-fem.py.mako"

    def prepare_context(self) -> dict:
        """The experiment, whose field the template assembles."""
        return {"experiment": self.experiment}
