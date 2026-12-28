"""TVB (The Virtual Brain) adapter for tvbo.

All TVB ↔ tvbo conversion logic lives here:

**Import (TVB → tvbo)**

- :func:`from_tvb_simulator` — full Simulator → SimulationExperiment
- :func:`from_tvb` — Connectivity → Network
- :func:`from_tvb_zip` — connectivity ZIP file → Network
- :func:`from_tvb_h5` — connectivity HDF5 file → Network
- :func:`from_tvb_surface` — Connectivity + Surface + RegionMapping → Network pair

**Export (tvbo → TVB)**

- :class:`TvbAdapter` — SimulationExperiment → Python program
- :func:`to_tvb` — Network → TVB Connectivity
- :func:`to_tvb_monitor` — Observation → TVB Monitor
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from tvbo.generate.backends.base import StepAdapter

if TYPE_CHECKING:
    pass


class TvbAdapter(StepAdapter):
    """Writes a `SimulationExperiment` as a program that runs it on TVB's simulator."""

    TEMPLATE = "tvbo-tvb-SimulationExperiment.py.mako"

    def refuse_unrenderable(self) -> None:
        """`BaseAdapter.refuse_unrenderable`, and a ``coupling_evaluation: per_stage`` wherever it would integrate another system: TVB computes the coupling once per step and hands it to every stage of its integrator's scheme."""
        super().refuse_unrenderable()
        if self.coupling_evaluation() == "per_stage":
            raise NotImplementedError(
                f"integration.coupling_evaluation: per_stage re-evaluates the coupling at every stage of {self.experiment.integration.method}, and TVB's simulator "
                "computes it once per step and holds it across the stages. Run the network on tvboptim, jax or networkdynamics, which honour "
                "per_stage, or declare per_step."
            )


# ── Simulator-level conversion ────────────────────────────────────
