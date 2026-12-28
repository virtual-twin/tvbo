"""What TVB's monitors recorded, as the recording every result is built from (`tvbo.run.results.build`)."""

from __future__ import annotations

import numpy as np


def tvb_recording(simulator, recorded, settle: float = 0.0, start_step: int | None = None) -> dict:
    """The recording of a run of *simulator* that returned *recorded*, one ``(times, values)`` per monitor.

    The trajectory is what the ``Raw`` monitor recorded, else what the first monitor did, and every other monitor is an observation, the trajectory's own too where the experiment declares it. TVB stamps a sample by the step that took it, ``k * dt``, and a configure on an initial history of H rows has counted H - 1 steps already, so the run opens at ``start_step * dt`` on TVB's clock, and the measured window *settle* later.

    Args:
        simulator: The TVB simulator, after the run.
        recorded: What its ``run`` returned.
        settle: Length of the settle the run begins with, in the simulator's time unit.
        start_step: The simulator's ``current_step`` before the run.
    """
    window = {
        "settle": float(settle),
        "opening": start_step * float(simulator.integrator.dt),
        "step": float(simulator.integrator.dt),
    }
    signals = [
        window | _signal(monitor, simulator, *signal) for monitor, signal in zip(simulator.monitors, recorded, strict=True)
    ]
    recorders = dict(zip(simulator.monitors, signals, strict=True))
    trajectory = next((signal for monitor, signal in recorders.items() if type(monitor).__name__ == "Raw"), signals[0])
    observations = {
        getattr(monitor, "observation_name", type(monitor).__name__): _observed(monitor, signal)
        for monitor, signal in recorders.items()
        if signal is not trajectory or hasattr(monitor, "observation_name")
    }
    return trajectory | {"observations": observations}


def _observed(monitor, signal: dict) -> dict:
    """*signal* cut to the variables the observation of *monitor* names as its source, since a monitor records every variable the model offers."""
    variables, wanted = signal["variables"], list(getattr(monitor, "observation_source", ()))
    if not wanted or np.shape(signal["data"])[1] != len(variables) or not set(wanted) <= set(variables):
        return signal
    return signal | {"variables": wanted, "data": signal["data"][:, [variables.index(name) for name in wanted]]}


def _signal(monitor, simulator, times, values) -> dict:
    """What *monitor* recorded, under the simulator's own labels."""
    return {
        "time": times,
        "data": values,
        "variables": [str(name) for name in simulator.model.variables_of_interest],
        "nodes": simulator.connectivity.region_labels,
        "modes": int(simulator.model.number_of_modes),
    }
