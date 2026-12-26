"""The stimulus an experiment applied, as the signals its container keeps."""

import numpy as np
import xarray as xr

from tvbo.specify.records import keyed_items


def stimulus_waveforms(experiment) -> dict:
    """``{name: expression in t}`` for every stimulus of *experiment* that is one signal in time.

    The candidates are the events the run integrates as time-domain inputs (:func:`~tvbo.specify.elaboration.stimuli.active_stimulus_events`), so the target of a ``fisher`` analysis, which is never integrated, is not among them. Of those, a condition-triggered (``continuous``/``discrete``) event fires on the state and a data-driven one (``dataLocation``) is already a file, so both are left out. Each remaining equation has its scalar parameters substituted, and one that still keeps a symbol other than ``t`` (an unset or per-node parameter) has no single signal in ``t`` and is left out too. The waveform is the event's shape before its per-node ``weights``. :func:`stimulus_signals` writes exactly these, and the experiment report shows the same set as display equations.
    """
    from sympy import Symbol

    from tvbo.generate.backends.tvboptim.utils import is_data_driven_event
    from tvbo.specify.elaboration.stimuli import active_stimulus_events
    from tvbo.specify.equations.expression import parse_eq

    t = Symbol("t")
    waveforms = {}
    for event in active_stimulus_events(experiment):
        rhs = getattr(getattr(event, "equation", None), "rhs", None)
        if (
            rhs is None
            or is_data_driven_event(event)
            or str(getattr(event, "event_type", "")).lower() in ("continuous", "discrete")
        ):
            continue
        values = {
            str(k): float(p.value)
            for k, p in keyed_items(getattr(event, "parameters", None), "parameters")
            if p.value is not None and np.ndim(p.value) == 0
        }
        expr = parse_eq(event.equation, symbols=[*values, "t"]).subs(values)
        if not expr.free_symbols - {t}:
            waveforms[str(event.name)] = expr
    return waveforms


def stimulus_signals(experiment, time) -> dict:
    """``{"event__<name>": DataArray}``, every stimulus waveform of *experiment* (:func:`stimulus_waveforms`) evaluated on *time*.

    A stimulus is a symbolic equation in ``t`` and its own parameters, so the signal a run was driven with can be recomputed exactly on the recorded clock and kept beside the trajectory it drove; a figure then draws the drive and the response from one container instead of retyping the pulse. *time* is the measurement clock of the recorded trajectory, the clock the backends evaluate the equation on.
    """
    from sympy import Symbol, lambdify

    t = np.asarray(time, dtype=float)
    return {
        f"event__{name}": xr.DataArray(
            np.array(np.broadcast_to(np.asarray(lambdify(Symbol("t"), expr, modules="numpy")(t), dtype=float), t.shape)),
            dims=["time"],
            coords={"time": t},
        )
        for name, expr in stimulus_waveforms(experiment).items()
    }
