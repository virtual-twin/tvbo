"""The clock a LEMS run is emitted on, and an expression or an onset placed on it."""

from __future__ import annotations

import re
from typing import NamedTuple

from tvbo.specify.elaboration.integration import integration_window
from tvbo.specify.elaboration.populations import ONSET_PARAMETERS, shift_onset
from tvbo.specify.records import normalize_params

_LEMS_TIME_UNITS = ("s", "ms", "us")
"""The time units LEMS's core dimensions name."""


def _lems_time_unit(experiment):
    """The LEMS spelling of *experiment*'s time unit, the one every time-valued number of the run is emitted in.

    The declaration is read by `time_unit_of` over the network, the integration and the experiment, innermost first, and normalised through the unit aliases, so ``second`` and ``s`` are one unit.

    Raises:
        ValueError: If the unit is not one LEMS names (`s`, `ms`, `us`): emitting the clock in another unit would rescale every time of the run.
    """
    from tvbo.specify.units import time_unit_of
    from tvbo.specify.units.names import normalize_unit

    declared = str(time_unit_of(getattr(experiment, "network", None), getattr(experiment, "integration", None), experiment))
    unit = normalize_unit(declared) or declared
    if unit not in _LEMS_TIME_UNITS:
        raise ValueError(
            f"the NeuroML backend cannot emit a clock in {declared!r}: LEMS names only {', '.join(_LEMS_TIME_UNITS)}. "
            "Declare the integration in one of them."
        )
    return unit


class LemsClock(NamedTuple):
    """The clock a LEMS run is emitted on, every value in `unit`.

    LEMS counts time from the start of the run and has no settle of its own, so a declared settle is integrated as the head of the run: `length` spans the settle and the measured window, and every input onset and every reading of ``t`` is moved `settle` later (`on_the_run_clock`, `on_the_measurement_clock`). The run is then reported on the measurement clock (`tvbo.run.runtimes.lems`).

    Attributes:
        step: The integration step.
        length: The LEMS ``<Simulation>`` length, the settle and the measured window together.
        settle: The declared ``transient_time``.
        unit: The LEMS spelling of the time unit (`_lems_time_unit`).
    """

    step: float
    length: float
    settle: float
    unit: str

    @property
    def settle_constant(self):
        """The ``SETTLE`` constant a ComponentType reads ``t - SETTLE`` from, as a LEMS quantity, or ``None`` without a settle."""
        return f"{self.settle}{self.unit}" if self.settle else None


def lems_clock(experiment):
    """The clock *experiment* is emitted on, its window read through `integration_window` like every other backend's."""
    window = integration_window(experiment)
    return LemsClock(window["dt"], window["total_duration"], window["transient_time"], _lems_time_unit(experiment))


_CLOCK_READING = re.compile(r"\bt\b")
"""A reading of the LEMS clock ``t`` in an emitted expression; LEMS spells its operators with dots (``.gt.``), so no operator contains it."""


def on_the_measurement_clock(expression, clock, in_model_time: bool = False):
    """*expression*, emitted LEMS, with every reading of ``t`` moved onto the measurement clock, and into model time units where *in_model_time*.

    A model's own equations read ``t`` on the measurement clock, as they do on every other backend, where the scan opens at ``-transient_time``. LEMS's ``t`` opens at the start of the settle, so it is read as ``t - SETTLE``, the constant `LemsClock.settle_constant` declares in the same ComponentType.

    LEMS's ``t`` is a time. A component type emitted dimensionless (``needs_sec``) states its equations in model time units, so there ``t`` is read as ``t / SEC``, the one-model-time-unit constant: `cos(omega*t)` otherwise takes a time as its argument, which jLEMS rejects.
    """
    reading = "(t - SETTLE)" if clock.settle else "t"
    if in_model_time:
        reading = f"({reading}/SEC)"
    return _CLOCK_READING.sub(reading, expression) if reading != "t" and expression else expression


def shifted(param, clock):
    """*param*, a declared onset, moved later by *clock*'s settle in its own unit (`shift_onset`); *param* itself without a settle."""
    if not clock.settle:
        return param
    later, _ = shift_onset((param.value, str(param.unit) if param.unit else None), (clock.settle, clock.unit))
    return param.model_copy(update={"value": later})


def on_the_run_clock(type_name, params, clock):
    """*params* of a NeuroML component of *type_name*, with its onset (`ONSET_PARAMETERS`) moved from the measurement clock onto the run's.

    A recipe declares an input's onset against the measured window; LEMS times it from the start of the run, a settle earlier. A component with no onset, or a run without a settle, comes back as it went in.
    """
    onset = ONSET_PARAMETERS.get(type_name)
    if not clock.settle or onset is None:
        return params
    params = normalize_params(params)
    return {**params, onset: shifted(params[onset], clock)} if onset in params else params
