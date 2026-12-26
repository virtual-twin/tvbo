#
# Module: observation_sampling.py
#
# Copyright © 2024 Charité Universitätsmedizin Berlin.
# Licensed under the EUPL-1.2
"""Backend-agnostic resolver for observation-monitor sampling step counts.

Observation models (e.g. ``BOLD_TVB``) are declared once as a backend-neutral YAML pipeline. The *number of samples* an observation emits, however, depends on the integration time-step ``dt`` chosen at run time, not on any value that can be frozen into the YAML. Freezing a step count into the pipeline (as ``subsample_to_period.stepsize = 180``) only holds when the input already sits on a particular stock grid; a backend that applies that literal to the raw integration grid produces the wrong sample count.

This module is the single source of truth that every Python backend (tvboptim, jax, tvb) uses to turn ``(declarative observation, integration dt)`` into the integer step counts that drive downsampling. Backends legitimately diverge only in *how* those counts are applied (circular-buffer convolution vs. functional window-mean+subsample vs. TVB monitor step-mod loop); the counts themselves must be identical.

It is intentionally free of heavy dependencies (no jax/tvb/juliacall) so both the tvboptim runtime module and the export adapters can import it cheaply and without circular-import risk.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

__all__ = [
    "ObservationSampling",
    "last_sampling_kind",
    "resolve_observation_sampling",
    "sampling_kind",
    "tvb_iround",
    "whole_ratio",
]


def tvb_iround(value: float) -> int:
    """TVB's ``iround``, character for character, so a monitor's step count is the one TVB would compute.

    The body is copied rather than reasoned about: it delegates to Python's ``round``, which is round-half-to-EVEN, and the ``- 0.5`` correction that follows only guards the float-representation case the TVB docstring cites. So this is not ``floor(x + 0.5)`` and differs from it at every exact half — ``tvb_iround(2.5)`` is 2, not 3. It is the canonical rounding shared by every backend, so that boundary ratios resolve to the same step count everywhere; a backend spelling it ``int(round(x))`` gets the same answer, and should call this anyway so the definition stays in one place.
    """
    rounded = round(value) - 0.5
    return int(rounded) + (rounded > 0)


def whole_ratio(longer: float, shorter: float, what: str) -> int:
    """How many times *shorter* fits in *longer*, refused unless that is a whole number of at least one.

    The check tvboptim's monitors make on every stride (`sampling_stride`), with its tolerance: a step that does not divide the other would be advanced on a rounded clock while its equations read the declared one. *what* names the two quantities in the error.
    """
    ratio = longer / shorter
    count = round(ratio)
    if count < 1 or not math.isclose(ratio, count, rel_tol=1e-9, abs_tol=1e-9):
        raise ValueError(f"{what}: {longer!r} is not a whole multiple of {shorter!r}.")
    return count


_tvb_iround = tvb_iround
"""Alias: the tvboptim runtime historically called this `_tvb_iround`."""


def sampling_kind(rhs: Any) -> str | None:
    """How a pipeline step's equation *rhs* samples time: ``"window"`` for an averaging window (``window_mean``), ``"subsample"`` for a decimation (``subsample``), else None.

    The kind of the last sampling step decides where an observation's sample is stamped: a window's mean at the mean time of the samples it averages, as tvboptim's ``TemporalAverage`` labels it, and a point sample at the step it takes.
    """
    rhs = str(rhs or "")
    if "window_mean(" in rhs:
        return "window"
    if "subsample(" in rhs:
        return "subsample"
    return None


def last_sampling_kind(rhs_list: Any) -> str | None:
    """The `sampling_kind` of the last step among the equations *rhs_list* of a pipeline that samples time, or None where none does; it decides where the pipeline's samples are stamped."""
    kinds = [kind for kind in map(sampling_kind, rhs_list) if kind]
    return kinds[-1] if kinds else None


def _to_numeric(value: Any) -> Any:
    """Coerce a string to int/float when possible, otherwise return as-is."""
    if isinstance(value, (int, float)):
        return value
    if isinstance(value, str):
        try:
            return int(value) if "." not in value else float(value)
        except ValueError:
            return value
    return value


def _iter_parameter_values(parameters: Any):
    """Yield ``(name, value)`` pairs from a schema Parameter collection."""
    if not parameters:
        return
    if hasattr(parameters, "items"):
        items = parameters.items()
    elif isinstance(parameters, (list, tuple)):
        items = ((getattr(p, "name", None), p) for p in parameters)
    else:
        items = []
    for key, parameter in items:
        name = getattr(parameter, "name", None) or key
        value = getattr(parameter, "value", parameter)
        if name is not None and value is not None:
            yield str(name), _to_numeric(value)


def _parameter_value(parameters: Any, name: str, default: Any = None) -> Any:
    for parameter_name, value in _iter_parameter_values(parameters):
        if parameter_name == name:
            return value
    return default


def _pipeline_argument(pipeline: Any, name: str) -> Any:
    """Return the named pipeline argument object (arguments are keyed by name)."""
    for step in pipeline or []:
        args = getattr(step, "arguments", None) or {}
        if hasattr(args, "__contains__") and name in args:
            return args[name]
    return None


def _time_argument_ms(argument: Any, default: float) -> float:
    """Resolve a time-valued schema argument to milliseconds."""
    if argument is None or getattr(argument, "value", None) is None:
        return default
    value = float(_to_numeric(argument.value))
    unit = str(getattr(argument, "unit", "") or "").lower()
    if unit in {"s", "sec", "second", "seconds"}:
        return value * 1000.0
    return value


def _obs_period(observation: Any) -> float | None:
    """The output sampling period in ms (``TR``): explicit ``period`` or ``TR``."""
    period = getattr(observation, "period", None)
    if period is None:
        period = _parameter_value(getattr(observation, "parameters", None), "TR")
    if period is None:
        return None
    return float(_to_numeric(period))


def _obs_downsample_period(observation: Any, default: float) -> float:
    """The interim (stock-grid) period in ms, from the pipeline ``stock_dt`` arg."""
    stock_dt = _pipeline_argument(getattr(observation, "pipeline", None), "stock_dt")
    return _time_argument_ms(stock_dt, default)


@dataclass(frozen=True)
class ObservationSampling:
    """Resolved sampling step counts for one observation at a given ``dt``.

    Attributes:
        period: Output sampling period in ms (``TR``).
        downsample_period: Interim/stock-grid period in ms.
        interim_istep: Integration steps per interim (stock) sample.
        output_istep: Integration steps per output sample (``period / dt``).
        output_interim_count: Interim samples per output sample (``output_istep // interim_istep``).
    """

    period: float | None
    downsample_period: float
    interim_istep: int
    output_istep: int
    output_interim_count: int


def resolve_observation_sampling(
    observation: Any,
    dt: float,
    *,
    default_downsample_period: float = 4.0,
) -> ObservationSampling:
    """Resolve an observation's sampling step counts from the integration ``dt``.

    This is the single supervenient resolver: it computes the integer step counts from the declarative observation plus the run-time ``dt``. Every Python backend routes through it so the emitted sample count is identical.

    Args:
        observation: A schema observation (must expose ``pipeline`` and either
            ``period`` or a ``TR`` parameter for output-sampled monitors).
        dt: Integration time-step in ms.
        default_downsample_period: Fallback interim period (ms) when the pipeline declares no ``stock_dt`` argument.

    Returns:
        An :class:`ObservationSampling` with the resolved step counts. When the observation declares no output period, ``output_istep`` /
        ``output_interim_count`` are 0.
    """
    dt = float(dt)
    period = _obs_period(observation)
    downsample_period = _obs_downsample_period(observation, default_downsample_period)

    interim_istep = tvb_iround(downsample_period / dt)
    output_istep = tvb_iround(period / dt) if period is not None else 0
    output_interim_count = output_istep // interim_istep if interim_istep else 0

    return ObservationSampling(
        period=period,
        downsample_period=downsample_period,
        interim_istep=interim_istep,
        output_istep=output_istep,
        output_interim_count=output_interim_count,
    )


def on_the_measurement_clock(data, settle: float, step: float, opening: float):
    """*data*, recorded on a run that opens at the start of its settle, moved onto the measurement clock, and how many of its samples are the settle.

    The settle ends at ``t = 0`` on every backend and the measured window opens one step later, so the two are ``(-settle, 0]`` and ``(0, duration]``: the state the run opens on is given to it and not sampled from it, and a recording that holds it has it left out. *opening* is the time *data*'s own axis gives the run's opening. A sample counts as before a boundary up to a quarter step after it: that absorbs a time column's rounding, and keeps out a sample stamped at the centre of its averaging window, whose first window inside the measured window is stamped half a step or more after ``t = 0``.
    """
    sampled = data.isel(time=np.asarray(data.time) > opening + step / 4)
    shifted = sampled.assign_coords(time=sampled.time - (opening + settle))
    return shifted, int((shifted.time <= step / 4).sum())
