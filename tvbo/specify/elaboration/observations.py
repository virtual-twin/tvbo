# Copyright © 2024 Charité Universitätsmedizin Berlin.
# SPDX-License-Identifier: EUPL-1.2

"""What an observation reads and how many samples it takes, the same on every backend.

An observation is declared once, as a pipeline of no particular backend, and the number of samples it emits depends on the step the run integrates by. So a step count is never stored in the declaration: `resolve_observation_sampling` reads it off the declaration and that step, and the backends differ only in how they apply it (a circular buffer, a window mean and a subsample, or the step loop of a TVB monitor).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from tvbo.specify.elaboration.names import reject_unnamed_members
from tvbo.specify.elaboration.pipeline import functions_by_name, is_defined
from tvbo.specify.elaboration.values import parameter_value, to_numeric
from tvbo.specify.records import keyed_items, slot_of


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


def pipeline_argument(pipeline: Any, name: str) -> Any:
    """Return the named pipeline argument object (arguments are keyed by name)."""
    for step in pipeline or []:
        args = getattr(step, "arguments", None) or {}
        if name in args:
            return args[name]
    return None


def time_argument_ms(argument: Any, default: float) -> float:
    """Resolve a time-valued schema argument to milliseconds."""
    if argument is None or getattr(argument, "value", None) is None:
        return default
    value = float(to_numeric(argument.value))
    unit = str(getattr(argument, "unit", "") or "").lower()
    if unit in {"s", "sec", "second", "seconds"}:
        return value * 1000.0
    return value


def _obs_period(observation: Any) -> float | None:
    """The output sampling period in ms (``TR``): explicit ``period`` or ``TR``."""
    period = getattr(observation, "period", None)
    if period is None:
        period = parameter_value(getattr(observation, "parameters", None), "TR")
    if period is None:
        return None
    return float(to_numeric(period))


def _obs_downsample_period(observation: Any, default: float) -> float:
    """The interim (stock-grid) period in ms, from the pipeline ``stock_dt`` arg."""
    stock_dt = pipeline_argument(getattr(observation, "pipeline", None), "stock_dt")
    return time_argument_ms(stock_dt, default)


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


def is_derived(obs: Any, experiment: Any) -> bool:
    """Return True if ``obs`` derives from other observations in ``experiment``, i.e. :func:`source_observations` names any."""
    return bool(source_observations(obs, experiment))


def source_observations(obs: Any, experiment: Any) -> list:
    """Return the source names of ``obs`` that resolve to other observations.

    A filtered view of ``obs.source`` keeping only entries whose name matches a key in ``experiment.observations``. Source entries may be bare strings, objects with a ``name`` attribute, or inlined Observation/StateVariable instances.

    A SELF-reference (an observation whose ``source`` names itself — e.g. an observation ``r_A`` with ``source: [r_A]`` that simply observes the model variable ``r_A``) is left out: an observation cannot derive from itself. Counting it would mis-route such an observation to the derived path, where it has no pipeline and is never computed, so the generated ``observations.r_A = _all_obs.r_A`` extraction raises AttributeError.
    """
    obs_names = set((getattr(experiment, "observations", {}) or {}).keys())
    if not obs_names:
        return []
    self_name = getattr(obs, "name", None)
    out = []
    for s in getattr(obs, "source", None) or []:
        name = getattr(s, "name", None) or s
        if isinstance(name, str) and name in obs_names and name != self_name:
            out.append(name)
    return out


def canonical_observation_ref(value: Any, observation_names: Any) -> Any:
    """Rewrite ``observations.<name>`` to the bare ``<name>`` a pipeline argument resolves.

    ``observations.<name>`` is how the spec names an observation from a loss, an exploration builder and a study analysis, so a pipeline argument accepts the same spelling rather than a second one. Anything that is not that spelling — a literal, ``network.observations.<measure>``, a name no observation carries — is returned unchanged, and a trailing ``.<key>`` is preserved so ``observations.psd.frequencies`` still reaches a named output.
    """
    if not isinstance(value, str) or not value.startswith("observations."):
        return value
    rest = value.split(".", 1)[1]
    return rest if rest.split(".", 1)[0] in set(observation_names or ()) else value


def fill_curated_observation(obs, functions: dict) -> None:
    """Fill *obs* from the curated model its ``iri`` names, where it names one, and add the functions the model's pipeline calls by name to *functions*, where one already there wins.

    The filling itself is :meth:`IriEnrichable.enrich`: what the observation states stays, the curated pipeline fills in. A curated model ships the helper functions its pipeline calls, an HRF kernel, a downsample, a convolution, and generated code reads those from ``experiment.functions``.

    Raises:
        LookupError: No curated record answers the ``iri`` and the observation declares no pipeline, class reference or dynamics of its own.
    """
    if not getattr(obs, "iri", None):
        return
    try:
        obs.enrich(source="database")
    except LookupError:
        if not any(getattr(obs, slot, None) for slot in ("pipeline", "class_reference", "dynamics")):
            raise LookupError(
                f"Observation {getattr(obs, 'name', None)!r} names {obs.iri!r}, which no curated record answers, "
                "and declares no pipeline, class reference or dynamics of its own; every backend would render it as something else."
            ) from None
        return
    for name, function in keyed_items(getattr(obs, "functions", None), "functions"):
        functions.setdefault(name, function)


def fill_curated_observations(experiment) -> None:
    """Fill each observation that names a curated model by ``iri`` from that model, and add the helper functions its pipeline calls to ``functions``, where one the experiment already declares wins."""
    if experiment.functions is None:
        experiment.functions = {}
    declared = len(experiment.functions)
    for _, observation in keyed_items(experiment.observations, "observations"):
        if observation is not None:
            fill_curated_observation(observation, experiment.functions)
    if len(experiment.functions) > declared:
        reject_unnamed_members(experiment)  # a curated model may key a function badly too


def refuse_undefined_steps(experiment) -> None:
    """Hold each step of an observation's pipeline to computing by something the generated code defines (:func:`tvbo.specify.elaboration.pipeline.is_defined`), its own body or that of the function it calls. A step without either is refused here, naming the observation and the step, before any backend writes a call that would fail when the program runs.

    Raises:
        ValueError: Nothing defines what a step computes.
    """
    functions = functions_by_name(experiment)
    for name, observation in keyed_items(experiment.observations, "observations"):
        for index, step in enumerate(getattr(observation, "pipeline", None) or ()):
            if not is_defined(step, functions):
                called = step.function or slot_of(step.callable, "name") or step.name or index
                raise ValueError(
                    f"observation {name!r}: nothing defines the step {str(called)!r} of its pipeline. Give it an `equation:` or a `callable:` with its `module:`, or declare the function under `functions:`; those with a body are {', '.join(sorted(k for k, v in functions.items() if is_defined(v))) or 'none'}."
                )


def refuse_unknown_measures(experiment) -> None:
    """Hold every ``network.observations.<measure>`` an observation references to the network's ``observational_measures``, where it declares any: names only, no data load, so a measure the network lacks is refused by name instead of failing as a ``NameError`` in generated JAX."""
    measures = experiment.network_observation_measures
    declared = set(getattr(experiment.network, "observational_measures", None) or [])
    for name, measure in measures.items():
        if declared and measure not in declared:
            raise ValueError(
                f"Observation '{name}' sources 'network.observations."
                f"{measure}', but network '{getattr(experiment.network, 'label', '?')}' "
                f"declares observational_measures={sorted(declared)}. "
                f"Add '{measure}' to the network or fix the observation source."
            )
