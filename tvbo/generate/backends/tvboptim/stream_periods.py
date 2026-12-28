"""How often a stream emits and how many steps the scan takes between two emissions."""

import math
from typing import Any

from tvbo.specify.elaboration.observation_axes import reduction_dims
from tvbo.specify.elaboration.values import to_numeric
from tvbo.specify.records import as_list, slot_of


def integration_dt(experiment: Any) -> float | None:
    """The experiment's integration step in ms, or ``None`` when there is no grid.

    Every reducer that turns a declared period into a number of steps needs this, so it is read in one place rather than re-walking ``experiment.integration.step_size`` at each call site.
    """
    dt = slot_of(slot_of(experiment, "integration"), "step_size") if experiment is not None else None
    return float(to_numeric(dt)) if dt else None


def assert_transient_on_sample_grid(experiment: Any, name: str, period_steps: int, kind: str) -> None:
    """Require the settle to be a whole number of an observation's output samples.

    The transient is integrated in-band and its leading OUTPUT samples are dropped at finalize, so the observation's sample grid is anchored to the scan while the reported one is anchored to measurement (t=0 is the settle's last step, the boundary the window opens after). The two coincide only when the settle spans whole output periods; otherwise every reported timestamp carries a fractional-period offset that silently changes whenever ``transient_time`` does. Raising here keeps one grid instead of two.

    Per consumer, not universal, because the two conventions are not equally forced. A consumer that emits on chunk boundaries taken from the scan can only be kept on one grid by this: the ``monitor``-kind observer, whose block reshape is what fixes its phase; the ``wave`` reducer, which decimates each block as ``block[period - 1 :: period]`` and refuses a block that is not a whole number of periods; and an external monitor class, which is a black box. A pipeline monitor is anchored to measurement whatever the settle is, since the cut moved to the input and the ``valid`` convolution's first output lands on measured step 0; so is the streaming stride/convolution reducer, which carries its own phase (see ``_measured_grid``). Raising for those would refuse a recipe for a misalignment that provably cannot reach it.

    ``kind`` names the consumer in the message, so it is passed rather than assumed: the observer resolver produces a monitor or a wave reducer from the same ``period``, and telling a modeller their wave detector is misaligned as a "monitor" sends them looking for an observation they do not have.

    What the guarded consumers have in common is that they drop the settle's samples with a floor -- ``skip // period`` -- which is right only when the settle spans whole periods and silently keeps one settle sample when it does not. The unguarded ones round that division up, because a sample straddling t=0 covers settle as well as measurement and belongs to neither window.
    """
    integ = slot_of(experiment, "integration")
    _dt = integration_dt(experiment)
    _tt = slot_of(integ, "transient_time")
    _tt = float(to_numeric(_tt)) if _tt else 0.0
    if not _tt or not _dt or period_steps <= 0:
        return
    n_transient = int(round(_tt / _dt))
    if n_transient % period_steps == 0:
        return
    _period_time = period_steps * _dt
    _lo = (n_transient // period_steps) * _period_time
    _hi = _lo + _period_time
    raise ValueError(
        f"Observation {name!r}: transient_time {_tt:g} is {n_transient / period_steps:.4g} "
        f"{kind} samples, not a whole number. The settle is integrated in-band and its leading "
        f"{kind} samples are dropped, so an unaligned settle offsets every reported timestamp by "
        f"a fraction of a sample. Set integration.transient_time to a multiple of the "
        f"{_period_time:g} sample period — nearest are {_lo:g} and {_hi:g}."
    )


def assert_measured_window_is_stable(experiment: Any, name: str) -> None:
    """Require the measured window an observation subtracts to be the one every scan it sees actually runs.

    A monitor is handed a window and tells settle from measurement by subtracting the recipe's measured step count from that window's own length. The subtraction is sound because every scan the monitor sees runs either the declared window (settle prepended, so the excess IS the settle) or a shorter tuning window (so the excess is zero and nothing is cut). An ``optimization.integration`` override breaks exactly that: it re-prepares with its own ``duration`` and ``step_size``, so a longer or finer-stepped tuning scan carries an excess that is not settle, and the monitor cuts real measurement off the front of it without saying so.

    Refused rather than accommodated, because the alternative reads of the excess are not distinguishable from inside the monitor -- shape is the only signal it has -- and a silent cut of the front of a fitting window is the kind of error that shows up as a fit that will not converge. No recipe in the tree sets the override today, so this closes a footgun rather than a live break.
    """
    optimizations = as_list(slot_of(experiment, "optimization"))
    integration = slot_of(experiment, "integration")
    for optimization in optimizations:
        override = slot_of(optimization, "integration")
        if override is None:
            continue
        for slot in ("duration", "step_size"):
            declared, overridden = slot_of(integration, slot), slot_of(override, slot)
            if overridden is None or declared is None or float(to_numeric(overridden)) == float(to_numeric(declared)):
                continue
            raise ValueError(
                f"Observation {name!r} reads its settle off the length of the window it is handed, "
                f"against integration.{slot} {to_numeric(declared)}; but optimization.integration "
                f"overrides {slot} to {to_numeric(overridden)}, so a tuning scan's window means "
                f"something else and the monitor would cut the front off it. Give the optimization "
                f"the same {slot} as the experiment, or drop the observation from the fitting stage. "
                f"An optimization.integration block carries the schema's default for every slot it "
                f"does not name, so one written to change only the method re-times the scan too — "
                f"restate {slot} on it if that was not the intent."
            )


def emission_period_steps(red: dict[str, Any] | None) -> int | None:
    """Integration steps between two consecutive samples a reduction folds into, or ``None`` when it folds every step.

    One reduction, one answer, because two things need it and they must not drift: a reducer that writes into a sample-indexed buffer needs a block size a slot boundary never falls inside, and the values it reports need timestamps. The period differs by kind -- ``ds_steps * tr_stride`` for a convolution (BOLD), ``ds_steps`` for a plain stride, ``period_steps`` for a monitor observer or a ``wave`` detector.

    This is emphatically NOT the question "does the output carry a time axis". A ``wave`` reduction decimates on a period and then collapses those samples into per-group scalars: it needs the block alignment and it has no time axis. Gating this on :func:`reduction_dims` conflated the two and silently dropped a wave observation's block back to the 1000-step default, which is how the whole-trajectory vmap it exists to avoid comes back. :func:`emission_time_period` is where the time-axis question belongs.
    """
    if red is None:
        return None
    if red.get("period_steps"):
        return int(red["period_steps"])
    if not red.get("ds_steps"):
        return None
    return int(red["ds_steps"]) * int(red.get("tr_stride", 1))


def streaming_block_size(reductions: Any, declared: Any = None, default: int = 1000) -> int:
    """The solver block a set of streamed reductions folds on, and the one place that decides it.

    A reducer that writes into a sample-indexed buffer emits once per :func:`emission_period_steps`, so a block that is not a whole number of that period puts a slot boundary inside a block. The reducer's own guard then reads every block as the short *final* tail -- the branch that exists so a run may end mid-period -- which advances the observer, emits nothing, and hands back the buffer it preallocated: right shape, right dimensions, right sweep coordinates, no signal and no error. The unit is therefore the least common multiple over every slotted reducer, and a stream that folds time away carries no period and takes ``default``.

    ``declared`` is a recipe's own ``block_size``. It is honoured only as a whole multiple of that unit, which is the invariant the schema already states for it, and a violation raises here at codegen rather than emitting a run that quietly produces zeros.
    """
    slotted = [_p for _p in (emission_period_steps(r) for r in (reductions or [])) if _p]
    unit = 1
    for step in slotted:
        unit = unit * step // math.gcd(unit, step)
    unit = unit if slotted else int(default)
    if not declared:
        return unit
    declared = int(declared)
    if slotted and declared % unit:
        raise ValueError(
            f"block_size={declared} is not a whole number of the {unit}-step emission period the streamed "
            f"observations fold on, so every block would be read as a partial tail and emit nothing. "
            f"Declare {unit} or a multiple of it."
        )
    return declared


def emission_time_period(red: dict[str, Any] | None) -> int | None:
    """Integration steps between two consecutive samples of a reduction's ``time`` axis, or ``None`` for a reduction whose output has no time axis.

    Having a period is not the same as reporting one sample per period: a ``wave`` detector decimates on a period and then folds those samples away, so the time axis is asked of :data:`_REDUCTION_DIMS` and only then the period of :func:`emission_period_steps`. The generated module stamps a streamed value by this period.
    """
    if "time" not in reduction_dims(red):
        return None
    return emission_period_steps(red)
