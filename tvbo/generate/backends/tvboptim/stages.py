"""The stages of a tuning algorithm, its windows and what it includes."""

import math
from collections.abc import Iterable
from typing import Any

from tvbo.specify.records import as_list


def get_include_info(inc: Any) -> tuple[str, dict]:
    """Extract algorithm name and argument overrides from AlgorithmInclude.

    Returns (algo_name, {param_name: value}) tuple.
    """
    if hasattr(inc, "algorithm"):
        algo = getattr(inc, "algorithm", None)
        algo_name = getattr(algo, "name", None) if hasattr(algo, "name") else str(algo)
        args = {}
        for arg in as_list(getattr(inc, "arguments", None)):
            name = getattr(arg, "name", None)
            if name:
                args[str(name)] = getattr(arg, "value", None)
        return algo_name, args
    return str(inc), {}


def selection_settings(algo: Any) -> dict | None:
    """``Algorithm.selection`` resolved for codegen, or None when the algorithm keeps its final iterate.

    Returns the ``criterion`` name, the comparison ``cmp`` (``'<'`` keeps the smallest value, ``'>'`` the largest), the first eligible iteration ``from_iteration``, and ``per_stage``, true when every stage ranks and restores its own best iterate. Shared by the algorithm and experiment templates so the two cannot disagree on a default.
    """
    sel = getattr(algo, "selection", None)
    if sel is None or not getattr(sel, "criterion", None):
        return None
    return {
        "criterion": str(sel.criterion),
        "cmp": ">" if str(getattr(sel, "mode", None) or "min") == "max" else "<",
        "from_iteration": int(getattr(sel, "from_iteration", None) or 0),
        "per_stage": str(getattr(sel, "scope", None) or "run") == "stage",
    }


def periods_ending_before(time: float, period: float) -> int:
    """How many simulation periods end before ``time``, which is also the index, counted from zero, of the first period that ends at or after it.

    Period ``i`` ends at ``(i + 1) * period``. ``Algorithm.update_start`` and ``Algorithm.window_start`` are both read through this, so a time that falls on the end of a period includes that period for both.
    """
    return max(0, int(math.ceil(float(time) / float(period) - 1e-9)) - 1)


def stage_definitions(algo: Any, hyperparams: dict) -> list[dict]:
    """``Algorithm.stages`` resolved for codegen, one mapping per declared stage, empty for an algorithm that declares none.

    Each mapping holds the stage's ``n_iterations``, its ``reset_state`` as a bool, and every hyperparameter of ``hyperparams`` at the value the stage runs with: the stage's own ``arguments`` entry where it has one, the algorithm's value otherwise.
    """
    definitions = []
    for stage in getattr(algo, "stages", None) or []:
        own = {str(arg.name): arg.value for arg in (getattr(stage, "arguments", None) or [])}
        definition = {
            "n_iterations": int(stage.n_iterations),
            "reset_state": bool(getattr(stage, "reset_state", False) or False),
        }
        for name, value in hyperparams.items():
            definition[name] = own.get(name, value)
        definitions.append(definition)
    return definitions


def stage_clock_settings(algo: Any, period: float, has_window: bool, rule_sources: Iterable[Any] = ()) -> dict | None:
    """``Algorithm.window_fill`` and ``Algorithm.window_start`` resolved for codegen, or None when the window is filled ahead of the stage.

    Returns ``excluded``, the number of simulation periods that end before ``window_start`` and whose samples therefore enter no window, and ``drops_handed_in``, true when ``window_start`` is declared, so samples handed in from before the clock started are left out with them. ``period`` is the algorithm's ``simulation_period`` and ``has_window`` says whether it slides an observation window at all. ``rule_sources`` are the algorithms whose update rules run in this one's loop. Refuses a clock declared on an included one of them, ``in_stage`` on an algorithm without a sliding window, and a ``window_start`` declared without ``in_stage``; a negative ``window_start`` is the schema's to refuse and counts here as zero. Shared by the algorithm and experiment templates so the two cannot disagree on whether a stage is on the clock.
    """
    fill = getattr(algo, "window_fill", None)
    fill = "before_stage" if fill is None else str(fill)
    start = getattr(algo, "window_start", None)
    name = getattr(algo, "name", "?")
    for source in rule_sources:
        if source is not algo and (
            getattr(source, "window_fill", None) is not None or getattr(source, "window_start", None) is not None
        ):
            raise ValueError(
                f"Algorithm '{name}' includes '{getattr(source, 'name', '?')}', which declares `window_fill` or `window_start`; an included rule runs on the clock of the algorithm that includes it, so the declaration belongs on '{name}'."
            )
    if fill != "in_stage":
        if start is not None:
            raise ValueError(
                f"Algorithm '{name}' declares window_start {start} without `window_fill: in_stage`; the time is read on the stage clock, which only `in_stage` starts."
            )
        return None
    if not has_window:
        raise ValueError(
            f"Algorithm '{name}' declares `window_fill: in_stage` but slides no observation window (it needs a `window_size` hyperparameter and an observation derived from another observation), so there is no fill to put on the stage clock."
        )
    excluded = 0 if start is None else periods_ending_before(start, period)
    return {"excluded": excluded, "drops_handed_in": start is not None}


def first_full_window(clock: int, valid: int, window: int, excluded: int) -> int:
    """The period of a stage, counted from zero, whose sample completes the first full window.

    The stage starts with the clock at ``clock`` periods and ``valid`` countable samples in a window of ``window``; a sample counts when its period is not among the first ``excluded`` of the trajectory.
    """
    if clock < excluded:
        return (excluded - clock) + window - 1
    return max(window - valid - 1, 0)


def _include_is_nested(inc: Any) -> bool:
    """True if an AlgorithmInclude uses nested (inner-loop) composition.

    Nested includes run the included algorithm's own run_<inner>() as a converging inner loop per outer iteration, so their rules/observations/ hyperparameters belong to the inner call, NOT the flattened outer loop.
    """
    return str(getattr(inc, "mode", "combined") or "combined") == "nested"


def get_all_observations_from_algo(algo: Any, algorithms_dict: dict) -> list[str]:
    """Get all observation names including from COMBINED included algorithms.

    Nested includes are skipped — their observations are computed inside the inner algorithm's own loop, not the outer one.
    """
    obs = []
    seen = set()

    # From included algorithms (combined-mode only)
    for inc in as_list(getattr(algo, "includes", None)):
        if _include_is_nested(inc):
            continue
        inc_name, _ = get_include_info(inc)
        inc_algo = algorithms_dict.get(inc_name)
        if inc_algo:
            for o in as_list(getattr(inc_algo, "observations", None)):
                o_str = str(o)
                if o_str not in seen:
                    obs.append(o_str)
                    seen.add(o_str)

    # This algorithm's observations
    for o in as_list(getattr(algo, "observations", None)):
        o_str = str(o)
        if o_str not in seen:
            obs.append(o_str)
            seen.add(o_str)

    return obs


def get_transitive_observations_from_algo(algo: Any, algorithms_dict: dict) -> list[str]:
    """Every observation name an algorithm's outer loop computes, through combined includes at any depth.

    Ordered as :func:`get_all_observations_from_algo` orders one level: each combined include's names (recursively, in include order) before the algorithm's own, each name once at its first appearance. The order is fixed by the declarations alone, so the generated code that lists these names is the same bytes under every ``PYTHONHASHSEED``. Nested includes are skipped, since their observations are computed in the inner algorithm's own loop and their inputs are passed there.
    """
    names: list[str] = []
    for inc in as_list(getattr(algo, "includes", None)):
        if _include_is_nested(inc):
            continue
        inc_algo = algorithms_dict.get(str(get_include_info(inc)[0]))
        if inc_algo:
            names += get_transitive_observations_from_algo(inc_algo, algorithms_dict)
    names += [str(o) for o in as_list(getattr(algo, "observations", None))]
    return list(dict.fromkeys(names))


def get_all_hyperparams(algo: Any, algorithms_dict: dict) -> dict:
    """Get all hyperparameters including from COMBINED included algorithms.

    Nested includes are skipped — their hyperparameters are passed directly to the inner algorithm's run_<inner>() call, not exposed on the outer signature.
    """
    all_hp = {}

    for inc in as_list(getattr(algo, "includes", None)):
        if _include_is_nested(inc):
            continue
        inc_name, arg_overrides = get_include_info(inc)
        inc_algo = algorithms_dict.get(inc_name)
        if inc_algo:
            for hp in as_list(getattr(inc_algo, "hyperparameters", None)):
                hp_name = str(getattr(hp, "name", ""))
                if hp_name in arg_overrides:
                    all_hp[hp_name] = arg_overrides[hp_name]
                else:
                    all_hp[hp_name] = getattr(hp, "value", None)

    for hp in as_list(getattr(algo, "hyperparameters", None)):
        all_hp[str(getattr(hp, "name", ""))] = getattr(hp, "value", None)

    return all_hp
