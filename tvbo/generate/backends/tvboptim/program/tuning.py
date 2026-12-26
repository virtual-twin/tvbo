"""The tuning algorithms of an experiment, each resolved to the loop a tvboptim program runs it in."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from tvbo.common.ordering import in_reading_order
from tvbo.generate.backends.tvboptim.equations import resolve_tail_samples
from tvbo.generate.backends.tvboptim.literals import coupling_param_keys
from tvbo.generate.backends.tvboptim.monitors import monitor_class_name
from tvbo.generate.backends.tvboptim.program.windows import refuse_incomplete_stages, resolve_window
from tvbo.generate.backends.tvboptim.stages import (
    get_include_info,
    periods_ending_before,
    selection_settings,
    stage_clock_settings,
    stage_definitions,
)
from tvbo.generate.printing.code import render_expression
from tvbo.specify.elaboration.connections import network_couplings
from tvbo.specify.elaboration.pipeline import is_external_observation, monitor_computed, obs_source
from tvbo.specify.equations.inlining import referenced
from tvbo.specify.records import safe_name


def tunings(known) -> dict[str, Any]:
    """The algorithms of the experiment as :func:`_tuning` resolves them, and their names in the order a run of all of them takes, each after those it depends on."""
    declared = {str(algorithm.name): algorithm for algorithm in known.algorithms_list}
    resolved = [_tuning(algorithm, declared, known) for algorithm in declared.values()]
    return {
        "tunings": resolved,
        "tuning_order": in_reading_order(
            {tuning.name: tuning.depends_on for tuning in sorted(resolved, key=lambda tuning: tuning.name)}
        ),
    }


def _tuning(algorithm, declared: dict, known) -> SimpleNamespace:
    """What one loop of *algorithm* is written from, the algorithms it includes merged into it.

    ``inputs`` are the observations it is handed, each with the value the run passes, ``measures`` how each simulated one is computed per iteration, ``functions`` what it computes from them, ``rules`` the updates and ``targets`` what they write. ``window`` is the sliding window it reads observations over, None without one, ``clock`` its stage clock and ``selection`` the choice of its best iterate. ``averaged`` are the observations it averages over several periods, with their number. ``monitors`` are the monitors it holds, ``remembering`` those of them that read history from before the window they are handed, ``carried`` the state it hands from one iteration to the next by key, and ``returned`` what it hands on beside its histories.

    Raises:
        ValueError: A slot the loop needs is missing, or what it declares contradicts the loop it runs in.
    """
    name = safe_name(algorithm.name)
    for slot in ("n_iterations", "simulation_period"):
        if getattr(algorithm, slot) is None:
            raise ValueError(f"Algorithm '{name}' requires '{slot}'")
    parts = _merged(algorithm, declared)
    period = float(algorithm.simulation_period)
    settings = {str(p.name): given.get(str(p.name), p.value) for part, given in parts for p in part.hyperparameters or []}
    unset = [setting for setting, value in settings.items() if value is None]
    if unset:
        raise ValueError(f"Algorithm '{name}' gives its hyperparameters {unset} no value")
    observations = list(dict.fromkeys(str(observation) for part, _ in parts for observation in part.observations or []))
    handed = [observation for observation in observations if is_external_observation(known.all_observations.get(observation))]
    simulated = [observation for observation in observations if observation not in handed]
    stages = stage_definitions(algorithm, settings)
    window = resolve_window(algorithm, simulated, settings, stages, known)
    clock = stage_clock_settings(algorithm, period, window is not None, [part for part, _ in parts])
    if clock:
        refuse_incomplete_stages(algorithm, window, clock, stages)
    waiting = window.over if clock else set()
    held = {name: f"state.coupling.{key}.{name}" for name, key in _coupling_keys(known).items()}
    functions = [_function(call, waiting) for part, _ in parts for call in part.functions or []]
    rules = [
        _rule(rule, part, given, algorithm, observations, settings, held, waiting, clock, known)
        for part, given in parts
        for rule in part.update_rules or []
    ]
    targets = {rule.target: rule.held for rule in rules}
    measures = [_measure(observation, algorithm, window, period, known) for observation in simulated]
    budget = None if algorithm.wall_time_budget is None else float(algorithm.wall_time_budget)
    sources = window.sources if window else []
    averaged = [(measure.name, measure.periods) for measure in measures if measure.how == "mean" and measure.periods]
    by_monitor = [measure.name for measure in measures if monitor_computed(known.observations.get(measure.name))]
    collected = [observation for observation in by_monitor if observation not in sources]
    held_monitors = list(dict.fromkeys([*by_monitor, *sources]))
    cohort = (
        [observation for observation in handed if observation in known.dataset_target_names] if known.cohort_on_device else []
    )
    selection = _selection(algorithm, functions, simulated, targets, waiting)
    return SimpleNamespace(
        name=name,
        n_iterations=int(algorithm.n_iterations),
        simulation_period=period,
        hyperparameters=settings,
        inputs={observation: _handed_value(observation, known) for observation in handed},
        required=[observation for observation in handed if known.all_observations[observation].data_source is not None],
        measures=measures,
        simulated=simulated,
        functions=functions,
        rules=rules,
        targets=[(target, _coupling_keys(known).get(target)) for target in targets],
        held=targets,
        warms_up=any(rule.warms_up for rule in rules),
        window=window,
        clock=clock,
        selection=selection,
        wall_time_budget=budget,
        save_every=algorithm.save_every,
        evaluate=algorithm.evaluate is not False,
        stages=stages,
        resets=any(stage["reset_state"] for stage in stages),
        joins_history=str(algorithm.history or "") == "all_stages",
        depends_on=[safe_name(dependency) for dependency in algorithm.depends_on or []],
        seed=getattr(algorithm.execution, "random_seed", None),
        monitors=[(observation, monitor_class_name(observation)) for observation in held_monitors],
        remembering=[observation for observation in held_monitors if observation in known.memory_monitors],
        averaged=averaged,
        collected=collected,
        cohort=cohort,
        shared=[observation for observation in handed if observation not in cohort],
        cohort_stages=[{key: value for key, value in stage.items() if key != "reset_state" or value} for stage in stages]
        or [{"n_iterations": int(algorithm.n_iterations), **settings}],
        carried=_carried(window, by_monitor),
        returned=_returned(window, clock, selection, collected, budget),
        progress=_progress(functions, simulated, waiting),
    )


def _merged(algorithm, declared: dict) -> list[tuple[Any, dict]]:
    """*algorithm* after the algorithms it includes, at any depth, each with the hyperparameters its include sets.

    Raises:
        NotImplementedError: An include runs to convergence inside each iteration (``mode: nested``).
    """
    parts = []
    for include in algorithm.includes or []:
        name, given = get_include_info(include)
        if str(include.mode or "combined") == "nested":
            raise NotImplementedError(
                f"algorithm {str(algorithm.name)!r} includes {name!r} with `mode: nested`, an inner loop in each of its iterations, which the scan it runs in cannot hold; use `mode: combined`."
            )
        if name in declared:
            *inner, (part, _) = _merged(declared[name], declared)
            parts += [*inner, (part, given)]
    return [*parts, (algorithm, {})]


def _coupling_keys(known) -> dict[str, str]:
    """Each coupling parameter's name with the key the state holds its coupling under."""
    return coupling_param_keys(network_couplings(known.network), known.coupling_state_key)


def _handed_value(observation: str, known) -> str:
    """The emitted value of an observation the loop is handed: an argument of the run, or the constant the module holds a measure of the network or the dataset in."""
    return observation if known.all_observations[observation].data_source is None else f"kwargs.get('{observation}')"


def _function(call, waiting: set[str]) -> SimpleNamespace:
    """A function the loop computes each iteration, by name and as its emitted ``call``; ``waits`` where an argument reads a window that has to fill first."""
    arguments = {str(name): argument.value for name, argument in (call.arguments or {}).items()}
    return SimpleNamespace(
        name=str(call.function),
        call=f"{call.function}({', '.join(f'{name}={value}' for name, value in arguments.items())})",
        waits=bool(referenced(waiting, *arguments.values())),
    )


def _rule(rule, source, given: dict, algorithm, observations, settings, held, waiting, clock, known) -> SimpleNamespace:
    """An update rule as a function of the program and its call: the ``parameters`` it takes after its target, the ``arguments`` the loop passes for them, its ``code`` and bounds, where the state holds its target (``held``), and the ``gate`` under which it applies, None for every iteration.

    It reads the observations of the loop, the hyperparameters its equation names, and any other parameter of the model, by value as the state stands when the rule fires, so a rule reads what an earlier one wrote in the same iteration. An included rule takes a hyperparameter at the value its include gives where the including algorithm has another of that name.
    """
    equation = str(rule.equation.rhs)
    target = str(getattr(rule.target_parameter, "name", rule.target_parameter))

    def leaf(name: str) -> str:
        return held.get(name, f"state.dynamics.{name}")

    own = {str(p.name): given.get(str(p.name), p.value) for p in source.hyperparameters or []}
    read = {name: own[name] for name in referenced([*own], equation)}
    rate = next((name for name in read if name.lower() in ("eta", "learning_rate", "lr")), None)
    warms_up = bool(rule.warmup) and rate is not None
    state = referenced([name for name in known.param_names if name not in {target, *observations, *read}], equation)
    names = [target, *observations, *read, *state, *(["eta_scale"] if warms_up else [])]
    gates = [
        "_apply_update" if "update_every" in settings else None,
        *_cadence(source, float(algorithm.simulation_period), clock),
        "_win_full" if _reads(rule, waiting) else None,
    ]
    return SimpleNamespace(
        name=safe_name(rule.name),
        target=target,
        held=leaf(target),
        parameters=names[1:],
        arguments=[
            *observations,
            *(repr(value) if source is not algorithm and settings[name] != value else name for name, value in read.items()),
            *map(leaf, state),
            *(["eta_scale"] if warms_up else []),
        ],
        rate=rate,
        warms_up=warms_up,
        code=render_expression(
            equation, format="jax", user_functions=known.user_functions, parameters=names, infer_broadcasting=True
        ),
        bounds=None if rule.bounds is None else (rule.bounds.lo, rule.bounds.hi),
        gate=" & ".join(filter(None, gates)) or None,
    )


def _reads(rule, waiting: set[str]) -> bool:
    """Whether *rule* needs an observation of *waiting*: its equation names one, or its ``requires`` lists one."""
    required = {str(getattr(name, "name", name)) for name in rule.requires or []}
    return bool(referenced(waiting, str(rule.equation.rhs)) or required & waiting)


def _cadence(source, period: float, clock) -> list[str]:
    """When the rules of *source* apply: from the first iteration that ends at or after its ``update_start``, read on the stage clock where one runs, and then at every ``apply_every``-th."""
    first = 0 if source.update_start is None else periods_ending_before(source.update_start, period)
    every = int(source.apply_every or 1)
    return [
        *([f"({'_clock' if clock else '_i'} >= {first})"] if first else []),
        *([f"(((_i + 1) % {every}) == 0)"] if every > 1 else []),
    ]


def _measure(name: str, algorithm, window, period: float, known) -> SimpleNamespace:
    """How the loop computes the observation *name* from the trajectory of one period, by ``how``: ``reduced`` and ``windowed`` read the sliding window, ``sample`` is the sample the window took, ``mean`` the mean of one recorded ``column`` over the trailing rows from ``start``, or over the last ``periods`` periods, and ``monitor`` what its monitor returns.

    Raises:
        ValueError: The experiment states nothing the loop can compute it by, or it averages over more periods than its monitor sees.
    """
    if window and name in window.reads:
        return SimpleNamespace(name=name, how="reduced" if name in window.reducers else "windowed")
    observation, sampled = known.observations.get(name), bool(window) and name in window.sources
    column = obs_source(observation) if observation is not None else None
    averaged = observation is not None and str(observation.aggregation or "") == "mean"
    periods = _tail_periods(name, observation, algorithm, period, known.dt) if averaged else None
    if periods and monitor_computed(observation):
        raise ValueError(
            f"Algorithm observation '{name}' averages over {periods} simulation periods, but its monitor computes it from one period's window; declare a tail within one simulation period."
        )
    if column and averaged and not monitor_computed(observation):
        if column not in known.recorded_variable_names:
            raise ValueError(
                f"Algorithm observation '{name}' averages '{column}', which is not a recorded variable: {known.recorded_variable_names}. Add it to model.output or to an observation source so the solver records it."
            )
        rows = None if periods else resolve_tail_samples(observation, known.dt, per_step=True)
        return SimpleNamespace(
            name=name,
            how="mean",
            column=known.recorded_variable_names.index(column),
            start=f"-{int(rows)}" if rows else "",
            periods=periods,
        )
    if sampled:
        return SimpleNamespace(name=name, how="sample")
    if monitor_computed(observation):
        return SimpleNamespace(name=name, how="monitor")
    why = (
        "is not declared in the experiment's observations"
        if name not in known.all_observations
        else "is derived from other observations and read over no window (`window_size`)"
        if observation is None
        else "is declared but is neither a mean-aggregation of a recorded variable nor a pipeline"
    )
    raise ValueError(
        f"Algorithm observation '{name}' {why}. Algorithm observations must resolve to either `source: [<recorded variable>], aggregation: mean` or a `pipeline:` in the experiment's `observations:` block; "
        f"otherwise the tuning loop references an undefined value. Recorded variables available: {known.recorded_variable_names}."
    )


def _tail_periods(name: str, observation, algorithm, period: float, step: float) -> int | None:
    """How many whole periods the trailing window of *observation* spans, the mean of that many most recent means, or None where it fits within one.

    Raises:
        ValueError: The window is stated in samples and longer than a period, is no whole number of periods, or would have to outlast a stage.
    """
    if observation.tail_duration is None:
        count, within = observation.tail_samples, int(round(period / step))
        if count is not None and int(count) > within:
            raise ValueError(
                f"Algorithm observation '{name}' sets tail_samples {count}, more than the {within} samples of one {period} simulation period; state a window across iterations as a tail_duration."
            )
        return None
    periods = float(observation.tail_duration) / period
    if periods <= 1.0 + 1e-9:
        return None
    if abs(periods - round(periods)) > 1e-9:
        raise ValueError(
            f"Algorithm observation '{name}' has tail_duration {observation.tail_duration}, {periods:g} of the algorithm's {period} simulation periods; a window across iterations is built from whole periods, so declare a whole multiple of {period}."
        )
    if algorithm.stages:
        raise ValueError(
            f"Algorithm '{algorithm.name}' runs in stages and its observation '{name}' averages over more than one simulation period; that window does not carry from one stage to the next."
        )
    return int(round(periods))


def _selection(algorithm, functions, simulated, targets: dict, waiting: set[str]) -> SimpleNamespace | None:
    """The best iterate the algorithm keeps (``Algorithm.selection``), None where it keeps the last: the ``criterion``, its emitted ``value``, how two values compare, the first iteration that counts and by which count (``eligible``), and whether it waits for a window to fill.

    Raises:
        ValueError: The criterion is neither a function of the algorithm nor an observation it simulates.
    """
    chosen = selection_settings(algorithm)
    if chosen is None:
        return None
    criterion = chosen["criterion"]
    function = next((function for function in functions if function.name == criterion), None)
    if function is None and criterion not in simulated:
        raise ValueError(
            f"Algorithm '{algorithm.name}' selection.criterion '{criterion}' is neither one of its functions {[function.name for function in functions]} nor one of its simulated observations {simulated}."
        )
    return SimpleNamespace(
        criterion=criterion,
        value=f"jnp.mean({criterion})" if function is None else f"jnp.mean(jnp.asarray(_{criterion}_val))",
        compare=chosen["cmp"],
        worst="jnp.inf" if chosen["cmp"] == "<" else "-jnp.inf",
        first=chosen["from_iteration"],
        eligible="_i" if chosen["per_stage"] else "_sel_gi",
        per_stage=chosen["per_stage"],
        waits=criterion in waiting or (function is not None and function.waits),
        targets=[(target, leaf.removeprefix("state.")) for target, leaf in targets.items()],
    )


def _carried(window, by_monitor: list[str]) -> dict[str, str]:
    """The observation state an iteration hands to the next, by its key in the loop state: the buffers and accumulators of the window, and the monitors."""
    sources = window.sources if window else []
    return {
        **{f"{name}__buf": f"_{name}_buffer" for name in sources},
        **{f"{name}__acc": f"_{name}_acc" for name in (window.reducers if window else ())},
        **{f"{name}__mon": f"_{name}_monitor" for name in dict.fromkeys([*by_monitor, *sources])},
    }


def _returned(window, clock, selection, collected: list[str], budget) -> dict[str, str]:
    """What the loop returns beside its histories. ``stage_clock`` is where a stage that continues the trajectory picks the clock up, and ``window_valid`` how many rows of the buffer it is handed hold samples: a full window, which every clocked stage ends on."""
    return {
        **({"stopped_at": "_stopped_at"} if budget is not None else {}),
        **({name: f"_{name}" for name in ("selection", "selected_iteration", "selected_value")} if selection else {}),
        **{f"{name}_buffer": f"_{name}_buffer_out" for name in collected},
        **{f"{name}_buffer": f"_{name}_buffer" for name in (window.sources if window else ())},
        **({"stage_clock": "_clock0 + int(n_iterations)", "window_valid": "int(window_size)"} if clock else {}),
    }


def _progress(functions, simulated: list[str], waiting: set[str]) -> dict[str, str]:
    """What the loop reports as it runs, each by name with its emitted value: its functions, then the mean of each simulated observation."""
    return {
        **{function.name: f"_{function.name}_val" for function in functions},
        **{name: recorded_mean(name, waiting) for name in simulated},
    }


def recorded_mean(name: str, waiting: set[str]) -> str:
    """The record an iteration keeps of the observation *name*, its mean; not a number before the first full window where it is computed from one."""
    return f"jnp.where(_win_full, jnp.mean({name}), jnp.nan)" if name in waiting else f"jnp.mean({name})"
