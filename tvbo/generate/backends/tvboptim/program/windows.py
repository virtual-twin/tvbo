"""The sliding window a tuning algorithm reads observations over."""

from __future__ import annotations

from types import SimpleNamespace

from tvbo.generate.backends.tvboptim.equations import equation_stage_bindings, refuse_unbound_equation_names
from tvbo.generate.backends.tvboptim.stages import first_full_window
from tvbo.generate.backends.tvboptim.stream_statistics import streaming_recipe
from tvbo.generate.printing.code import render_expression
from tvbo.generate.printing.reducers import resolve_streaming_reducer
from tvbo.specify.elaboration.observations import canonical_observation_ref
from tvbo.specify.elaboration.pipeline import obs_sources, pipeline_step_name


def resolve_window(algorithm, simulated: list[str], settings: dict, stages: list[dict], known) -> SimpleNamespace | None:
    """The window of *algorithm*, None where it has no ``window_size`` or simulates no observation derived from another.

    ``sources`` are the observations whose samples it buffers, and ``reads`` the derived ones computed from a buffer, each with its source, the call on the buffer and that call's settings. ``reducers`` are those a registered recipe updates sample by sample, where the call would read the whole window each iteration, and ``fold`` is the printed recipe they share. ``over`` is every observation that depends on the window. ``sizes`` are the windows of the stages, ``largest`` the largest where they differ: the buffer then has that length in every stage (``masked``, where every reducer can read part of it), so the loop compiles once.
    """
    if "window_size" not in settings:
        return None
    depends = {
        name: [source for source in obs_sources(known.derived_observations_dict[name]) if source in known.all_observations]
        for name in simulated
        if name in known.derived_observations_dict
    }
    sources = sorted({source for read in depends.values() for source in read if source in known.observations})
    if not sources:
        return None
    size = int(settings["window_size"])
    sizes = [size if stage["window_size"] is None else int(stage["window_size"]) for stage in stages]
    reads = {name: _read(algorithm, name, read, known) for name, read in depends.items()}
    reducers = {name: reducer for name in reads if (reducer := _reducer(name, reads[name].source, known))}
    varies = len(set(sizes)) > 1
    return SimpleNamespace(
        sources=sources,
        reads=reads,
        reducers=reducers,
        fold=_fold(reducers),
        over=_over(depends, sources),
        size=size,
        sizes=sizes,
        largest=max(sizes) if varies else None,
        masked=varies
        and bool(reducers)
        and all(getattr(reducer.recipe, "resync_masked", ()) for reducer in reducers.values()),
    )


def _read(algorithm, name: str, sources: list[str], known) -> SimpleNamespace:
    """How the derived observation *name* is computed from the buffer of its first source: the first step of its pipeline, a library callable with its numeric ``settings``, or its equation as a function of the buffer.

    Raises:
        ValueError: It reads no observation of the window, or its first step is neither.
    """
    observation = known.derived_observations_dict[name]
    if not sources or not observation.pipeline:
        raise ValueError(
            f"Algorithm '{algorithm.name}' reads derived observation '{name}' over a sliding window, and it has {'no pipeline' if sources else 'no source observation'} to compute it by."
        )
    source, step = sources[0], observation.pipeline[0]
    call = step.callable
    if call:
        if not call.module or not call.name:
            raise ValueError(
                f"Derived observation '{name}' is computed by a callable without a {'name' if call.module else 'module'}; give its full path."
            )
        settings = [
            f", {key}={argument.value}"
            for key, argument in (step.arguments or {}).items()
            if argument.value is not None and str(argument.value) != source and _is_number(argument.value)
        ]
        return SimpleNamespace(source=source, call=f"{call.module}.{call.name}", settings="".join(settings))
    if step.equation is None:
        raise ValueError(
            f"Derived observation '{name}' is computed over a sliding window, and its first pipeline step {pipeline_step_name(step, 0)!r} is neither a callable nor an equation, its own or a curated function's named by `iri`, so nothing can be called on the window buffer."
        )
    equation, expression, constants, bound = equation_stage_bindings(
        name,
        step,
        [source],
        lambda value: str(canonical_observation_ref(value, known.all_observations)),
        user_functions=known.user_functions,
    )
    refuse_unbound_equation_names(expression, {source, *bound, *constants})
    code = render_expression(
        equation, format="jax", user_functions=known.user_functions, parameters=constants, infer_broadcasting=True
    )
    if bound:
        code = f"(lambda {', '.join(bound)}: {code})({', '.join(bound.values())})"
    return SimpleNamespace(source=source, call=f"(lambda {source}: {code})", settings="")


def _is_number(value) -> bool:
    return str(value).replace(".", "").replace("-", "").isdigit()


def _reducer(name: str, source: str, known) -> SimpleNamespace | None:
    """The registered recipe that updates *name* by the sample that enters and the one that leaves the window of *source*, with the samples it skips and the variable it reads; None without one."""
    step = known.derived_observations_dict[name].pipeline[0]
    recipe = streaming_recipe(step, "window") if source in known.observations else None
    if recipe is None:
        return None
    given = {str(key): argument.value for key, argument in (step.arguments or {}).items()}
    return SimpleNamespace(
        source=source, recipe=recipe, skip_t=int(given.get("skip_t") or 0), s_var=int(given.get("s_var") or 0)
    )


def _fold(reducers: dict[str, SimpleNamespace]) -> dict | None:
    """The one recipe of *reducers* as emitted assignments, with the variables it holds joined as the program unpacks them (``held``); None without a reducer.

    Raises:
        NotImplementedError: They follow different recipes, where the loop defines one.
    """
    recipes = list({id(reducer.recipe): reducer.recipe for reducer in reducers.values()}.values())
    if len(recipes) > 1:
        raise NotImplementedError(
            f"observations {sorted(reducers)} update over one sliding window by {len(recipes)} different recipes; the loop holds one."
        )
    if not recipes:
        return None
    fold = resolve_streaming_reducer(recipes[0], "jax")
    return fold | {"held": ", ".join(fold["state"])}


def _over(depends: dict[str, list[str]], sources: list[str]) -> set[str]:
    """The observations of *depends* that read one of *sources*, through any number of others."""
    over: set[str] = set()
    while grown := {name for name, read in depends.items() if name not in over and {*read} & {*sources, *over}}:
        over |= grown
    return over


def refuse_incomplete_stages(algorithm, window, clock: dict, stages: list[dict]) -> None:
    """Raise where a stage on the clock ends before its first full window, wherever the samples it opens with are known here: at a reset, and at the first stage where samples handed in are dropped. A stage hands on a full window, as the loop's ``window_valid`` says."""
    schedule = [(stage["n_iterations"], stage["reset_state"]) for stage in stages] or [(int(algorithm.n_iterations), False)]
    passed, held = 0, 0 if clock["drops_handed_in"] else None
    for index, ((periods, resets), size) in enumerate(zip(schedule, window.sizes or [window.size], strict=True), start=1):
        if resets:
            passed, held = 0, 0
        if held is not None:
            first = first_full_window(passed, min(held, size), size, clock["excluded"])
            if first > periods - 1:
                raise ValueError(
                    f"Algorithm '{algorithm.name}' declares `window_fill: in_stage` and stage {index} of {len(schedule)} runs {periods} periods, but its first window of {size} samples is complete only in period {first + 1}; "
                    "a stage on the clock has to be long enough to complete its first window."
                )
        passed, held = passed + periods, size
