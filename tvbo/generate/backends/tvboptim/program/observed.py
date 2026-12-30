"""The observations of an experiment, split by how a tvboptim program computes them."""

from __future__ import annotations

from typing import Any

from tvbo.generate.backends.tvboptim.axes import observation_axes
from tvbo.generate.backends.tvboptim.literals import set_literal
from tvbo.generate.backends.tvboptim.losses import get_observation_refs
from tvbo.generate.backends.tvboptim.reductions import resolve_reductions, streaming_post_eval_plan
from tvbo.generate.backends.tvboptim.stream_periods import streaming_block_size
from tvbo.specify.elaboration.connections import edge_label
from tvbo.specify.elaboration.observation_axes import observation_closure
from tvbo.specify.elaboration.observations import is_derived
from tvbo.specify.elaboration.pipeline import (
    data_source_arrays,
    forward_traced_observations,
    functions_by_name,
    has_host_pipeline,
    step_output_names,
)
from tvbo.specify.records import as_list


def observations_by_kind(experiment) -> dict[str, Any]:
    """The observations of *experiment*, each in the one collection that computes it: ``observations`` by a monitor, ``derived_observations_dict`` from other observations, ``analysis_observations_dict`` from the solve or the loss, such as a gradient or an exponent, and ``trial_reduced_dict`` over the trials of an ensemble, on the host once every trial is done.

    ``unrecorded_observation_names`` are computed for what reads them and dropped before a sweep stacks its cells (``record: false``). ``has_host_pipeline_obs`` says a pipeline calls code outside JAX, which a sweep can only run outside jit, ``data_sources`` are the arrays its ``data_source.<key>`` arguments read, and ``traced_observation_names`` are those a forward run traces under jit as a loss does.
    """
    every = dict(experiment.observations or {})
    analyses = {name: obs for name, obs in every.items() if getattr(obs, "analysis", None) is not None}
    over_trials = {name: obs for name, obs in every.items() if str(getattr(obs, "reduce", None) or "") == "trials"}
    for name, obs in over_trials.items():
        _refuse_reduction_over_trials(name, obs, every)
    solved = {name: obs for name, obs in every.items() if name not in analyses and name not in over_trials}
    derived = {name: obs for name, obs in solved.items() if is_derived(obs, experiment)}
    raw = {name: obs for name, obs in solved.items() if name not in derived}
    network_names, observation_names = get_observation_refs(solved)
    return {
        "all_observations": every,
        "network_observation_names": network_names,
        "observation_names": observation_names,
        "observations": raw,
        "derived_observations_dict": derived,
        "derived_observation_names": set(derived),
        "analysis_observations_dict": analyses,
        "has_lyapunov": any(str(getattr(o.analysis, "type", None) or "") == "lyapunov" for o in analyses.values()),
        "trial_reduced_dict": over_trials,
        "unrecorded_observation_names": {n for n, obs in every.items() if getattr(obs, "record", None) is False},
        "has_host_pipeline_obs": has_host_pipeline([*raw.values(), *derived.values()]),
        "data_sources": data_source_arrays(experiment),
        "traced_observation_names": forward_traced_observations(raw, functions_by_name(experiment)),
    }


def analyses_read(experiment, derived_observation_names, analysis_observations_dict) -> dict[str, Any]:
    """The analyses the derived observations read, evaluated ahead of them on the network (``sourced_analyses``), the derived observations that read one (``analysis_readers``), and what a call of ``compute_all_observations`` states for them, nothing where there are none: the network (``hands_network``), and through ``asks_for(names)`` the restriction to what *names* read, so a caller that holds no network reaches no analysis it does not need. ``analyses_behind(names)`` are the analyses among what *names* read, themselves included."""

    def analyses_behind(names) -> set[str]:
        return observation_closure(experiment, names) & analysis_observations_dict.keys()

    sourced = sorted(analyses_behind(derived_observation_names))

    def asks_for(names) -> str:
        return f", only={set_literal(observation_closure(experiment, names))}" if sourced else ""

    return {
        "sourced_analyses": sourced,
        "analysis_readers": sorted(name for name in derived_observation_names if analyses_behind([name])),
        "hands_network": ", network=network" if sourced else "",
        "asks_for": asks_for,
        "analyses_behind": analyses_behind,
    }


def _refuse_reduction_over_trials(name: str, observation, observations: dict) -> None:
    """Raise where *observation*, a reduction over trials, does not reduce one other observation by one step.

    Raises:
        ValueError: Its source is no observation, or it has several sources or steps.
    """
    sources = [str(getattr(source, "name", None) or source) for source in as_list(getattr(observation, "source", None) or [])]
    if not sources or any(source not in observations for source in sources):
        raise ValueError(
            f"observation {name!r} declares reduce: trials, so every `source` must name another "
            f"observation (its per-trial values are what gets stacked); got {sources!r}. "
            f"Sourcing a raw state variable would stack full trajectories across all trials."
        )
    if len(sources) != 1 or len(getattr(observation, "pipeline", None) or []) != 1:
        raise ValueError(
            f"observation {name!r} (reduce: trials) supports exactly one source observation and one pipeline stage."
        )


def observations_from_network(network_observation_names, network_obs_measures, all_observations) -> dict[str, Any]:
    """The observations taken from the network, by where their value comes from: ``measured``, a measure the run hands over (``network.observations.*``, ``dataset.subject.*``), and ``from_edges``, each with the label of the connectome matrix it is.

    Raises:
        ValueError: One is neither, so nothing would define it.
    """

    def label(name):
        sources = (str(getattr(source, "name", None) or source) for source in as_list(all_observations[name].source))
        return next(filter(None, map(edge_label, sources)), None)

    from_edges = {name: label(name) for name in sorted(network_observation_names) if name not in network_obs_measures}
    undefined = [name for name, of in from_edges.items() if of is None]
    if undefined:
        raise ValueError(
            f"network observations {undefined!r} are neither measure-bound (network.observations.* / dataset.subject.*) nor a connectome matrix (network.weight / network.edges.<label>), so nothing would define them."
        )
    return {
        "measured": sorted(set(network_observation_names) & set(network_obs_measures)),
        "from_edges": from_edges,
    }


def reductions_and_axes(experiment, observation_names, network_observation_names, derived_observation_names) -> dict[str, Any]:
    """How each observation is reduced and which axes it has, resolved once for every part of the program that computes, folds or labels one.

    ``stream_plan`` is what a fold of the whole experiment computes. The base run folds its observations as it integrates and never holds its trajectory (``base_streams``, in blocks of ``base_block``) only where every observation it takes from the trajectory is folded and every derived one is computed from those: a single one that is not keeps the trajectory.
    """
    reductions = resolve_reductions(experiment)
    plan = streaming_post_eval_plan(experiment, reductions)
    axes = observation_axes(experiment, reductions)
    from_trajectory = {*observation_names} - {*network_observation_names, *derived_observation_names}
    streams = (
        bool(plan["names"]) and from_trajectory == {*plan["names"]} and {*derived_observation_names} <= {*plan["deliverables"]}
    )
    return {
        "reductions": reductions,
        "stream_plan": plan,
        "base_streams": streams,
        "base_block": plan["period_in_steps"] or streaming_block_size([]),
        "observation_axes": axes,
        "computed_dims": dict(axes.dims),
    }


def output_key(observation) -> str | None:
    """The name of the last output of *observation*'s last pipeline step, None where it names none and is read as ``.data`` or as the value itself."""
    pipeline = getattr(observation, "pipeline", None)
    output = pipeline[-1].output if pipeline else None
    return step_output_names(output, "")[-1] if output else None


def called_modules(*collections: dict) -> set[str]:
    """The modules the pipelines of the observations in *collections* call by dotted name, which the program has to import itself."""
    stages = [stage for held in collections for obs in held.values() for stage in getattr(obs, "pipeline", None) or []]
    return {str(stage.callable.module) for stage in stages if getattr(getattr(stage, "callable", None), "module", None)}
