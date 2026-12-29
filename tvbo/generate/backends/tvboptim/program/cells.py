"""What one cell of an exploration computes and returns, and how the trials of an ensemble differ."""

from __future__ import annotations

from typing import Any

from tvbo.generate.backends.tvboptim.analyses import linear_responses, refuse_unread_by_linear_response
from tvbo.generate.backends.tvboptim.literals import max_of, observed_code, times
from tvbo.generate.backends.tvboptim.program.parameters import noise_draw
from tvbo.generate.backends.tvboptim.starts import refuse_trial_starts_under_algorithms
from tvbo.generate.backends.tvboptim.stream_periods import streaming_block_size
from tvbo.specify.elaboration.observation_axes import TRAJECTORY_DIMS, observable_dims
from tvbo.specify.elaboration.pipeline import observation_closure, pipeline_stage_is_host
from tvbo.specify.records import as_list, value_of


def cells(known) -> dict[str, Any]:
    """The explorations with how a cell binds its axes (:func:`_axes_by_binding`), what their cells compute (:func:`_computed`), how their trials differ (:func:`_trials`), how far a swept delay can reach (:func:`_reach`), and what their results are named by; and whether a cell or a trial of one draws its own parameter starts (``redraws_starts``)."""
    explorations = []
    for sweep in known.sweeps:
        # A search, a scan and a restarted branch return containers of their own.
        gridded = sweep["strategy"] == "grid" and sweep["sweep_seeding"] != "from_previous" and not sweep["branch_seed"]
        for add in (_axes_by_binding, _computed, _seeded, _trials, _reach, *([_returned] if gridded else [])):
            sweep = sweep | add(sweep, known)
        explorations.append(sweep | {"gridded": gridded, "summary": _summary(sweep)})
    return {
        "explorations": explorations,
        "redraws_starts": any(sweep["seeds_starts"] or sweep["trial_starts"] for sweep in explorations),
    }


def _summary(sweep: dict) -> str:
    """The axes of the sweep with their numbers of points, ``?`` where only a run knows it, or its trials where it has no axis."""
    axes = " x ".join(f"{axis['name']}[{axis['n'] or '?'}]" for axis in sweep["axes"])
    return axes or f"{sweep['n_trials']} trials"


def _axes_by_binding(sweep: dict, known) -> dict[str, Any]:
    """The axes a cell writes itself before it runs, one node of an array each (``node_axes``) or an initial value (``start_axes``), and the factor that puts each swept edge leaf on the integration's clock (``on_clock``)."""
    return {
        "node_axes": [axis for axis in sweep["axes"] if axis["element_idx"] is not None],
        "start_axes": [axis for axis in sweep["axes"] if axis["scope"] == "initial_conditions"],
        "on_clock": {
            axis["path"].removeprefix("graph."): axis["clock_factor"]
            for axis in sorted(sweep["axes"], key=lambda axis: axis["path"])
            if axis["clock_factor"]
        },
    }


def _computed(sweep: dict, known) -> dict[str, Any]:
    """What a cell hands back: the observations it records or bundles (``returns_bunch``), a score, or its trajectory (``returns_trajectory``), and which of them it folds as it integrates.

    A cell folds every observation it records (``streams``), bundles (``bundle_streams``) or scores (``call_streams``) or none, since one that is not folded needs the whole trajectory. A parameter swept per node, a swept seed, noise injected per trial and an algorithm run in the cell keep the trajectory, but for a bundle a swept seed and an algorithm do not. A folded observation is one array, so a score that reads another of its outputs keeps the trajectory too, as does one that reads an analysis.

    ``cell`` are the names a cell's run is bound to, ``observed`` the call that computes what the cell reads and ``analysed`` the one that evaluates the analyses at it. An analysis is taken on the network at the state the measured window opened from, which a cell that settles hands on (``hands_opening``).

    Raises:
        ValueError: An observation the cell reads is computed from a linear response that does not follow an axis of the sweep.
    """
    called = sweep["observable_type"] == "function_call"
    named = bool(sweep["observable"])
    bundles = not called and not named and bool(known.observation_names or known.derived_observation_names)
    if called:
        reads = [argument["obs"] for argument in sweep["observable_args"] if argument.get("obs")]
    else:
        reads = [sweep["observable"]] if named else [*known.observations, *known.derived_observations_dict] if bundles else []
    reads = sweep["record"] or reads
    refuse_unread_by_linear_response(
        f"exploration {sweep['name']!r}",
        {axis["label"]: axis["path"] for axis in sweep["axes"]},
        linear_responses(known.all_observations, known.derived_observation_names & {*reads}),
    )
    reads_analysis = bool(known.analyses_behind(reads))
    recorded = [name for name in sweep["record"] if name not in known.analysis_observations_dict]
    plain = not (known.stochastic_param_info or sweep["node_axes"])
    can_fold = plain and not sweep["algorithms"] and all(axis["scope"] != "execution" for axis in sweep["axes"])
    streams = (
        not called and not named and can_fold and bool(recorded) and all(known.reductions.get(n) is not None for n in recorded)
    )
    folded = known.stream_plan["names"]
    whole = all(a.get("obs") not in folded or a.get("key") in (None, "data") for a in sweep["observable_args"])
    closure = [] if streams else sorted(observation_closure(known.all_observations, recorded))
    stages = [stage for name in closure for stage in getattr(known.all_observations.get(name), "pipeline", None) or []]
    record_on_host = any(map(pipeline_stage_is_host, stages))
    hands_opening = known.has_transient and not streams and reads_analysis
    computed = {
        "returns_bunch": bundles or bool(sweep["record"]),
        "returns_trajectory": not (called or named or bundles or sweep["record"]),
        "streams": streams,
        "stream_names": recorded,
        "stream_block": streaming_block_size([known.reductions.get(name) for name in recorded], declared=sweep["block_size"]),
        "bundles": bundles,
        "bundle_streams": bundles and known.base_streams and plain and not known.analysis_observations_dict,
        "call_streams": called and known.base_streams and can_fold and whole and not reads_analysis,
        "record_closure": closure,
        "record_on_host": record_on_host,
        "on_host": known.has_host_pipeline_obs or record_on_host,
        "hands_opening": hands_opening,
        "cell": "result, settle, _opened" if hands_opening else "result, settle",
        "analysed": f"compute_analysis_observations({'_opened, _network, settle=settle' if hands_opening else 's, _network'})",
        "observed": f"compute_all_observations(result, {'_opened' if hands_opening else 's'}, settle=settle{known.asks_for(reads)}{', network=_network' if reads_analysis else ''})",
    }
    return computed | (_score(sweep, known) if called else {})


def _score(sweep: dict, known) -> dict[str, Any]:
    """The call that scores a cell over its trajectory (``score``) and over its folded observations (``folded_score``), the simulated observations it reads (``scored``), the derived ones it needs with those they read (``score_closure``), and what a folding cell folds for it (``score_folds``), the base run's set where it reads none of them."""
    names = {argument["obs"] for argument in sweep["observable_args"] if argument.get("obs")}
    derived = names & {*known.derived_observation_names}
    simulated = (names & {*known.observation_names}) - {*known.network_observation_names} - derived
    folded = known.stream_plan["names"]

    def argument(given: dict, streamed: bool) -> str:
        if "literal" in given:
            return repr(given["literal"])
        name, key = given["obs"], given["key"]
        if name in derived or name in simulated:
            value = f"_all_obs.{name}" if streamed or name in derived else f"_{name}"
            return observed_code(value, key)
        if name in known.network_observation_names:
            return f"kwargs.get('{name}', {name})"
        return f"kwargs['{name or given['name']}']"

    def call(streamed: bool) -> str:
        return f"{sweep['observable_func']}({', '.join(argument(given, streamed) for given in sweep['observable_args'])})"

    return {
        "score": call(False),
        "folded_score": call(True),
        "scored": sorted(simulated),
        "score_needs_derived": bool(derived),
        "score_closure": sorted(observation_closure(known.all_observations, derived) & {*known.derived_observation_names}),
        "score_folds": [n for n in folded if n in observation_closure(known.all_observations, names)] or folded,
    }


def _seeded(sweep: dict, known) -> dict[str, Any]:
    """What a cell draws of its own: under the seed it sweeps (``seeds``, the swept seeds, None without a seed axis) its parameters (``seeds_starts``), and under that seed, by its number in a sweep that redraws, or by both its initial state (``draws_opening``), with the emitted arguments that key the draw of the cell, its first trial's (``cell_draw``), and of its trial ``i`` (``trial_draw``)."""
    seeds = next((axis["values"] for axis in sweep["axes"] if axis["scope"] == "execution"), None)
    seeds_opening = known.seeded_initial_states and seeds is not None
    seed = "s.dynamics._noise_seed" if seeds_opening else "kwargs.get('random_seed')"
    first = "s.dynamics._cell" + (f" * {sweep['n_trials']}" if sweep["n_trials"] > 1 else "")
    return {
        "seeds": seeds,
        "draws_opening": seeds_opening or sweep["redrawn"],
        "cell_draw": f"{seed}, {first}" if sweep["redrawn"] else seed,
        "trial_draw": f"{first} + i, {seed}" if sweep["redrawn"] else f"i, {seed}",
        "seeds_starts": known.seeded_parameter_starts and seeds is not None,
    }


def _trials(sweep: dict, known) -> dict[str, Any]:
    """What makes the trials of an ensemble differ: the parameters each draws (``trial_starts``), a network of its own (``trial_network``), and, where the trials are mapped (``trials_mapped``), one array per random input with the name a trial reads it by (``trial_inputs``). ``draws`` are the noises injected per trial, by parameter, each as its emitted draw from the trial's key ``k``, and ``n_ensemble`` the length of the trial axis a cell's value carries, 1 where the trials are averaged or the same.

    Raises:
        ValueError: The trials are mapped and an event draws its nodes per trial, which only a host loop can advance, or an algorithm tunes cells whose trials draw their own parameters.
    """
    several = sweep["n_trials"] > 1
    starts = known.trial_parameter_starts and several
    network = known.trial_network and several
    mapped = several and bool(known.stochastic_param_info or known.sv_distribution_info)
    if starts and sweep["algorithms"]:
        refuse_trial_starts_under_algorithms(sweep["name"], known.parameter_start_groups)
    if mapped and known.subset_mask_events:
        raise ValueError(
            f"exploration {sweep['name']!r} draws its trials from a stochastic parameter / initial-condition distribution, which cannot also advance the per-trial mask of "
            f"subset events {[str(event.name) for event in known.subset_mask_events]!r}. Declare the ensemble as a trial-only exploration (n_trials over solver noise) instead."
        )
    looped = (
        several
        and not mapped
        and bool(known.has_noise or known.subset_mask_events or known.trial_bank_events or starts or network)
    )
    inputs = [("_ti", "jnp.arange(_n_trials)")] if starts or network else []
    inputs += [(f"_tn_{name}", f"_trial_noises_{name}") for name in known.stochastic_param_info]
    inputs += [("ic", "_trial_ics")] if known.sv_distribution_info else []
    return {
        "trial_starts": starts,
        "trial_network": network,
        "trials_mapped": mapped,
        "trials_looped": looped,
        "trial_inputs": inputs,
        "draws": _noise_draws(known.stochastic_param_info, known.n_nodes) if mapped else {},
        "n_ensemble": sweep["n_trials"] if (mapped or looped) and sweep["average"] != "trials" else 1,
    }


def _noise_draws(stochastic: dict, n_nodes: int) -> dict[str, str]:
    """The emitted draw of one trial of each parameter of *stochastic*, drawn over time, as a single run draws it; several parameters take a key each from the trial's."""
    several = len(stochastic) > 1
    keys = [
        f"jax.random.split(k, {len(stochastic) + 1})[{index}]" if several else "k" for index in range(1, len(stochastic) + 1)
    ]
    return {
        name: noise_draw(name, info, key, "_n_steps_stoch", str(n_nodes))
        for (name, info), key in zip(stochastic.items(), keys, strict=True)
    }


def _reach(sweep: dict, known) -> dict[str, Any]:
    """The emitted bounds that size the delay buffer, which is static, for every cell of a sweep that can lengthen a delay: ``longest_tract`` over ``slowest_speed``, or ``longest_delay``; None where the sweep moves none of them."""
    by_leaf = {
        leaf: [axis for axis in sweep["axes"] if axis["path"] == f"graph.{leaf}"] for leaf in ("speed", "lengths", "delays")
    }

    def longest(leaf: str) -> str:
        on_leaf = times(known.leaf_clock_factor[leaf])
        reached = [
            f"float(jnp.max(_axisvals_{axis['name']}))" if axis["builder_expr"] else repr(max(axis["values"] or [axis["hi"]]))
            for axis in by_leaf[leaf]
        ]
        return max_of([f"float(jnp.max(_{leaf}))", *(f"{each}{on_leaf}" for each in reached)])

    slowest = [min(axis["values"] or [axis["lo"]]) for axis in by_leaf["speed"]]
    moves_tract = bool(by_leaf["speed"] or by_leaf["lengths"])
    return {
        "longest_tract": longest("lengths") if moves_tract else None,
        "slowest_speed": f"min(_v_build, {min(slowest)})" if slowest else "_v_build",
        "longest_delay": longest("delays") if by_leaf["delays"] else None,
        "built_before": [axis for leaf in ("lengths", "delays") for axis in by_leaf[leaf] if axis["builder_expr"]],
    }


def _returned(sweep: dict, known) -> dict[str, Any]:
    """How the result of the exploration is named: what a cell's value is (``result_label``), its axes (``cell_dims``), the emitted length of the trial axis of the output ``_obs_key`` (``output_trials``), which a value an algorithm tuned has none of since the trials of a cell share it, and the reductions over its trials (``over_trials``, each a name, the observation it reads and the emitted call)."""
    trajectory = ", ".join(known.model_output_names) if known.has_model_output else sweep["observable_func"]
    tuned, trials = [*sweep["tuned"]], sweep["n_ensemble"]
    return {
        "output_trials": f"1 if _obs_key in {tuned} else {trials}" if tuned and trials > 1 else trials,
        "result_label": sweep["observable"] or trajectory,
        "cell_dims": TRAJECTORY_DIMS
        if sweep["returns_trajectory"]
        else observable_dims(sweep, known.experiment, known.observation_dims),
        "over_trials": _over_trials(sweep, known.trial_reduced_dict),
    }


def _over_trials(sweep: dict, reductions: dict) -> list[tuple[str, str, str]]:
    """The observations of *reductions* (``reduce: trials``), each with the observation it reads and its call on the host, on the values of that observation stacked over the trials.

    Raises:
        ValueError: The exploration sweeps a grid, has no trials or returns no observations to stack, or the call is not named by module and name.
    """
    if not reductions:
        return []
    names = sorted(reductions)
    if not sweep["returns_bunch"]:
        raise ValueError(
            f"observations {names!r} declare reduce: trials, but exploration {sweep['name']!r} returns a raw trajectory rather than a bundle of observations, so there is no per-trial source to stack. "
            "Give the exploration an observation bundle (declare `record:` or observations without an `observable`)."
        )
    if sweep["axes"]:
        raise ValueError(
            "reduce: trials is not supported together with a parameter grid yet; declare the ensemble as a trial-only exploration (n_trials without axes)."
        )
    if sweep["n_trials"] < 2:
        raise ValueError(
            f"observations {names!r} declare reduce: trials, but exploration {sweep['name']!r} has no trial ensemble to reduce over (n_trials={sweep['n_trials']})."
        )
    calls = []
    for name, observation in reductions.items():
        source = as_list(observation.source)[0]
        source = str(getattr(source, "name", None) or source)
        stage = observation.pipeline[0]
        call = stage.callable
        if not call or not call.module or not (call.name or call.qualname):
            raise ValueError(
                f"observation {name!r} (reduce: trials) needs its single pipeline stage to name a `callable` with both `module` and `name`; the stage runs host-side by dotted name."
            )
        given = {str(key): value_of(argument) for key, argument in (stage.arguments or {}).items()}
        reads = next((key for key, value in given.items() if str(value) == source), None)
        settings = [f"{key}={value!r}" for key, value in given.items() if value is not None and str(value) != source]
        stacked = f"{reads}=_tr_src_arr" if reads else "_tr_src_arr"
        calls.append((name, source, f"{call.module}.{call.name or call.qualname}({', '.join([stacked, *settings])})"))
    return calls
