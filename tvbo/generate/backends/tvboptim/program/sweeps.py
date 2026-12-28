"""The explorations of an experiment as a tvboptim program runs them."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from tvbo.generate.backends.tvboptim.analyses import analysis_settings, render_adiabatic_signal, settled_rollout_call
from tvbo.generate.backends.tvboptim.explorations import normalize_n_parallel, parse_observable_args, refuse_untimed_parts
from tvbo.generate.backends.tvboptim.graph import bypasses_grid
from tvbo.generate.backends.tvboptim.program.observed import called_modules, output_key
from tvbo.generate.backends.tvboptim.program.sweep_axes import builder_modules, sweep_axes
from tvbo.specify.elaboration.exploration import redraws
from tvbo.specify.elaboration.optimization import layout
from tvbo.specify.elaboration.shapes import terms_dims
from tvbo.specify.elaboration.trials import realised_per_trial
from tvbo.specify.elaboration.values import iter_parameter_values
from tvbo.specify.records import as_list, safe_name, slot_of


def sweeps(known: SimpleNamespace) -> dict[str, Any]:
    """The explorations of the experiment, each resolved to what its function in the program does, the axes of what their cells record, and the modules the program has to import to call an observation, a function or build an axis."""
    declared = list((known.experiment.explorations or {}).values())
    explorations = [_sweep(exploration, known) for exploration in declared]
    if known.timing:
        refuse_untimed_parts(explorations, forward_run=not known.has_algorithms)
    return {
        "sweeps": explorations,
        "has_explorations": bool(explorations),
        "has_nsga2": any(sweep["strategy"] == "nsga2" for sweep in explorations),
        "has_warmstart": any(sweep["sweep_seeding"] == "from_previous" for sweep in explorations),
        "observation_dims": {**known.computed_dims, **_tuned_dims(explorations, known)},
        "called_modules": builder_modules(declared)
        | called_modules(known.derived_observations_dict, known.trial_reduced_dict)
        | known.monitor_modules,
    }


def _sweep(exploration, known) -> dict[str, Any]:
    """What *exploration* runs: its ``axes`` (:func:`tvbo.generate.backends.tvboptim.program.sweep_axes.sweep_axes`), how its cells are laid over the device, what each records or is scored by, the algorithms that tune each cell first, the outputs that record what they tuned (``tuned``, each with its target and the coupling that holds it, None for the dynamics), and what its strategy adds."""
    sweep = {
        "name": safe_name(exploration.name),
        "label": exploration.label or "",
        "mode": exploration.mode or "product",
        "n_parallel": normalize_n_parallel(exploration),
        "n_trials": 1 if exploration.n_trials is None else int(exploration.n_trials),
        "average": str(exploration.average) if exploration.average else None,
        "parallel_mode": str(exploration.parallel_mode or "auto"),
        "parallel_batch_size": exploration.parallel_batch_size or None,
        "block_size": exploration.block_size or None,
        "record": [str(name) for name in exploration.record or []],
        "axes": sweep_axes(exploration, known),
        **_observable(exploration.observable, known.all_observations),
        "algorithms": (tunings := _wired(exploration, known)),
        "tuned": {
            f"algorithm_{tuning.name}_{target}": (target, owner) for tuning in tunings for target, owner in tuning.targets
        },
        "strategy": str(exploration.strategy or "grid"),
        "objectives": [str(name) for name in exploration.objectives or []],
        "sweep_seeding": str(exploration.sweep_seeding or "independent"),
        "sweep_direction": str(exploration.sweep_direction or "up"),
        "redrawn": redraws(exploration),
        "adiabatic": None,
        "branch_seed": known.from_experiment_branch,
        "warmstart_analysis": [],
    }
    if sweep["redrawn"]:
        drawn = any(len(known.node_state_overrides.get(name, ())) < known.n_nodes for name in known.sv_distribution_info)
        _refuse_undrawn_cells(known.experiment, exploration, drawn=drawn)
    if sweep["strategy"] == "nsga2":
        sweep |= _search(exploration, sweep, known)
    elif sweep["strategy"] == "adiabatic_scan":
        sweep |= _adiabatic_scan(exploration, sweep, known)
    if sweep["sweep_seeding"] == "from_previous" and not sweep["adiabatic"]:
        sweep |= _warm_started(sweep, known)
    if sweep["branch_seed"]:
        sweep |= _over_a_branch(sweep, known)
    return sweep


def _refuse_undrawn_cells(experiment, exploration, drawn: bool) -> None:
    """Refuse an *exploration* of *experiment* that declares ``sweep_seeding: redrawn`` where no cell would open from a draw of its own.

    That is a sweep without axes, whose trials draw their own already, one whose body never reaches the grid binding (`bypasses_grid`), an experiment whose `initial_state` starts every cell from a state reached before, and one no initial state of which is left to a draw, which *drawn* says.
    """
    method = str(slot_of(slot_of(experiment, "initial_state", None), "method", None) or "")
    if not slot_of(exploration, "space", None):
        reason = "it sweeps no axis, and the trials of an ensemble draw their own initial states already"
    elif bypasses_grid(experiment, exploration):
        reason = "its strategy or initial state runs a body that opens no cell from a draw"
    elif method in ("from_working_point", "from_experiment"):
        reason = f"`initial_state: {{method: {method}}}` starts every cell from the one state reached before the sweep"
    elif not drawn:
        reason = "no state variable declares a `distribution` its initial state is drawn from, or the nodes' own `state` replaces every draw"
    else:
        return
    raise ValueError(
        f"exploration {slot_of(exploration, 'name', None)!r}: `sweep_seeding: redrawn` draws the initial state of every cell anew, but {reason}."
    )


def _observable(observable, observations: dict) -> dict[str, Any]:
    """What a cell is scored by: a function called with arguments, or one observation, by its name and the output of it that is read; neither where the exploration names none."""
    scored = {
        "observable_type": "observation",
        "observable_func": "",
        "observable_args": [],
        "observable": "",
        "output_key": None,
    }
    if not observable:
        return scored
    function = observable.function
    name = getattr(function, "name", None) or str(function or "")
    if observable.arguments:
        return scored | {
            "observable_type": "function_call",
            "observable_func": name,
            "observable_args": parse_observable_args(observable.arguments),
        }
    return scored | {"observable": name, "output_key": output_key(observations.get(name))}


def _wired(exploration, known) -> list:
    """The algorithms that tune every cell of *exploration* before it is measured, as the base run resolves them.

    Raises:
        ValueError: The experiment declares no such algorithm.
    """
    tunings = {tuning.name: tuning for tuning in known.tunings}
    unknown = [name for name in exploration.algorithms or [] if safe_name(name) not in tunings]
    if unknown:
        raise ValueError(f"exploration '{exploration.name}' wires unknown algorithm '{unknown[0]}'")
    return [tunings[safe_name(name)] for name in exploration.algorithms or []]


def _tuned_dims(explorations, known) -> dict[str, tuple]:
    """The axes of each parameter an algorithm tunes in the cells of a sweep, by the name the sweep records it under: per node or per edge, as its parameter declares."""
    couplings = getattr(known.network, "coupling", None) or {}
    owners = {None: known.model} | {known.coupling_state_key(name): coupling for name, coupling in couplings.items()}
    dims = {
        name: terms_dims(layout((owners[owner].parameters or {}).get(target)))
        for sweep in explorations
        for name, (target, owner) in sweep["tuned"].items()
    }
    return {name: laid for name, laid in dims.items() if laid and name not in known.computed_dims}


def _search(exploration, sweep: dict, known) -> dict[str, Any]:
    """The decision variables of a multi-objective search (``strategy: nsga2``), each the state leaf it writes, its bounds and how its value is decoded, and the settings of the genetic algorithm.

    Raises:
        ValueError: The search names no objective, or an axis has no bounds.
    """
    if not sweep["objectives"]:
        raise ValueError(f"nsga2 exploration '{sweep['name']}' requires objectives")
    variables = []
    for axis in as_list(exploration.space):
        if axis.domain is None or axis.domain.lo is None or axis.domain.hi is None:
            raise ValueError(f"nsga2 axis '{axis.parameter}' requires domain lo/hi")
        variables.append(
            {
                "path": known.parameter_keypath(axis.parameter),
                "label": str(axis.parameter),
                "lo": float(axis.domain.lo),
                "hi": float(axis.domain.hi),
                "transform": str(axis.transform or "none"),
            }
        )
    settings = {
        "population_size": 8,
        "num_generations": 40,
        "seed": 42,
        "reference_point": [1.0e6] * len(sweep["objectives"]),
    }
    for name, value in iter_parameter_values(exploration.parameters):
        if name == "reference_point":
            settings[name] = [float(each) for each in value]
        else:
            settings[name] = int(value) if name in settings else float(value)
    return {"nsga2_axes": variables, "ga": settings}


def _adiabatic_scan(exploration, sweep: dict, known) -> dict[str, Any]:
    """The envelope a scan along one axis records of its ``signal``, an expression over the recorded variables: a warm-started sweep up, and back down unless ``bothways`` is 0.

    Raises:
        ValueError: The scan has no axis, or names no signal.
    """
    if not sweep["axes"]:
        raise ValueError(f"adiabatic_scan exploration '{sweep['name']}' requires one space axis")
    settings = dict(iter_parameter_values(exploration.parameters))
    if not settings.get("signal"):
        raise ValueError(f"adiabatic_scan '{sweep['name']}' requires a 'signal' parameter (e.g. signal: {{value: 'y1 - y2'}})")
    return {
        "adiabatic": {
            "axis": sweep["axes"][0],
            "signal_code": render_adiabatic_signal(str(settings["signal"]), known.recorded_variable_names),
            "segment_time": float(settings.get("segment_time", 2000.0)),
            "skip": float(settings.get("transient_time", 1000.0)),
        },
        "sweep_seeding": "from_previous",
        "sweep_direction": "bidirectional" if int(float(settings.get("bothways", 1))) else "up",
    }


def _warm_started(sweep: dict, known) -> dict[str, Any]:
    """What a sweep that opens each value from the settled state of the one before records of each settled rollout: the reductions of one state variable, and the analyses that start again from the state it settled in.

    Raises:
        ValueError: It sweeps other than one axis, records nothing, or records what is neither.
    """
    where = f"warm-start '{sweep['name']}'"
    if len(sweep["axes"]) != 1:
        raise ValueError(f"{where} requires exactly one swept axis")
    if not sweep["record"]:
        raise ValueError(f"{where} (sweep_seeding=from_previous) requires record: [...]")
    integration = known.integration
    analysed = [name for name in sweep["record"] if name in known.analysis_observations_dict]
    reduced = [_reduction(name, where, known) for name in sweep["record"] if name not in analysed]
    return {
        "warmstart_records": reduced,
        **_restarted(analysed, where, known, reduced),
        "warmstart_segment": float(integration.duration),
        "warmstart_skip": float(integration.transient_time or 0.0),
    }


def _reduction(name: str, where: str, known) -> dict[str, Any]:
    """The observation *name* as one call on the rollout of the state variable it reads."""
    observation = known.all_observations.get(name)
    if observation is None:
        raise ValueError(f"{where} records unknown observation '{name}'")
    sources, pipeline = [str(source) for source in observation.source or []], observation.pipeline or []
    call = pipeline[0].callable if pipeline else None
    if len(sources) != 1 or len(pipeline) != 1 or not getattr(call, "module", None):
        raise ValueError(
            f"warm-start record '{name}' must be a single-source, single-callable trajectory reduction with a module, or an analysis observation "
            "(analysis rides the scan as a post-scan pass; multi-source pipeline observations are not supported on the scan)"
        )
    called = settled_rollout_call(
        f"{where} records '{name}'",
        f"{call.module}.{call.name}",
        pipeline[0].arguments,
        sources[0],
        known.var_names,
        known.all_observations,
    )
    return {"name": name, "call": called}


def _over_a_branch(sweep: dict, known) -> dict[str, Any]:
    """The analyses a sweep over another experiment's recorded branch restarts at each of its points, a cell of its own that array tasks can share out.

    Raises:
        ValueError: Its axis states points of its own, or it records nothing or what is no analysis.
    """
    where = f"branch exploration '{sweep['name']}'"
    if len(sweep["axes"]) != 1 or not sweep["axes"][0]["is_branch"]:
        raise ValueError(
            f"{where} requires exactly one axis whose values are supplied by the from_experiment branch (declare `space: [{{parameter: <the source's swept parameter>}}]` with no domain)"
        )
    if not sweep["record"]:
        raise ValueError(f"{where} requires record: [...] (the analysis to restart)")
    for name in sweep["record"]:
        if name not in known.analysis_observations_dict:
            raise ValueError(
                f"{where} records '{name}'; only analysis observations (e.g. lyapunov) can be restarted per branch point. "
                "Trajectory-reduction observations belong on the source scan that produced the branch."
            )
    return _restarted(sweep["record"], where, known)


def _restarted(names, where: str, known, reduced=()) -> dict[str, Any]:
    """The analyses *names* that start again at each swept value (``warmstart_analysis``), and the emitted value of all the sweep records by name, the exponent and the vector of each analysis after the *reduced* rollouts (``restart_records``)."""
    analyses = [_restarted_analysis(name, where, known) for name in names]
    records = {each["name"]: f"jnp.asarray(_ws_res.stats[{each['name']!r}])" for each in reduced}
    for analysis in analyses:
        name = analysis["name"]
        records |= {name: f"{name}_lam", f"{name}_xi": f"{name}_xi"}
    return {"warmstart_analysis": analyses, "restart_records": records}


def _restarted_analysis(name: str, where: str, known) -> dict[str, Any]:
    """The settings of the Lyapunov analysis *name*, the one type that starts from a settled state."""
    analysis = known.analysis_observations_dict[name].analysis
    kind = str(analysis.type or "")
    if kind != "lyapunov":
        raise ValueError(
            f"{where} records analysis observation '{name}' of type '{kind}'; only 'lyapunov' is restartable per branch point (it is seeded from each point's settled state)."
        )
    return {"name": name, "type": kind, **analysis_settings(analysis, name)}


def trial_networks(sweeps, network, use_sparse) -> dict[str, Any]:
    """Whether each trial of an ensemble integrates a realisation of the network of its own (``trial_network``), with its own weights and, where they vary, tract lengths.

    Raises:
        ValueError: The graph is sparse, whose edges are stored once, or such an ensemble also tunes its cells or sweeps the weights or lengths each trial replaces.
    """
    ensembles = [sweep for sweep in sweeps if sweep["n_trials"] > 1] if realised_per_trial(network) else []
    if ensembles and use_sparse:
        raise ValueError(
            "network.realisation: trial runs every trial on a dense graph: each trial's weights replace the graph's on one set of edges, which a sparse graph stores once. "
            "Drop `graph_representation: sparse`."
        )
    for sweep in ensembles:
        if sweep["algorithms"]:
            raise ValueError(
                f"exploration {sweep['name']!r} wires an algorithm into an ensemble whose network is built anew for each trial (`realisation: trial`), and the algorithm tunes each cell once on one network. "
                "Run the ensemble without the algorithm, or build the network once per run."
            )
        replaced = [axis["label"] for axis in sweep["axes"] if axis["path"] in ("graph.weights", "graph.lengths")]
        if replaced:
            raise ValueError(
                f"exploration {sweep['name']!r} sweeps {replaced} on a network built anew for each trial (`realisation: trial`), whose trials each replace the weights and tract lengths with their own. "
                "Sweep the generator's or the transform's parameters in experiments of their own, or build the network once per run."
            )
    return {"trial_network": bool(ensembles)}
