"""The fits, inferences and algorithms of an experiment as a tvboptim program runs them."""

from __future__ import annotations

import importlib.util
import math
from typing import Any

from tvbo.generate.backends.tvboptim.adapter import solver_source
from tvbo.generate.backends.tvboptim.analyses import (
    linear_responses,
    refuse_unread_by_linear_response,
    resolve_optimizer_mode,
    resolve_solver_kwargs,
)
from tvbo.generate.backends.tvboptim.literals import free_parameter_ref, max_of, times
from tvbo.generate.backends.tvboptim.starts import refuse_initial_value_on_parameter_start, resolve_optimization_starts
from tvbo.specify.elaboration.events import post_step_resets
from tvbo.specify.elaboration.optimization import fitted_parameters, optax_optimizer, seed_name
from tvbo.specify.elaboration.optimization import optimization_stages as declared_stages
from tvbo.specify.elaboration.shapes import shape_code
from tvbo.specify.records import safe_name


def declared_fits(experiment) -> dict[str, Any]:
    """The fits, inferences and algorithms *experiment* declares, and the cohort a run holds on the device, where each subject's target is a row of one batch: its subjects, none where they cannot be listed here, and the batch size, None to size it by the memory."""
    on_device = bool(getattr(experiment, "dataset_on_device", lambda: False)())
    try:
        subjects = list(experiment.dataset_subject_ids()) if on_device else []
    except Exception:
        subjects = []
    fits, inferences, algorithms = (
        list((getattr(experiment, slot, None) or {}).values()) for slot in ("optimizations", "inferences", "algorithms")
    )
    return {
        "optim_list": fits,
        "has_optimization": bool(fits),
        "inference_list": inferences,
        "has_inference": bool(inferences),
        "algorithms_list": algorithms,
        "has_algorithms": bool(algorithms),
        "cohort_on_device": on_device,
        "dataset_target_names": set(getattr(experiment, "dataset_observation_targets", None) or {}),
        "cohort_subject_ids": subjects,
        "cohort_batch_size": experiment.dataset_batch_size() if on_device else None,
    }


def operating_point(experiment) -> dict[str, Any]:
    """The constraint that defines the operating point, from the first algorithm that holds a variable at a target by updating a parameter; the linear-response observations solve it directly, where the tuning loop approaches it with noise."""
    for algorithm in (experiment.algorithms or {}).values():
        held = algorithm.objective
        if held is None or held.target_variable is None or held.target_value is None or not algorithm.update_rules:
            continue
        tuned = algorithm.update_rules[0].target_parameter
        return {
            "operating_point": {
                "constraint_variable": str(held.target_variable),
                "target": float(held.target_value),
                "free_parameter": str(getattr(tuned, "name", tuned)),
            }
        }
    return {"operating_point": None}


def fit_stages(
    experiment, optim_list, all_couplings, parameter_start_groups, parameter_keypath, parameter_dims
) -> dict[str, Any]:
    """The stages of the fits in the order they run, each with its free parameters and their axes, and what it hands `optax_optimizer` beside its name and learning rate.

    Raises:
        ValueError: optax cannot build a stage's optimizer, or a stage gives an initial value to a parameter that states where it starts.
    """
    stages = []
    for stage in (stage for fit in optim_list for stage in declared_stages(fit)):
        free = fitted_parameters(stage, experiment, all_couplings)
        clip = None if stage.gradient_clip is None else float(stage.gradient_clip)
        # `has_aux` is no argument of an optimizer: the emitted loss says itself whether it returns more than its value.
        hyperparameters = {
            str(given.name): float(given.value)
            for given in stage.hyperparameters or []
            if given.name and given.name != "has_aux" and given.value is not None
        }
        warmup_from = getattr(stage, "warmup_from", None)
        resolved = {
            "name": str(stage.name) if stage.name else f"stage_{len(stages)}",
            "label": str(stage.label or ""),
            "algorithm": str(stage.algorithm or "adam"),
            "learning_rate": float(stage.learning_rate or 0.01),
            "max_iterations": int(stage.max_iterations or 100),
            "warmup_from": str(warmup_from) if warmup_from else None,
            "free_parameters": free,
            "marks": [_mark(parameter, parameter_keypath) for parameter in free],
            "parameter_dims": parameter_dims(free),
            "hyperparameters": hyperparameters,
            "optimizer_kwargs": hyperparameters | ({} if clip is None else {"gradient_clip": clip}),
            "gradient_clip": clip,
            "wall_time_budget": None if stage.wall_time_budget is None else float(stage.wall_time_budget),
            "save_every": None if stage.save_every is None else int(stage.save_every),
        }
        # Where optax is not installed, the call in the generated script is the check.
        if importlib.util.find_spec("optax") is not None:
            try:
                optax_optimizer(resolved["algorithm"], resolved["learning_rate"], **resolved["optimizer_kwargs"])
            except ValueError as error:
                raise ValueError(f"optimization stage {resolved['name']!r}: {error}") from None
        stages.append(resolved)
    refuse_initial_value_on_parameter_start(stages, parameter_start_groups, parameter_keypath)
    return {
        "coupling_keys": set(all_couplings),
        "optimization_stages": stages,
        "any_gradient_clip": any(stage["gradient_clip"] is not None for stage in stages),
    }


def _mark(parameter, parameter_keypath) -> dict[str, Any]:
    """A free parameter as the fit marks it: the state path it lies at, the value it starts from (its own ``initial_value``, else that of the state it is handed), its bounds, None where it has none, and the shape a value per node takes."""
    path = parameter_keypath(free_parameter_ref(parameter))
    low, high = parameter.get("lower_bound"), parameter.get("upper_bound")
    start = parameter.get("initial_value")
    shape = parameter.get("shape")
    return {
        "name": parameter["name"],
        "path": path,
        "start": f"init_state.{path}" if start is None else f"jnp.asarray({start})",
        "bounds": None if low is None and high is None else (_bound(low, "-jnp.inf"), _bound(high, "jnp.inf")),
        "shape": None if not parameter["heterogeneous"] else shape_code(shape) if shape else "(n_nodes,)",
    }


def _bound(value, unbounded: str) -> str:
    """The emitted bound *value*, *unbounded* where there is none; an infinite one by name, which the program can read."""
    if value is None:
        return unbounded
    return repr(float(value)) if math.isfinite(value) else "jnp.inf" if value > 0 else "-jnp.inf"


def fitted_delays(optimization_stages, inference_priors, parameter_keypath, built_speed, delay_clock_factor) -> dict[str, Any]:
    """The argument that sizes the history buffer where a fit or an inference moves the delays, empty where none does. The buffer is static, so it holds the longest delay they can reach: the longest tract over the slowest speed, or the longest delay, that the domains of the fitted parameters and the priors allow.

    Raises:
        ValueError: A speed that is moved has no positive lower bound, or a length or delay no finite upper one.
    """
    moved = [
        (free_parameter_ref(parameter), parameter.get("lower_bound"), parameter.get("upper_bound"))
        for stage in optimization_stages
        for parameter in stage["free_parameters"]
    ]
    moved += [(prior["name"], prior["lo"], prior["hi"]) for priors in inference_priors.values() for prior in priors]
    fitted = {leaf: [] for leaf in ("speed", "lengths", "delays")}
    for reference, lowest, highest in moved:
        scope, _, leaf = parameter_keypath(reference).partition(".")
        if scope == "graph" and leaf in fitted:
            fitted[leaf].append((reference, lowest, highest))
    if any(not (lowest or 0) > 0 for _, lowest, _ in fitted["speed"]):
        raise ValueError(
            "a fitted or inferred 'network.conduction_speed' needs a domain with a positive `lo`: the history buffer is static and holds the longest delay, "
            "the longest tract over the slowest speed that can be reached, and without a positive lower bound there is none to size it from."
        )
    for reference, _, highest in fitted["lengths"] + fitted["delays"]:
        if highest in (None, float("inf")):
            raise ValueError(
                f"a fitted or inferred {reference!r} needs a domain with a finite `hi`: the history buffer is static and holds the longest delay "
                "that can be reached, and without an upper bound there is none to size it from."
            )
    slowest = min([built_speed, *(lowest for _, lowest, _ in fitted["speed"])])

    def longest(built: str, leaf: str) -> str:
        return max_of([built, *(repr(highest) for _, _, highest in fitted[leaf])])

    lengths = f"{longest('float(jnp.max(distances))', 'lengths')}{times(delay_clock_factor)} / {slowest!r}"
    delays = longest("float(jnp.nanmax(delays))", "delays")
    return {
        "fitted_max_delay_arg": f"max_delay={lengths} * (1.0 + 1e-4), " if fitted["speed"] or fitted["lengths"] else "",
        "fitted_delay_max_arg": f"max_delay={delays} * (1.0 + 1e-4), " if fitted["delays"] else "",
    }


def moves_the_linear_response_follows(
    optimization_stages, tunings, parameter_keypath, all_observations, derived_observation_names
) -> dict[str, Any]:
    """Adds no name: it only checks that every parameter a fit or an algorithm moves is one the linear response behind a derived observation follows, since what they end on is where that observation is reported.

    Raises:
        ValueError: One is not, such as a parameter of the coupling function.
    """
    analyses = linear_responses(all_observations, derived_observation_names)
    for stage in optimization_stages:
        references = map(free_parameter_ref, stage["free_parameters"])
        moved = {reference: parameter_keypath(reference) for reference in references}
        refuse_unread_by_linear_response(f"optimization {stage['name']!r}", moved, analyses)
    for tuning in tunings:
        moved = {rule.target: rule.held.removeprefix("state.") for rule in tuning.rules}
        refuse_unread_by_linear_response(f"algorithm {tuning.name!r}", moved, analyses)
    return {}


def fit_settings(experiment, integration, model, optim_list, optimization_stages, solver_block) -> dict[str, Any]:
    """The optimizer of the first stage, the integration of the fit's own solves (``opt_integration``, None where it runs the experiment's), the mode it is differentiated in, and the algorithm it starts from. A fit that names none starts from the network as built."""
    first = optimization_stages[0] if optimization_stages else {}
    own = experiment.fit_integration(optim_list[0]) if optim_list else None
    settings = dict.fromkeys(("opt_dt", "opt_t1", "opt_solver_import", "opt_solver_class", "opt_solver"))
    if own is not None:
        solver_import, solver = solver_source(own.method, own)
        step = float(own.step_size)
        settings = {
            "opt_dt": step,
            "opt_t1": float(own.duration),
            "opt_solver_import": solver_import,
            "opt_solver_class": solver,
            "opt_solver": f"get_solver(block_size={solver_block}, solver_kwargs=dict({resolve_solver_kwargs(own, step)}), solver_class={solver})",
        }
    return {
        **settings,
        "opt_integration": own,
        "opt_mode": resolve_optimizer_mode(own or integration),
        "optimizer_name": first.get("algorithm", "adam"),
        "optimizer_hyperparams": first.get("hyperparameters", {}),
        "learning_rate": first.get("learning_rate", 0.01),
        "max_steps": first.get("max_iterations", 100),
        "model_resets": post_step_resets(model, "tvboptim"),
        "opt_depends_on": getattr(optim_list[0], "depends_on", None) if optim_list else None,
    }


def fits_from_a_front(
    experiment,
    optim_list,
    explorations,
    optimization_stages,
    all_couplings,
    parameter_keypath,
    parameter_dims,
    opt_integration,
    opt_mode,
    n_nodes,
) -> dict[str, Any]:
    """The fit that refines every point of a search's front in parallel, which replaces the fit of one state (``refine_info``, None where no fit names a search).

    Raises:
        NotImplementedError: That fit states an integration of its own, where the points it starts from ran at the experiment's.
    """
    searches = {search["name"]: search for search in explorations if search["strategy"] == "nsga2"}
    refined = [
        (fit, searches[safe_name(seed_name(fit))])
        for fit in optim_list
        if seed_name(fit) and safe_name(seed_name(fit)) in searches
    ]
    if refined and opt_integration is not None:
        raise NotImplementedError(
            f"optimization {optim_list[0].name!r} refines the points of an exploration, which runs at the experiment's integration, and states an integration of its own. Leave it out."
        )
    if not refined:
        return {"has_refine": False, "refine_info": None}
    fit, search = refined[0]
    stage = optimization_stages[0] if optimization_stages else {}
    seeds = [{"path": axis["path"], "transform": axis["transform"], "col": at} for at, axis in enumerate(search["nsga2_axes"])]
    seeded = {seed["path"] for seed in seeds}
    free = [_refined_parameter(entry, parameter_keypath, seeded, n_nodes) for entry in fit.free_parameters or []]
    observed = [str(name) for name in (getattr(getattr(fit, "loss", None), "arguments", None) or {})]
    return {
        "has_refine": True,
        "refine_info": {
            "name": safe_name(fit.name),
            "exploration": search["name"],
            "objectives": list(search["objectives"]),
            "seed_axes": seeds,
            "free_params": free,
            "parameter_dims": parameter_dims(fitted_parameters(fit, experiment, all_couplings)),
            "optimizer": stage.get("algorithm", "adam"),
            "optimizer_kwargs": stage.get("optimizer_kwargs", {}),
            "learning_rate": stage.get("learning_rate", 0.001),
            "max_steps": stage.get("max_iterations", 200),
            "opt_mode": opt_mode,
            **_refined_outcome(observed, search["objectives"], free),
        },
    }


def axis_value(values: str, transform: str, column: int) -> str:
    """The emitted values a search's decision variable takes in *column* of the array *values*, decoded from their logarithm where the axis searches in it."""
    taken = f"{values}[:, {column}]"
    return f"10.0 ** {taken}" if transform == "log10" else taken


def _refined_outcome(observed: list[str], objectives: list[str], free: list[dict]) -> dict[str, Any]:
    """What the fit from one point of a front hands back: every value it records under its emitted name (``recorded``), and which of them are its fitted parameters by state path (``fitted_fields``) and its final observations by name (``final_fields``).

    The loss of the fit is read as the two correlations it maximises, the observation named for a functional connectivity and the one named for a frequency or gradient, else the first and last it is given.
    """
    connectivity = next((name for name in observed if "fc" in name.lower()), observed[0] if observed else "fc_corr_val")
    frequency = next(
        (name for name in observed if "freq" in name.lower() or "grad" in name.lower()),
        observed[-1] if observed else "freq_grad_corr",
    )
    fc, freq = (f"_obs_data(_oa.{name})" for name in (connectivity, frequency))
    return {
        "recorded": {
            "final_fc_corr": fc,
            "final_freq_corr": freq,
            "final_loss": f"(-({fc}) - ({freq}))",
            **{f"final_{name}": f"_obs_data(_oa.{name})" for name in objectives},
            **{f"{parameter['name']}_final": f"jnp.asarray(_final.{parameter['path']})" for parameter in free},
        },
        "fitted_fields": {parameter["path"]: f"{parameter['name']}_final" for parameter in free},
        "final_fields": {connectivity: "final_fc_corr", frequency: "final_freq_corr"} | {n: f"final_{n}" for n in objectives},
    }


def _refined_parameter(entry, parameter_keypath, seeded: set[str], n_nodes: int) -> dict[str, Any]:
    """A free parameter of a fit from a front: its state path, the value it starts from, one per node where it is fitted per node and the front seeds it with one (its path is among *seeded*), and its bounds, None where it has none."""
    path, domain = parameter_keypath(entry.parameter), entry.domain
    low, high = (None, None) if domain is None else (domain.lo, domain.hi)
    return {
        "name": str(entry.parameter).rsplit(".", 1)[-1],
        "path": path,
        "start": f"jnp.asarray(_s.{path})" + (f" * jnp.ones({n_nodes})" if entry.heterogeneous and path in seeded else ""),
        "bounds": None if low is None and high is None else (_bound(low, "-jnp.inf"), _bound(high, "jnp.inf")),
    }


def kept_opening(has_algorithms, has_optimization, has_refine, opt_depends_on, opt_integration) -> dict[str, bool]:
    """Whether the program keeps the state it opened from, before an algorithm or a fit changes it: every algorithm starts there, and a fit unless it refines a front or integrates on its own (``keeps_opening``)."""
    fits_from_it = has_optimization and not has_refine and (bool(opt_depends_on) or opt_integration is None)
    return {"keeps_opening": has_algorithms or fits_from_it}


def fit_from_several_starts(optim_list, optimization_stages, explorations, parameter_keypath, has_noise) -> dict[str, Any]:
    """The starts of a fit run from several of them (``Optimization.starts``), the experiment's one fit, which the program runs in place of the single one; None where it declares none."""
    if not optim_list or getattr(optim_list[0], "starts", None) is None:
        return {"starts_info": None}
    by_name = {exploration["name"]: exploration for exploration in explorations}
    return {
        "starts_info": resolve_optimization_starts(
            optim_list[0], optimization_stages[0], by_name, parameter_keypath, has_noise
        )
    }
