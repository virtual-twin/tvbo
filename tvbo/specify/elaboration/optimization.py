"""What an optimization stage fits and what its loss calls, resolved once for every reader.

A stage names the parameters it fits in ``free_parameters``. Each entry fits its parameter at the parameter's own layout, its declared ``shape`` or, with ``heterogeneous: true``, one value per node, and writes ``shape`` or ``heterogeneous`` only to change that layout; ``heterogeneous: false`` or ``shape: "()"`` narrows it to one scalar. An entry that writes the layout its parameter already declares is a restatement and is refused, so the layout has one home. :func:`fitted_parameters` resolves every entry of a stage to the parameter, its owner and the layout it is fitted at; the tvboptim stage marking reads it. :func:`loss_callee` names what an optimization's loss calls and the module it is imported from, which the generated loss and the check refusing a loss nothing defines both read. :func:`parse_loss_function` reads the whole call, with the observations its arguments name, :func:`fit_losses` that of every fit, and :func:`loss_observations` the observations the fit's loss reads, by itself or through one it reads. :func:`optax_optimizer` builds the optax transformation a stage declares, at code generation to refuse what optax cannot build and in the generated script to run it, :func:`refuse_unhonoured_fit_controls` refuses at load a gradient clip, wall-time budget, history interval or multi-start declaration the fit would not honour, :func:`refuse_nonpositive_budget` a wall-time budget of no seconds, on a stage or an algorithm, :func:`refuse_budget_under_a_trace` a budget on an algorithm its caller traces, :func:`refuse_unkept_history` a history interval or a stage history where the algorithm keeps no such history, and :func:`refuse_reserved_tracks` a tracked quantity named as a track the history keeps for itself. :func:`seed_name` is the one reading of the name an optimization's ``depends_on`` points at.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from tvbo.specify.elaboration.connections import network_couplings
from tvbo.specify.elaboration.observation_axes import observation_closure
from tvbo.specify.elaboration.pipeline import functions_by_name, spells_literal
from tvbo.specify.records import as_list, keyed_items


def optimization_stages(optimization: Any) -> list:
    """The stages of *optimization*; one written without stages is its own single stage."""
    return list(optimization.stages or []) or ([optimization] if optimization.free_parameters else [])


def seed_name(optimization: Any) -> str | None:
    """The name of the exploration or algorithm *optimization* declares in ``depends_on``, or None where it depends on neither."""
    seed = getattr(optimization, "depends_on", None)
    return None if seed is None else str(getattr(seed, "name", seed))


def optax_optimizer(name: str, learning_rate: float, *, gradient_clip: float | None = None, **hyperparameters: Any) -> Any:
    """The optax gradient transformation an optimization stage declares: the optimizer *name* built from *learning_rate* and *hyperparameters*, after a clip of the gradient to the global norm *gradient_clip* when one is given.

    An optimizer is a top-level optax function that takes a ``learning_rate`` and returns a gradient transformation, so 'adam', 'adabelief' and 'rmsprop' resolve and a transform such as 'clip_by_global_norm' or a loss such as 'l2_loss' does not. The result takes the extra arguments (`value`, `grad`, `value_fn`) tvboptim's step hands every optimizer, whatever optax built. The code generator calls this once per stage, so a declaration it refuses never reaches a run.

    Raises:
        ValueError: Naming the optimizer, when optax has no optimizer of that name, when the optimizer takes no hyperparameter of a declared name, or when *gradient_clip* is not positive.
    """
    import inspect

    import optax

    build = None if str(name).startswith("_") else getattr(optax, str(name), None)
    try:
        signature = inspect.signature(build) if callable(build) else None
    except (TypeError, ValueError):
        signature = None
    if signature is None or "learning_rate" not in signature.parameters:
        raise ValueError(
            f"optimizer {name!r}: optax has no optimizer of that name; an optimizer is a top-level optax function taking a `learning_rate`, such as 'adam', 'adabelief', 'rmsprop' or 'sgd'."
        )
    unknown = sorted(set(hyperparameters) - set(signature.parameters))
    if unknown and not any(p.kind is inspect.Parameter.VAR_KEYWORD for p in signature.parameters.values()):
        taken = [p for p in signature.parameters if p != "learning_rate"]
        raise ValueError(
            f"optimizer {name!r} takes no hyperparameter {', '.join(map(repr, unknown))}; it takes {', '.join(taken)}."
        )
    if gradient_clip is not None and not float(gradient_clip) > 0:
        raise ValueError(
            f"optimizer {name!r}: gradient_clip {gradient_clip!r} is no global-norm threshold; it must be positive."
        )
    transformation = build(learning_rate=learning_rate, **hyperparameters)
    if not isinstance(transformation, optax.GradientTransformation):
        raise ValueError(f"optimizer {name!r}: optax.{name} returns no gradient transformation, so it is no optimizer.")
    if gradient_clip is not None:
        transformation = optax.chain(optax.clip_by_global_norm(float(gradient_clip)), transformation)
    return optax.with_extra_args_support(transformation)


def refuse_nonpositive_budget(owner: str, budget: Any) -> None:
    """Raise, naming *owner* (e.g. ``algorithm 'fic'``), where a declared wall-time *budget* is no positive number of seconds."""
    if budget is not None and not float(budget) > 0:
        raise ValueError(f"{owner}: wall_time_budget {budget!r} must be a positive number of seconds.")


def _traced_algorithms(algorithms: dict, explorations: dict, cohort_on_device: bool) -> Iterator[tuple[str, str, str]]:
    """Every algorithm its caller traces, as ``(algorithm, where it runs, what else to do)``.

    An algorithm is traced by its caller when another algorithm includes it in ``nested`` mode, when an exploration names it in its ``algorithms`` and so runs it in every cell, and when the experiment tunes its cohort on device (*cohort_on_device*). Such a run hands back the tuned values alone: no clock can stop it and none of its history is kept. *algorithms* and *explorations* map the experiment's algorithm and exploration names to their records.
    """
    for outer, algorithm in algorithms.items():
        for include in getattr(algorithm, "includes", None) or []:
            if str(getattr(include, "mode", None) or "combined") == "nested":
                where = f"runs as the nested inner loop of algorithm {outer!r}, inside its traced tuning loop"
                yield str(getattr(include, "algorithm", include)), where, "include it in combined mode"
    for outer, exploration in explorations.items():
        for inner in map(str, getattr(exploration, "algorithms", None) or []):
            where = f"runs in every cell of exploration {outer!r}, whose cells share one batched loop"
            yield inner, where, "run the algorithm on its own"
    if cohort_on_device:
        for name in sorted(algorithms):
            yield name, "tunes the cohort on device, whose subjects share one batched loop", "tune the subjects one by one"


def refuse_budget_under_a_trace(algorithms: dict, explorations: dict, cohort_on_device: bool) -> None:
    """Raise, naming the algorithm and its caller, where an algorithm that declares a ``wall_time_budget`` is called under a trace (`_traced_algorithms`), in which no clock can stop it."""
    for name, where, instead in _traced_algorithms(algorithms, explorations, cohort_on_device):
        if getattr(algorithms.get(name), "wall_time_budget", None) is not None:
            raise ValueError(
                f"algorithm {name!r} declares a wall_time_budget and {where}, where no clock can stop it; drop the budget or {instead}."
            )


def refuse_unkept_history(algorithms: dict, explorations: dict, cohort_on_device: bool) -> None:
    """Raise, naming the algorithm, where it declares how its history is kept and keeps no such history.

    ``history`` chooses among the stages of a schedule, so it is refused on an algorithm without ``stages``. ``save_every`` and ``history`` are refused on an algorithm called under a trace (`_traced_algorithms`), which keeps none of its history, naming the caller.
    """
    for name, algorithm in algorithms.items():
        if getattr(algorithm, "history", None) is not None and not getattr(algorithm, "stages", None):
            raise ValueError(
                f"algorithm {name!r} declares history {str(algorithm.history)!r} and runs no stages, whose records it would choose among; drop history or declare stages."
            )
    for name, where, instead in _traced_algorithms(algorithms, explorations, cohort_on_device):
        for slot in ("save_every", "history"):
            if getattr(algorithms.get(name), slot, None) is not None:
                raise ValueError(
                    f"algorithm {name!r} declares {slot} and {where}, which keeps its tuned values and none of its history; drop {slot} or {instead}."
                )


def refuse_reserved_tracks(algorithms: dict) -> None:
    """Raise, naming the algorithm and the name, where an algorithm tracks an observation, a function or an update rule's target under a name its history keeps for a track of its own (:data:`tvbo.specify.elaboration.optimization.HISTORY_TRACKS`), which would replace that quantity's records."""
    for name, algorithm in algorithms.items():
        tracked = [
            *(getattr(o, "name", o) for o in as_list(getattr(algorithm, "observations", None))),
            *(f.function for f in as_list(getattr(algorithm, "functions", None)) if f.function),
            *(
                getattr(r.target_parameter, "name", r.target_parameter)
                for r in as_list(getattr(algorithm, "update_rules", None))
            ),
        ]
        for track in map(str, tracked):
            if track in HISTORY_TRACKS:
                raise ValueError(
                    f"algorithm {name!r} tracks a quantity named {track!r}, which its history keeps for a track of its own ({', '.join(HISTORY_TRACKS)}); rename the quantity."
                )


def refuse_unhonoured_fit_controls(
    name: str, optimization: Any, explorations: dict, algorithms: dict, n_optimizations: int
) -> None:
    """Raise where *optimization* declares a fit control that its fit would not honour.

    A stage-level control (`gradient_clip`, `wall_time_budget`, `save_every`) written on an optimization that fits in `stages` would be ignored, since its stages carry their own; a non-positive budget is no budget; and a fit that refines the front of an nsga2 exploration cannot stop its traced per-seed fits on a budget and keeps no history to store at an interval. `starts` (`OptimizationStarts`) is held to its own rules: the one optimization of the experiment's *n_optimizations*; a single-stage fit without `trajectory_observations`; a `depends_on` naming an exploration or an algorithm of the experiment; a grid exploration in `depends_on` comes with `starts`, a `criterion` it computes (the name its observable calls, or a `record` entry) and either `n` or `fraction`, a fraction between 0 and 1; and `criterion` or `fraction` without a grid exploration, or `starts` from an nsga2 front, are refused. *explorations* and *algorithms* map the experiment's exploration and algorithm names to their records.
    """
    stages = optimization_stages(optimization)
    for slot in ("gradient_clip", "wall_time_budget", "save_every"):
        if getattr(optimization, "stages", None) and getattr(optimization, slot, None) is not None:
            raise ValueError(
                f"optimization {name!r} declares {slot} on itself and fits in stages, which carry their own; declare {slot} on each stage that uses it."
            )
    for stage in stages:
        refuse_nonpositive_budget(f"optimization {name!r}", getattr(stage, "wall_time_budget", None))
    starts = getattr(optimization, "starts", None)
    seed = seed_name(optimization)
    exploration = explorations.get(seed)
    strategy = str(getattr(exploration, "strategy", None) or "grid") if exploration is not None else None
    for slot, unhonoured in (
        ("wall_time_budget", "where no step can stop on the clock"),
        ("save_every", "which keeps no history"),
    ):
        if strategy == "nsga2" and any(getattr(stage, slot, None) is not None for stage in stages):
            raise ValueError(
                f"optimization {name!r} refines the front of exploration {seed!r}, one fit per seed inside one traced run, {unhonoured}; drop {slot}."
            )
    if starts is None:
        if strategy == "grid":
            raise ValueError(
                f"optimization {name!r} depends on grid exploration {seed!r}, whose best cells start a multi-start fit; declare `starts` with a `criterion` and `n` or `fraction`, or drop `depends_on`."
            )
        return
    where = f"optimization {name!r}: starts"
    if n_optimizations > 1:
        raise ValueError(
            f"optimization {name!r} declares starts, and the experiment runs {n_optimizations} optimizations; a multi-start fit is the experiment's one optimization."
        )
    if seed is not None and seed not in explorations and seed not in algorithms:
        raise ValueError(
            f"{where}: depends_on {seed!r} names neither an exploration nor an algorithm of the experiment, so nothing supplies the starts it promises; name one, or drop `depends_on`."
        )
    if len(stages) != 1:
        raise ValueError(
            f"{where} run a single-stage fit from every start, and the optimization fits in {len(stages)} stages; fit in one stage or drop `starts`."
        )
    if getattr(optimization, "trajectory_observations", None):
        raise ValueError(
            f"{where}: trajectory_observations are observed at the saved iterates of one fit, and `starts` runs many; drop one of them."
        )
    if strategy not in (None, "grid"):
        raise ValueError(
            f"{where} come from a grid exploration, and {seed!r} searches by {strategy!r}, whose front the optimization refines without `starts`."
        )
    n, fraction, criterion = starts.n, starts.fraction, starts.criterion
    if strategy != "grid":
        for slot, value in (("fraction", fraction), ("criterion", criterion)):
            if value is not None:
                raise ValueError(
                    f"{where}: `{slot}` ranks the cells of a grid exploration, so it is declared only with a grid exploration in `depends_on`."
                )
        return
    if n is not None and fraction is not None:
        raise ValueError(f"{where}: the best cells of {seed!r} are counted by `n` or `fraction`, not both.")
    if n is None and fraction is None:
        raise ValueError(
            f"{where} from grid exploration {seed!r} needs `n` or `fraction`, the count of its best cells to start from."
        )
    if fraction is not None and not 0 < float(fraction) <= 1:
        raise ValueError(f"{where}: `fraction` {fraction!r} is a share of the cells, between 0 and 1.")
    if criterion is None:
        raise ValueError(
            f"{where} from grid exploration {seed!r} needs a `criterion`, the observation its cells are ranked by."
        )
    observable = getattr(getattr(exploration, "observable", None), "function", None)
    computed = ([str(getattr(observable, "name", observable))] if observable is not None else []) + [
        str(r) for r in (exploration.record or [])
    ]
    if str(criterion) not in computed:
        raise ValueError(
            f"{where}: criterion {str(criterion)!r} is not computed by exploration {seed!r}, which computes {', '.join(map(repr, computed)) or 'nothing by name'}."
        )


def loss_callee(loss: Any) -> tuple[str, str | None]:
    """The name *loss* calls and the module that name is imported from.

    A ``function:`` reference names a Function the experiment declares, so it imports nothing and its module is ``None``. A ``callable:`` is called by its ``name`` (else ``qualname``) and imported from its ``module``, ``None`` when it states none. A loss stating neither calls ``loss``.
    """
    function = getattr(loss, "function", None)
    if function:
        return (function if isinstance(function, str) else getattr(function, "name", None) or str(function)), None
    call = getattr(loss, "callable", None)
    if call:
        return getattr(call, "name", None) or getattr(call, "qualname", None) or "loss", getattr(call, "module", None) or None
    return "loss", None


def parse_loss_arguments(loss_call: Any) -> tuple[list[dict], set[str]]:
    """Parse loss function call arguments.

    Returns:
        (parsed_args, obs_refs) where:
        - parsed_args: list of dicts with 'name', 'type', and type-specific keys
        - obs_refs: set of observation names referenced
    """
    loss_args = getattr(loss_call, "arguments", None) or {}  # keyed by name
    parsed_args = []
    obs_refs = set()

    for arg_name, arg in loss_args.items():
        arg_value = getattr(arg, "value", None)

        if not arg_name:
            continue

        if arg_value is not None:
            if spells_literal(arg_value):
                parsed_args.append({"name": arg_name, "type": "constant", "value": arg_value})
                continue
            val_str = str(arg_value)

            # Parse observation references
            if val_str.startswith("observations."):
                parts = val_str.split(".", 2)
                obs_name = parts[1] if len(parts) > 1 else None
                output_key = parts[2] if len(parts) > 2 else None
                if obs_name:
                    obs_refs.add(obs_name)
                    parsed_args.append(
                        {
                            "name": arg_name,
                            "type": "observation",
                            "obs_name": obs_name,
                            "output_key": output_key,
                        }
                    )
            elif "." in val_str:
                # Old-style obs_name.key
                obs_name, output_key = val_str.split(".", 1)
                obs_refs.add(obs_name)
                parsed_args.append(
                    {
                        "name": arg_name,
                        "type": "observation",
                        "obs_name": obs_name,
                        "output_key": output_key,
                    }
                )
            else:
                # Just observation name
                obs_refs.add(val_str)
                parsed_args.append(
                    {
                        "name": arg_name,
                        "type": "observation",
                        "obs_name": val_str,
                        "output_key": None,
                    }
                )
        else:
            # No value = runtime input
            parsed_args.append(
                {
                    "name": arg_name,
                    "type": "runtime",
                    "kwarg_name": arg_name,
                }
            )

    return parsed_args, obs_refs


def parse_loss_function(opt: Any) -> dict | None:
    """Parse optimization loss function specification.

    Returns dict with: opt_name, func_name, module (the module ``func_name`` is imported from, ``None`` for a declared function), args, obs_refs, agg_over, agg_type or None if no loss defined.
    """
    loss_call = getattr(opt, "loss", None)
    if not loss_call:
        return None

    func_name, module = loss_callee(loss_call)

    # Parse aggregate specification
    aggregate = getattr(loss_call, "aggregate", None)
    agg_over = None
    agg_type = None
    if aggregate:
        agg_over = str(getattr(aggregate, "over", "")).split(".")[-1] or None
        agg_type = str(getattr(aggregate, "type", "mean")).split(".")[-1]

    # Parse arguments
    parsed_args, obs_refs = parse_loss_arguments(loss_call)

    return {
        "opt_name": getattr(opt, "name", None) or "loss",
        "func_name": func_name,
        "module": module,
        "args": parsed_args,
        "obs_refs": obs_refs,
        "agg_over": agg_over,
        "agg_type": agg_type,
    }


def fit_losses(experiment: Any) -> list[dict]:
    """The parsed loss (:func:`parse_loss_function`) of every fit of *experiment* that declares one, in declared order; the first is the loss the generated fit minimises."""
    fits = keyed_items(getattr(experiment, "optimizations", None), "optimizations")
    return [loss for _, fit in fits if (loss := parse_loss_function(fit))]


def loss_observations(experiment: Any) -> set[str]:
    """The observations the loss of *experiment*'s fit reads, by itself or through one it reads (:func:`tvbo.specify.elaboration.observation_axes.observation_closure`); none where no fit declares a loss."""
    losses = fit_losses(experiment)
    if not losses:
        return set()
    observations = dict(keyed_items(experiment.observations, "observations"))
    return observation_closure(observations, losses[0]["obs_refs"], functions_by_name(experiment)) & set(observations)


def fitted_dims(entry: dict) -> tuple:
    """The axes a parameter is fitted on, from its parsed entry as :func:`fitted_parameters` resolves it: those its layout gives (:func:`tvbo.specify.elaboration.shapes.terms_dims`)."""
    from tvbo.specify.elaboration.shapes import terms_dims

    return terms_dims(_written_layout(entry))


def layout(parameter: Any) -> tuple:
    """The layout *parameter* declares, as shape terms: its ``shape``, else ``(n_nodes,)`` when it is heterogeneous, else a scalar."""
    from tvbo.specify.elaboration.shapes import N_NODES, shape_terms

    terms = shape_terms(getattr(parameter, "shape", None))
    if terms is not None:
        return terms
    return (N_NODES,) if getattr(parameter, "heterogeneous", False) else ()


def _written_layout(entry: dict) -> tuple | None:
    """The layout a parsed stage entry writes: its ``shape``, else ``(n_nodes,)`` for ``heterogeneous: true`` and a scalar for ``heterogeneous: false``, or None when it writes neither and inherits its parameter's."""
    from tvbo.specify.elaboration.shapes import N_NODES, shape_terms

    if entry.get("shape") is not None:
        return shape_terms(entry["shape"])
    if entry.get("heterogeneous") is None:
        return None
    return (N_NODES,) if entry["heterogeneous"] else ()


def _declared(entry: dict, model: Any, couplings: dict) -> Any:
    """The Parameter a parsed stage entry names on its owner, or None for one tvbo does not declare (an event's, the noise's)."""
    owner = couplings.get(entry["coupling_key"]) if entry.get("coupling_key") else model
    return (getattr(owner, "parameters", None) or {}).get(entry["name"])


def fitted_parameters(stage: Any, experiment: Any, couplings: dict | None = None) -> list[dict]:
    """Every parameter *stage* fits, each as the parsed entry with its layout after inheritance.

    Each entry is parsed by :func:`tvbo.specify.elaboration.optimization.parse_free_param` against the experiment's dynamics and *couplings* (by default the network's), then given the layout it is fitted at: the one it writes, or else its parameter's own. ``heterogeneous`` and ``shape`` in the result state that layout. A written layout equal to the parameter's own is refused, naming the stage and the parameter.
    """
    from tvbo.specify.elaboration.shapes import shape_terms, terms_code

    couplings = network_couplings(experiment.network) if couplings is None else couplings
    model = experiment.dynamics
    fitted = []
    for raw in stage.free_parameters or []:
        entry = parse_free_param(raw, couplings, model)
        parameter = _declared(entry, model, couplings)
        written = _written_layout(entry)
        if parameter is not None:
            own = layout(parameter)
            if written == own:
                raise ValueError(
                    f"optimization stage {getattr(stage, 'name', None)!r}: the entry for {entry['name']!r} writes the layout {terms_code(own) if own else 'of a scalar'} that {entry['name']!r} declares; "
                    f"an entry fits its parameter at the parameter's own layout, so write `{{parameter: ...}}` without `shape` or `heterogeneous`, or write them only to change the layout"
                )
            if written is None:
                written = own
                entry["shape"] = str(parameter.shape) if shape_terms(getattr(parameter, "shape", None)) else None
        entry["heterogeneous"] = bool(written)
        if not written:
            entry["shape"] = None
        fitted.append(entry)
    return fitted


def _bounds(parameter: Any) -> tuple[float | None, float | None]:
    """The ``(lo, hi)`` of the domain *parameter* declares, None for one it leaves out or does not state as a number."""

    def number(value):
        try:
            return None if value is None else float(value)
        except (TypeError, ValueError):
            return None

    domain = getattr(parameter, "domain", None)
    return number(getattr(domain, "lo", None)), number(getattr(domain, "hi", None))


def _owner_bounds(name: str, model: Any, couplings: dict) -> tuple[float | None, float | None]:
    """The bounds the parameter *name* declares on the dynamics *model*, else on the first of *couplings* that has it."""
    for owner in (model, *couplings.values()):
        parameters = getattr(owner, "parameters", None) or {}
        if name in parameters and (_bounds(parameters[name]) != (None, None) or owner is not model):
            return _bounds(parameters[name])
    return None, None


def parse_free_param(free: Any, couplings: dict, model: Any = None) -> dict:
    """The ``FreeParameter`` *free* resolved against the dynamics *model* and the *couplings*: its ``name``, the ``coupling_key`` or ``dynamics_key`` of the scope it names, the ``heterogeneous`` and ``shape`` it writes (None where it writes none), its ``lower_bound`` and ``upper_bound``, the parameter's own where it states none, and its ``initial_value`` where it states one.

    An entry without a scope belongs to the dynamics, or to the first coupling that declares the parameter when the dynamics does not.
    """
    scope, _, name = str(free.parameter).rpartition(".")
    coupling_key = scope if scope in couplings else None
    if coupling_key is None and model and name not in (model.parameters or {}):
        coupling_key = next((key for key, c in couplings.items() if name in (getattr(c, "parameters", None) or {})), None)
    (lower, upper), (own_lower, own_upper) = _bounds(free), _owner_bounds(name, model, couplings)
    entry = {
        "name": name,
        "heterogeneous": free.heterogeneous,
        "shape": str(free.shape) if free.shape else None,
        "coupling_key": coupling_key,
        "dynamics_key": scope if scope and scope not in couplings else None,
        "lower_bound": own_lower if lower is None else lower,
        "upper_bound": own_upper if upper is None else upper,
    }
    if free.initial_value is not None:
        entry["initial_value"] = float(free.initial_value)
    return entry


HISTORY_TRACKS = ("stage", "wall_time")
"""The tracks an algorithm's history holds of its own beside the quantities it tracks: ``wall_time``, the wall-clock seconds of each record, and ``stage``, the stage of each record under ``history: all_stages`` (:meth:`AlgorithmResult.join_stages`). No tracked quantity takes one of these names (:func:`refuse_reserved_tracks`), and the convergence summary leaves them out."""


def refuse_unobservable_iterates(experiment) -> None:
    """Hold each optimization's ``trajectory_observations`` to what can be observed at the saved iterates of a fit.

    They are evaluated at the saved iterates of a single-stage fit, so the experiment has to fit in one stage and the optimization must not refine the front of an exploration, whose seeds each run a fit of their own; and each must name an observation the experiment declares.
    """
    optimizations = keyed_items(experiment.optimizations, "optimizations")
    if not any(getattr(optimization, "trajectory_observations", None) for _, optimization in optimizations):
        return
    n_stages = sum(len(optimization_stages(optimization)) for _, optimization in optimizations)
    fronts = {
        str(name)
        for name, exploration in keyed_items(experiment.explorations, "explorations")
        if str(getattr(exploration, "strategy", None) or "grid") == "nsga2"
    }
    declared = [str(name) for name, _ in keyed_items(experiment.observations, "observations")]
    for name, optimization in optimizations:
        observed = [str(o) for o in (getattr(optimization, "trajectory_observations", None) or [])]
        if not observed:
            continue
        seed = seed_name(optimization)
        if seed in fronts or n_stages > 1:
            raise ValueError(
                f"optimization {name!r}: trajectory_observations {observed!r} are observed at the saved iterates of a single-stage fit; "
                f"{f'it refines the front of exploration {seed!r}' if seed in fronts else f'the experiment fits in {n_stages} stages'}, so drop them or fit in one stage."
            )
        unknown = [o for o in observed if o not in declared]
        if unknown:
            raise ValueError(
                f"trajectory_observations names {', '.join(map(repr, unknown))}, which the experiment does not declare; its observations are {', '.join(declared) or 'none'}."
            )


def refuse_undefined_losses(experiment) -> None:
    """Hold each optimization's loss to calling a name the generated code defines.

    A loss whose ``callable`` names its ``module`` is imported from it; any other loss calls a Function the experiment declares under ``functions:``. A loss naming neither is refused here, naming the optimization and the missing function, rather than generated into a ``loss_fn`` that raises ``NameError`` on its first evaluation.
    """
    declared = {str(name) for name, _ in keyed_items(experiment.functions, "functions")}
    for name, optimization in keyed_items(experiment.optimizations, "optimizations"):
        loss = getattr(optimization, "loss", None)
        if not loss:
            continue
        callee, module = loss_callee(loss)
        if module is None and callee not in declared:
            raise ValueError(
                f"optimization {name!r}: its loss calls {callee!r}, which no `functions:` entry declares and no `callable: {{module: ...}}` imports; declare {callee!r} under `functions:` or name the module on the loss's `callable:`."
            )


def refuse_unhonoured_controls(experiment) -> None:
    """Hold each algorithm's wall-time budget to a positive number of seconds, its budget to a caller that does not trace it (`refuse_budget_under_a_trace`), its history interval and stage history to an algorithm that keeps such a history (`refuse_unkept_history`), its tracked quantities to names its history does not keep for itself (`refuse_reserved_tracks`), and each optimization's gradient clip, wall-time budget, history interval and multi-start declaration to what its fit honours (`refuse_unhonoured_fit_controls`)."""
    explorations = {str(name): exploration for name, exploration in keyed_items(experiment.explorations, "explorations")}
    algorithms = {str(name): algorithm for name, algorithm in keyed_items(experiment.algorithms, "algorithms")}
    for name, algorithm in algorithms.items():
        refuse_nonpositive_budget(f"algorithm {name!r}", getattr(algorithm, "wall_time_budget", None))
    refuse_budget_under_a_trace(algorithms, explorations, experiment.dataset_on_device())
    refuse_unkept_history(algorithms, explorations, experiment.dataset_on_device())
    refuse_reserved_tracks(algorithms)
    optimizations = keyed_items(experiment.optimizations, "optimizations")
    for name, optimization in optimizations:
        refuse_unhonoured_fit_controls(str(name), optimization, explorations, algorithms, len(optimizations))
