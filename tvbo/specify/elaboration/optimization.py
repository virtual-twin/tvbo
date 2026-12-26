"""What an optimization stage fits and what its loss calls, resolved once for every reader.

A stage names the parameters it fits in ``free_parameters``. Each entry fits its parameter at the parameter's own layout, its declared ``shape`` or, with ``heterogeneous: true``, one value per node, and writes ``shape`` or ``heterogeneous`` only to change that layout; ``heterogeneous: false`` or ``shape: "()"`` narrows it to one scalar. An entry that writes the layout its parameter already declares is a restatement and is refused, so the layout has one home. :func:`fitted_parameters` resolves every entry of a stage to the parameter, its owner and the layout it is fitted at; the tvboptim stage marking reads it. :func:`loss_callee` names what an optimization's loss calls and the module it is imported from, which the generated loss and the check refusing a loss nothing defines both read. :func:`optax_optimizer` builds the optax transformation a stage declares, at code generation to refuse what optax cannot build and in the generated script to run it, :func:`refuse_unhonoured_fit_controls` refuses at load a gradient clip, wall-time budget, history interval or multi-start declaration the fit would not honour, :func:`refuse_nonpositive_budget` a wall-time budget of no seconds, on a stage or an algorithm, :func:`refuse_budget_under_a_trace` a budget on an algorithm its caller traces, :func:`refuse_unkept_history` a history interval or a stage history where the algorithm keeps no such history, and :func:`refuse_reserved_tracks` a tracked quantity named as a track the history keeps for itself. :func:`seed_name` is the one reading of the name an optimization's ``depends_on`` points at.
"""

from __future__ import annotations

import ast
from collections.abc import Iterator
from typing import Any

from tvbo.specify.elaboration.connections import network_couplings
from tvbo.specify.records import as_list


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
    from tvbo.specify.elaboration.optimization import HISTORY_TRACKS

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
    from tvbo.specify.elaboration.optimization import parse_free_param
    from tvbo.specify.elaboration.shapes import shape_terms, terms_code

    couplings = network_couplings(experiment.network) if couplings is None else couplings
    model = experiment.dynamics
    fitted = []
    for raw in stage.free_parameters or []:
        entry = parse_free_param(raw, set(couplings), model, couplings)
        if entry is None:
            continue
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


def get_domain_bounds(param_name: str, model: Any, all_couplings: dict) -> tuple[float | None, float | None]:
    """Lookup domain bounds from model.parameters or coupling.parameters.

    Returns (lo, hi) tuple, where None means unbounded.
    """

    def extract_bounds(param):
        """Read `(lo, hi)` domain bounds from a parameter as floats.

        Args:
            param: A schema parameter whose optional `domain` carries `lo`/`hi`.

        Returns:
            A `(lo, hi)` tuple of floats; either is `None` when unset or when the bound is not numeric.
        """
        domain = getattr(param, "domain", None)
        if not domain:
            return (None, None)
        bounds = []
        for attr in ("lo", "hi"):
            value = getattr(domain, attr, None)
            try:
                bounds.append(float(value) if value is not None else None)
            except (TypeError, ValueError):
                bounds.append(None)
        return (bounds[0], bounds[1])

    # Check dynamics parameters
    if model and hasattr(model, "parameters") and param_name in model.parameters:
        lo, hi = extract_bounds(model.parameters[param_name])
        if lo is not None or hi is not None:
            return (lo, hi)

    # Check coupling parameters
    for cobj in all_couplings.values():
        if hasattr(cobj, "parameters") and cobj.parameters and param_name in cobj.parameters:
            return extract_bounds(cobj.parameters[param_name])

    return (None, None)


def parse_free_param(fp: Any, coupling_keys: set[str], model: Any = None, all_couplings: dict = None) -> dict | None:
    """Parse a free_parameter entry.

    Handles: str, dotted notation, stringified dict, dict, and Parameter objects.

    Returns dict with: name, heterogeneous (None where the entry writes none), shape, coupling_key, dynamics_key, lower_bound, upper_bound
    """
    all_couplings = all_couplings or {}
    result = None
    source_key = None
    is_coupling = False

    # FreeParameter wrapper object: has .parameter (dotted ref), .heterogeneous, .shape, .domain
    if hasattr(fp, "parameter") and getattr(fp, "parameter", None):
        ref = str(fp.parameter)
        if "." in ref:
            prefix, param_name = ref.rsplit(".", 1)
            is_coupling = prefix in coupling_keys
            source_key = prefix
        else:
            param_name = ref
        result = {
            "name": param_name,
            "heterogeneous": getattr(fp, "heterogeneous", None),
            "shape": str(fp.shape) if getattr(fp, "shape", None) else None,
            "coupling_key": source_key if is_coupling else None,
            "dynamics_key": source_key if not is_coupling and source_key else None,
        }
        domain = getattr(fp, "domain", None)
        if domain:
            lo = getattr(domain, "lo", None)
            hi = getattr(domain, "hi", None)
            if lo is not None:
                try:
                    result["lower_bound"] = float(lo)
                except (TypeError, ValueError):
                    pass
            if hi is not None:
                try:
                    result["upper_bound"] = float(hi)
                except (TypeError, ValueError):
                    pass
        # Optional optimizer start value (overrides the referenced Parameter's value), so the descent can begin from a declared point without mutating the base config.
        iv = getattr(fp, "initial_value", None)
        if iv is not None:
            iv = getattr(iv, "value", iv)
            try:
                result["initial_value"] = float(iv)
            except (TypeError, ValueError):
                pass

    elif isinstance(fp, str):
        stripped = fp.strip()

        # Check for stringified dict
        if stripped.startswith("{") and stripped.endswith("}"):
            try:
                parsed = ast.literal_eval(stripped)
                if isinstance(parsed, dict) and "name" in parsed:
                    param_name = str(parsed["name"])
                    if "." in param_name:
                        prefix, param_name = param_name.rsplit(".", 1)
                        is_coupling = prefix in coupling_keys
                        source_key = prefix
                    result = {
                        "name": param_name,
                        "heterogeneous": parsed.get("heterogeneous"),
                        "shape": parsed.get("shape"),
                        "coupling_key": source_key if is_coupling else None,
                        "dynamics_key": source_key if not is_coupling and source_key else None,
                    }
            except (ValueError, SyntaxError):
                pass

        if result is None:
            # Check for dotted notation
            if "." in stripped:
                prefix, param_name = stripped.rsplit(".", 1)
                is_coupling = prefix in coupling_keys
                source_key = prefix
                result = {
                    "name": param_name,
                    "heterogeneous": None,
                    "shape": None,
                    "coupling_key": source_key if is_coupling else None,
                    "dynamics_key": source_key if not is_coupling else None,
                }
            else:
                result = {
                    "name": fp,
                    "heterogeneous": None,
                    "shape": None,
                    "coupling_key": None,
                    "dynamics_key": None,
                }

    elif isinstance(fp, dict) and "name" in fp:
        param_name = str(fp["name"])
        if "." in param_name:
            prefix, param_name = param_name.rsplit(".", 1)
            is_coupling = prefix in coupling_keys
            source_key = prefix
        result = {
            "name": param_name,
            "heterogeneous": fp.get("heterogeneous"),
            "shape": str(fp["shape"]) if fp.get("shape") else None,
            "coupling_key": source_key if is_coupling else None,
            "dynamics_key": source_key if not is_coupling and source_key else None,
        }
        # Check for domain in dict
        domain = fp.get("domain", {})
        if isinstance(domain, dict):
            if "lo" in domain:
                try:
                    result["lower_bound"] = float(domain["lo"])
                except (TypeError, ValueError):
                    pass
            if "hi" in domain:
                try:
                    result["upper_bound"] = float(domain["hi"])
                except (TypeError, ValueError):
                    pass

    elif not isinstance(fp, (str, dict)):
        # Parameter object
        param_name = str(getattr(fp, "name", ""))
        if "." in param_name:
            prefix, param_name = param_name.rsplit(".", 1)
            is_coupling = prefix in coupling_keys
            source_key = prefix
        result = {
            "name": param_name,
            "heterogeneous": bool(getattr(fp, "heterogeneous", False)),
            "shape": str(fp.shape) if getattr(fp, "shape", None) else None,
            "coupling_key": source_key if is_coupling else None,
            "dynamics_key": source_key if not is_coupling and source_key else None,
        }
        # Check domain on Parameter object
        domain = getattr(fp, "domain", None)
        if domain:
            lo = getattr(domain, "lo", None)
            hi = getattr(domain, "hi", None)
            if lo is not None:
                try:
                    result["lower_bound"] = float(lo)
                except (TypeError, ValueError):
                    pass
            if hi is not None:
                try:
                    result["upper_bound"] = float(hi)
                except (TypeError, ValueError):
                    pass

    if result is None:
        return None

    # Set defaults
    result.setdefault("coupling_key", None)
    result.setdefault("dynamics_key", None)

    # Lookup bounds from model if not specified
    if "lower_bound" not in result or "upper_bound" not in result:
        if model or all_couplings:
            model_lo, model_hi = get_domain_bounds(result["name"], model, all_couplings)
            if "lower_bound" not in result and model_lo is not None:
                result["lower_bound"] = model_lo
            if "upper_bound" not in result and model_hi is not None:
                result["upper_bound"] = model_hi

    result.setdefault("lower_bound", None)
    result.setdefault("upper_bound", None)
    result.setdefault("shape", None)

    # Auto-detect coupling parameters
    if result.get("coupling_key") is None and model and all_couplings:
        param_name = result["name"]
        is_dynamics = hasattr(model, "parameters") and param_name in model.parameters
        if not is_dynamics:
            for ck, cobj in all_couplings.items():
                if hasattr(cobj, "parameters") and cobj.parameters and param_name in cobj.parameters:
                    result["coupling_key"] = ck
                    break

    return result


HISTORY_TRACKS = ("stage", "wall_time")
"""The tracks an algorithm's history holds of its own beside the quantities it tracks: ``wall_time``, the wall-clock seconds of each record, and ``stage``, the stage of each record under ``history: all_stages`` (:meth:`AlgorithmResult.join_stages`). No tracked quantity takes one of these names (:func:`tvbo.specify.elaboration.optimization.refuse_reserved_tracks`), and the convergence summary leaves them out."""
