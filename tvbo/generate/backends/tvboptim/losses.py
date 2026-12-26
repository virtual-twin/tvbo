"""What a fit's loss calls: the function, and the observations its arguments name."""

import inspect
from collections.abc import Mapping
from typing import Any

from tvbo.generate.backends.tvboptim.equations import obs_has_all_args, refuse_unbound_stage_arguments
from tvbo.generate.backends.tvboptim.explorations import parse_observable_args
from tvbo.specify.elaboration.pipeline import functions_by_name, is_network_observation, spells_literal
from tvbo.specify.records import keyed_items, slot_of


def get_observation_refs(observations_dict: dict[str, Any]) -> tuple[set[str], list[str]]:
    """Categorize observations into network vs simulation-derived, after refusing a pipeline step that leaves an argument unbound (:func:`refuse_unbound_stage_arguments`).

    Returns:
        (network_observation_names, observation_names_with_all_args)
    """
    network_obs = set()
    valid_obs = []

    for name, obs in observations_dict.items():
        refuse_unbound_stage_arguments(name, obs)
        if is_network_observation(obs):
            network_obs.add(name)
        if obs_has_all_args(obs):
            valid_obs.append(name)

    return network_obs, valid_obs


def get_observation_dependencies(obs_name: str, derived_obs_dict: dict[str, Any], all_observations: Any) -> list[str]:
    """Observations that ``obs_name`` derives from — its ``source`` entries that are themselves observations (edges in the observation dependency graph), each once in declared order.

    ``all_observations`` is the full observation collection (its membership test filters sources down to observation references, ignoring result/state sources).
    """
    deps: list[str] = []
    dobs_def = derived_obs_dict.get(obs_name)
    if dobs_def:
        for src in dobs_def.source or []:
            key = getattr(src, "name", None) or src
            if key in all_observations:
                deps.append(str(src.name) if hasattr(src, "name") else str(src))
    return list(dict.fromkeys(deps))


def toposort_observations(obs_names: list[str], derived_obs_dict: dict[str, Any], all_observations: Any) -> list[str]:
    """Dependency-order observations so any that lists another as a ``source`` is emitted AFTER that source — the same dependency-graph principle used for derived variables/parameters (see ``tvbo.specify.equations.dependencies``). Independent observations keep their input order (stable / deterministic). Lives in the tvboptim adapter so the mako templates only call it rather than redefining the sort inline."""
    sorted_obs: list[str] = []
    visited: set[str] = set()
    obs_set = set(obs_names)

    def visit(name):
        """Depth-first visit `name`, emitting its in-scope dependencies first.

        Recurses into each dependency that is itself part of `obs_names`, then appends `name` to `sorted_obs`, so every source lands before the observation that derives from it.

        Args:
            name: Observation to place after every observation it derives from.
        """
        if name in visited:
            return
        visited.add(name)
        for dep in get_observation_dependencies(name, derived_obs_dict, all_observations):
            if dep in obs_set:
                visit(dep)
        sorted_obs.append(name)

    for name in obs_names:
        visit(name)
    return sorted_obs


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
    from tvbo.specify.elaboration.optimization import loss_callee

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


def is_simple_callable(function: Any) -> bool:
    """Whether *function* only names a callable, which the generated script then imports under the function's name: no ``apply_on_dimension``, equation or source code asks for a definition around it. Argument defaults in the recipe are documentation there, not code to generate."""
    return bool(function.callable) and not (function.apply_on_dimension or function.equation or function.source_code)


def positional_parameters(callee: str, module: str | None, functions: Mapping[str, Any]) -> list[str] | None:
    """The parameters the generated script's *callee* takes by position, in order, or None where they cannot be read while the code is rendered.

    A Function the experiment declares (*functions*, by name) is defined in the script with the signature ``function-def.mako`` writes from its arguments, those without a value first, so the helpers that write it answer here. One that only names a callable (`is_simple_callable`) is imported instead, like a call's own ``callable`` from *module*, and answers with the signature of what is imported. None for a callable that does not import here or has no readable signature, for one taking ``*args``, which binds by position on purpose, and for a kernel generator, whose signature its ``time_range`` shapes.
    """
    import importlib

    from tvbo.generate.templates import lookup

    function = functions.get(callee)
    if function is not None and not is_simple_callable(function):
        if function.time_range:
            return None
        signature = lookup.get_template("function-def.mako").module
        return signature.get_func_args(function) + [name for name, _ in signature.get_func_params_with_defaults(function)]
    if function is not None:
        module, callee = function.callable.module, function.callable.name or function.callable.qualname
    try:
        parameters = inspect.signature(getattr(importlib.import_module(module), callee)).parameters.values()
    except Exception:
        return None
    if any(parameter.kind is inspect.Parameter.VAR_POSITIONAL for parameter in parameters):
        return None
    positional = (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    return [parameter.name for parameter in parameters if parameter.kind in positional]


def refuse_misbound_arguments(experiment: Any) -> None:
    """Raise where a call the generated script makes by position would hand an argument to another parameter than the one its key names.

    An optimization's loss and an exploration's scoring function are called with their ``arguments`` in the order the mapping declares them, and an ``iri`` overlay merges a curated call's arguments with the recipe's own, in an order neither function has. So in a call that names a positional parameter of its function (`positional_parameters`), every argument has to name one and be declared at that parameter's position; the leading parameters may be declared and the rest left to their defaults. A call none of whose keys is a parameter labels its arguments, as ``rmse(x, y)`` called with ``simulated_fc`` and ``empirical_fc``: the order is all that binds them, so there is nothing to hold it to. A function whose parameters cannot be read is not checked either.

    Raises:
        ValueError: Naming the optimization or exploration, the function with its parameters, and the first argument that is no positional parameter or is declared at another position than its parameter's.
    """
    from tvbo.specify.elaboration.optimization import loss_callee

    functions = functions_by_name(experiment)
    calls = [
        (f"optimization {name!r}: its loss", fit.loss, parse_loss_arguments(fit.loss)[0])
        for name, fit in keyed_items(slot_of(experiment, "optimizations"), "optimizations")
        if slot_of(fit, "loss")
    ] + [
        (f"exploration {name!r}: its observable", sweep.observable, parse_observable_args(sweep.observable.arguments))
        for name, sweep in keyed_items(slot_of(experiment, "explorations"), "explorations")
        if slot_of(slot_of(sweep, "observable"), "arguments")
    ]
    for owner, call, passed in calls:
        callee, module = loss_callee(call)
        parameters = positional_parameters(callee, module, functions)
        names = [argument["name"] for argument in passed]
        if parameters is None or not set(names) & set(parameters):
            continue
        signature = f"{callee}({', '.join(parameters)})"
        for position, name in enumerate(names):
            if name not in parameters:
                raise ValueError(
                    f"{owner} passes {name!r} to {signature}, which takes no parameter of that name by position, beside arguments that name its parameters; the arguments are passed in the order they are declared, so declare only the function's parameters, in its order, and drop one inherited through `iri` with `{name}: null`."
                )
            if parameters.index(name) != position:
                raise ValueError(
                    f"{owner} declares {name!r} as argument {position + 1}, and it is parameter {parameters.index(name) + 1} of {signature}; the arguments are passed in the order they are declared, so its value would reach {parameters[position]!r}. Declare them in the function's order, leaving out none before the last one declared."
                )
