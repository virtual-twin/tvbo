"""The functions a tvboptim program defines or imports, and the loss its fit minimises."""

from __future__ import annotations

from typing import Any

from tvbo.generate.backends.tvboptim.literals import observed_code
from tvbo.generate.backends.tvboptim.losses import is_simple_callable, parse_loss_function
from tvbo.specify.elaboration.observation_axes import laid_functions


def declared_functions(experiment, optim_list, observation_axes) -> dict[str, Any]:
    """The experiment's functions as the program has them: ``imported_functions``, each a module, a name in it and the name the program gives it, and ``defined_functions``, each with the axes its equation is laid on where a pipeline step calls a copy of it.

    One that only names a callable is imported under its own name, one that also states an equation or an axis is defined around the callable. A loss that names its module is imported too, unless the experiment declares a function of that name.
    """
    functions = dict(experiment.functions or {})
    imported, wrapped, defined = {}, {}, []
    for name, function in functions.items():
        call = function.callable
        if call and not (call.module and (call.name or call.qualname)):
            continue
        if call:
            called = call.name or call.qualname
            into, given = (imported, str(name)) if is_simple_callable(function) else (wrapped, f"_callable_{called}")
            into[call.module, called] = given
        if not call or not is_simple_callable(function):
            defined.append((function, None))
    losses = [loss for fit in optim_list if (loss := parse_loss_function(fit))]
    for loss in losses:
        if loss["module"] and loss["func_name"] not in functions:
            imported[loss["module"], loss["func_name"]] = loss["func_name"]
    return {
        "imported_functions": [(*key, name) for held in (imported, wrapped) for key, name in sorted(held.items())],
        "defined_functions": [*defined, *laid_functions(observation_axes.laid, functions)],
        "loss_functions": losses,
    }


def objective(loss_functions, network_observation_names, dataset_reconcile_indices) -> dict[str, Any]:
    """The loss of the first fit that declares one: the ``loss_call``, over the observations of a state (``loss_reads``) and the arguments a run is handed (``runtime_kwargs_needed``, of every loss), and the statistic ``loss_over`` that collects it where it is evaluated once per node or time.

    A target whose nodes are matched by label carries a gather, and a simulated observation is read on the nodes the two share. An observation taken from data may be handed over by the run instead.
    """
    handed = sorted(
        {argument["kwarg_name"] for loss in loss_functions for argument in loss["args"] if argument["type"] == "runtime"}
    )
    if not loss_functions:
        return {
            "loss_name": "optimization",
            "loss_call": None,
            "loss_reads": [],
            "loss_over": None,
            "runtime_kwargs_needed": handed,
        }
    loss = loss_functions[0]
    shared = next((a["obs_name"] for a in loss["args"] if a.get("obs_name") in dataset_reconcile_indices), None)

    def emitted(argument) -> str:
        if argument["type"] != "observation":
            return str(argument["value"]) if argument["type"] == "constant" else argument["kwarg_name"]
        name, output = argument["obs_name"], argument["output_key"]
        value = observed_code(f"_obs.{name}", output)
        if name in network_observation_names:
            return f"kwargs.get('{name}', {value})"
        return value if shared is None else f"_gather2d({value}, _DATASET_RECON_IDX['{shared}'])"

    function, arguments = loss["func_name"], ", ".join(map(emitted, loss["args"]))
    over = loss["agg_over"] in ("node", "time")
    statistic = loss["agg_type"] if loss["agg_type"] in ("mean", "sum", "max", "min") else "mean"
    return {
        "loss_name": loss["opt_name"],
        "loss_call": f"jax.vmap({function})({arguments})" if over else f"{function}({arguments})",
        "loss_reads": [argument["obs_name"] for argument in loss["args"] if argument["type"] == "observation"],
        "loss_over": statistic if over else None,
        "runtime_kwargs_needed": handed,
    }
