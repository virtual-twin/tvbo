"""The parts of an experiment a tvboptim program is written from, and the slots of its state and its records."""

from __future__ import annotations

import warnings
from typing import Any

from tvbo.generate.backends.tvboptim.literals import format_bounds_array
from tvbo.generate.backends.tvboptim.noise import get_noise_covariance
from tvbo.generate.printing.code import render_expression
from tvbo.specify.elaboration.outputs import (
    get_mode_layout,
    get_output_channels,
    get_recorded_variable_names,
    resolve_model_output_indices,
    state_only_derived_var_names,
    state_only_recorded_aux,
)
from tvbo.specify.elaboration.values import get_state_bounds


def printers(experiment) -> dict[str, Any]:
    """The parts of *experiment* a program is written from, and the printers that write their equations as JAX: ``jaxcode`` knows the experiment's own functions, ``realign_render`` writes them inline, so what is computed again after the solve stands alone."""
    model = experiment.dynamics
    user_functions = {str(name): str(name) for name in experiment.functions or {}}

    def jaxcode(expr, params=None, dims=None, laid_axes=None):
        return render_expression(
            expr, format="jax", user_functions=user_functions, parameters=params, dims=dims, laid_axes=laid_axes
        )

    return {
        "model": model,
        "integration": experiment.integration,
        "network": experiment.network,
        "user_functions": user_functions,
        "jaxcode": jaxcode,
        "realign_render": lambda obj: model.render_equation(obj, format="jax", inline_functions=True),
    }


def state_layout(experiment, model) -> dict[str, Any]:
    """The slots of the state and of what a run records.

    A model of several modes folds the mode axis into the state axis: ``state_names`` is the solver's flat (variable, mode) order and ``var_names`` the variables themselves, which name the result's variable axis; ``state_rows`` is the first slot of each. ``output_idx`` are the channels a single run presents, and ``cell_indices`` those a sweep cell without an observable returns, the model's outputs where it declares any. ``state_only_aux`` are the recorded auxiliaries computed again from the states after the solve, of a model of one mode alone, and ``state_only_derived`` what they are built from, in the order to compute it.
    """
    n_modes, state_names, _ = get_mode_layout(model)
    if n_modes > 1:
        # The test configuration in pyproject filters this message by "number_of_modes=" and "EXPERIMENTAL".
        warnings.warn(
            f"number_of_modes={n_modes} (mode-coupled model '{getattr(model, 'name', '?')}') "
            "on the tvboptim backend is EXPERIMENTAL: the per-node mode axis is folded into "
            "the state axis (each variable occupies n_modes scalar slots). Validated against "
            "TVB to machine precision for the Stefanescu-Jirsa ReducedSet models; other "
            "multi-mode coupling topologies may not be faithful. Use the tvb backend for "
            "reference results.",
            stacklevel=2,
        )
    model_output_indices, model_output_names = resolve_model_output_indices(model, experiment)
    output_idx, output_names, record_subset = get_output_channels(model, experiment)
    state_only_aux = state_only_recorded_aux(model, experiment) if n_modes == 1 else []
    lowest, highest, has_state_bounds = get_state_bounds(model)
    return {
        "state_names": state_names,
        "state_rows": {name: state_names.index(name if n_modes == 1 else f"{name}__mode0") for name in model.state_variables},
        "var_names": list(model.state_variables),
        "param_names": [parameter.name for parameter in model.parameters.values()],
        "has_model_output": bool(getattr(model, "output", None)),
        "model_output_names": model_output_names,
        "recorded_variable_names": get_recorded_variable_names(model, experiment)[2],
        "output_idx": output_idx,
        "output_channel_names": output_names,
        "record_subset": record_subset,
        "state_only_aux": state_only_aux,
        "state_only_derived": state_only_derived_var_names(model) if state_only_aux else [],
        "cell_indices": model_output_indices or output_idx,
        "cell_names": model_output_names if model_output_indices else output_names,
        "has_state_bounds": has_state_bounds,
        "state_bounds_lo_str": format_bounds_array(lowest, "jax"),
        "state_bounds_hi_str": format_bounds_array(highest, "jax"),
        "noise_cov": get_noise_covariance(model, experiment),
    }
