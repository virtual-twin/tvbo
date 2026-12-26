"""The solver, the network, the window and the device of a tvboptim program."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from tvbo.generate.backends.tvboptim.adapter import solver_source
from tvbo.generate.backends.tvboptim.analyses import resolve_solver_kwargs
from tvbo.generate.backends.tvboptim.device import jax_platform
from tvbo.generate.backends.tvboptim.graph import weight_transform_codegen
from tvbo.generate.backends.tvboptim.noise import one_noise_sigma
from tvbo.specify.units import time_unit_of, unit_to_si_factor
from tvbo.specify.units.declared import stated_labels


def solver_settings(experiment, integration, settle) -> dict[str, Any]:
    """The solver, its step and its arguments. ``warmstart_solver_kwargs`` are those of a forward scan, which honours ``coupling_evaluation`` and takes none of the arguments a gradient needs, and ``time_si_factor`` the seconds of one unit of the integration's time, which puts a frequency on a physical axis."""
    method = integration.method or "euler"
    solver_import, solver_class = solver_source(method, integration)
    time_unit = time_unit_of(integration, experiment)
    per_stage = str(getattr(integration, "coupling_evaluation", None)) == "per_stage"
    return {
        "solver_import": solver_import,
        "solver_class": solver_class,
        "dt": settle["dt"],
        "time_unit": time_unit,
        "time_si_factor": unit_to_si_factor(time_unit),
        "solver_kwargs_str": resolve_solver_kwargs(integration, settle["dt"]),
        "warmstart_solver_kwargs": "recompute_coupling_per_stage=True" if per_stage else "",
    }


def noise_settings(experiment, model, noise_cov) -> dict[str, Any]:
    """The noise that drives the states, from the experiment's one reader of amplitudes and targets: the standard deviation of each state's Wiener increment per step, and the states with a positive one.

    A covariance over the state axis mixes the axis the amplitude varies along, where ``L diag(sigma)`` is not the declared ``diag(sigma) C diag(sigma)``, so the amplitudes are folded into it (``noise_cov_fold``) and every state is driven at unit amplitude.
    """
    driven = experiment.noise_driven
    fold = bool(noise_cov) and str(noise_cov["axis"]) == "state"
    return {
        "noise_sigma_per_state": experiment.noise_sigma_array.tolist(),
        "noise_sigma_targeted": list(driven.values()),
        "has_noise": bool(driven),
        "noise_cov_fold": fold,
        "noise_sigma_value": 1.0 if fold else one_noise_sigma(driven),
        "noise_targets": list(model.state_variables) if fold else list(driven),
    }


def network_settings(network) -> dict[str, Any]:
    """The size of the network, its conduction speed as a number and as the program spells it, which defines no `inf`, and its ``transforms:``, which the program applies to the raw weights."""
    speed = getattr(network, "conduction_speed", None)
    speed = 1.0 if speed is None else float(getattr(speed, "value", speed))
    code, constants, needs_lengths, needs_network = weight_transform_codegen(network)
    reads_run_data = hasattr(network, "sourced_transform_arguments") and bool(network.sourced_transform_arguments("weight"))
    return {
        "n_nodes": getattr(network, "number_of_nodes", None) or getattr(network, "number_of_regions", 1),
        "built_speed": speed,
        "conduction_speed": "jnp.inf" if speed == float("inf") else speed,
        "weight_transform_jax": code,
        "weight_transform_const_env": constants,
        "weight_transform_needs_lengths": needs_lengths,
        "weight_transform_needs_network": needs_network,
        "has_weight_transforms": bool(code),
        "weight_transform_distances_arg": "distances=distances, " if needs_lengths else "",
        "weight_transform_network_arg": "transform_network=transform_network, " if needs_network else "",
        "weight_transform_reads_run_data": reads_run_data,
    }


def network_files(experiment, network) -> dict[str, Any]:
    """The BIDS folder a script that runs on its own loads the network from, resolved against the file the experiment was read from, with the measures it asks for, None where the network names none; the region labels it states, and the arrays it reads from files staged beside the script."""
    folder = network.bids_dir
    if folder is not None:
        source = getattr(experiment, "_source_file", None)
        folder = str((Path(source).parent if source and not Path(folder).is_absolute() else Path()).joinpath(folder).resolve())
    return {
        "bids_dir": folder,
        "bids_measures": {
            slot: list(measures)
            for slot in ("structural_measures", "observational_measures")
            if (measures := getattr(network, slot))
        },
        "stated_labels": stated_labels(experiment),
        "staged_arrays": experiment.staged_arrays(),
    }


def window_settings(integration, settle, has_noise) -> dict[str, Any]:
    """The measured window *settle* resolved, and how the noise of a scan is drawn.

    A measured scan opens at ``scan_t0``, zero: the settle is a scan of its own over ``(-transient_time, 0]`` that hands its endpoint on, so no gradient reaches into it. The run and every scan at its parameters share one settle, a swept cell settles at its own values. ``noise_draw`` chooses the realisation, which tvboptim ties to blocking: with a block grain each block's noise is drawn from its own key, without one the whole array at once. A settle keeps only its tail (``settle_folds``, in blocks of ``settle_block``) wherever blocking cannot change it: on the grain its noise is drawn on anyway, or with no noise to draw.
    """
    if not integration.duration:
        raise ValueError("a tvboptim program needs integration.duration")
    block_size = int(getattr(integration, "block_size", None) or 1000)
    blocked = str(getattr(integration, "noise_draw", None) or "fused") == "blocked"
    solver_block = repr(block_size) if blocked else "None"
    settle_folds = blocked or not has_noise
    return {
        "t1_default": settle["duration"],
        "transient_time": settle["transient_time"],
        "has_transient": settle["transient_time"] > 0,
        "scan_t0": 0.0,
        "n_transient": settle["n_transient"],
        "solver_block": solver_block,
        "settle_folds": settle_folds,
        "settle_block": repr(block_size) if settle_folds else solver_block,
    }


def execution_settings(experiment) -> dict[str, Any]:
    """Workers, precision and device of the run, and ``timed``, which writes the call of a part of it: through the run's own record (`tvbo.run.timing.RunTiming`) where ``execution.timing`` asks for its time, else as it is."""
    execution = experiment.execution
    accelerator = str(getattr(execution, "accelerator", None) or "auto")
    precision = str(getattr(execution, "precision", None) or "float64")
    timing = getattr(execution, "timing", None)

    def timed(part, call, read=""):
        return f"_TIMING.run({part!r}, lambda: {call}{read})" if timing else call

    return {
        "n_workers": int(getattr(execution, "n_workers", None) or 1),
        "enable_x64": precision == "float64",
        "accelerator": accelerator,
        "jax_platform": jax_platform(accelerator),
        "settle_seed": getattr(experiment.run_noise, "settle_seed", None),
        "timing": timing,
        "timed": timed,
    }
