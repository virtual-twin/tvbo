"""The parameters and states of a model as a tvboptim program declares them, and where they start."""

from __future__ import annotations

from typing import Any

from tvbo.generate.backends.tvboptim.graph import restarts_over_a_branch
from tvbo.generate.backends.tvboptim.literals import get_param_info, materialise_lazy_params, render_jax_default
from tvbo.generate.backends.tvboptim.noise import refuse_seed_outside_key_range
from tvbo.generate.backends.tvboptim.starts import draw_expression, resolve_parameter_starts, stochastic_moments
from tvbo.specify.elaboration.distributions import (
    distribution_family,
    initial_state_distribution,
)
from tvbo.specify.elaboration.nodes import get_node_param_overrides, get_node_state_overrides
from tvbo.specify.elaboration.shapes import dynamics_sizes, shape_code


def dynamics_parameters(experiment, model, dfun, network, all_couplings, n_nodes, state_names) -> dict[str, Any]:
    """The model's parameters and initial states, and the values nodes set of their own, which make a parameter an array over the nodes.

    A size of a declared shape is no parameter of the program, and one drawn over time (``distribution.axis: time``) is handed in after ``prepare()`` as an array read per step, so ``stochastic_param_info`` holds it apart. The ``lazy`` entries are the parameters read from a file or made by a producer, a coupling's among them.
    """
    _, defaults, shapes = get_param_info(model.parameters)
    node_values = get_node_param_overrides(network, n_nodes, defaults)
    coupling_lazy = {
        name: materialise_lazy_params(getattr(coupling, "parameters", None), experiment)
        for name, coupling in all_couplings.items()
    }
    return {
        "dyn_param_names": list(dfun.defaults),
        "dyn_param_defaults": defaults,
        "dyn_param_shapes": {**shapes, **{name: "(n_nodes,)" for name in node_values if name not in shapes}},
        "dyn_sizes": dynamics_sizes(model, experiment),
        "dyn_param_lazy": materialise_lazy_params(model.parameters, experiment),
        "coupling_param_lazy": coupling_lazy,
        "any_coupling_lazy": any(coupling_lazy.values()),
        "node_param_overrides": node_values,
        "node_state_overrides": get_node_state_overrides(network, n_nodes, state_names, list(dfun.initial_state)),
        "stochastic_param_info": {
            name: {
                **drawn,
                "default": 0.0 if model.parameters[name].value is None else float(model.parameters[name].value),
                "shape": str(model.parameters[name].shape or ""),
            }
            for name, drawn in dfun.drawn.items()
        },
    }


def starting_points(experiment, integration, parameter_keypath) -> dict[str, Any]:
    """Where a run starts from another: the ramp whose settled end is this run's initial state, each step settling for the run's own transient, or the recorded branch of a source run, at every point of which an analysis starts again as a cell of its own."""
    ramp = None
    initial_state = getattr(experiment, "initial_state", None)
    if str(getattr(initial_state, "method", None) or "") == "from_working_point":
        axis = initial_state.ramp
        if axis is None or not getattr(axis, "parameter", None):
            raise ValueError("initial_state.method=from_working_point requires ramp.parameter + ramp.domain")
        low, high = float(getattr(axis.domain, "lo", None) or 0.0), float(axis.domain.hi)
        ramp = {
            "path": parameter_keypath(axis.parameter),
            "lo": low,
            "hi": high,
            "n": int(getattr(axis.domain, "n", None) or round((high - low) / float(axis.domain.step)) + 1),
            "settle": max(float(getattr(integration, "transient_time", None) or 0.0), 0.0) or float(integration.duration),
        }
    return {"from_working_point": ramp, "from_experiment_branch": restarts_over_a_branch(experiment)}


def drawn_starts(
    experiment, model, all_couplings, coupling_feeds, state_rows, has_noise, random_seed, settle_seed, from_working_point
) -> dict[str, Any]:
    """The initial states a trial draws, and the parameters that state where their value starts, by a distribution over space or an equation, which `create_network()` and every cell of a seed axis compute with the same functions.

    ``seeded_parameter_starts`` and ``seeded_initial_states`` say what a seed axis draws anew without noise.

    Raises:
        ValueError: A seed that keys a draw does not fit the 32-bit unsigned integer the program casts it to.
    """
    initial_states = {
        name: {
            **initial_state_distribution(state, random_seed),
            "idx": state_rows[name],
        }
        for name, state in model.state_variables.items()
        if getattr(state, "distribution", None)
    }
    inputs = {name: [key for key, feed in coupling_feeds.items() if feed.coupling == name] for name in all_couplings}
    groups = resolve_parameter_starts(experiment, random_seed, couplings=all_couplings, coupling_inputs=inputs)
    names = {
        (group["owner_kind"], group["owner"] if group["owner_kind"] == "coupling" else None): set(group["names"])
        for group in groups
    }
    if has_noise or any(group["run_key"] for group in groups):
        refuse_seed_outside_key_range(random_seed, "execution.random_seed")
    if has_noise and settle_seed is not None:
        refuse_seed_outside_key_range(settle_seed, "the settle_seed of the noise")
    return {
        "sv_distribution_info": initial_states,
        "parameter_start_groups": groups,
        "parameter_start_names": names,
        "seeded_parameter_starts": any(group["seeded"] for group in groups),
        "seeded_initial_states": from_working_point is None and any(not s["own_seed"] for s in initial_states.values()),
        "edge_parameter_starts": any(group["edges"] for group in groups),
        "trial_parameter_starts": any(group["trial"] for group in groups),
        "start_seed_arg": "random_seed=kwargs.get('random_seed'), " if groups else "",
    }


def built_parameters(
    all_couplings,
    dyn_param_names,
    dyn_param_defaults,
    dyn_param_shapes,
    dyn_sizes,
    dyn_param_lazy,
    coupling_param_lazy,
    node_param_overrides,
    parameter_start_names,
    stochastic_param_info,
) -> dict[str, Any]:
    """What `create_network()` gives each parameter of the dynamics (``dynamics_values``) and of each coupling (``coupling_values``), by name: its drawn or computed start, the values nodes set, the array read from its store, or its declared number, filled to its shape. ``run_draws`` are the noises a single run injects, by the parameter each is."""

    def value(name, owner, starts, lazy, shape, default):
        if name in starts:
            return f"_{owner}_starts['{name}']"
        if name in lazy:
            return f"_load_param({lazy[name][0]!r}, {lazy[name][1]!r})"
        return render_jax_default(default) if shape is None else f"jnp.full({shape}, {default})"

    def shape_of(name):
        shape = dyn_param_shapes.get(name)
        return shape_code(shape, dyn_sizes) if shape is not None and dyn_sizes else shape

    starts = parameter_start_names.get(("dynamics", None), ())
    dynamics = {
        name: value(name, "dynamics", starts, dyn_param_lazy, shape_of(name), dyn_param_defaults.get(name, 1.0))
        for name in dyn_param_names
    }
    set_by_nodes = {
        name: f"jnp.array([{', '.join(map(str, values))}])"
        for name, values in node_param_overrides.items()
        if name in dynamics and name not in starts
    }
    couplings = {}
    for key, coupling in all_couplings.items():
        names, defaults, shapes = get_param_info(getattr(coupling, "parameters", None))
        starts = parameter_start_names.get(("coupling", key), ())
        lazy = coupling_param_lazy[key]
        couplings[key] = {name: value(name, key, starts, lazy, shapes.get(name), defaults.get(name, 1.0)) for name in names}
    return {
        "dynamics_values": dynamics | set_by_nodes,
        "coupling_values": couplings,
        "run_draws": {
            name: noise_draw(name, info, "_subkey", "n_steps", "n_nodes") for name, info in stochastic_param_info.items()
        },
    }


def noise_draw(name: str, info: dict[str, Any], key: str, steps: str, nodes: str) -> str:
    """The emitted draw of the noise of the parameter *name* over the steps a run integrates, and per node where it has a value per node, under the emitted *key*.

    Raises:
        ValueError: Its distribution is none a program can draw.
    """
    family = distribution_family(info["dist"])
    if family is None:
        raise ValueError(
            f"parameter {name!r} is drawn over time from {info['dist']!r}, a distribution the tvboptim backend cannot draw"
        )
    shape = f"({steps}, {nodes})" if "n_nodes" in info["shape"] else f"({steps},)"
    mean, std = stochastic_moments(info)
    return draw_expression(family, key, shape, lo=info["lo"], hi=info["hi"], mean=mean, std=std)
