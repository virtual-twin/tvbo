"""The axes of an exploration: what each binds in a tvboptim program, and the points it takes there."""

from __future__ import annotations

import importlib
import re
from typing import Any

from tvbo.generate.backends.tvboptim.graph import bypasses_grid
from tvbo.generate.backends.tvboptim.keypaths import network_leaf_is_matrix
from tvbo.generate.backends.tvboptim.noise import refuse_seed_outside_key_range
from tvbo.generate.backends.tvboptim.starts import refuse_axis_on_parameter_start, refuse_unknown_axis_parameter
from tvbo.specify.elaboration.exploration import axis_scope, axis_values, domain_values
from tvbo.specify.elaboration.values import range_point_count
from tvbo.specify.records import as_list, keyed_items, value_of


def sweep_axes(exploration, known) -> list[dict[str, Any]]:
    """The axes of *exploration*, in the order it declares them, under what the program has *known* so far.

    Each says what it binds: its declared reference (``label``) and the ``scope`` that names, the ``path`` of the state leaf the program writes, the ``name`` its variables carry, the ``owner`` of a coupling's or external input's parameter, the ``row`` of the state variable whose initial value it is, and the statistic that collapses it (``reduce``). Its points are ``values`` with their count ``n``, a range (``lo``, ``hi``, ``n``), or an array the program makes at run time (``builder_expr``); an axis whose points are a recorded branch has none (``is_branch``). A parameter with a value per node is swept by one axis per node, numbered by ``element_idx``. A field an axis has no use for is None.
    """
    return [axis for declared in as_list(exploration.space) for axis in _resolved(declared, exploration, known)]


def axis_label(axis: dict[str, Any]) -> str:
    """The name of *axis* in the result: its declared reference, and the node it sweeps where a parameter has a value per node."""
    return axis["label"] if axis["element_idx"] is None else f"{axis['label']}[{axis['element_idx']}]"


def axis_slot(axis: dict[str, Any]) -> str:
    """The leaf of the program's state *axis* sweeps: its path, or a scalar slot beside it for one node of an array, which each cell writes into the array before it runs."""
    if axis["element_idx"] is None:
        return axis["path"]
    owner, _, leaf = axis["path"].rpartition(".")
    return f"{owner}._{leaf}_el{axis['element_idx']}"


def axis_count(axis: dict[str, Any]) -> str:
    """The emitted count of the points of *axis*, a range, which a run can set by name (``n_<axis>``)."""
    option = f"n_{axis['name']}" if axis["element_idx"] is None else f"n_{axis['name']}_{axis['element_idx']}"
    return f"kwargs.get({option!r}, {axis['n']})"


def builder_modules(explorations) -> set[str]:
    """The modules of the callables that build an axis of *explorations* when the program runs; the seeds of a seed axis are built with the program."""
    return {
        str(axis.builder.callable.module)
        for exploration in explorations
        for axis in as_list(exploration.space)
        if axis.builder is not None and str(axis.parameter) != "execution.random_seed"
    }


def _resolved(axis, exploration, known) -> list[dict[str, Any]]:
    """The one axis *axis* is in the program, or one per node."""
    reference, referenced = str(axis.parameter), axis_values(axis) is not None
    stated = referenced or axis.builder is not None or axis.domain or axis.explored_values or axis.element_domains
    if not stated and not known.from_experiment_branch:
        raise ValueError(
            f"exploration axis requires domain, explored_values, values, element_domains, or builder for {reference} (or initial_state source_point='branch', which supplies the axis values)"
        )
    bound = _binding(axis, reference, known)
    if not stated:
        return [bound | {"is_branch": True}]
    if bound["scope"] == "execution":
        return [bound | _seeds(axis, exploration, known)]
    if referenced:
        return [bound | {"builder_expr": f"_bdv({reference!r})", "referenced": True}]
    if axis.builder is not None:
        return [bound | {"builder_expr": _builder_call(axis)}]
    if bound["scope"] == "dynamics" and "n_nodes" in known.dyn_param_shapes.get(bound["name"], ""):
        return [bound | own for own in _points_per_node(axis, known.n_nodes)]
    return [bound | _points(reference, axis.domain, axis.explored_values)]


def _binding(axis, reference: str, known) -> dict[str, Any]:
    """What *axis* binds, refused where nothing in the program reads it or something else writes it."""
    scope, owner, leaf = axis_scope(
        reference, couplings=known.all_couplings, external=known.external_input_parameters, model=known.model
    )
    if scope is None:
        raise ValueError(
            f"exploration axis '{reference}': unknown scope '{owner}'. The reserved scopes are 'noise.', 'network.', 'initial_conditions.' and 'execution.random_seed'; "
            f"otherwise a dotted parameter names this experiment's dynamics ('{known.model.name}'), one of its couplings ({_listed(known.all_couplings)}), "
            f"or one of its external inputs ({_listed(known.external_input_parameters)})."
        )
    path = known.parameter_keypath(reference)
    _REFUSALS[scope](reference, owner, leaf, path, known)
    reduce = axis.reduce
    edge_leaf = path.removeprefix("graph.") if scope == "network" else None
    return {
        "name": re.sub(r"\W", "_", leaf),
        "label": reference,
        "scope": scope,
        "path": path,
        "owner": known.coupling_state_key(owner) if scope == "coupling" else owner if scope == "external" else None,
        "row": known.state_rows[leaf] if scope == "initial_conditions" else None,
        "element_idx": None,
        **dict.fromkeys(("values", "lo", "hi", "n", "builder_expr", "across", "whole", "clock_factor")),
        "referenced": False,
        "is_branch": False,
        **(_edge_wraps(edge_leaf, known.leaf_clock_factor) if network_leaf_is_matrix(edge_leaf) else {}),
        "reduce": None if reduce is None else str(reduce.statistic or "mean"),
    }


def _edge_wraps(leaf: str, clock_factors: dict) -> dict[str, str]:
    """The emitted wraps that turn a point of an axis on the per-edge *leaf* into the matrix the leaf holds: of a scalar, written across the edges, which leaves the axis 1-D (``across``), and of a whole matrix (``whole``). Either is put on the integration's clock where the leaf's own unit is another (``clock_factor``)."""
    factor = clock_factors.get(leaf, 1.0)
    if factor == 1.0:
        return {"across": "_across_edges", "whole": "None"}
    return {"across": f"_{leaf}_across_edges", "whole": f"_{leaf}_on_clock", "clock_factor": factor}


def _listed(names) -> str:
    return ", ".join(sorted(names)) if names else "none declared"


def _refuse_noise(reference, owner, leaf, path, known) -> None:
    refuse_noise_without_one_amplitude(f"exploration axis '{reference}'", known)


def refuse_noise_without_one_amplitude(subject: str, known) -> None:
    """Refuse *subject*, which sets the noise amplitude of the run, where the experiment declares no noise or drives its states at several.

    Raises:
        ValueError: Naming *subject* and which of the two it is.
    """
    if not known.has_noise:
        raise ValueError(
            f"{subject}: this experiment declares no noise, so there is no amplitude to vary. Declare a noise sigma on a state variable (or on the integration) to vary it."
        )
    if len(set(known.noise_sigma_targeted)) > 1:
        raise ValueError(
            f"{subject}: this experiment declares a HETEROGENEOUS noise amplitude ({known.noise_sigma_per_state}), and one scalar would overwrite that whole per-state profile: "
            "every targeted state would be driven at the same amplitude, silently answering a different question than the one declared. Vary a scale factor, or declare one sigma shared by every targeted state variable."
        )


def _refuse_network(reference, owner, leaf, path, known) -> None:
    if path == "graph.weights" and known.edge_parameter_starts:
        raise ValueError(
            f"exploration axis '{reference}': a parameter of this experiment draws one value per connection on the network's edges, "
            "and a swept weight matrix could change which entries are edges from cell to cell. Drop the axis, or declare the parameter without a distribution."
        )


def _refuse_initial_condition(reference, owner, leaf, path, known) -> None:
    if leaf not in known.model.state_variables:
        raise ValueError(
            f"exploration axis '{reference}': unknown state variable '{leaf}' (state variables: {', '.join(known.model.state_variables)})."
        )
    if leaf in known.sv_distribution_info:
        raise ValueError(
            f"exploration axis '{reference}': state variable '{leaf}' also declares a distribution, which resamples its initial value per run and would overwrite the swept value. "
            "Drop the distribution to sweep the initial condition deterministically, or drop the axis to keep the stochastic n_trials ensemble."
        )


def _refuse_coupling(reference, owner, leaf, path, known) -> None:
    refuse_unknown_axis_parameter(reference, f"coupling '{owner}'", leaf, known.all_couplings[owner].parameters or {})
    refuse_axis_on_parameter_start(reference, "coupling", owner, leaf, known.parameter_start_groups)


def _refuse_external(reference, owner, leaf, path, known) -> None:
    refuse_unknown_axis_parameter(reference, f"external input '{owner}'", leaf, known.external_input_parameters[owner])


def _refuse_execution(reference, owner, leaf, path, known) -> None:
    refuse_unknown_axis_parameter(reference, "the execution", leaf, ("random_seed",))


def _refuse_dynamics(reference, owner, leaf, path, known) -> None:
    refuse_unknown_axis_parameter(reference, f"the dynamics '{known.model.name}'", leaf, known.param_names)
    refuse_axis_on_parameter_start(reference, "dynamics", None, leaf, known.parameter_start_groups)


_REFUSALS = {
    "noise": _refuse_noise,
    "network": _refuse_network,
    "initial_conditions": _refuse_initial_condition,
    "coupling": _refuse_coupling,
    "external": _refuse_external,
    "execution": _refuse_execution,
    "dynamics": _refuse_dynamics,
}
"""For each scope of `tvbo.specify.elaboration.exploration.axis_scope`, what raises where an axis in it cannot be swept."""


def _points(reference: str, domain, listed) -> dict[str, Any]:
    """The points *listed*, else those *domain* spans: a range the program lays out itself, or its values where they are spaced by their logarithm."""
    if not listed:
        if domain is None or domain.lo is None or domain.hi is None:
            raise ValueError(f"exploration axis '{reference}' requires explored_values or a domain with lo and hi")
        if not domain.log_scale:
            return {"lo": float(domain.lo), "hi": float(domain.hi), "n": range_point_count(domain)}
        listed = domain_values(domain)
    return {"values": [float(value) for value in listed], "n": len(listed)}


def _points_per_node(axis, n_nodes: int) -> list[dict[str, Any]]:
    """The points of each node *axis* sweeps: its own domain, which names its node or takes the node at its position, else the shared points. A node with neither keeps its declared value."""
    own = {
        position if domain.element is None else domain.element: domain
        for position, domain in enumerate(axis.element_domains or [])
    }
    shared = axis.explored_values or axis.domain
    points = []
    for node in range(n_nodes):
        if node not in own and not shared:
            continue
        domain = own.get(node, axis.domain)
        listed = (own[node].explored_values if node in own else None) or axis.explored_values
        points.append({"element_idx": node, **_points(f"{axis.parameter}[{node}]", domain, listed)})
    return points


def _seeds(axis, exploration, known) -> dict[str, Any]:
    """The seeds of a seed axis, each of which keys every cell's noise and draws, so the cells are an ensemble.

    Raises:
        ValueError: Nothing in the program reads the seed, so every cell would be the same, or one is no 32-bit unsigned integer.
    """
    where = f"exploration {str(exploration.name)!r}"
    unread = not (known.has_noise or known.seeded_parameter_starts or known.seeded_initial_states)
    if unread or bypasses_grid(known.experiment, exploration):
        why = (
            "this experiment's integration declares no noise (every state's sigma is 0) and draws no parameter or initial state under the run's seed"
            if unread
            else f"this exploration's body (strategy {str(exploration.strategy or 'grid')!r}) never reaches the per-cell grid binding that applies the seed"
        )
        raise ValueError(
            f"exploration axis 'execution.random_seed' has no consumer in {where}: the seed keys the solver's noise and every draw that follows the run's seed, but {why}, so every cell would produce an identical result. "
            "Either make the seed reachable (give the integration noise, and use the default grid strategy), or drop the axis and vary the ensemble through a mechanism that does apply here "
            "(e.g. Exploration.n_trials with a StateVariable.distribution for an initial-condition ensemble)."
        )
    if axis.builder is not None:
        seeds = _built_seeds(axis.builder)
    elif axis.explored_values:
        seeds = axis.explored_values
    else:
        first = int(axis.domain.lo or 0)
        seeds = range(first, first + range_point_count(axis.domain))
    seeds = [int(seed) for seed in seeds]
    for seed in seeds:
        refuse_seed_outside_key_range(seed, f"{where}: execution.random_seed")
    return {"values": seeds, "n": len(seeds)}


def _built_seeds(builder) -> list:
    """The seeds the callable of *builder* gives, called here because the program is written with them."""
    arguments = dict(keyed_items(builder.arguments, "arguments"))
    late = [str(name) for name, argument in arguments.items() if _read_at_run_time("", name, argument)]
    if late:
        raise ValueError(
            f"exploration axis 'execution.random_seed' has a builder whose argument(s) {late} resolve at run time, but the seed values are baked into the grid at codegen. "
            "Give the builder literal arguments, or state the seeds with `explored_values:`/`domain:`."
        )
    build = getattr(importlib.import_module(builder.callable.module), builder.callable.name)
    return build(**{str(name): value_of(argument) for name, argument in arguments.items()})


def _builder_call(axis) -> str:
    """The emitted call of the callable that builds the points of *axis*."""
    build = axis.builder.callable
    if build is None or not build.module or not build.name:
        raise ValueError(f"builder for exploration axis '{axis.parameter}' requires callable: {{name, module}}")
    arguments = [
        f"{name}={_read_at_run_time(axis.parameter, name, argument) or repr(value_of(argument))}"
        for name, argument in keyed_items(axis.builder.arguments, "arguments")
    ]
    return f"{build.module}.{build.name}({', '.join(arguments)})"


def _read_at_run_time(axis, name, argument) -> str | None:
    """The emitted read of a builder *argument* that only a run holds, an array of another experiment (``used:``) or an observation of the base run; None for a literal."""
    if getattr(argument, "used", None) is not None:
        return f"_bdv({f'{axis}::{name}'!r})"
    value = value_of(argument)
    if isinstance(value, str) and "observations." in value:
        return f"_bov({value.split('observations.', 1)[1]!r})"
    return None
