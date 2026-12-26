"""tvboptim adapter for tvbo.

Export (tvbo → tvboptim)

- :func:`to_tvboptim` — Network → tvboptim Network or DenseGraph / DenseDelayGraph
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from tvbo.adapters.base import (
    BaseAdapter,
    coupling_evaluation_in_effect,
    declared_node_count,
    dense_matrix,
    edge_needs,
    post_step_resets,
    refuse_model_events,
    refuse_observations,
    refuse_parameter_starts,
    refuse_trial_network,
    require_edge_attributes,
    run_seed,
)
from tvbo.adapters.smallscale.lowering import node_dynamics_name
from tvbo.utils import keyed_items, network_couplings, noise_sigmas, normalize_params

if TYPE_CHECKING:
    from tvbo.classes.network import Network

# Canonical integration method -> the tvboptim native solver, or the diffrax method `adaptive_solver` steps by. Keyed by the name `tvbo.utils.integration_method` resolves a recipe's spelling to, so the accepted spellings are written down once, for every backend, rather than once per template.
SOLVER_MAP = {
    "Euler": "Euler",
    "Heun": "Heun",
    "RungeKutta4thOrder": "RungeKutta4",
    "Dopri5": "Dopri5",
    "Tsit5": "Tsit5",
}


def solver_class(method) -> str:
    """The tvboptim solver class that integrates by *method*.

    Raises for a method tvboptim has no solver for. Falling back to ``Euler`` — which the templates this centralises each did — silently integrates a fourth-order recipe by a first-order scheme and reports the result as the recipe's own.
    """
    from tvbo.utils import integration_method

    canonical = integration_method(method)
    if canonical not in SOLVER_MAP:
        raise NotImplementedError(
            f"integration method {method!r} ({canonical}) has no tvboptim solver; it integrates by one of {sorted(SOLVER_MAP)}"
        )
    return SOLVER_MAP[canonical]


def tolerances(integration) -> dict[str, float]:
    """The error tolerances *integration* declares for an adaptive method, by the names `tvbo.classes.solver_wrappers.adaptive_solver` takes them under."""
    return {slot: float(BaseAdapter.declared_integration(integration, slot)) for slot in ("abs_tol", "rel_tol")}


def solver_source(method, integration) -> tuple[str, str]:
    """The import line and the solver class, as Python source, that integrate by *method*: tvboptim's own class for a fixed-step method, `tvbo.classes.solver_wrappers.adaptive_solver` at *integration*'s tolerances for an adaptive one."""
    name = solver_class(method)
    if BaseAdapter.is_fixed_step(method):
        return f"from tvboptim.experimental.network_dynamics.solvers import {name}", name
    arguments = ", ".join(f"{slot}={value!r}" for slot, value in tolerances(integration).items())
    return "from tvbo.classes.solver_wrappers import adaptive_solver", f"adaptive_solver({name!r}, {arguments})"


def solver_type(method, integration):
    """The solver class `solver_source` names, itself."""
    from tvboptim.experimental.network_dynamics import solvers

    from tvbo.classes.solver_wrappers import adaptive_solver

    name = solver_class(method)
    return getattr(solvers, name) if BaseAdapter.is_fixed_step(method) else adaptive_solver(name, **tolerances(integration))


class TvboptimAdapter(BaseAdapter):
    """What the tvboptim templates need, resolved in Python before they emit anything."""

    DELAY_CARRIERS = ("length", "delay")
    """Tract lengths build a ``DenseLengthGraph`` (delays = lengths / speed, differentiable); explicit per-edge delays build a ``DenseDelayGraph``."""

    READS_DECLARED_DELAYS = True
    """A network that states its delays (`Network.states_delays`) builds a delay graph over `Network.integrated_delays` (`graph_selection`)."""

    def resolve_couplings(self):
        """The network's couplings, one key per distinct coupling.

        tvbo can reach the same coupling under more than one name — the function's, a coupling-input key, an explicit ``CouplingInput.source`` — and tvboptim wants one key per object, so the aliases are collapsed against the model that names them.
        """
        from tvbo.templates.tvboptim.utils import normalize_coupling_aliases

        return normalize_coupling_aliases(dict(super().resolve_couplings()), getattr(self.experiment, "dynamics", None))

    def resolve_trajectory_observations(self) -> tuple[list, list]:
        """The observations the experiment's fit evaluates at each saved iterate, by name, and the sorted closure of observations they read, which is all an iterate traces.

        The saved iterates are simulated under one JAX map, so every observation in the closure has to trace, and one whose pipeline runs a host callable is refused. Whether the fit can be observed at its iterates at all is a property of the spec, checked by `SimulationExperiment._validate_trajectory_observations` here too, so a spec edited after loading is checked on every render.
        """
        from tvbo.templates.tvboptim.utils import observation_closure, pipeline_stage_is_host

        self.experiment._validate_trajectory_observations()

        fits = keyed_items(self.experiment.optimizations, "optimizations")
        names = [str(o) for o in (getattr(fits[0][1], "trajectory_observations", None) or [])] if fits else []
        observations = dict(keyed_items(self.experiment.observations, "observations"))
        closure = sorted(observation_closure(observations, names))
        host = sorted(
            {
                n
                for n in closure
                for stage in (getattr(observations.get(n), "pipeline", None) or [])
                if pipeline_stage_is_host(stage)
            }
        )
        if host:
            raise ValueError(
                f"trajectory_observations are mapped under JAX across the saved iterates, and {', '.join(host)} runs a host callable; observe a traceable observation instead."
            )
        return names, closure


def solver_weights(network, apply_transforms: bool = False, delayed: bool | None = None):
    """The weight matrix as the emitted tvboptim graph takes it: a BCOO when that graph is sparse and the network stores its weights sparse, a dense ``jnp`` array otherwise.

    The one place a scipy matrix becomes a JAX one on this path, so a csr companion reaches ``SparseGraph`` without ``toarray``. The run path asks for the raw weights because the emitted ``create_network`` applies the declared transforms; `to_tvboptim`, which builds the graph itself, asks for them applied. *delayed* is `emitted_graph`'s *has_delay*.
    """
    import jax.numpy as jnp
    from scipy import sparse

    from tvbo.templates.tvboptim.utils import emitted_graph

    matrix = network.matrix("weight", apply_transforms=apply_transforms)
    if sparse.issparse(matrix) and emitted_graph(network, delayed)[2] == "sparse":
        from jax.experimental.sparse import BCOO

        return BCOO.from_scipy_sparse(matrix.tocoo())
    return jnp.asarray(matrix.toarray() if sparse.issparse(matrix) else matrix, dtype=float)


def handed_network(namespace, network) -> dict:
    """The network argument the generated module's `create_network` takes, as every caller of the module hands it over.

    A weight transform whose callable takes `network` is called in process with the network it transforms (`Network._apply_transform`); the module's `create_network` then takes that object as `transform_network`, and it is decided by the module's own signature, so a frozen script decides what it is handed.

    Args:
        namespace: The executed tvboptim module.
        network: The experiment's `Network`.

    Returns:
        `{"transform_network": network}` when `create_network` takes it, an empty dict otherwise.
    """
    import inspect

    takes = "transform_network" in inspect.signature(namespace.create_network).parameters
    return {"transform_network": network} if takes else {}


def _build_graph(
    network: Network,
    delays: bool = True,
    max_delay: float | None = None,
    dt: float | None = None,
    time_unit: str | None = None,
):
    """Build a tvboptim graph from a tvbo Network, by what the network measures.

    - delays the network states (`Network.states_delays`: declared, or on its explicit edges) → a delay graph over `Network.integrated_delays`, dense or sparse as the weights are;
    - tract lengths present → ``DenseLengthGraph`` (delays = lengths / conduction_speed, so conduction speed is a live sweepable/differentiable leaf), the lengths scaled onto *time_unit* where the units of length and speed give another time (`Network.lengths_on_clock`);
    - no delays (or *delays* False) → ``DenseGraph``.

    ``max_delay`` sets the graph's ``max_delay_bound`` (static history-buffer size); ``None`` defaults it to the build-speed maximum delay. *dt* is the integration step and *time_unit* the clock it is in, which the declared delays are read with.
    """
    import jax.numpy as jnp
    from jax.experimental.sparse import BCOO
    from tvboptim.experimental.network_dynamics.graph import DenseGraph, SparseDelayGraph, SparseGraph
    from tvboptim.experimental.network_dynamics.graph.base import (
        DenseDelayGraph,
        DenseLengthGraph,
    )

    require_edge_attributes(
        network, "tvboptim", edge_needs(network, delay_carriers=TvboptimAdapter.DELAY_CARRIERS, delayed=delays)
    )
    weights = solver_weights(network, apply_transforms=True, delayed=bool(delays))
    labels = network.node_labels

    if not delays:
        if isinstance(weights, BCOO):
            return SparseGraph(weights, region_labels=labels)
        return DenseGraph(weights=weights, region_labels=labels)

    if network.states_delays():
        # The delays the network states, declared or on its edges.
        delay_matrix = jnp.nan_to_num(jnp.asarray(network.integrated_delays(dt, time_unit), dtype=float))
        if isinstance(weights, BCOO):
            return SparseDelayGraph(weights, delay_matrix, region_labels=labels, max_delay_bound=max_delay)
        return DenseDelayGraph(
            weights=weights,
            delays=delay_matrix,
            region_labels=labels,
            max_delay_bound=max_delay,
        )

    lengths = dense_matrix(network, "length")
    if lengths is not None and np.any(lengths > 0):
        lengths = jnp.asarray(network.lengths_on_clock(lengths, time_unit), dtype=float)
        cs = getattr(network, "conduction_speed", None)
        speed = float(getattr(cs, "value", cs)) if cs is not None else 3.0
        # Elementwise then max, as DenseLengthGraph measures it; the other order is a ULP short.
        if max_delay is not None:
            bound = max_delay
        elif speed > 0:
            bound = float(jnp.max(lengths / speed)) * (1.0 + 1e-4)
        else:
            bound = 0.0
        return DenseLengthGraph(
            weights=weights,
            lengths=lengths,
            speed=speed,
            region_labels=labels,
            max_delay_bound=bound,
        )

    return DenseGraph(weights=weights, region_labels=labels)


def _extract_noise(dynamics, noise=None):
    """The tvboptim noise on the state variables of *dynamics* that `tvbo.utils.noise_sigmas` gives a positive amplitude under the integration-level *noise*, or ``None`` where it drives none.

    One sigma drives them all (`one_noise_sigma`, which refuses different amplitudes, as the codegen templates do), applied to every state variable or to those driven alone; the noise is ``MultiplicativeNoise`` where a driven state variable's noise, its own else *noise*, declares ``additive: false``, else ``AdditiveNoise``.
    """
    driven = {name: sigma for name, sigma in noise_sigmas(dynamics, noise).items() if sigma > 0}
    if not driven:
        return None
    from tvboptim.experimental.network_dynamics.noise import AdditiveNoise, MultiplicativeNoise

    from tvbo.templates.tvboptim.utils import one_noise_sigma

    states = dynamics.state_variables
    apply_to = list(driven) if len(driven) < len(states) else None
    additive = all(getattr(getattr(states[name], "noise", None) or noise, "additive", True) is not False for name in driven)
    return (AdditiveNoise if additive else MultiplicativeNoise)(apply_to=apply_to, sigma=one_noise_sigma(driven))


def to_tvboptim(
    network: Network,
    delays: bool | None = None,
    return_type: str = "network",
    dynamics=None,
    coupling=None,
    noise=None,
    max_delay: float | None = None,
    interpolate_delays: bool = False,
    dt: float | None = None,
    time_unit: str | None = None,
    **kwargs,
):
    """Export a tvbo Network to a tvboptim Network or graph object.

    When *dynamics* / *coupling* are not provided explicitly, they are auto-extracted from ``network.dynamics`` and ``network.coupling`` using each object's ``.execute('tvboptim')`` method.

    Parameters
    ----------
    network : Network
        tvbo Network instance with weights (and optionally lengths) matrices.
    delays : bool or None, default=None
        Whether to include delay matrices in the graph. When ``None`` (default), auto-inferred from ``network.coupling``: uses delays only when at least one coupling has ``delayed=True``.
    return_type : str, default="network"
        ``"network"`` — return a full ``tvboptim.experimental.network_dynamics.Network`` (requires *dynamics* and *coupling*).
        ``"graph"`` — return only the ``DenseGraph`` / ``DenseDelayGraph``.
    dynamics : AbstractDynamics, optional
        tvboptim dynamics instance. If not given, auto-extracted from ``network.dynamics``.
    coupling : AbstractCoupling | dict, optional
        tvboptim coupling instance(s). If not given, auto-extracted from ``network.coupling``.
    noise : AbstractNoise, optional
        tvboptim noise instance. Optional.
    max_delay : float, optional
        Concrete upper bound on the delay, forwarded to ``DenseDelayGraph`` to size the static history buffer. Pass it when the delays are meant to vary differentiably (e.g. ``delays = lengths / speed`` with ``speed`` optimised) so the buffer length stays static while the delays may be JAX tracers. When ``None``, derived from the concrete delays.
    interpolate_delays : bool, default=False
        When True, enable linear interpolation between bracketing history steps on every delayed coupling, making the coupling differentiable w.r.t. the continuous delay (and hence conduction speed). Works with each of tvboptim's buffer strategies (``"roll"``, ``"circular"``, ``"preallocated"``).
    dt : float, optional
        The integration step of the run the network is built for.
    time_unit : str, optional
        The clock *dt* is in. A network that declares its delays is read with both (`Network.integrated_delays`).
    **kwargs
        Extra keyword arguments forwarded to the tvboptim ``Network`` constructor.

    Returns:
    -------
    Network or DenseGraph or DenseDelayGraph
    """
    # Auto-infer delays from coupling metadata if not specified
    if delays is None:
        delays = any(getattr(coup_obj, "delayed", False) for coup_obj in network_couplings(network).values())

    if delays:
        from tvbo.templates.tvboptim.utils import refuse_interpolated_delay_function

        refuse_interpolated_delay_function(network, every_coupling=interpolate_delays)
    graph = _build_graph(network, delays=delays, max_delay=max_delay, dt=dt, time_unit=time_unit)

    if return_type == "graph":
        return graph

    # Auto-extract dynamics from network if not provided
    if dynamics is None and hasattr(network, "dynamics") and network.dynamics:
        dyn_key = next(iter(network.dynamics))
        dyn_obj = network.dynamics[dyn_key]
        dynamics = dyn_obj.execute("tvboptim")
    else:
        dyn_obj = None

    # CouplingInput.source remaps function keys to CI keys, then name matching, then position.
    if coupling is None and network_couplings(network):
        coup_dict = {key: coup_obj.execute("tvboptim") for key, coup_obj in network_couplings(network).items()}
        if dynamics is not None and hasattr(dynamics, "COUPLING_INPUTS"):
            ci_keys = set(dynamics.COUPLING_INPUTS.keys())
            func_keys = list(coup_dict.keys())

            # Build func_name → ci_name mapping from source attribute
            remap = {}
            if dyn_obj is not None and hasattr(dyn_obj, "coupling_inputs") and dyn_obj.coupling_inputs:
                for ci_name, ci_obj in dyn_obj.coupling_inputs.items():
                    src = getattr(ci_obj, "source", None)
                    if src and src in coup_dict:
                        remap[src] = ci_name

            if remap:
                # Apply explicit source remapping
                coupling = {}
                for fk, fv in coup_dict.items():
                    ci_name = remap.get(fk, fk)
                    coupling[ci_name] = fv
            elif set(func_keys) <= ci_keys:
                # Names already match COUPLING_INPUTS
                coupling = coup_dict
            else:
                # Positional fallback
                coupling = list(coup_dict.values())
        else:
            coupling = coup_dict

    if dynamics is None or coupling is None:
        raise ValueError(
            "dynamics and coupling are required for return_type='network'. "
            "Set network.dynamics/coupling, pass them as kwargs, "
            "or use return_type='graph' for just the graph."
        )

    # Auto-extract noise from dynamics state variables if not provided
    if noise is None and dyn_obj is not None:
        noise = _extract_noise(dyn_obj)

    # Linear history interpolation makes d(state)/d(delay) informative, so speed is optimisable.
    if interpolate_delays:
        _is_collection = isinstance(coupling, (dict, list, tuple))
        _coups = [c for _, c in keyed_items(coupling, "coupling")] if _is_collection else [coupling]
        for _c in _coups:
            if hasattr(_c, "history_interpolation"):
                _c.history_interpolation = "linear"

    from tvboptim.experimental.network_dynamics import Network as TvboptimNetwork

    return TvboptimNetwork(
        dynamics=dynamics,
        coupling=coupling,
        graph=graph,
        noise=noise,
        **kwargs,
    )


# Heterogeneous networks (different dynamics per node on one shared connectome)


def is_heterogeneous(experiment) -> bool:
    """True when the experiment's nodes run more than one distinct dynamics.

    The trigger for the heterogeneous tvboptim path: a homogeneous experiment (one model on every node) uses :func:`to_tvboptim`, a heterogeneous one :func:`to_heterogeneous_network`. Delegates to the adapter-layer predicate every codegen backend already uses, so this path agrees with them about the nodes that declare no ``dynamics`` and fall back to the experiment's.
    """
    from tvbo.adapters.base import BaseAdapter

    return BaseAdapter(experiment).is_heterogeneous()


def _source_readout(source_var, state_names, group_name):
    """Map an ``Edge.source_var`` to a ``SignalRoute`` source (a state name).

    P1 supports state variables, including the ``<state>_out`` spelling (the node's coupling-source value, which for a plain neural mass equals the state). A ``source_var`` that names a derived/output variable — one that depends on the node's coupling input, e.g. a relay's ``r_eff`` — needs the upstream readout-signature change and is deferred (see plan problem #2).
    """
    states = tuple(state_names)
    if source_var is None:
        return states[0]
    name = source_var
    if name.endswith("_out") and name[:-4] in states:
        name = name[:-4]
    if name in states:
        return name
    raise NotImplementedError(
        f"source_var {source_var!r} on group {group_name!r} is not a state "
        f"variable {states}. Derived/output readouts (whose value depends on the "
        f"node's coupling input) need the upstream SignalRoute readout-signature "
        f"change."
    )


def _target_input(target_var, dyn_optim, group_name):
    """Map an ``Edge.target_var`` to a ``SignalRoute`` target coupling-input name."""
    inputs = tuple(dyn_optim.COUPLING_INPUTS)
    if not inputs:
        raise ValueError(f"target group {group_name!r} declares no coupling inputs")
    if target_var is None:
        return inputs[0]
    if target_var in inputs:
        return target_var
    raise ValueError(f"target_var {target_var!r} is not a coupling input {inputs} on group {group_name!r}")


def _resolve_coupling(network, edge):
    """The ``Coupling`` governing an edge, as ``(name, object)``.

    ``Edge.coupling`` is a name-reference slot (``inlined: false``), so it arrives either as a bare name — resolved here against the network's declared couplings — or as an inline ``Coupling`` that ``Network.__init__`` reattached.
    An edge that names no coupling inherits the network's own, when the network declares exactly one. Returns ``(None, None)`` when nothing is declared anywhere, i.e. the default linear route.
    """
    declared = {getattr(c, "name", None): c for c in network_couplings(network).values()}
    ref = getattr(edge, "coupling", None)
    if ref is None:
        return next(iter(declared.items())) if len(declared) == 1 else (None, None)
    if isinstance(ref, str):
        return ref, declared.get(ref)
    return getattr(ref, "name", None), ref


def _route_coupling(coupling, name, delayed: bool):
    """Build a selector-free ``PrePostCoupling`` for a route.

    A ``SignalRoute`` owns its source/local readouts, so the coupling must be constructed without ``incoming_states`` / ``local_states``. Linear coupling lowers directly — tvbo's ``a``/``b`` (``post_expression: a*gx + b``) are tvboptim's ``G``/``b``. Any other coupling function needs a selector-free emission of its own expressions, which is not implemented yet; it raises rather than being silently simulated as linear.
    """
    from tvboptim.experimental.network_dynamics.coupling import (
        DelayedLinearCoupling,
        LinearCoupling,
    )

    if name is not None and str(name) != "Linear":
        raise NotImplementedError(
            f"coupling {str(name)!r} is not yet lowered to a selector-free "
            "SignalRoute coupling; heterogeneous routes support Linear coupling."
        )
    params = normalize_params(getattr(coupling, "parameters", None))
    kwargs = {
        jl: float(params[tvbo_name].value)
        for tvbo_name, jl in (("a", "G"), ("b", "b"))
        if getattr(params.get(tvbo_name), "value", None) is not None
    }
    cls = DelayedLinearCoupling if delayed else LinearCoupling
    return cls(**kwargs)


def to_heterogeneous_network(
    network: Network,
    *,
    dynamics_lib=None,
    default_dynamics: str | None = None,
    delays: bool | None = None,
    max_delay: float | None = None,
    dt: float | None = None,
    time_unit: str | None = None,
    noise=None,
):
    """Build a tvboptim ``HeterogeneousNetwork`` from a heterogeneous tvbo Network.

    Nodes are partitioned into ``NodeGroup``s by their referenced dynamics (graph order = node order); edges are collapsed into ``SignalRoute``s keyed by ``(coupling NAME, target_var, delayed)`` — keying on object identity would split two edges naming one coupling into two routes, applying the shared graph twice. The shared graph is built by the same :func:`_build_graph` the homogeneous path uses, so the connectome weights (with signs) and delays carry over unchanged.

    Parameters
    ----------
    network : Network
        A heterogeneous tvbo Network (``is_heterogeneous(network)`` is True).
    dynamics_lib : mapping, optional
        ``{name: Dynamics}`` resolving each ``Node.dynamics`` reference. Defaults to ``network.dynamics``.
    default_dynamics : str, optional
        Name used for nodes that declare no ``dynamics`` of their own (``Node.dynamics`` is optional — the experiment's dynamics is the documented fallback).
    delays, max_delay, dt, time_unit : optional
        Forwarded to :func:`_build_graph`; ``delays=None`` auto-infers from the network's couplings (any ``delayed=True``).
    noise : Noise, optional
        The integration-level noise, which drives in each group the state variables it targets (:func:`_extract_noise`).
    """
    from tvboptim.experimental.network_dynamics import (
        HeterogeneousNetwork,
        NodeGroup,
        SignalRoute,
    )

    nodes = list(getattr(network, "nodes", None) or [])
    if not nodes:
        raise ValueError("to_heterogeneous_network: network has no nodes")
    dyn_lib = dict(dynamics_lib or getattr(network, "dynamics", None) or {})

    # `Node.id` identifies, it does not position, so ids are mapped to graph indices.
    node_index = network.node_index_map()
    group_idx: dict[str, list[int]] = {}
    node_group: list[str] = []
    for i, node in enumerate(nodes):
        dname = node_dynamics_name(node, default_dynamics)
        if dname is None:
            raise ValueError(
                f"node {i} ({getattr(node, 'label', '?')}) has no dynamics and the experiment declares none to fall back on"
            )
        group_idx.setdefault(dname, []).append(i)
        node_group.append(dname)

    if delays is None:
        # `delayed` may be declared only on edges, so both places are asked.
        delays = any(getattr(c, "delayed", False) for c in network_couplings(network).values()) or any(
            getattr(getattr(e, "coupling", None), "delayed", False) for e in (getattr(network, "edges", None) or [])
        )
    graph = _build_graph(network, delays=delays, max_delay=max_delay, dt=dt, time_unit=time_unit)

    # --- NodeGroups (+ per-group AbstractDynamics for readout validation)
    groups = {}
    optim_dyn = {}
    for dname, idxs in group_idx.items():
        dyn_obj = dyn_lib.get(dname)
        if dyn_obj is None:
            raise ValueError(f"dynamics {dname!r} not found; pass dynamics_lib or set network.dynamics[{{dname!r}}]")
        D = dyn_obj.execute("tvboptim")
        optim_dyn[dname] = D
        groups[dname] = NodeGroup(
            dynamics=D,
            nodes=np.asarray(idxs, dtype=int),
            noise=_extract_noise(dyn_obj, noise),
        )

    # --- collapse edges into routes keyed by (coupling name, target_var, delayed)
    routes_acc: dict = {}
    for edge in getattr(network, "edges", None) or []:
        s, t = getattr(edge, "source", None), getattr(edge, "target", None)
        if s is None or t is None:
            continue  # template/matrix edges live entirely in graph.weights
        if s not in node_index or t not in node_index:
            raise ValueError(
                f"edge {s} -> {t} references a node id that the network does not declare (known ids: {sorted(node_index)})"
            )
        sg, tg = node_group[node_index[s]], node_group[node_index[t]]
        cname, ccoup = _resolve_coupling(network, edge)
        edelayed = bool(getattr(ccoup, "delayed", delays)) if ccoup is not None else delays
        key = (cname, getattr(edge, "target_var", None), edelayed)
        acc = routes_acc.setdefault(key, {"source": {}, "target": {}, "coupling": ccoup})
        readout = _source_readout(getattr(edge, "source_var", None), optim_dyn[sg].STATE_NAMES, sg)
        prev = acc["source"].get(sg)
        if prev is not None and prev != readout:
            raise NotImplementedError(
                f"group {sg!r} emits inconsistent source_vars ({prev!r} vs "
                f"{readout!r}) on one route; a per-source route split is not yet "
                "implemented"
            )
        acc["source"][sg] = readout
        acc["target"][tg] = _target_input(getattr(edge, "target_var", None), optim_dyn[tg], tg)

    routes = {}
    single = len(routes_acc) == 1
    for i, ((cname, _target_var, edelayed), acc) in enumerate(routes_acc.items()):
        name = "coupling" if single else f"route_{i}"
        routes[name] = SignalRoute(
            source=acc["source"],
            coupling=_route_coupling(acc["coupling"], cname, edelayed),
            target=acc["target"],
        )

    return HeterogeneousNetwork(graph=graph, groups=groups, routes=routes)


def _heterogeneous_solution_to_dataarray(sol, het, network):
    """Assemble a ``HeterogeneousSolution`` into ONE labeled xarray ``DataArray``.

    Groups carry different state variables, so the ``variable`` axis is the ordered UNION of every group's variable names and a node holds ``NaN`` for variables its group lacks. Dims and coords are written directly as ``(time, variable, node)``, the layout a forward run has on every backend for models without modes, so the result is keyed at assembly time, with no positional reshaping or ``TimeSeries`` round-trip downstream.

    ``sol.to_graph`` owns the group -> graph-node scatter and its NaN fill, so the ordering contract stays on the tvboptim side. Variables are written into a preallocated container rather than stacked, which would hold a second full copy of the result while it copies.
    """
    import xarray as xr

    var_order: list[str] = []
    for g in het.group_names:
        for v in sol.variable_names.get(g) or []:
            if v not in var_order:
                var_order.append(v)

    ts = np.asarray(sol.ts)
    first = np.asarray(sol.to_graph(var_order[0]))
    n_time, n_nodes = first.shape
    data = np.empty((n_time, len(var_order), n_nodes), dtype=first.dtype)
    data[:, 0, :] = first
    for k, v in enumerate(var_order[1:], 1):
        data[:, k, :] = np.asarray(sol.to_graph(v))
    node_labels = [str(x) for x in (network.node_labels or list(range(n_nodes)))]
    return xr.DataArray(
        data=data,
        dims=["time", "variable", "node"],
        coords={"time": ts, "variable": var_order, "node": node_labels},
        name="HeterogeneousSolution",
    )


def _declared_covariance(dyn_obj, context=None):
    """The one ``(covariance, axis)`` a dynamics declares, or ``(None, None)``.

    Resolved through ``param_io`` so the matrix carries the same provenance a parameter does — a literal, a file, or (the usual case) a ``producer:``. Every noisy state variable must agree on the structure: tvboptim draws one Wiener block per step for all of them, so two different covariances cannot both be imposed on it, and silently honouring one would change the science on the other.
    """
    from tvbo.data import param_io

    found = None
    for sv_name, sv in (dyn_obj.state_variables).items():
        noise = getattr(sv, "noise", None)
        cov = getattr(noise, "covariance", None) if noise is not None else None
        if cov is None:
            continue
        axis = getattr(noise, "correlated_over", None)
        if axis is None:
            raise ValueError(
                f"state variable {sv_name!r}: `noise.covariance` is set but "
                f"`noise.correlated_over` is not. A covariance without a named axis "
                f"does not identify a process; set it to `node` (or `state`/`mode`)."
            )
        axis = str(axis)
        matrix = np.asarray(param_io.resolve(cov, context=context), dtype=float)
        if found is None:
            found = (matrix, axis, sv_name)
        elif found[1] != axis or not np.array_equal(found[0], matrix):
            raise ValueError(
                f"state variables {found[2]!r} and {sv_name!r} declare different "
                f"correlated noise; one Wiener block is shared across all noisy states, "
                f"so they must declare the same covariance and axis."
            )
    return (found[0], found[1]) if found else (None, None)


def _correlated_noise_factors(lib, het, context=None):
    """Per-group covariance factors for every group whose dynamics declares one.

    Groups are named after their dynamics, so the library key *is* the group key. Each group keeps its own factor rather than one winning globally: a heterogeneous network may legitimately drive its groups with different processes, and a group that declares no covariance must keep its independent increment.

    Returns ``(factors_by_group, axis)``, or ``(None, None)`` when nothing is declared.
    """
    from tvbo.classes.correlated_noise import covariance_factor

    factors, axes = {}, set()
    for name in het.group_names:
        dyn = (lib or {}).get(name)
        if dyn is None:
            continue
        cov, axis = _declared_covariance(dyn, context=context)
        if cov is None:
            continue
        n_group_nodes = len(het.group_nodes[name])
        if axis in ("node", "region") and cov.shape[0] != n_group_nodes:
            raise ValueError(
                f"group {name!r}: `noise.covariance` is {cov.shape[0]}x{cov.shape[0]} "
                f"but the group has {n_group_nodes} nodes; a covariance over the node "
                f"axis must be square in the number of nodes."
            )
        factors[name] = covariance_factor(cov, name=f"{name}.noise.covariance")
        axes.add(axis)
    if not factors:
        return None, None
    if len(axes) > 1:
        raise ValueError(
            f"groups declare `noise.correlated_over` on different axes ({sorted(axes)}); "
            f"one solver mixes every group's increment, so they must agree."
        )
    return factors, axes.pop()


def _seed_group_noise(config, het, seed: int) -> None:
    """Seed every noisy group's PRNG from the experiment's resolved seed.

    ``prepare`` leaves each group on tvboptim's default ``jax.random.key(0)``, so without this the declared ``execution.random_seed`` is ignored and two groups of matching shape draw byte-identical noise. Folding the group's index into one base key gives each an independent stream that still reproduces from the declared seed.
    """
    import jax

    base = jax.random.key(int(seed))
    for i, name in enumerate(het.group_names):
        noise = getattr(config.groups[name], "noise", None)
        if noise is not None:
            noise.key = jax.random.fold_in(base, i)


def run_heterogeneous_tvboptim(experiment, *, dynamics_lib=None, seed=None, **kwargs):
    """Run a heterogeneous ``SimulationExperiment`` on tvboptim, in process.

    Builds a ``HeterogeneousNetwork`` from the experiment's network, integrates it by the declared method (`solver_class`), and returns an ``ExperimentResult`` whose integration ``TimeSeries`` carries a per-group variable union (see :func:`_heterogeneous_solution_to_dataarray`). This is the P1 path that lets ``exp.run("tvboptim")`` handle heterogeneous networks without the codegen experiment template (that is a later milestone). *seed* overrides the recipe's ``execution.random_seed``. Unknown ``kwargs`` (e.g. ``benchmark``, ``mode``) are accepted and ignored.

    The window is `BaseAdapter.get_integration_info`'s, as on every other backend: ``transient_time`` is integrated ahead of the measured ``duration`` in the same scan, and the result's ``.data`` is the measured window with the settle kept on ``.transient``.
    """
    from tvboptim.experimental.network_dynamics import prepare

    from tvbo.data.types import ExperimentResult, SimulationResult

    refuse_observations(experiment, "heterogeneous tvboptim")
    refuse_parameter_starts(experiment, "heterogeneous tvboptim")
    refuse_trial_network(experiment, "heterogeneous tvboptim")
    adapter = TvboptimAdapter(experiment)
    network = experiment.network
    lib = dynamics_lib if dynamics_lib is not None else adapter.build_dynamics_dict()
    for dynamics in lib.values():
        refuse_model_events(
            post_step_resets(dynamics, "heterogeneous tvboptim"),
            "heterogeneous tvboptim",
            "a grouped network steps one state per group, and the per-step event wrapper applies one model's events to one state",
        )
    default_dyn = next(iter(lib), None) if dynamics_lib is None else None
    window = adapter.get_integration_info()
    dt, method, n_transient = window["dt"], window["method"], window["n_transient"]
    het = to_heterogeneous_network(
        network,
        dynamics_lib=lib,
        default_dynamics=default_dyn,
        dt=dt,
        time_unit=experiment._clock(),
        noise=getattr(experiment.integration, "noise", None),
    )

    n_steps = max(1, n_transient + window["n_measured"])
    evaluation = coupling_evaluation_in_effect(experiment.integration, declared_node_count(network))
    solver = solver_type(method, experiment.integration)(
        block_size=min(100, n_steps), recompute_coupling_per_stage=evaluation == "per_stage"
    )
    _factors, _axis = _correlated_noise_factors(lib, het, context=experiment)
    if _factors is not None:
        from tvbo.classes.correlated_noise import CorrelatedNoiseSolver

        solver = CorrelatedNoiseSolver(solver, _factors, axis=_axis)

    # One scan over (-settle, duration] on the measurement clock: the settle ends at t = 0 and `n_transient` cuts it off `.data`.
    simulate, config = prepare(het, solver, t0=-n_transient * dt, t1=window["duration"], dt=dt)
    _seed_group_noise(config, het, run_seed(experiment) if seed is None else seed)
    sol = simulate(config)
    da = _heterogeneous_solution_to_dataarray(sol, het, network)
    return ExperimentResult(
        integration=SimulationResult(data=da, n_transient=n_transient),
        source=experiment,
        name=getattr(experiment, "label", None),
    )
